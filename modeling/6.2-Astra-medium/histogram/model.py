#!/usr/bin/env python3
"""Analytical elapsed seconds for the histogram CUDA ROI.

Evidence paths are relative to level1/histogram. CMakeLists.txt links cuda/main.cu
with cuda/impl/{smem,gmem}.cu as histogram_{smem,gmem}_cuda. inputs.yaml selects
one genre per run, one iteration and entropy reduction zero. cuda/impl/impl.h
defines the channel counts and bins. In main, HPCPERF_ROI_BEGIN_SYNC follows
GenerateRandomImage, host conversions, output poisoning and cudaFree(0) context
setup. HPCPERF_ROI_END_SYNC follows impl_run, before hpcperf_check_device,
impl_release, reporting, verification and capture.

Times use decimal GB and billions of operations. Defaults are illustrative,
uncalibrated values. Supply sustained rates for this grid and memory hierarchy.
The first pass has only 256 blocks and the reduction only 2 or 6. An effective
reduction bandwidth should capture cache residency, low concurrency and latency
of its strided loop. Launch latency means exposed dispatch time on the critical
path. Fit malloc/free and copy startup with a warm context, excluding waits for
already-accounted device work. Copy bandwidth is end-to-end for pageable host
buffers, including runtime staging. The synchronized boundaries and blocking
readback enclose all work. There are no independent streams or pipelined images.

For fixed genre, allocation/API costs, partial initialization/export and merge
are fixed; transfer and binning slopes grow with image area. Within binning,
compare bytes/pixel divided by bandwidth, decode operations/pixel divided by
issue rate, and channel updates/pixel divided by contention-adjusted atomic
rate. The largest sets the pixel-loop slope. Upload adds pixel size/H2D rate
even if atomics dominate device execution. float4 uploads 16 bytes per pixel
for three updates; uchar4 uploads four for three; uchar1 uploads one for one.
"""

import argparse
import json
import math


# inputs.yaml, in s/m/l order within each genre. Dimensions in pixels.
SIZES = {
    "uchar1": ((3584, 2016), (10880, 6120), (18816, 10584)),
    "uchar4": ((1920, 1080), (5376, 3024), (9472, 5328)),
    "float4": ((896, 504), (2688, 1512), (4736, 2664)),
}
INPUTS = {f"{genre}-w{w}-h{h}-i1": (genre, w, h, 1)
          for genre, sizes in SIZES.items() for w, h in sizes}
DEFAULT_INPUT = "uchar1-w3584-h2016-i1"
# (bytes per pixel, active channels); alpha is transported but never binned.
FORMATS = {"uchar1": (1, 1), "uchar4": (4, 3), "float4": (16, 3)}
BLOCKS = 16 * 16
BINS = 256


def collision_factor(genre, sensitivity):
    """Estimate same-address serialization using the view of a random warp lane.

    For iid bin probabilities p, its 31 peers contribute 31*sum(p^2) matching
    addresses on average. Model a linear fractional service penalty per match.
    This is a calibration proxy, not the exact warp completion time; rates and
    sensitivity absorb bank conflicts, concurrent warps and atomic combining.
    Sensitivity zero uses a directly calibrated workload-specific atomic rate.
    """
    pair_probability = 1 / BINS
    if genre == "uchar1":
        # main averages three uniform random bytes with integer truncation.
        # Coefficients of (1+x+...+x^255)^3 count ordered triples by sum.
        # Inclusion-exclusion removes triples with components exceeding 255.
        counts = [0] * BINS
        for total in range(3 * 255 + 1):
            for j, coefficient in enumerate((1, -3, 3)):
                k = total - BINS * j
                if k >= 0:
                    counts[total // 3] += coefficient * (k + 2) * (k + 1) // 2
        pair_probability = sum((count / BINS**3)**2 for count in counts)
    # For float4, converting byte/256 back via DecodePixel's *256 is exact.
    return 1 + sensitivity * 31 * pair_probability


def service(amount, giga_rate):
    """Seconds at a rate in billions of units per second."""
    return (amount / 1e9) / giga_rate


def binning_seconds(genre, pixels, variant, h):
    """histogram_{smem,gmem}_atomics, one launch with 32x4 threads per block.

    The 2-D grid strides by 512 columns and 64 rows, visiting every pixel once.
    Approximate concurrent pixel fetch, decode and atomic issue with a roofline
    max. Loop/address overhead and partial occupancy enter the effective rates.
    Block-local phases are ordered by __syncthreads(); residual barrier stalls
    may be included in the effective rates. Summing phase costs approximates
    aggregate execution when blocks reach their barriers at different times.
    """
    size, channels = FORMATS[genre]
    bins = channels * BINS
    updates = pixels * channels
    # DecodePixel widens each byte, or multiplies and converts each float.
    decode = service(updates * (2 if genre == "float4" else 1), h.decode_gops)
    partial_bytes = 4 * BLOCKS * bins
    pixel_bytes = pixels * size
    if variant == "smem":
        # Shared zeroing covers 3 padding words per block. Following the second
        # barrier the export reads only active shared words and stores to global.
        setup = service(4 * BLOCKS * (bins + 3), h.shared_gbs)
        export = max(service(partial_bytes, h.shared_gbs),
                     service(partial_bytes, h.device_gbs))
        atomic_rate = h.shared_gatomics
        # Each 32-bit atomic is logically a 4-byte read plus a 4-byte write.
        atomic_memory = service(8 * updates, h.shared_gbs)
    else:
        # Global active words are cleared in place. Only a fraction of logical
        # RMW traffic may reach backing memory when the hot partials fit cache.
        setup = service(partial_bytes, h.device_gbs)
        export = 0
        pixel_bytes += 8 * updates * h.atomic_backing_fraction
        atomic_rate = h.global_gatomics
        atomic_memory = 0
    atomic = service(updates, atomic_rate) * collision_factor(genre, h.contention)
    return setup + max(service(pixel_bytes, h.device_gbs), decode, atomic,
                       atomic_memory) + export


def merge_seconds(channels, h):
    """histogram_{smem,gmem}_accum: 128 threads/block, exactly one thread/bin.

    Each sums 256 uint32 loads/adds at stride NUM_PARTS=1024 words, then
    overwrites one uint32 output. Neighboring lanes load neighboring bins.
    """
    bins = BINS * channels
    adds = bins * BLOCKS
    return max(service(4 * (adds + bins), h.merge_gbs), service(adds, h.add_gops))


def predict(workload, variant, h):
    """run_genre and run_{smem,gmem}_atomics, in default-stream order."""
    genre, width, height, iterations = workload
    size, channels = FORMATS[genre]
    pixels = width * height
    # Outer allocations: image and histogram. Their frees are after ROI_END.
    # Each iteration queries properties, allocates BLOCKS*1024*4 = 1 MiB,
    # launches the dependent kernels, and frees the partial buffer. cudaMalloc
    # reserves space; the first kernel explicitly initializes the live words.
    upload = service(pixels * size, h.h2d_gbs)
    download = service(4 * BINS * channels, h.d2h_gbs)
    outer = (2 * h.malloc_us + 2 * h.copy_us + h.boundary_us) * 1e-6
    inner = (h.query_us + h.malloc_us + 2 * h.launch_us + h.free_us) * 1e-6
    iteration = inner + binning_seconds(genre, pixels, variant, h) + merge_seconds(channels, h)
    return outer + upload + iterations * iteration + download


def main():
    parser = argparse.ArgumentParser(
        description="Predict CUDA histogram ROI seconds. Hardware defaults are illustrative and uncalibrated.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT, help="registered input ID")
    parser.add_argument("--variant", choices=("smem", "gmem"), default="smem", help="CUDA implementation")
    rates = (
        ("h2d-gbs", 24, "upload GB/s"), ("d2h-gbs", 20, "download GB/s"),
        ("device-gbs", 600, "first-pass effective global bandwidth, GB/s"),
        ("shared-gbs", 4000, "shared-memory GB/s"),
        ("merge-gbs", 40, "small-grid reduction bandwidth, GB/s"),
        ("decode-gops", 500, "effective pixel decode rate, billion scalar ops/s"),
        ("add-gops", 80, "small-grid reduction rate, billion adds/s"),
        ("shared-gatomics", 200, "shared billion updates/s before contention penalty"),
        ("global-gatomics", 35, "global billion updates/s before contention penalty"),
    )
    overheads = (
        ("contention", 1, "fractional atomic cost increase per matching peer"),
        ("atomic-backing-fraction", 0.02, "fraction [0,1] of logical global atomic bytes charged to backing memory"),
        ("malloc-us", 8, "host/runtime microseconds per allocation"),
        ("free-us", 5, "host/runtime microseconds per partial free, excluding kernel wait"),
        ("query-us", 1, "microseconds per cudaGetDeviceProperties call"),
        ("launch-us", 4, "exposed microseconds per kernel dispatch"),
        ("copy-us", 3, "fixed microseconds per cudaMemcpy"),
        ("boundary-us", 0, "residual synchronized ROI marker/host overhead, microseconds per run"),
    )
    for name, default, description in rates + overheads:
        parser.add_argument("--" + name, type=float, default=default, help=description)
    args = parser.parse_args()
    for name, _, _ in rates + overheads:
        value = getattr(args, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name} must be finite and nonnegative")
    for name, _, _ in rates:
        if getattr(args, name.replace("-", "_")) == 0:
            parser.error(f"--{name} must be positive")
    if args.atomic_backing_fraction > 1:
        parser.error("--atomic-backing-fraction must be at most 1")
    seconds = predict(INPUTS[args.input], args.variant, args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("parameters give elapsed time outside the representable range")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
