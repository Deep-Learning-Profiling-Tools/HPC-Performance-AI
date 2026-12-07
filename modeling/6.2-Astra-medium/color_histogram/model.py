#!/usr/bin/env python3
"""Wall-clock model of color_histogram_cuda. All defaults are illustrative.

Evidence paths are relative to level1/color_histogram. CMakeLists.txt builds
one BACKEND=CUDA implementation, cuda/impl/default.cu. inputs.yaml supplies the
pixel counts below, seed 1, one GPU and one invocation. No tier passes -n,
so cuda/main.cc supplies 256 colors. common/hist_benchmark.cc::Initialize
uses new[] (pageable host buffers) and rand_r % num_colors before the timer.

cuda/main.cc brackets exactly impl_run (cuda/impl/impl.h) with
HPCPERF_ROI_BEGIN_SYNC / HPCPERF_ROI_END_SYNC. Context setup via cudaFree(0)
precedes it. CheckDeviceErrors, impl_release, capture, Verify and host cleanup
follow it. The blocking result copy already waits for Histogram. The model
sums ordered default-stream stages and exposed host overheads. Calibrate API
latencies as non-overlapped costs, excluding device work already charged.
Use end-to-end pageable copy bandwidths including staging and device access.

The kernel model approximates block-local phases as successive grid phases.
The barrier is per block, so different blocks can actually be in different
phases. Within each phase, competing resource times combine by maximum.
Use sustained rates for this small fixed grid (128 blocks, only two warps
each), including occupancy, instruction mix, cache effects and contention.
The private arrays occupy 8 MiB logically. Their local-memory accesses may
hit cache or amplify transactions for lane-dependent addresses. Local GB/s
is useful requested bytes/s through that hierarchy, not a DRAM traffic claim.
Atomic throughput should reflect warps merging into the same 256 hot bins.

Small N pays fixed allocation/API, private initialization and full-bin scan
costs. As pixels/thread grows the number of merges saturates, while upload,
pixel reads and private increments grow linearly. Compare 4/H2D seconds per
pixel with the count phase's per-pixel resource times to find the large-tier
bottleneck on a particular machine (bandwidths expressed in bytes/s).
"""

import argparse
import json
import math


PIXELS = {"x2097152": 2097152, "x16777216": 16777216, "x50331648": 50331648}
COLORS = 256
THREADS = 128 * 64
WORD = 4  # sizeof(uint32_t), bytes
GIGA = 1e9
US = 1e-6


def expected_merges(n):
    """Each thread atomically adds once for each distinct color it encounters.

    Each registered N is divisible by THREADS; each thread visits k=N/T
    pixels in grid strides. For independent uniform colors, P(bin untouched)
    is (1-1/C)^k. This approximates the seeded sequence's occupancy. Exact
    bounds for these nonempty threads are T <= merges <= T*min(k,C).
    """
    k = n // THREADS
    return THREADS * COLORS * -math.expm1(k * math.log1p(-1 / COLORS))


def kernel_seconds(n, h):
    """Histogram: source-level lane operations and useful byte counts.

    Model one private zero per thread/bin, one private RMW per pixel, and
    one private load/test per thread/bin (reuse loaded value for atomic).
    Count loop also reads one coalesced u32 pixel per lane; the two memory
    streams may compete for DRAM. local_dram_ratio converts requested local
    bytes to estimated DRAM bytes, absorbing caching and sector overfetch.
    Treat pixel reads as streaming from DRAM. Atomic RMWs logically read and
    write 4 B each; the hot 1 KiB result's traffic and serialization are
    included in the effective atomic rate. The issue ceiling is expressed
    in completed source loop iterations/s, folding in index advances, loop
    control, predication, and (in the count loop) the integer increment.
    """
    bins = THREADS * COLORS
    issue = h.loop_giter_s * GIGA
    dram = h.dram_gb_s * GIGA
    local = h.local_gb_s * GIGA

    def phase(iterations, local_bytes, pixel_bytes=0, atomic_time=0):
        return max(iterations / issue, local_bytes / local,
                   (pixel_bytes + local_bytes * h.local_dram_ratio) / dram,
                   atomic_time)

    init = phase(bins, WORD * bins)
    count = phase(n, 2 * WORD * n, WORD * n)
    merges = expected_merges(n) if h.merges_per_thread is None else THREADS * h.merges_per_thread
    merge = phase(bins, WORD * bins, atomic_time=merges / (h.atomic_gops_s * GIGA))
    # One __syncthreads per block. Effective exposed grid-wide stall in us.
    return init + count + h.barrier_us * US + merge


def predict(n, h):
    """impl_run: two mallocs, upload, zero result, one launch, download."""
    result_bytes = WORD * COLORS
    api = (2 * h.malloc_us + 2 * h.copy_us + h.memset_us + h.launch_us + h.sync_us) * US
    upload = WORD * n / (h.h2d_gb_s * GIGA)
    zero = result_bytes / (h.dram_gb_s * GIGA)
    download = result_bytes / (h.d2h_gb_s * GIGA)
    return api + upload + zero + kernel_seconds(n, h) + download


def main():
    parser = argparse.ArgumentParser(
        description="CUDA color_histogram ROI model. Hardware defaults are illustrative, unmeasured.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=PIXELS, default="x2097152", help="registered pixel workload")
    parser.add_argument("--variant", choices=["default"], default="default", help="CUDA implementation")
    rates = [
        ("h2d-gb-s", 20, "pageable upload GB/s"),
        ("d2h-gb-s", 18, "pageable download GB/s"),
        ("dram-gb-s", 600, "effective device DRAM GB/s"),
        ("local-gb-s", 400, "effective private-array useful GB/s"),
        ("loop-giter-s", 100, "billion lane loop iterations/s"),
        ("atomic-gops-s", 2, "billion contended u32 global atomic adds/s"),
    ]
    overheads = [
        ("malloc-us", 12, "us per device allocation with a warm context"),
        ("copy-us", 4, "fixed us per cudaMemcpy"),
        ("memset-us", 3, "fixed us per cudaMemset"),
        ("launch-us", 5, "fixed us per kernel launch"),
        ("sync-us", 0, "additional exposed synchronization or ROI overhead in us"),
        ("barrier-us", 0.2, "effective exposed kernel barrier cost in us for the grid"),
        ("local-dram-ratio", 0.25, "DRAM bytes per requested private-array byte"),
    ]
    for name, default, help_text in rates + overheads:
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    parser.add_argument("--merges-per-thread", type=float,
                        help="mean distinct colors/thread; defaults to uniform occupancy estimate")
    args = parser.parse_args()
    for name, _, _ in rates + overheads:
        value = getattr(args, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0 or (value == 0 and name in {r[0] for r in rates}):
            parser.error("invalid value for --" + name)
    n = PIXELS[args.input]
    limit = min(COLORS, n // THREADS)
    if args.merges_per_thread is not None and not 1 <= args.merges_per_thread <= limit:
        parser.error(f"--merges-per-thread must be between 1 and {limit}")
    seconds = predict(n, args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("parameters exceed the numeric range of the model")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
