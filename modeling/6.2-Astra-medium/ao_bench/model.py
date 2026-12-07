#!/usr/bin/env python3
"""Analytical elapsed seconds for the ao_bench CUDA ROI.

Evidence (paths relative to the ao_bench source directory):
  inputs.yaml supplies the three square images below, one render, 2x2
  subsampling, one GPU, and the registered default. CMakeLists.txt builds
  ao_bench_cuda from cuda/main.cu and cuda/impl/default.cu for BACKEND=CUDA.
  cuda/impl/impl.h defines vec, Sphere, Plane, Input and Output.
  cuda/main.cu::main brackets impl_run with HPCPERF_ROI_{BEGIN,END}_SYNC.
  Scene construction, host image malloc/memset and cudaFree(0) precede it.
  The final error check, impl_release, PPM output and host free follow it.

This is a source-operation model, not a CUDA instruction simulator. Count
FP32 adds/subtracts/multiplies individually (FMA = 2); count sqrt, divide,
sin and cos separately. Omit sign changes, moves, comparisons, casts and
loop/index instructions from arithmetic demand. Use sustained effective
rates for this mix to allow for divergence, register pressure, instruction
lowering, compiler simplification and occupancy. No rates are measurements.

For calibration, use primary-hit and conditional path frequencies for this
view and effective GPU rates at this block size. The small scene is assumed
cache resident, with temporaries in registers. Calibrate pageable copy rates
end to end and per-call latencies with an initialized context. Increasing
image area amortizes fixed host/API time. For these aligned tiers with the
same view and rates, ray work, RGB traffic and copy-back all scale with area:
there is no intrinsic large-size change of kernel bottleneck. Compare the
kernel resource times, then compare their maximum with the serial D2H time.
"""
import argparse
import json
import math


# (width pixels, height pixels, renders, primary samples per axis)
INPUTS = {
    "w1664-h1664-iter1": (1664, 1664, 1, 2),
    "w4736-h4736-iter1": (4736, 4736, 1, 2),
    "w8192-h8192-iter1": (8192, 8192, 1, 2),
}
DEFAULT_INPUT = "w1664-h1664-iter1"
SPHERE_BYTES = 3 * 4 * 4  # 3 spheres, each center.xyz and radius in float32


def kernel_seconds(width, height, samples, a):
    """One render_kernel, ceil(W/16) x ceil(H/16) blocks of 16x16 threads.

    All registered dimensions fill every block. Each active lane owns one
    pixel, seeds RNG once and accumulates in registers until the RGB stores.
    h=hit_fraction is per primary sample. The plane covers roughly the lower
    half of the view, and spheres extend above the horizon. Use 0.55 as an
    illustrative estimate. Secondary count ranges from 0 to 64 per primary.
    The same three sphere tests and one plane test run even after a hit.
    """
    pixels = width * height
    primary = pixels * samples**2
    hits = primary * a.hit_fraction
    secondary = 8**2 * hits  # NAO_SAMPLES squared in ambient_occlusion
    rays = primary + secondary

    # vdot = 3 mul + 2 add. Sphere base: rs (3), B and C dots
    # (10), radius squared and subtract (2), D (2). D>0 adds a
    # sqrt and subtraction. A closest update computes p (6), n (3)
    # and normalizes (dot, sqrt, 3 divides assuming a nonzero vector).
    sphere_tests = 3 * rays
    positive_d = sphere_tests * a.discriminant_fraction
    updates = positive_d * a.sphere_update_fraction
    fp = 17 * sphere_tests + positive_d + 14 * updates
    roots = positive_d + updates
    divides = 3 * updates

    # Plane: dots for d,v (10), then dot(org,n)+d and divide.
    # Treat near-parallel rays as negligible. Closest update forms p.
    fp += 16 * rays + 6 * rays * a.plane_update_fraction
    divides += rays

    # Camera coordinates: assume half-width/height hoisted; add and
    # subtract per axis, two quotients per axis. Normalize direction.
    fp += (4 + 5) * primary
    roots += primary
    divides += 7 * primary

    # Per primary hit: offset p (6), two crosses (2*9), two basis
    # normalization dots (2*5), final AO subtract and RGB accumulation (1+3).
    fp += 38 * hits
    roots += 2 * hits
    divides += 7 * hits  # 2*3 for the basis and 1 for AO scaling

    # Each AO sample draws theta,phi: 2 RNG float subtracts, 1 phi
    # multiply, 2 trig-result multiplies, 2 ops under sqrt for z,
    # and 3 dots to rotate. Only occluded samples increment the sum.
    fp += (22 + a.occluded_fraction) * secondary
    roots += 2 * secondary
    trig = 2 * secondary
    # RNG::operator(): 3 shift/XOR pairs, mask and OR per call.
    bit_ops = 2 * 8 * secondary
    # Average and clamp three channels (divide, scale by 255.5).
    divides += 3 * pixels
    fp += 3 * pixels

    # Logical sphere references request 48 bytes/ray. Default assumes
    # one cold scene fill per render; miss fraction interpolates to the
    # uncached logical load volume. Plane (24 B) is a by-value kernel
    # argument. The ideal RGB write volume is 3 B/pixel; sector waste,
    # caching of the stores and spills require an effective bandwidth.
    dram_bytes = 3 * pixels + SPHERE_BYTES * (1 + (rays - 1) * a.scene_miss_fraction)
    # Roofline approximation: independent resource ceilings can overlap
    # across resident warps. Aggregate special math at one effective rate
    # calibrated for this instruction mix (sqrt/div/trig costs can differ).
    return max(fp / (a.gpu_tflops * 1e12),
               (roots + divides + trig) / (a.math_gops * 1e9),
               bit_ops / (a.integer_gops * 1e9),
               dram_bytes / (a.dram_gbps * 1e9))


def predict(workload, a):
    """impl_run repeats render serially, including allocation and teardown."""
    width, height, renders, samples = workload
    # cudaMemcpy and the launch share default-stream order. The D2H copy
    # waits for the kernel and returns a complete image in pageable host
    # memory. Its bandwidth includes staging. Do not charge the wait twice.
    upload = SPHERE_BYTES / (a.h2d_gbps * 1e9)
    download = 3 * width * height / (a.d2h_gbps * 1e9)
    # Successful non-DEBUG path. API costs are non-overlapped overheads,
    # exclusive of byte transport and kernel service; host_us covers
    # impl_run loop, render argument setup and successful status checks.
    overhead = (2 * a.malloc_us + 2 * a.free_us + 2 * a.copy_us
                + a.launch_us + a.host_us) * 1e-6
    return renders * (overhead + upload + kernel_seconds(width, height, samples, a)
                      + download)


def main():
    parser = argparse.ArgumentParser(
        description="ao_bench CUDA ROI estimate. Hardware and branch defaults are illustrative.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT)
    parser.add_argument("--variant", choices=["default"], default="default",
                        help="cuda/impl/default.cu, target ao_bench_cuda")
    for name, value, help_text in [
        ("gpu-tflops", 20, "effective FP32 TFLOP/s"),
        ("math-gops", 600, "effective billion mixed sqrt/div/sin/cos calls/s"),
        ("integer-gops", 10000, "effective billion RNG bit operations/s"),
        ("dram-gbps", 800, "effective kernel DRAM GB/s"),
        ("h2d-gbps", 20, "pageable host-to-device GB/s"),
        ("d2h-gbps", 18, "pageable device-to-host GB/s"),
        ("malloc-us", 12, "device allocation overhead in us/call"),
        ("free-us", 8, "device free overhead in us/call"),
        ("copy-us", 4, "fixed memcpy overhead in us/call"),
        ("launch-us", 5, "kernel launch overhead in us/call"),
        ("host-us", 0.5, "remaining CPU overhead in us/render"),
        ("hit-fraction", 0.55, "fraction of primary rays hitting scene"),
        ("discriminant-fraction", 0.12, "fraction of all sphere tests with D>0"),
        ("sphere-update-fraction", 0.25, "fraction of D>0 tests updating closest hit"),
        ("plane-update-fraction", 0.25, "fraction of all plane tests updating closest hit"),
        ("occluded-fraction", 0.2, "fraction of AO rays that hit any object"),
        ("scene-miss-fraction", 0, "fraction of repeated logical sphere bytes reaching DRAM"),
    ]:
        parser.add_argument("--" + name, type=float, default=value, help=help_text)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if name in ("variant", "input"):
            continue
        if (not math.isfinite(value) or value < 0
                or (name.endswith("_fraction") and value > 1)
                or (not name.endswith(("_us", "_fraction")) and value == 0)):
            parser.error("invalid value for --" + name.replace("_", "-"))
    seconds = predict(INPUTS[args.input], args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("parameters exceed the numeric range of the model")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
