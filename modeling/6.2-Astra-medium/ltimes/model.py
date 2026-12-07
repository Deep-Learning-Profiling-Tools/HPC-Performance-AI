#!/usr/bin/env python3
"""Analytical wall time of the ltimes_cuda region in level1/ltimes.

Evidence (paths relative to that benchmark): inputs.yaml supplies (size, reps)
and the default input. CMakeLists.txt builds cuda/main.cu + cuda/impl/default.cu
for BACKEND=CUDA. cuda/impl/impl.h specifies the host-to-host contract.
main places impl_run between HPCPERF_ROI_BEGIN_SYNC and HPCPERF_ROI_END_SYNC.
Host data generation, output poisoning and context setup precede the markers.
The later error checks, impl_release, golden capture and CPU check follow them.

In default.cu::ltimes, one active lane owns one (zone, group, moment) and
performs D multiply-adds (2 FP64 FLOPs each) on every launch. All counts are
independent of array values. Per direction the source references ell and psi
and reads and updates phi (32 logical bytes per lane). Physical traffic
depends on compilation and caches. Our streaming estimate assumes phi's
partial sums stay on chip within a launch, the warp shares its D psi values,
and all groups reuse the M*D ell table. Thus one launch streams phi twice,
psi once and ell once. Reuse across launches can reduce off-chip traffic
when the arrays fit in cache. Strided ell loads, imperfect coalescing and
repeated phi accesses can reduce throughput. Calibrate device-gbps as
streaming-estimate bytes / memory service time for the relevant working set.

The roofline compares useful FLOPs per streaming byte with lane-adjusted
FP64 FLOP/s per byte/s. Below that balance the memory term dominates the
kernel. Fixed allocation/API and submission costs matter more at small size.
For larger inputs the kernel work and host-link payloads both grow with Z;
the slower directional link or the repeated kernels may dominate the ROI.
All defaults are illustrative scenario inputs, with decimal GB and TFLOP.
"""

import argparse
import json
import math


INPUTS = {
    "size200000": (200000, 50),
    "size1600000": (1600000, 50),
    "size4900000": (4900000, 50),
}
D, G, M = 6, 32, 25  # directions, energy groups, moments (cuda/main.cu)
DOUBLE_BYTES = 8  # common/rp_common.hpp::Real_type


def zones(size):
    """main's target_size is a requested number of psi elements."""
    return max(1, (size + D * G // 2) // (D * G))


def array_bytes(z):
    return tuple(DOUBLE_BYTES * n for n in (M * G * z, M * D, D * G * z))


def kernel_seconds(z, hw):
    """One default.cu launch, assuming a saturated grid and overlapping roofs."""
    outputs = M * G * z
    # Grid (ceil(M/32), ceil(G/4), ceil(Z/2)), blocks of 32*4*2.
    blocks = ((M + 31) // 32) * ((G + 3) // 4) * ((z + 1) // 2)
    active_fraction = outputs / (blocks * 256)
    compute = (2 * D * outputs) / (hw.fp64_tflops * 1e12 * active_fraction)
    phi, ell, psi = array_bytes(z)
    memory = (2 * phi + ell + psi) / (hw.device_gbps * 1e9)
    return max(compute, memory)


def predict(size, reps, hw):
    """Ordered default-stream timeline in seconds (one call to impl_run)."""
    z = zones(size)
    phi, ell, psi = array_bytes(z)
    # Ordinary new[] in rp_common.hpp: directional effective copy rates
    # include any pageable-memory staging. Each cudaMemcpy has a setup cost.
    upload = (phi + ell + psi) / (hw.h2d_gbps * 1e9)
    download = phi / (hw.d2h_gbps * 1e9)
    fixed = (3 * hw.malloc_us + 4 * hw.copy_us + hw.control_us) * 1e-6
    submit = hw.launch_us * 1e-6
    kernel = kernel_seconds(z, hw)
    # No inter-launch barrier: host submissions can overlap earlier kernels.
    # Each kernel uses the preceding phi and executes in stream order. First
    # submission and last execution bookend a two-stage pipeline. The explicit
    # sync drains it before D2H; its wait is already in this critical path.
    batch = submit + (reps - 1) * max(submit, kernel) + kernel
    return fixed + upload + batch + download


def main():
    parser = argparse.ArgumentParser(
        description="Predict CUDA ltimes ROI seconds. Hardware defaults are illustrative.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default="size1600000")
    parser.add_argument("--variant", choices=["default"], default="default",
                        help="cuda/impl/default.cu (Base_CUDA)")
    for name, default, help_text in (
        ("fp64-tflops", 10, "sustained FP64 TFLOP/s with all lanes active"),
        ("device-gbps", 800, "effective kernel bandwidth in streaming GB/s"),
        ("h2d-gbps", 20, "effective pageable host-to-device GB/s"),
        ("d2h-gbps", 18, "effective pageable device-to-host GB/s"),
        ("malloc-us", 10, "warm-context device allocation time in us/call"),
        ("copy-us", 3, "fixed copy setup time in us/call"),
        ("launch-us", 4, "host loop and enqueue time in us/launch"),
        ("control-us", 3, "total residual host setup, error check and sync overhead in us/ROI"),
    ):
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if name in ("input", "variant"):
            continue
        if not math.isfinite(value) or value < 0 or (not name.endswith("_us") and value == 0):
            parser.error("invalid hardware parameter --" + name.replace("_", "-"))
    seconds = predict(*INPUTS[args.input], args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("parameters exceed the numerical range of the model")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
