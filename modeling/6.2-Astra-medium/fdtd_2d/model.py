#!/usr/bin/env python3
"""Predict wall seconds for one fdtd_2d_cuda ROI. All defaults are illustrative.

Evidence paths are relative to level1/fdtd_2d. CMakeLists.txt builds cuda/main.cu
and cuda/impl/default.cu for BACKEND=CUDA. inputs.yaml supplies the square grid
edge (cells) and repetitions (steps) for one GPU. cuda/impl/impl.h defines three
row-major fields and the periodic source. common/rp_common.hpp defines doubles
and allocates ordinary pageable host buffers. In cuda/main.cu the interval
between HPCPERF_ROI_BEGIN_SYNC and HPCPERF_ROI_END_SYNC contains impl_run.
Host input generation, result poisoning and context creation precede it. The
second device check, impl_release, golden capture and verification follow it.

Each kernel uses a roofline with effective FP64 and memory service rates. For
large grids the two electric updates do 3 FLOPs per 24-32 modeled bytes/cell,
and the magnetic update 5 per 32-48 (asymptotic). A kernel is bandwidth-limited
when its FLOPs/byte falls below device FLOPs/s divided by bytes/s. At fixed
step count, stencil work and bulk copies grow quadratically in the edge, the
row write grows linearly, and submission and dispatch costs stay fixed.
The row's tiny grid favors latency. Small tiers may retain fields across steps
in cache. Supply an effective bandwidth for the working set (24*n*n+320 bytes)
to represent that effect. This approximation omits explicit cache replacement,
transaction alignment, partial-block efficiency and queue backpressure.

Calibration inputs are sustained workload-scale rates, end-to-end pageable
copy rates by direction, warm-context API costs and device dispatch latency.
Copy rates include host staging. Kernel rates absorb indexing, predicates and
instruction scheduling. All counts are independent of field values.
"""

import argparse
import json
import math


INPUTS = {"size592": (592, 320), "size1672": (1672, 320), "size2896": (2896, 320)}
DEFAULT_INPUT = "size1672"
SOURCE_LENGTH = 40  # cuda/main.cu m_tsteps, in doubles
DOUBLE_BYTES = 8


def kernel_work(n, reuse):
    """Return (FP64 FLOPs, modeled bytes) per launch, in default.cu order.

    BODY1 has ceil(n/256) blocks. Its n lanes load one common fict[t] and
    store n ey values. Assume broadcast/cache service of the scalar. BODY2..4
    use ceil(n/32) by ceil(n/8) blocks of 32 by 8 threads. Their predicates
    give the exact active counts below. Fused multiply-add counts as 2 FLOPs.
    Interpolate from source-level references to unique words within a kernel:
    count reads and writes separately, with one write per updated value.
    """
    electric = n * (n - 1)  # BODY2 skips first row, BODY3 first column
    magnetic = (n - 1) ** 2  # BODY4 skips last row and last column
    # Each electric cell reads its field and two hz values, then writes its
    # field. The union of the hz pairs spans the full n*n grid.
    electric_words = 4 * electric - reuse * (2 * electric - n * n)
    # Each magnetic cell reads hz and two pairs (ex and ey), then writes hz.
    # Per input field those pairs cover n*(n-1) distinct words.
    magnetic_words = 6 * magnetic - reuse * (4 * magnetic - 2 * electric)
    electric_work = (3 * electric, DOUBLE_BYTES * electric_words)
    return ((0, DOUBLE_BYTES * (n + 1)), electric_work, electric_work,
            (5 * magnetic, DOUBLE_BYTES * magnetic_words))


def kernel_phase(n, reps, hw):
    """Host and GPU clocks (seconds) start together after the uploads.

    Each launch becomes ready after its host call. A single default stream
    serializes all kernels, including across steps. CPU launch/loop work can
    overlap previously submitted GPU work. cudaGetLastError follows the loop.
    cudaDeviceSynchronize waits for the later clock plus fixed return overhead.
    """
    durations = [
        hw.dispatch_us * 1e-6 + max(flops / hw.fp64_tflops * 1e-12,
                                    size / hw.device_gbps * 1e-9)
        for flops, size in kernel_work(n, hw.reuse)
    ]
    host = device = 0.0
    for _ in range(reps):
        for duration in durations:
            host += hw.launch_us * 1e-6
            device = max(host, device) + duration
        host += hw.loop_us * 1e-6  # increment, modulo 40 and loop control
    host += hw.error_us * 1e-6
    return max(host, device) + hw.sync_us * 1e-6


def predict(n, reps, hw):
    """Add the serial allocation, blocking copy and time-stepping phases."""
    fields = 3 * DOUBLE_BYTES * n * n
    upload = fields + DOUBLE_BYTES * SOURCE_LENGTH
    setup = (hw.setup_us + 4 * hw.malloc_us) * 1e-6
    h2d = 4 * hw.copy_us * 1e-6 + upload / hw.h2d_gbps * 1e-9
    d2h = 3 * hw.copy_us * 1e-6 + fields / hw.d2h_gbps * 1e-9
    return setup + h2d + kernel_phase(n, reps, hw) + d2h


def main():
    parser = argparse.ArgumentParser(
        description="CUDA fdtd_2d ROI model. Hardware defaults are illustrative, unmeasured.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT, help="registered workload")
    parser.add_argument("--variant", choices=["default"], default="default", help="CUDA implementation")
    for name, default, description in (
        ("fp64-tflops", 10, "sustained FP64 TFLOP/s"),
        ("device-gbps", 1000, "effective device bandwidth in decimal GB/s"),
        ("h2d-gbps", 20, "host to device pageable-copy GB/s"),
        ("d2h-gbps", 20, "device to host pageable-copy GB/s"),
        ("reuse", 1, "fraction of repeated stencil neighbor reads served by local reuse [0,1]"),
        ("setup-us", 1, "host argument, size and grid setup microseconds per ROI"),
        ("malloc-us", 10, "average microseconds per cudaMalloc"),
        ("copy-us", 3, "fixed microseconds per cudaMemcpy"),
        ("launch-us", 3, "host microseconds per kernel submission"),
        ("dispatch-us", 2, "fixed GPU microseconds per queued kernel"),
        ("loop-us", 0.05, "additional host microseconds per step"),
        ("error-us", 0.2, "host microseconds per last-error check"),
        ("sync-us", 2, "device sync microseconds beyond waiting for outstanding work"),
    ):
        parser.add_argument("--" + name, type=float, default=default, help=description)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if name in ("input", "variant"):
            continue
        if not math.isfinite(value) or value < 0 or (name.endswith(("gbps", "tflops")) and value == 0):
            parser.error(f"invalid value for --{name.replace('_', '-')}")
    if args.reuse > 1:
        parser.error("--reuse must be between 0 and 1")
    seconds = predict(*INPUTS[args.input], args)
    if not math.isfinite(seconds):
        parser.error("parameters exceed representable prediction range")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
