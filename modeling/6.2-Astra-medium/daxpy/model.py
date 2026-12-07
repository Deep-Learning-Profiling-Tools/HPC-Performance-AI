#!/usr/bin/env python3
"""Analytical elapsed seconds for the daxpy_cuda ROI. No runtime dependencies.

Sources relative to level1/daxpy: CMakeLists.txt links cuda/main.cu with
cuda/impl/default.cu. inputs.yaml supplies (N elements, R repetitions) below.
Its "size" variants change N on the same executable. cuda/impl/impl.h passes
host x, y, a, N and R to impl_run and returns host y_out. common/rp_common.hpp
defines double elements and allocates pageable host arrays with new[].

cuda/main.cu places the synchronized ROI markers around impl_run. Input
generation, output poisoning and context setup precede the markers. Device
error checks in main, impl_release (two frees), capture and verification follow.
Inside impl_run, two cudaMalloc calls each reserve 8N bytes. Two cudaMemcpy
uploads each move 8N bytes. The final download moves 8N bytes into y_out.
Use effective pageable transfer rates (including staging) and a per-copy API
intercept. Treat transfers as serial with computation in the default stream.

cuda/impl/default.cu::daxpy launches ceil(N/256) blocks of 256 threads.
The guard admits exactly N updates, independent of x and y values. Scalar a
is a launch argument. Each update reads x and y, writes y, and does one FP64
multiply and one add (2 FLOPs even if fused). Total work is 2NR FLOPs and
24NR logical bytes. The next launch consumes the preceding y. Model a cold
first streaming pass and warm L2 reuse if both vectors fit in usable cache.
This binary capacity approximation ignores partial residency, upload warming
and writeback timing. Calibrate effective rates for this access pattern.
Tail lanes, indexing and occupancy are folded into the achieved rates.

Each pass takes the larger of compute and memory service plus device dispatch.
At intensity 1/12 FLOP/B, memory limits the pass when FP64 FLOP/s divided by
the serving bandwidth in B/s exceeds 1/12. Small N can instead expose launch
latency or host issue rate. Larger N amortizes fixed costs but may lose reuse.
The CPU issues successive launches asynchronously while the stream executes
them serially. cudaGetLastError can overlap remaining GPU work. The subsequent
cudaDeviceSynchronize waits for completion before the download. Its fixed cost
is modeled as a non-overlapped return/barrier overhead. The two allocations,
three copy intercepts and host launch loop are charged within the ROI.

All hardware defaults are illustrative assumptions. For calibration use
achieved FP64 and streaming bandwidths, usable L2 capacity, pageable copy
slopes/intercepts in each direction, warm-context allocation latency at 8N
bytes and separate host issue, device dispatch and synchronization latencies.
"""

import argparse
import json
import math


INPUTS = {
    "size1000000": (1_000_000, 500),
    "size4000000": (4_000_000, 500),
    "size16000000": (16_000_000, 500),
}
US = 1e-6
GB = 1e9


def pass_seconds(n, bandwidth_gbs, hw):
    compute = (2 * n / 1e12) / hw.fp64_tflops
    memory = (24 * n / GB) / bandwidth_gbs
    return hw.dispatch_us * US + max(compute, memory)


def kernel_phase_seconds(n, reps, hw):
    cold = pass_seconds(n, hw.dram_gbs, hw)
    fits = 16 * n / 1e6 <= hw.cache_mb
    warm = pass_seconds(n, hw.l2_gbs, hw) if fits else cold
    issued = finished = 0.0
    for rep in range(reps):
        issued += hw.issue_us * US
        finished = max(issued, finished) + (cold if rep == 0 else warm)
    return max(issued + hw.error_check_us * US, finished) + hw.sync_us * US


def predict(n, reps, hw):
    vector_gb = 8 * n / GB
    uploads = 2 * (hw.copy_us * US + vector_gb / hw.h2d_gbs)
    download = hw.copy_us * US + vector_gb / hw.d2h_gbs
    return 2 * hw.malloc_us * US + uploads + kernel_phase_seconds(n, reps, hw) + download


def main():
    parser = argparse.ArgumentParser(
        description="Predict daxpy CUDA ROI seconds with illustrative hardware defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default="size1000000",
                        help="registered workload")
    parser.add_argument("--variant", choices=["default"], default="default",
                        help="CUDA implementation")
    parameters = [
        ("fp64-tflops", 10, "achieved FP64 throughput (10^12 FLOP/s)"),
        ("dram-gbs", 1000, "streaming device bandwidth (GB/s)"),
        ("l2-gbs", 3000, "resident vector bandwidth (GB/s)"),
        ("cache-mb", 32, "usable L2 capacity (decimal MB, zero disables reuse)"),
        ("h2d-gbs", 20, "pageable upload bandwidth (decimal GB/s)"),
        ("d2h-gbs", 20, "pageable download bandwidth (decimal GB/s)"),
        ("malloc-us", 20, "host elapsed microseconds per device allocation"),
        ("copy-us", 4, "fixed microseconds per copy"),
        ("issue-us", 4, "host microseconds per loop iteration including launch API"),
        ("dispatch-us", 2, "device microseconds per launch before useful work"),
        ("error-check-us", 1, "host microseconds for the in-ROI last-error check"),
        ("sync-us", 3, "fixed synchronization microseconds excluding GPU wait"),
    ]
    for name, default, help_text in parameters:
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    args = parser.parse_args()
    for name, _, _ in parameters:
        value = getattr(args, name.replace("-", "_"))
        rate = name.endswith(("-gbs", "-tflops"))
        if not math.isfinite(value) or value < 0 or (rate and value == 0):
            parser.error("--" + name + " requires a finite " +
                         ("positive" if rate else "nonnegative") + " value")
    seconds = predict(*INPUTS[args.input], args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("parameters produce an unrepresentable elapsed time")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
