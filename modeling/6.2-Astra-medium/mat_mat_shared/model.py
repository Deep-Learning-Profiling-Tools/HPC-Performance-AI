#!/usr/bin/env python3
"""Analytical wall time of mat_mat_shared_cuda, in seconds.

Source paths below are relative to level1/mat_mat_shared. CMakeLists.txt
links cuda/main.cu and cuda/impl/default.cu for BACKEND=CUDA. inputs.yaml
supplies the (matrix edge N in elements, launch count reps) pairs below.
probe-rand is a correctness case; its prediction is hypothetical. Random
operands change no kernel branches. common/rp_common.hpp defines FP64 data
and ordinary new[] host buffers.

cuda/main.cu brackets impl_run (cuda/impl/impl.h) with ROI markers after
host initialization, output poisoning and CUDA context creation. Device
frees, driver error checks, capture and optional CPU verification follow
the ROI. Assume a successful run and negligible marker instrumentation.

Kernel model: max of compute, global-memory and shared-memory service times.
Effective rates should reflect the tile access pattern, occupancy, address
arithmetic and two block barriers per K tile (2*q**3 block barriers per
launch). This roofline assumes latency hiding across blocks. Shared bandwidth
is in logical lane bytes/s, including broadcast reads. Assume the compiler
keeps the per-thread Cs accumulator in a register; the source declares three
16x16 double shared arrays (6144 bytes/block before optimization). Calibrate
the logical shared rate against this traffic convention if Cs is materialized.

For aligned large N without inter-block cache reuse, global arithmetic
intensity approaches 2 FLOP/byte. Compute dominates global traffic when
FLOP/byte exceeds effective FP64 FLOP/s divided by DRAM bytes/s, provided
shared accesses can also keep up. Reuse reduces DRAM pressure. Kernel work
grows cubically versus quadratic host transfers and fixed call overheads,
so small matrices and slower host links favor transfer/overhead limits.
All defaults are illustrative assumptions, independent of any benchmark run.
"""

import argparse
import json
import math


INPUTS = {
    "size592-r1": (592, 1),
    "size1680-r1": (1680, 1),
    "size2896-r1": (2896, 1),
    "probe-rand": (1000, 5),
}
TILE = 16
DOUBLE_BYTES = 8


def kernel_seconds(n, hw):
    """One mat_mat_shared launch, from MAT_MAT_SHARED_BODY_0 through _4."""
    q = (n + TILE - 1) // TILE
    threads = (q * TILE) ** 2  # q*q CTAs, each containing 16*16 lanes
    fmas = threads * q * TILE  # padded lanes and zero-filled K tail execute
    compute = (2 * fmas / hw.fp64_tflops) * 1e-12

    # Per launch each A and B element is loaded by q different CTAs.
    # Only valid C elements are stored. Model one compulsory input pass
    # and a tunable DRAM miss fraction for the remaining requests. Treat
    # each launch as cold, ignoring sector overhead and write allocation.
    matrix_bytes = DOUBLE_BYTES * n * n
    dram_bytes = matrix_bytes * (3 + 2 * (q - 1) * hw.reload_fraction)
    global_time = (dram_bytes / hw.dram_gbps) * 1e-9

    # Every lane writes As, Bs once per K tile, including zero padding,
    # then consumes two shared operands per multiply-add.
    shared_bytes = DOUBLE_BYTES * 2 * (threads * q + fmas)
    shared_time = (shared_bytes / hw.shared_tbps) * 1e-12
    return max(compute, global_time, shared_time)


def predict_seconds(n, reps, hw):
    """Critical path of cuda/impl/default.cu::impl_run on the default stream."""
    matrix_bytes = n * n * DOUBLE_BYTES
    # cudaMalloc x3, cudaMemcpy x4. Effective pageable-copy rates include
    # staging and DMA; use end-to-end bandwidth and separate fixed per-call
    # latency. No explicit async copies, auxiliary streams or host math.
    setup = (3 * hw.malloc_us + 4 * hw.copy_us) * 1e-6
    transfers = (3 * matrix_bytes / hw.h2d_gbps + matrix_bytes / hw.d2h_gbps) * 1e-9

    # Each launch becomes runnable after host submission. Later submissions
    # and the final cudaGetLastError can overlap earlier GPU execution.
    # cudaDeviceSynchronize joins both timelines before the blocking D2H.
    host = device = 0.0
    kernel = kernel_seconds(n, hw)
    for _ in range(reps):
        host += hw.launch_us * 1e-6
        device = max(device, host) + kernel
    host += hw.error_check_us * 1e-6
    return setup + transfers + max(host, device) + hw.sync_us * 1e-6


def main():
    parser = argparse.ArgumentParser(
        description="Predict the CUDA impl_run ROI with illustrative, unmeasured defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default="size1680-r1",
                        help="registered workload")
    parser.add_argument("--variant", choices=["default"], default="default",
                        help="CUDA implementation (Base_CUDA)")
    rates = [
        ("fp64-tflops", 10, "sustained scalar FP64 throughput in TFLOP/s"),
        ("dram-gbps", 1000, "sustained device DRAM bandwidth in GB/s"),
        ("shared-tbps", 20, "effective logical shared bandwidth in TB/s"),
        ("h2d-gbps", 24, "pageable host-to-device bandwidth in GB/s"),
        ("d2h-gbps", 24, "pageable device-to-host bandwidth in GB/s"),
    ]
    latencies = [
        ("malloc-us", 10, "warm allocation time in us per matrix"),
        ("copy-us", 3, "fixed memcpy overhead in us per call"),
        ("launch-us", 5, "host loop and launch submission time in us per launch"),
        ("error-check-us", 1, "cudaGetLastError host time in us"),
        ("sync-us", 3, "fixed synchronization overhead in us beyond waiting"),
    ]
    for name, default, help_text in rates + latencies:
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    parser.add_argument("--reload-fraction", type=float, default=1.0,
                        help="fraction of repeated operand loads served by DRAM (0..1)")
    args = parser.parse_args()
    for name, _, _ in rates + latencies:
        value = getattr(args, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0:
            parser.error("--" + name + " must be finite and nonnegative")
    for name, _, _ in rates:
        if getattr(args, name.replace("-", "_")) == 0:
            parser.error("--" + name + " must be positive")
    if not 0 <= args.reload_fraction <= 1:
        parser.error("--reload-fraction must be between 0 and 1")
    seconds = predict_seconds(*INPUTS[args.input], args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("prediction outside representable time range")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
