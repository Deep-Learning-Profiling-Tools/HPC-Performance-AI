#!/usr/bin/env python3
"""Wall-clock model for the atomic_reduction CUDA ROI, with illustrative defaults.

Paths below are relative to level1/atomic_reduction. CMakeLists.txt builds
atomic_reduction_<version>_cuda from cuda/main.cu and cuda/impl/<version>.cu.
inputs.yaml supplies (arrayLength in int32 elements, N in passes) below.
cuda/impl/impl.h defines the host input and scalar output. In cuda/main.cu
the BEGIN_SYNC / END_SYNC markers surround impl_run. Input generation,
checksum, context creation, device-error check, free, and verification are
outside. There is no warm-up or intermediate host read in impl_run.

For k consecutive integers per thread-step, cuda/impl/v{1,2,4,8,16}.cu
assigns chunk j to thread j modulo the launched thread count. Across threads
there are n/k steps, each with k loads, k-1 expression adds and one accumulator
add. Every launched thread ends with one unconditional atomicAdd to the same
int. Random input bits affect the sum only. The logical atomic read and write
are 8 bytes per update, but the hot word can stay on chip. Charge these updates
to a contended single-address service rate, without assuming 8 DRAM bytes each.

For all tiers the base grid hits its cap. Increasing n thus increases upload,
load and add times linearly while the atomic count stays at 262144/k per pass.
At small sizes fixed latencies or hot-word service can dominate. Larger k
reduces contention but also shrinks the grid and spaces adjacent lanes' loads
k ints apart at a given scalar load instruction. Calibrate effective useful
read bandwidth and add throughput for the grid, access pattern and cache state
in question. The slower resource sets the streaming time. A slow host link can
dominate even a large improvement in kernel time. All rates are decimal.
"""

import argparse
import json
import math


INPUTS = {
    "n2097152-r1": (2097152, 1),
    "n16777216-r1": (16777216, 1),
    "n52428800-r1": (52428800, 1),
}
VARIANTS = {"v1": 1, "v2": 2, "v4": 4, "v8": 8, "v16": 16}
INT_BYTES = 4
BLOCK_THREADS = 128
US = 1e-6


def kernel_seconds(n, k, hw):
    """One launch. Assume loads and arithmetic pipeline across active warps."""
    base_blocks = min((n + BLOCK_THREADS - 1) // BLOCK_THREADS, 2048)
    threads = (base_blocks // k) * BLOCK_THREADS
    load_time = n * INT_BYTES * 1e-9 / hw.read_gbs
    add_time = n * 1e-9 / hw.add_gops
    atomic_time = threads * 1e-6 / hw.atomic_mops
    # A thread issues its atomic after consuming its own chunks. Earlier
    # blocks may finish while later blocks stream. Interpolate between
    # sequential phases and full overlap of the shorter phase.
    stream_time = max(load_time, add_time)
    return (max(stream_time, atomic_time)
            + (1 - hw.atomic_overlap) * min(stream_time, atomic_time))


def copy_seconds(byte_count, bandwidth_gbs, overhead_us):
    """Effective end-to-end pageable copy rate includes CPU staging costs."""
    return overhead_us * US + byte_count * 1e-9 / bandwidth_gbs


def predict_seconds(n, repeats, k, hw):
    """Sum ordered default-stream stages. Latencies are exposed critical-path
    costs. Launch includes host dispatch and fixed per-pass loop bookkeeping.
    The blocking D2H copy waits for the kernel, already counted in the pass.
    The optional boundary cost covers residual synchronized-marker overhead.
    """
    allocations = 2 * hw.malloc_us * US  # cudaMalloc(4*n), cudaMalloc(4)
    upload = copy_seconds(INT_BYTES * n, hw.h2d_gbs, hw.copy_us)
    # cudaMemset is a separate operation. Its calibrated latency includes
    # dispatch and completion of the entire four-byte clear.
    one_pass = (hw.clear_us + hw.launch_us) * US + kernel_seconds(n, k, hw)
    download = copy_seconds(INT_BYTES, hw.d2h_gbs, hw.copy_us)
    return allocations + upload + repeats * one_pass + download + hw.boundary_us * US


def main():
    parser = argparse.ArgumentParser(
        description="Predict the CUDA ROI with illustrative, unmeasured hardware defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default="n52428800-r1",
                        help="registered workload ID")
    parser.add_argument("--variant", choices=VARIANTS, default="v1",
                        help="linked CUDA implementation")
    parameters = (
        ("h2d-gbs", 20, "pageable upload throughput (GB/s)"),
        ("d2h-gbs", 20, "pageable download throughput (GB/s)"),
        ("read-gbs", 600, "effective kernel input read throughput (useful GB/s)"),
        ("add-gops", 2000, "effective local int32 addition rate (billion adds/s)"),
        ("atomic-mops", 150, "same-word throughput (million source atomicAdds/s)"),
        ("atomic-overlap", 0, "fraction of shorter streaming/atomic phase hidden [0,1]"),
        ("malloc-us", 15, "mean warm-context allocation time (us/call)"),
        ("copy-us", 5, "fixed copy overhead excluding waits for prior work (us/call)"),
        ("clear-us", 3, "exposed four-byte memset time (us/pass)"),
        ("launch-us", 5, "exposed kernel launch and host loop overhead (us/pass)"),
        ("boundary-us", 0, "residual ROI synchronization and host bookkeeping (us/ROI)"),
    )
    for name, default, help_text in parameters:
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    args = parser.parse_args()
    for name, _, _ in parameters:
        value = getattr(args, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name} requires a finite nonnegative value")
        if name.endswith(("-gbs", "-gops", "-mops")) and value == 0:
            parser.error(f"--{name} requires a positive throughput")
    if args.atomic_overlap > 1:
        parser.error("--atomic-overlap must be in [0,1]")
    seconds = predict_seconds(*INPUTS[args.input], VARIANTS[args.variant], args)
    if not math.isfinite(seconds):
        parser.error("prediction exceeds floating-point range")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
