#!/usr/bin/env python3
"""Analytical wall time for the bitonic_sort CUDA ROI, in seconds.

Evidence paths are relative to level1/bitonic_sort. CMakeLists.txt builds
bitonic_sort_cuda from cuda/main.cu and cuda/impl/default.cu. inputs.yaml
registers one GPU, n = 22/24/26 (small/medium/large), and seed k = 2.
Each input has N = 2**n signed 4-byte keys. cuda/main.cu::main generates
rand() % 1000 keys, poisons the output, and creates the context before
HPCPERF_ROI_BEGIN_SYNC. The markers enclose one impl_run(Input, Output)
(cuda/impl/impl.h). Error checking, impl_release (cudaFree), golden capture,
and optional serial verification follow HPCPERF_ROI_END_SYNC.

In default.cu::impl_run, step s = 0..n-1 visits stages j = s..0. Stage j
occurs n-j times, giving L = n(n+1)/2 launches. Each has N/256 full blocks.
In bitonic_sort, every thread computes i, seq_num = i/seq_len, half length,
the first-half predicate, and direction from seq_num/two_power and parity.
Here seq_len = 2**(j+1) and two_power = 2**(s-j). Only first-half threads
compare keys. Thus L*N threads perform index/control work and L*N/2 pairs
undergo a directed comparison. The compute ceiling uses completed pair
decisions/s for this instruction mix, including inactive lanes, integer
division, predicates and conditional exchange. Calibrate for the target
compiler and typical stage mix. This avoids assuming a SASS instruction count.

Assuming register reuse, each pair loads two ints and, on a strict swap,
stores two. Logical global bytes per pass are 4*N*(1+p), with swap fraction
p in [0,1]. Equal keys never swap. The seed fixes the sequence on a given C
runtime, but p depends on ties and intermediate order. A common p models a
representative pass. Endpoints bound logical traffic; they can also bracket
the estimated time with all rates held fixed. Calibrate device bandwidth in
logical bytes/s: cache reuse between launches, partial-warp transactions,
conditional stores and stride can change physical DRAM traffic. Use rates
appropriate to the footprint, particularly when the array fits in cache.

With fixed effective rates, a pass is memory-limited when bandwidth divided
by pair throughput is below 8*(1+p) bytes/pair. Device work grows as N*L,
copies as N, and host submissions as L. Small passes can expose dispatch
latency or host issue gaps. Larger arrays amortize those fixed costs and
perform more passes per copy. All defaults are illustrative calibration
inputs, independent of any particular GPU or benchmark measurements.
"""

import argparse
import json
import math


INPUT_EXPONENT = {"exp22": 22, "exp24": 24, "exp26": 26}
KEY_BYTES = 4
MICROSECOND = 1e-6
GIGA = 1e9


def copy_seconds(byte_count, gbps, latency_us):
    """One cudaMemcpy. Effective end-to-end rate includes pageable staging."""
    return latency_us * MICROSECOND + byte_count / (gbps * GIGA)


def stage_seconds(keys, hw):
    """Roofline overlap of comparison work and global traffic within a pass."""
    pairs = keys // 2
    payload = pairs * (2 * KEY_BYTES) * (1 + hw.swap_fraction)
    return hw.dispatch_us * MICROSECOND + max(
        pairs / (hw.gpairs_s * GIGA), payload / (hw.device_gbps * GIGA)
    )


def predict_seconds(exponent, hw):
    """Predict elapsed time assuming successful allocation and a warmed context."""
    keys = 1 << exponent
    byte_count = keys * KEY_BYTES
    launches = exponent * (exponent + 1) // 2
    # Fixed setup covers host size calculation (pow, sizeof) and call overhead.
    # Model the initial synchronous API upload as completed before submission.
    setup = (hw.setup_us + hw.malloc_us) * MICROSECOND
    upload = copy_seconds(byte_count, hw.h2d_gbps, hw.copy_us)
    # Each enqueue includes host loop control, pow for seq_len, shift for
    # two_power, grid/argument setup and CUDA launch submission. The first
    # kernel waits for its submission. Subsequently device start is the later
    # of host submission and previous completion. For identical service times
    # the recurrence reduces to the pipeline fill plus L-1 steady intervals.
    issue = hw.issue_us * MICROSECOND
    service = stage_seconds(keys, hw)
    sort = issue + service + (launches - 1) * max(issue, service)
    # Default-stream kernels are ordered. Blocking D2H drains the last kernel
    # before returning the sorted host array; no per-launch host sync. Treat
    # copy overhead as serialized. sync_us is residual ROI boundary overhead
    # only; the wait for queued GPU work is already included above.
    download = copy_seconds(byte_count, hw.d2h_gbps, hw.copy_us)
    return setup + upload + sort + download + hw.sync_us * MICROSECOND


def main():
    parser = argparse.ArgumentParser(
        description="Predict the bitonic_sort CUDA ROI using illustrative hardware defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", choices=INPUT_EXPONENT, default="exp24",
                        help="registered workload (seed 2)")
    parser.add_argument("--variant", choices=["default"], default="default",
                        help="CUDA implementation")
    for option, default, help_text in [
        ("device-gbps", 800, "effective kernel bandwidth (decimal GB/s)"),
        ("gpairs-s", 100, "compute ceiling (billion pair decisions/s)"),
        ("h2d-gbps", 16, "pageable upload bandwidth (decimal GB/s)"),
        ("d2h-gbps", 16, "pageable download bandwidth (decimal GB/s)"),
        ("copy-us", 5, "fixed memcpy overhead (us/copy)"),
        ("malloc-us", 20, "device allocation time for the selected size (us)"),
        ("setup-us", 0.1, "fixed host setup (us/run)"),
        ("issue-us", 4, "host loop and submission (us/launch)"),
        ("dispatch-us", 1, "device dispatch overhead (us/launch)"),
        ("sync-us", 0, "residual ROI synchronization overhead (us/run)"),
        ("swap-fraction", 0.5, "fraction of pairs swapped per pass (0 to 1)"),
    ]:
        parser.add_argument("--" + option, type=float, default=default, help=help_text)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, (int, float)) and (not math.isfinite(value) or value < 0):
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if min(args.device_gbps, args.gpairs_s, args.h2d_gbps, args.d2h_gbps) == 0:
        parser.error("bandwidths and compute throughput must be positive")
    if args.swap_fraction > 1:
        parser.error("--swap-fraction must be at most 1")
    seconds = predict_seconds(INPUT_EXPONENT[args.input], args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("parameters give a time outside the representable range")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
