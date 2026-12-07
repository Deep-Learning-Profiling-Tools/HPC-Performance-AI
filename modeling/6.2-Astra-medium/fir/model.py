#!/usr/bin/env python3
"""Analytical elapsed time for one fir_cuda ROI, in seconds.

Source paths below are relative to level1/fir. CMakeLists.txt builds fir_cuda
from cuda/main.cc, common/fir_benchmark.cc and cuda/impl/default.cu.
cuda/main.cc brackets one impl_run (cuda/impl/impl.h) with ROI sync markers.
Signal generation, output poisoning and context creation precede the ROI.
Error checks, impl_release, golden capture, Verify and cleanup follow it.

inputs.yaml varies the number of signal blocks B on one GPU. X samples per
signal block, K taps and seed are fixed. Device footprint is 4*(2*X+2*K)
bytes throughout. Each of B launches has X/64 CUDA blocks of 64 threads.
The FIR's branches depend only on indices, so seed and sample values have
no effect on work. All X threads evaluate all K taps even for zero history.

Calibration: defaults are illustrative assumptions. Use warmed-context API
latencies, effective pageable memcpy rates and fixed copy costs for this
host/device pair. The copy intercept includes driver/staging and blocking
return overhead; exclude the preceding kernel's execution when fitting it.
Use effective FIR throughput and device memory service bandwidth at this
grid size (64 CUDA blocks for every registered input). These rates absorb
limited parallelism, instruction overhead and dependent accumulation.

Only the kernel compute/memory terms overlap in the roofline estimate.
Default-stream ordering and the synchronous copy-back serialize the block
pipeline. B scales the entire recurring cost linearly, amortizing setup but
leaving the kernel size and the per-sample copy and launch costs fixed.
Small copies pay their full API latency. For larger payloads or slower links
the bytes/rate terms grow relative to those latencies. Within the kernel,
compute limits throughput when FLOPs/rate exceeds modeled bytes/bandwidth.
"""

import argparse
import json
import math
from typing import NamedTuple


class Workload(NamedTuple):
    blocks: int
    samples_per_block: int
    seed: int


INPUTS = {f"y{b}-x4096": Workload(b, 4096, 1) for b in (128, 1024, 8192)}
DEFAULT_INPUT = "y1024-x4096"
TAPS = 16  # common/fir_benchmark.h, FirBenchmark::num_tap_
FLOAT_BYTES = 4
US = 1e-6
GIGA = 1e9


def copy_seconds(size_bytes, rate_gbs, latency_us):
    return latency_us * US + size_bytes / GIGA / rate_gbs


def kernel_seconds(x, hw):
    """fir_cuda in cuda/impl/default.cu, per launch.

    Per tap and output: one coefficient read, one sample read, one multiply
    and one add (2 FLOPs even if fused). K*(K-1)/2 sample reads come from
    history across the first K-1 threads. The rest come from the input.
    Each thread writes one float. The reuse scenario counts each distinct
    word once per launch: X inputs, K coefficients, K-1 history, X outputs.
    The no-reuse scenario charges every logical access. Interpolate payload
    traffic between these scenarios; actual bus transactions can differ due
    to sector granularity, broadcast, cache residency and writeback policy.
    """
    flops = 2 * x * TAPS
    distinct_words = 2 * x + 2 * TAPS - 1
    logical_words = x * (2 * TAPS + 1)
    words = distinct_words + hw.reload_fraction * (logical_words - distinct_words)
    return max(flops / GIGA / hw.fp32_gflops,
               words * FLOAT_BYTES / GIGA / hw.device_gbs)


def predict(work, hw):
    """InitializeBuffers + InitializeData + Run, cuda/impl/default.cu."""
    x = work.samples_per_block
    history = TAPS * FLOAT_BYTES
    payload = x * FLOAT_BYTES
    upload_history = copy_seconds(history, hw.h2d_gbs, hw.copy_us)
    # One host malloc and four cudaMalloc calls. InitializeData zeros history
    # and uploads history and coeff; Run zeros and uploads history again.
    setup = (hw.host_alloc_us + 4 * hw.device_alloc_us) * US
    setup += 2 * history / GIGA / hw.host_gbs + 3 * upload_history

    block = copy_seconds(payload, hw.h2d_gbs, hw.copy_us) + upload_history
    block += hw.launch_us * US + kernel_seconds(x, hw)
    block += copy_seconds(payload, hw.d2h_gbs, hw.copy_us)
    # Host loop copies the last K input samples to history after every D2H,
    # including the last. Count K host reads and K writes. The host rate is
    # effective for small cached accesses; loop_us covers remaining control.
    block += 2 * history / GIGA / hw.host_gbs + hw.loop_us * US
    return setup + work.blocks * block


def nonnegative(arg):
    value = float(arg)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative value")
    return value


def positive(arg):
    value = nonnegative(arg)
    if value == 0:
        raise argparse.ArgumentTypeError("rate must be positive")
    return value


def main():
    parser = argparse.ArgumentParser(description="Predict the elapsed FIR CUDA ROI.",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT, help="registered input")
    parser.add_argument("--variant", choices=("default",), default="default", help="CUDA implementation")
    group = parser.add_argument_group("Illustrative hardware and runtime assumptions (uncalibrated)")
    group.add_argument("--fp32-gflops", type=positive, default=1000., help="effective FP32 GFLOP/s")
    group.add_argument("--device-gbs", type=positive, default=200., help="effective device GB/s")
    group.add_argument("--reload-fraction", type=nonnegative, default=0.,
                       help="fraction of repeated kernel loads charged to memory [0,1]")
    group.add_argument("--h2d-gbs", type=positive, default=12., help="host to device payload GB/s")
    group.add_argument("--d2h-gbs", type=positive, default=12., help="device to host payload GB/s")
    group.add_argument("--host-gbs", type=positive, default=20., help="host history read+write GB/s")
    group.add_argument("--copy-us", type=nonnegative, default=3., help="fixed us per cudaMemcpy")
    group.add_argument("--launch-us", type=nonnegative, default=4., help="fixed us per kernel launch")
    group.add_argument("--device-alloc-us", type=nonnegative, default=10., help="us per cudaMalloc")
    group.add_argument("--host-alloc-us", type=nonnegative, default=0.2, help="us per malloc")
    group.add_argument("--loop-us", type=nonnegative, default=0.05, help="host loop overhead us/block")
    args = parser.parse_args()
    if args.reload_fraction > 1:
        parser.error("--reload-fraction must be in [0,1]")
    seconds = predict(INPUTS[args.input], args)
    if not math.isfinite(seconds):
        parser.error("predicted duration exceeds the floating-point range")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
