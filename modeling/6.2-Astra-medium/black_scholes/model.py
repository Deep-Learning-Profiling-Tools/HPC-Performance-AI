#!/usr/bin/env python3
"""Analytical elapsed time for the black_scholes CUDA ROI, in seconds.

Sources relative to level1/black_scholes: inputs.yaml registers one GPU,
three option counts, and x1048576 as default. CMakeLists.txt builds the single
black_scholes_cuda target with cuda/impl/default.cu for BACKEND=CUDA.
cuda/main.cc brackets one impl_run(Input, Output) (cuda/impl/impl.h).
common/bs_benchmark.{cc,h} generate the padded random floats and poison the
two host outputs before timing. Context creation is also before the ROI.
Error checking, impl_release, capture, optional CPU verification and cleanup
follow it. The prediction assumes a successful run with an idle device.

Calibration: all CLI hardware defaults are illustrative. Use effective rates
for the 32-block grid of 64-thread blocks, including underutilization, math
library lowering and instruction dependencies. Use end-to-end bandwidth for
pageable new[] host buffers, with fixed copy API cost fitted separately.
Use warm-context allocation and stream costs; fit launch overhead to the
nonoverlapping dispatch gap and query period to the host busy-loop cadence.

For full chunks compare the per-chunk dispatch and polling overhead with
kernel time and with the link time for 8192 bytes up and 16384 bytes down.
Slower math, device memory, links or host dispatch can each dominate. All
registered tiers enlarge the number of chunks, keeping grid size fixed:
per-launch overhead persists with scale, while setup is amortized.
"""

import argparse
import json
import math


INPUTS = {"x1048576": 1048576, "x4194304": 4194304, "x16777216": 16777216}
TILE = 256  # options per tile
CHUNK = 8 * TILE  # gpu_chunk_ tiles per launch
US = 1e-6
GIGA = 1e9


def kernel_seconds(n, hw):
    """Roofline estimate for bs_cuda on n padded options (one per thread).

    Count source-level binary arithmetic, with FMA counting as two and /2
    charged as a scale. Five interpolations take 4 ops each. sigma_sqrt_t_
    takes one multiply plus sqrt; d1 takes 5 ordinary ops plus two divides
    and log; d2 takes one subtract. Discount takes 2 multiplies and exp.
    Forming two prices takes 6 ops. Each of four Phi evaluations adds
    2 ops in the reciprocal denominator, 2 in the exponential argument,
    8 in Horner evaluation and 4 in the final product/subtraction, plus one
    reciprocal and exp. For each nonzero +/- pair exactly one sign correction
    subtracts from one: assume two such subtracts across both pairs (0..2).
    Negations, fabs, comparisons/selects, conversions and index arithmetic
    are folded into the effective rates. Unsuffixed interpolation literals
    promote arithmetic to double; the ordinary rate represents this mix.
    Reuse of s=k, common subexpressions and +/- Phi terms can reduce issued
    instructions. Rates are in source-equivalent work per second.

    Sum arithmetic service times assuming no overlap between math classes;
    use the slower of arithmetic and streaming service. Logical traffic is
    one contiguous float read and two float writes; effective bandwidth
    absorbs cache effects. Partial grids use the same rates as full grids.
    """
    ordinary_ops = 5 * 4 + 1 + 5 + 1 + 2 + 6 + 4 * 16 + 2
    divides = 2 + 4
    math_calls = 1 + 1 + 1 + 4  # sqrt, log, discount exp, four Phi exp
    compute = n / GIGA * (ordinary_ops / hw.arith_gops
                          + divides / hw.div_gops + math_calls / hw.math_gcalls)
    return max(compute, 12 * n / GIGA / hw.device_gbs)


def launch_loop_seconds(padded, hw):
    """IsGpuCompleted samples completion once per host query/loop period q.

    The empty stream needs one successful initial query. After dispatch each
    nonfinal kernel gets ceil(kernel/q) queries, including the success that
    permits the next launch. Busy polls overlap GPU execution; rounding adds
    less than q detection latency per chunk under periodic polling. The
    final launch has no following query: the legacy default-stream D2H copy
    waits on the blocking stream. Charge its remaining work once here.
    """
    count = (padded + CHUNK - 1) // CHUNK
    q = hw.query_us * US
    full = kernel_seconds(CHUNK, hw)
    sampled = math.ceil(full / q) * q
    last = kernel_seconds(padded - (count - 1) * CHUNK, hw)
    return q + count * hw.launch_us * US + (count - 1) * sampled + last


def predict_seconds(options, hw):
    """Serialized impl_run stages; only the input array is uploaded."""
    padded = ((options + TILE - 1) // TILE) * TILE
    array_bytes = 4 * padded
    setup = (3 * hw.malloc_us + hw.stream_us) * US
    upload = hw.copy_us * US + array_bytes / GIGA / hw.h2d_gbs
    download = 2 * (hw.copy_us * US + array_bytes / GIGA / hw.d2h_gbs)
    return setup + upload + launch_loop_seconds(padded, hw) + download


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return number


def main():
    parser = argparse.ArgumentParser(
        description="CUDA Black-Scholes ROI model. Hardware defaults are illustrative.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default="x1048576",
                        help="registered option count ID")
    parser.add_argument("--variant", choices=["default"], default="default",
                        help="CUDA implementation")
    for flag, default, help_text in (
        ("arith-gops", 500, "effective mixed arithmetic throughput (Gop/s)"),
        ("div-gops", 50, "effective variable division throughput (Gop/s)"),
        ("math-gcalls", 30, "effective sqrt/log/exp mix throughput (Gcall/s)"),
        ("device-gbs", 250, "effective kernel memory bandwidth (decimal GB/s)"),
        ("h2d-gbs", 12, "pageable upload bandwidth (decimal GB/s)"),
        ("d2h-gbs", 12, "pageable download bandwidth (decimal GB/s)"),
        ("malloc-us", 15, "average time per device allocation (us)"),
        ("stream-us", 5, "stream creation time (us)"),
        ("copy-us", 4, "fixed overhead per cudaMemcpy (us)"),
        ("launch-us", 4, "host bookkeeping and nonoverlapping dispatch per grid (us)"),
        ("query-us", 0.5, "stream query and polling loop period (us)"),
    ):
        parser.add_argument("--" + flag, type=positive, default=default, help=help_text)
    args = parser.parse_args()
    try:
        seconds = predict_seconds(INPUTS[args.input], args)
        if not math.isfinite(seconds):
            raise OverflowError
    except (OverflowError, ZeroDivisionError):
        parser.error("hardware parameters exceed the numerical range of the model")
    print(json.dumps({"input": args.input, "variant": args.variant,
                      "predicted_seconds": seconds}, allow_nan=False))


if __name__ == "__main__":
    main()
