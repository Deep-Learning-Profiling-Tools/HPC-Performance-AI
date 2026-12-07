#!/usr/bin/env python3
"""Analytical wall time of the srad_v1_cuda ROI. All defaults are illustrative.

Evidence paths are relative to level1/srad_v1. CMakeLists.txt builds main.cu
and default.cu under cuda/ and cuda/impl/ respectively. In cuda/main.cu the
BEGIN_SYNC / END_SYNC pair encloses impl_run. The input PGM read, resize,
output buffer poisoning and context creation precede it. Error synchronization,
impl_release, golden capture and file output follow it.

cuda/impl/default.cu orders all launches on one stream. Sum kernel service
times and estimate the *exposed* dispatch and host API costs. The first scalar
D2H copy waits for the reduction and the final D2H waits for compress. Waiting
for earlier kernels is already in their service times. No async transfer stream
or inter-iteration pipelining appears in this implementation.

For calibration use effective per-stage rates: logical device traffic / kernel
time, source operations / compute-bound time, end-to-end pageable cudaMemcpy
rates and small-copy intercepts. Launch and error-check intercepts represent
unhidden wall time (host issue can overlap prior GPU work). Host statistics
latency includes loop bookkeeping. The allocation intercepts approximate warm
context calls. No timings or device identification are built into this model.

At fixed iterations, large-image streaming and arithmetic grow with rows*cols.
In each kernel, bytes / bandwidth exceeding arithmetic service time predicts
a bandwidth limit. Cached image or index reuse reduces stencil traffic; rates
should reflect any cache residency across kernels and the compiler's actual
precision, address arithmetic and instruction schedule. For small images the
two blocking scalar copies, launches and underfilled reduction levels can
outweigh their useful work. Fixed API costs are amortized over more pixels on
larger tiers, though each additional reduction level adds a launch per step.
"""

import argparse
import json
import math
from typing import NamedTuple


class Workload(NamedTuple):
    rows: int
    cols: int
    iterations: int
    step: float  # dimensionless lambda; changes values, not loop bounds
    image: str


# inputs.yaml. Probe is a registered correctness case, also predictable here.
INPUTS = {
    "iter100": Workload(502, 458, 100, 0.5, "data/image.pgm"),
    "img1516x1384-iter100": Workload(1516, 1384, 100, 0.5, "data/image.pgm"),
    "img2626x2396-iter100": Workload(2626, 2396, 100, 0.5, "data/image.pgm"),
    "probe-edges-n20": Workload(502, 458, 20, 0.5, "data/probe_edges.pgm"),
}
BLOCK = 512  # cuda/define.c: NUMBER_THREADS; fp=float, 4 B; assume 4 B int
US = 1e-6
GIGA = 1e9


def kernel(h, traffic, simple, divisions=0, specials=0, critical=0):
    """One launch in seconds. Mixed arithmetic uses additive service demands.

    Simple ops count add/sub/mul/compare individually (FMA counts as two).
    Memory and arithmetic may overlap within a kernel. critical is an optional
    longest-block latency floor in seconds. All rates are effective, decimal SI.
    """
    arithmetic = (simple / h.math_gops + divisions / h.div_gops
                  + specials / h.special_gops) / GIGA
    return h.launch_us * US + max(traffic / (h.device_gbs * GIGA),
                                  arithmetic, critical)


def reduction(h, pixels):
    """cuda/impl/reduce_kernel.cu: simultaneous trees for sum and sum of squares."""
    count, stride = pixels, 1
    seconds, levels = 0.0, 0
    while count > 1:
        blocks = (count + BLOCK - 1) // BLOCK
        last = (count - 1) % BLOCK + 1
        tree = 1 << (last.bit_length() - 1)
        tail = last - tree  # one thread rereads this suffix from both globals
        # For last==1 source df stays zero: no store; the in-place singleton
        # already occupies the correct partial-result slot.
        writers = blocks - int(last == 1)
        # Two floats per input and per block result. Later-level input loads
        # are BLOCK^level words apart; model sparse traffic via a tunable
        # effective transaction size. Each block output is isolated too.
        word = 4 if stride == 1 else h.sparse_bytes
        traffic = 2 * ((count + tail) * word + writers * h.sparse_bytes)
        adds = 2 * (count - blocks)
        # Initial shared staging barrier, then log2(tree size) barriers.
        # Tail additions for both arrays are covered by one pair latency.
        full_depth = BLOCK.bit_length() if count >= BLOCK else 0
        longest_ns = max(full_depth * h.barrier_ns,
                         tree.bit_length() * h.barrier_ns + tail * h.tail_ns)
        seconds += kernel(h, traffic, adds, critical=longest_ns * 1e-9)
        levels += 1
        count, stride = blocks, stride * BLOCK
    return seconds, levels


def copy_time(h, calls, size, bandwidth):
    """Aggregate seconds for same-direction blocking copies, size in bytes."""
    return calls * h.copy_us * US + size / (bandwidth * GIGA)


def predict(w, h):
    n = w.rows * w.cols
    tables = 8 * (w.rows + w.cols)  # iN,iS,jW,jE
    # Four mallocs, paired index stores for each row/column, four border fixes.
    # Device allocations: image, 4 differences, c, 2 sum buffers, 4 tables.
    # Allocation reserves 32*n+tables bytes; there is no explicit zero fill.
    setup = (4 * h.host_alloc_us + 12 * h.device_alloc_us) * US
    setup += (tables + 16) / (h.host_gbs * GIGA)
    upload = copy_time(h, 5, tables + 4 * n, h.h2d_gbs)
    download = copy_time(h, 1, 4 * n, h.d2h_gbs)

    # cuda/impl/{extract,compress}_kernel.cu: in-place read + write, scale
    # by constant and exp/log per pixel (constant division modeled as multiply).
    transforms = 2 * kernel(h, 8 * n, n, specials=n)
    # prepare_kernel.cu: reuse I in register, write I and I*I.
    prepare = kernel(h, 12 * n, n)
    reduce_time, levels = reduction(h, n)
    statistics = copy_time(h, 2, 8, h.d2h_gbs) + h.stats_us * US

    # srad_kernel.cu: 5 image reads, 4 index reads, 5 writes = 56 B/pixel.
    # With within-pass reuse: one image read, five writes, one table scan.
    # srad2_kernel.cu: 3 distinct c reads (cN=cW), 2 indices, 4 derivatives,
    # image read/write = 44 B/pixel; ideal reuse: 7 words/pixel + S/E tables.
    # reuse interpolates between logical traffic and ideal within-pass traffic.
    srad_bytes = 56 * n - h.reuse * (32 * n - tables)
    update_bytes = 44 * n - h.reuse * (16 * n - tables / 2)
    # Simple ops by expression: derivatives 4, G2 8, L 3, num 4, den 2,
    # qsqr denominator 1, normalized difference 3, final denominator 1.
    # Five divisions. Saturation takes 1..2 comparisons per pixel; assume
    # 2 (predicated upper bound). No early exit or change in memory traffic.
    srad = kernel(h, srad_bytes, 28 * n, divisions=5 * n)
    # Four products + three adds for D; two products + one add for I.
    update = kernel(h, update_bytes, 10 * n)
    # device.c: checkCUDAError calls cudaGetLastError, not a device fence.
    # Setup/extract/compress/copy-back; per step prepare, three checks per
    # reduce, two around sum copies, srad and srad2. Launch count is
    # 2 + iterations*(3+levels), already included in kernel service estimates.
    checks = 4 + w.iterations * (5 + 3 * levels)
    return (setup + upload + transforms + download + checks * h.check_us * US
            + w.iterations * (prepare + reduce_time + statistics + srad + update))


def positive(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive value")
    return value


def main():
    p = argparse.ArgumentParser(description="CUDA SRAD ROI model with illustrative, unmeasured hardware defaults.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--input", choices=INPUTS, default="iter100", help="registered input")
    p.add_argument("--variant", choices=["default"], default="default", help="CUDA implementation")
    for flag, default, help_text in (
        ("device-gbs", 800, "effective device bandwidth (GB/s)"),
        ("math-gops", 8000, "effective simple arithmetic rate (Gop/s)"),
        ("div-gops", 500, "effective mixed-precision division rate (Gdiv/s)"),
        ("special-gops", 200, "effective exp/log rate (Gfunctions/s)"),
        ("sparse-bytes", 32, "effective bytes per sparse reduction word"),
        ("barrier-ns", 30, "shared reduction round including barrier (ns)"),
        ("tail-ns", 5, "serial remainder cost per pair of sums (ns)"),
        ("launch-us", 3, "exposed dispatch overhead per kernel (us)"),
        ("host-gbs", 12, "effective host table generation and store rate (GB/s)"),
        ("h2d-gbs", 20, "pageable host-to-device bandwidth (GB/s)"),
        ("d2h-gbs", 20, "pageable device-to-host bandwidth (GB/s)"),
        ("copy-us", 4, "fixed cost per cudaMemcpy (us)"),
        ("stats-us", 0.1, "host mean, mean squared, variance, q0sqr: 3 divides, multiply, subtract (us/step)"),
        ("host-alloc-us", 0.2, "host malloc overhead (us/call)"),
        ("device-alloc-us", 10, "cudaMalloc overhead (us/call)"),
        ("check-us", 0.1, "exposed host error-check time (us/call)"),
    ):
        p.add_argument("--" + flag, type=positive, default=default, help=help_text)
    p.add_argument("--reuse", type=float, default=0.5, help="within-stencil reuse fraction [0,1]")
    args = p.parse_args()
    if not 0 <= args.reuse <= 1:
        p.error("--reuse must be between zero and one")
    seconds = predict(INPUTS[args.input], args)
    if not math.isfinite(seconds):
        p.error("hardware parameters exceed the model's numeric range")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
