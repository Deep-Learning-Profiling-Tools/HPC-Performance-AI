#!/usr/bin/env python3
"""CUDA host-to-host ROI estimate for bilateral_filter. All defaults are illustrative.

Evidence paths below are relative to level1/bilateral_filter. CMakeLists.txt
builds bilateral_filter_cuda from cuda/main.cu and cuda/impl/default.cu.
inputs.yaml supplies nine single-GPU runs. Each passes a sixth argument R,
so main calls impl_run once between HPCPERF_ROI_BEGIN_SYNC and END_SYNC.
Host malloc, random image generation, output poisoning, variance setup and
cudaFree(0) precede the ROI. Error checking, impl_release, golden capture and
common/reference.h verification follow it.

Timing is for one fresh process with its CUDA context ready. setup allocates
two images and uploads src. run_filter submits repeat kernels in the default
stream, then a blocking D2H cudaMemcpy. Its wait for the kernel is already
in kernel time. Serialized stage times assume exposed launch overhead (all
registered repeat counts are one). There is no explicit copy/compute pipeline.
Effective directional bandwidths include staging of the driver's pageable
malloc buffers. API latencies cover host service, and host_us covers residual
ROI dispatch and synchronization overhead after accounting for completed work.

Calibrate rates on the intended machine with pageable transfer curves, warm
context API latencies, effective instruction throughputs for the compiled math
mode, and cache/DRAM traffic counters. All rates are aggregate decimal units.
The largest resource time predicts the kernel limiter, assuming concurrent
pipelines and enough blocks to occupy the GPU. Dependencies, shared execution
units, border divergence and partial blocks can lower attainable rates.
At fixed radius, bytes copied and tap count scale with image area, amortizing
fixed costs. A larger radius increases tap work quadratically at the same
transfer volume. Reuse can keep DRAM traffic near one read and one write per
pixel even as load instructions and expf calls grow. For larger working sets
use a miss fraction appropriate to the cache and traversal order.
"""

import argparse
import json
import math
from typing import NamedTuple


class Workload(NamedTuple):
    width: int  # pixels
    height: int  # pixels
    radius: int  # pixels
    intensity: float = 0.5  # variance_I in squared intensity units
    spatial: float = 0.5  # variance_spatial in squared pixels
    repeat: int = 1  # launches


INPUTS = {
    f"r{r}-w{w}-h{h}-rep1": Workload(w, h, r)
    for r in (3, 6, 9)
    for w, h in ((1480, 720), (4144, 2016), (7104, 3456))
}
DEFAULT_INPUT = "r3-w4144-h2016-rep1"


def kernel_seconds(work, hw):
    """One bilateralFilter<R> launch, using source-level useful lane counts.

    ceil(w/16)*ceil(h/16) blocks of 16*16 threads test idx,idy. Exactly w*h
    threads survive. Edges remap coordinates, so every pixel evaluates every
    tap. Values in [0,255] change weights (including expf underflow), with no
    value-dependent pruning. exp throughput represents the input-dependent
    average cost of the compiled expf, including any library slow paths.
    """
    n = work.width * work.height
    blocks = ((work.width + 15) // 16) * ((work.height + 15) // 16)
    taps = n * (2 * work.radius + 1) ** 2

    # Per tap: shared intensity difference and square (2), exponent sum (1),
    # amplitude multiply (1), normalization add (1), weighted accumulation (2,
    # counting an FMA as two FLOPs). Signs fold into operations. Denominators
    # assumed loop-invariant. Model both per-tap divisions and the final
    # res/normalization separately. A compiler using reciprocal multiplies
    # changes the effective division rate; calibrate to that instruction mix.
    fp_ops = 7 * taps
    divisions = 2 * taps + n
    # Integer work proxy: 4 coordinate ops + 2 bounds tests per launched lane,
    # 2 ops for id; per tap 2 offsets + 4 comparisons + 2 address ops +
    # 2 differences, 2 squares, 1 add. Each boundary crossing remaps one
    # coordinate: per axis both edges sum to R*(R+1) crossings over that axis,
    # repeated for every position and offset on the orthogonal axis.
    # Effective rate absorbs predication, hoisting, conversions and loop control.
    r = work.radius
    fixes = r * (r + 1) * (2 * r + 1) * (work.width + work.height)
    integer_ops = 6 * 256 * blocks + 2 * n + 13 * taps + fixes

    # in[id] once, in[id_w] per tap, out[id] once, each a 4-byte float.
    # Logical load/store service includes hits. Cold streaming approximation
    # for off-chip payload: 8*N compulsory bytes plus a fraction of redundant
    # reads. Endpoints model full reuse and no reuse; sector overfetch,
    # writeback timing and residency from H2D are absorbed into effective rates.
    logical_bytes = 4 * (2 * n + taps)
    dram_bytes = 8 * n + hw.miss_fraction * 4 * taps
    return max(fp_ops / (hw.fp32_tflops * 1e12),
               divisions / (hw.div_gops * 1e9),
               taps / (hw.exp_gops * 1e9),
               integer_ops / (hw.integer_tops * 1e12),
               logical_bytes / (hw.load_store_gbs * 1e9),
               dram_bytes / (hw.dram_gbs * 1e9))


def roi_seconds(work, hw):
    image_bytes = 4 * work.width * work.height
    upload = image_bytes / (hw.h2d_gbs * 1e9)
    download = image_bytes / (hw.d2h_gbs * 1e9)
    fixed_us = (2 * hw.malloc_us + 2 * hw.copy_us
                + work.repeat * hw.launch_us + hw.host_us)
    return fixed_us * 1e-6 + upload + work.repeat * kernel_seconds(work, hw) + download


def main():
    parser = argparse.ArgumentParser(
        description="Predict bilateral_filter CUDA ROI seconds using illustrative, unmeasured hardware defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT, help="registered workload")
    parser.add_argument("--variant", choices=["default"], default="default", help="CUDA implementation")
    rates = (
        ("fp32-tflops", 15, "ordinary FP32 arithmetic, TFLOP/s"),
        ("div-gops", 400, "effective FP32 divisions, billion/s"),
        ("exp-gops", 250, "effective expf evaluations, billion/s"),
        ("integer-tops", 12, "effective integer operations, trillion/s"),
        ("load-store-gbs", 8000, "aggregate logical load/store payload, GB/s"),
        ("dram-gbs", 1000, "device DRAM payload, GB/s"),
        ("h2d-gbs", 24, "pageable upload, GB/s"),
        ("d2h-gbs", 22, "pageable download, GB/s"),
    )
    latencies = (
        ("malloc-us", 15, "cudaMalloc time per image, us"),
        ("copy-us", 4, "fixed overhead per cudaMemcpy, us"),
        ("launch-us", 5, "exposed overhead per launch, us"),
        ("host-us", 2, "remaining host control and marker overhead per ROI, us"),
    )
    for name, default, help_text in rates + latencies:
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    parser.add_argument("--miss-fraction", type=float, default=0.05,
                        help="fraction of redundant input payload served from DRAM [0,1]")
    args = parser.parse_args()
    for name, _, _ in rates + latencies:
        value = getattr(args, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0 or (value == 0 and not name.endswith("-us")):
            parser.error(f"invalid hardware parameter --{name}")
    if not 0 <= args.miss_fraction <= 1:
        parser.error("--miss-fraction must be in [0,1]")
    seconds = roi_seconds(INPUTS[args.input], args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("hardware parameters exceed the numerical range of the model")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
