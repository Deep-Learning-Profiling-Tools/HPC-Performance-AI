#!/usr/bin/env python3
"""Analytical wall time for burgers_equation_cuda. All defaults are illustrative.

Evidence (paths relative to level1/burgers_equation): CMakeLists.txt builds
cuda/main.cu and cuda/impl/default.cu for BACKEND=CUDA. inputs.yaml supplies
the IDs, default, single GPU and (X points, Y points, time steps) below.
cuda/impl/impl.h specifies row-major double fields. main's synchronized ROI
brackets impl_run. Initialization, probe setup, cudaFree(0) context creation,
post-ROI error check, impl_release, output capture and verification are outside.
The probe prediction describes its impl_run if timed. Only launch geometry
controls branches, so its shifted v hat has no effect on the work count.

Calibration: use sustained FP64 and memory rates for these access patterns,
effective pageable host transfer rates (malloc buffers, including staging),
warm-context API costs, host launch cadence and device dispatch cost. All
bandwidths are decimal. Kernel time uses a roofline maximum, assuming overlap
of arithmetic and memory service. The streaming bandwidth applies when the
four fields exceed usable cache capacity. When they fit, assume retention
between launches and use effective cache bandwidth. This size threshold is
an approximation: partial residency, cold fills, dirty evictions, transaction
alignment, edge-block underfill and occupancy can alter the effective rates.

For large grids core and update scale as XY per step. Core becomes compute
limited when its equivalent FLOPs/byte exceed the machine FLOP/byte ratio;
update streams four doubles/point. Boundary work scales only as X+Y and
small kernels may spend most of their time in launch or dispatch. Transfers
scale as XY once per call, so their relative cost falls with more steps.
"""

import argparse
import json
import math


INPUTS = {
    "x516-y510-t100": (516, 510, 100),
    "x1460-y1442-t100": (1460, 1442, 100),
    "x2526-y2494-t100": (2526, 2494, 100),
    "probe-x820-y810-t100": (820, 810, 100),
}
DEFAULT_INPUT = "x2526-y2494-t100"


def core_flop_equivalents(interior, div_weight):
    """core, per active thread, assuming register common-subexpression reuse.

    Four uniform coefficients cost 3 multiplies (nu*dt, dx*dx, dy*dy)
    and 4 divides. Charge them per thread as in the kernel, with adjustable
    throughput cost per divide. The two advection prefactors times u or v
    cost 2 more multiplies shared between outputs. For each output count
    one doubled center, 4 ops per diffusion axis (sum, subtract, scale, add)
    and 3 per advection axis (difference, scale, subtract). FMA counts as 2.
    At unit divide weight this is 39 FLOPs/site. Compiler scheduling,
    coefficient hoisting and division throughput affect realized cost.
    """
    return interior * (3 + 4 * div_weight + 2 + 2 * (1 + 2 * 4 + 2 * 3))


def kernel_times(x, y, hw):
    """Return ordered device service times in seconds, including dispatch.

    default.cu grids: core rounds (X-2,Y-2) up in 16x16 tiles. The
    other kernels round X, Y, XY up to blocks of 256. Bounds checks mask
    excess lanes; only active sites load/store or do FP arithmetic.
    Each core site loads 5 distinct values per field and stores 2 doubles.
    Perfect neighbor reuse reads each old field except its four corners
    once. Interpolate redundant reads between that limit and 10 per site.
    bound_h and bound_v each write 4 doubles per active lane, including
    corners in both launches. Model contiguous row stores at payload size
    and charge an adjustable transaction size per strided column store.
    update copies two complete fields (2 loads + 2 stores, zero FP ops).
    """
    points = x * y
    interior = (x - 2) * (y - 2)
    bandwidth = hw.dram_gbps
    if 32 * points <= hw.cache_mib * 2**20:
        bandwidth = hw.cache_gbps
    bytes_per_second = bandwidth * 1e9
    unique_reads = 2 * (points - 4)
    core_reads = unique_reads + hw.redundant_fraction * (10 * interior - unique_reads)
    memory_time = 8 * (core_reads + 2 * interior) / bytes_per_second
    math_time = core_flop_equivalents(interior, hw.div_weight) / (hw.fp64_tflops * 1e12)
    service = (max(memory_time, math_time), 32 * x / bytes_per_second,
               4 * hw.column_bytes * y / bytes_per_second, 32 * points / bytes_per_second)
    return tuple(t + hw.dispatch_us * 1e-6 for t in service)


def predict_default(workload, hw):
    """impl_run: 4 mallocs, 4 H2D copies, ordered launches, 2 D2H copies.

    Approximate synchronous cudaMemcpy calls as serial latency + payload/rate.
    The host can submit the next launch while the GPU runs the preceding one.
    Each kernel waits for both submission and its default-stream predecessor.
    First D2H waits for update, second finishes before return; no per-step
    device fence. Host loop and argument packing are folded into submit_us;
    setup_us covers scalar unpacking, grid setup and residual ROI overhead.
    """
    x, y, steps = workload
    field_bytes = 8 * x * y
    fixed = (hw.setup_us + 4 * hw.malloc_us + 6 * hw.copy_us) * 1e-6
    uploads = 4 * field_bytes / (hw.h2d_gbps * 1e9)
    downloads = 2 * field_bytes / (hw.d2h_gbps * 1e9)
    device_times = kernel_times(x, y, hw)
    host = device = 0.0
    for _ in range(steps):
        for duration in device_times:
            host += hw.submit_us * 1e-6
            device = max(device, host) + duration
    return fixed + uploads + device + downloads


VARIANTS = {"default": predict_default}


def main():
    parser = argparse.ArgumentParser(
        description="CUDA ROI estimate with illustrative, unmeasured hardware defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT, help="registry input ID")
    parser.add_argument("--variant", choices=VARIANTS, default="default", help="CUDA implementation")
    settings = (
        ("dram-gbps", 900, "sustained device streaming bandwidth [GB/s]"),
        ("cache-gbps", 2500, "sustained resident-field bandwidth [GB/s]"),
        ("cache-mib", 32, "usable cache capacity [MiB], zero disables residency"),
        ("fp64-tflops", 8, "sustained FP64 throughput [TFLOP/s]"),
        ("div-weight", 8, "FP64 FLOP-equivalent cost per divide"),
        ("redundant-fraction", 0.15, "fraction of redundant stencil reads served at modeled bandwidth [0..1]"),
        ("column-bytes", 32, "effective bytes per strided 8-byte boundary store"),
        ("h2d-gbps", 12, "effective pageable upload rate [GB/s]"),
        ("d2h-gbps", 12, "effective pageable download rate [GB/s]"),
        ("setup-us", 1, "fixed host setup and ROI overhead [us/run]"),
        ("malloc-us", 15, "device allocation latency [us/call]"),
        ("copy-us", 4, "fixed copy overhead [us/call]"),
        ("submit-us", 3, "host issue time [us/launch]"),
        ("dispatch-us", 2, "device dispatch latency [us/kernel]"),
    )
    for name, default, help_text in settings:
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    args = parser.parse_args()
    for name, _, _ in settings:
        value = getattr(args, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0:
            parser.error("--" + name + " requires a finite nonnegative value")
        if name.endswith(("gbps", "tflops")) and value == 0:
            parser.error("--" + name + " requires a positive rate")
    if args.redundant_fraction > 1 or args.column_bytes < 8:
        parser.error("redundant fraction must be <= 1 and column bytes must be >= 8")
    seconds = VARIANTS[args.variant](INPUTS[args.input], args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("parameters exceed the numerical range of this model")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
