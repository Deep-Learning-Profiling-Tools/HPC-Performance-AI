#!/usr/bin/env python3
"""Predict the host-to-host ROI of bezier_surface_cuda, in seconds.

Evidence paths below are relative to level1/bezier_surface. CMakeLists.txt
links cuda/main.cu and cuda/impl/default.cu for BACKEND=CUDA. inputs.yaml
selects one GPU, -f data/control.txt and -n N. Params defaults both degrees
to 3. read_input supplies 16 XYZs; cuda/impl/impl.h and the registered f32
output give 3 floats * 4 bytes per XYZ. Coordinates affect results, but no
kernel loop bound or branch depends on the values read from control.txt.

In cuda/main.cu::run, HPCPERF_ROI_BEGIN_SYNC / END_SYNC enclose impl_run.
File parsing, host malloc/memset, optional CPU evaluation and cudaFree(0)
context setup precede it. Error checking, impl_release, verification and
golden capture follow it. The copies use pageable malloc buffers. Calibrate
their bandwidth with end-to-end pageable copy rates (including staging),
and their fixed costs with copy-call intercepts. Allocation cost is a mean
per call for a warm context at the relevant sizes. Launch latency covers
host submission and dispatch. host-us covers remaining scalar setup and any
in-timer marker overhead. D2H completion already pays the kernel wait.

Device rates are illustrative calibration inputs. Use rates for the compiled
math mode and block size: count source-level pow/div calls per second so
constant folding, instruction lowering, special arguments and loop overhead
can be reflected in effective rates. For example, each row has endpoints at
j=0 and n-1, so endpoint pow behavior contributes only O(1/n) of the j work.
The compute model adds instruction-class service times; the roofline allows
overlap with global traffic. Small grids leave SMs idle, and serial columns
lengthen each row. As more blocks fill the machine, compute throughput rises;
when saturated, kernel work and D2H bytes both scale as n squared. Compare
the kernel roofs and the serial D2H time to assess which machine rate limits
a tier. Fixed API costs matter most for small surfaces.
"""

import argparse
import json
import math


INPUTS = {"n832": 832, "n2368": 2368, "n4096": 4096}
DEGREE = 3
XYZ_BYTES = 12
BLOCK_ROWS = 256


def kernel_seconds(n, hw):
    """Estimate one BezierGPU grid. All throughputs use decimal giga units."""
    points = n * n
    width = DEGREE + 1
    terms = width ** 2
    # One sweep k=0..3 for bi plus four sweeps for bj per point.
    # In a sweep BezierBlend has 4*3 numerator multiplies and 2+1+1+2
    # coefficient divides. Six positive exponents each cost a pow and a
    # multiply; three use (1-mu). Source count assumes no cross-iteration
    # reuse. Integer indexing, control and conversions fold into the rates.
    sweeps = 1 + width
    powers = 2 * DEGREE * sweeps
    simple = (width * DEGREE + 3 * DEGREE) * sweeps + 9 * terms
    # Each XYZ term has two multiplies and one add per coordinate; FMA=2 ops.
    # mui uses one division per row, muj one per point.
    divisions = 2 * sum(range(DEGREE)) * sweeps * points + n + points
    compute_full = (simple * points / hw.fp32_gops
                    + powers * points / hw.pow_gcalls
                    + divisions / hw.div_gcalls) * 1e-9

    # Model one equally fast block per SM per wave. Rates describe a full
    # wave of 256-thread blocks, including latency hiding by its eight warps
    # per SM. Fractional final blocks conservatively cost a full block slot.
    blocks = (n + BLOCK_ROWS - 1) // BLOCK_ROWS
    waves = (blocks + hw.sms - 1) // hw.sms
    utilization = n / (waves * hw.sms * BLOCK_ROWS)

    # Logical reads = 192 B/point; all lanes read the same tiny table.
    # Assume cache reuse, budget one cold table fill per block. Logical
    # writes = 12 B/point. Adjacent lanes store rows 12*n B apart. Allow
    # variable transaction amplification: ideal write combining is 1x;
    # three separate 32-B sectors per lane for XYZ would give 8x.
    traffic = XYZ_BYTES * (terms * blocks + points * hw.store_factor)
    # Effective bandwidth assumes the same per-active-SM scaling as compute.
    return max(compute_full, traffic / (hw.device_gbps * 1e9)) / utilization


def predict_seconds(n, hw):
    """impl_run: two cudaMalloc, H2D, one launch, blocking D2H in order."""
    input_bytes = XYZ_BYTES * (DEGREE + 1) ** 2
    output_bytes = XYZ_BYTES * n * n
    fixed = (2 * hw.malloc_us + 2 * hw.copy_us + hw.launch_us + hw.host_us)
    return (fixed * 1e-6 + input_bytes / (hw.h2d_gbps * 1e9)
            + kernel_seconds(n, hw) + output_bytes / (hw.d2h_gbps * 1e9))


def main():
    parser = argparse.ArgumentParser(
        description="CUDA ROI model with illustrative, unmeasured hardware defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default="n4096", help="registered grid")
    parser.add_argument("--variant", choices=["default"], default="default",
                        help="CUDA implementation")
    parser.add_argument("--sms", type=int, default=100, help="streaming multiprocessors")
    for name, default, meaning in [
        ("fp32-gops", 10000, "effective simple FP32 Gop/s at full grid utilization"),
        ("pow-gcalls", 100, "effective billion source pow calls/s at full utilization"),
        ("div-gcalls", 500, "effective billion FP divides/s at full utilization"),
        ("device-gbps", 1000, "effective device bandwidth in GB/s at full utilization"),
        ("store-factor", 2, "global write traffic bytes per logical output byte"),
        ("h2d-gbps", 20, "pageable upload GB/s"),
        ("d2h-gbps", 20, "pageable download GB/s"),
        ("malloc-us", 10, "device allocation microseconds per call"),
        ("launch-us", 5, "microseconds per kernel launch"),
        ("copy-us", 3, "fixed microseconds per copy"),
        ("host-us", 1, "residual host setup and ROI overhead in microseconds"),
    ]:
        parser.add_argument("--" + name, type=float, default=default, help=meaning)
    args = parser.parse_args()
    if args.sms <= 0:
        parser.error("--sms must be positive")
    for name, value in vars(args).items():
        if isinstance(value, float):
            if not math.isfinite(value) or value < 0 or (value == 0 and not name.endswith("_us")):
                parser.error("invalid hardware parameter --" + name.replace("_", "-"))
    if args.store_factor < 1:
        parser.error("--store-factor must be at least 1")
    try:
        seconds = predict_seconds(INPUTS[args.input], args)
    except ArithmeticError:
        parser.error("hardware parameters exceed the model's numeric range")
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("prediction exceeds the model's numeric range")
    print(json.dumps({"input": args.input, "variant": args.variant, "predicted_seconds": seconds}))


if __name__ == "__main__":
    main()
