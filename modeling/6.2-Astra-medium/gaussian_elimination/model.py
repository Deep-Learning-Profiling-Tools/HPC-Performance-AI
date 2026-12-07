#!/usr/bin/env python3
"""CPU-only predictor of one gaussian_elimination_cuda ROI, in seconds.

Evidence paths are relative to level1/gaussian_elimination. CMakeLists.txt
links cuda/gaussian.cu with cuda/impl/default.cu. inputs.yaml supplies the
three single-GPU "-s n" cases below. n is the matrix order in float32 elements.
cuda/impl/impl.h defines separate host input and output buffers. In the driver,
matrix generation, host allocation, result poisoning and cudaFree(0) precede
HPCPERF_ROI_BEGIN_SYNC. The markers enclose one impl_run. The final error
check, impl_release (three device frees), and printing follow ROI_END_SYNC.
Marker instrumentation is assumed negligible with the GPU already idle.

All rates and call latencies below are illustrative calibration inputs.
GB and G mean 10^9. GPU bandwidths are effective *logical operand* GB/s
for each kernel. Calibrate using the stated logical byte counts divided by
memory service time. Reuse of the pivot row and multipliers can raise these
rates above DRAM bandwidth. Strides (Fan1 accesses columns, Fan2 maps x to
rows), partial warps and memory transactions can lower them. A single rate
per kernel averages over changing cache residency. The block rate represents
grid dispatch and guard execution, including blocks that immediately exit.
Use effective FP32 rates for the actual operations (FMA counts as two FLOPs).

At each pivot a roofline maximum approximates overlapping resource demands
within each kernel. The two device synchronizations serialize the kernels
and successive pivots. There are no independent streams. Call overheads
represent exposed latency beyond kernel execution or data movement.
The fixed per-pivot latency is O(n) in total. Copies and the serial host
solve grow quadratically. Fan2 work and total Fan2 blocks grow cubically.
For large active rectangles its logical intensity is 2/16 FLOP/B, so
bandwidth limits active updates when the FP32 rate exceeds bandwidth/8
and block supply is sufficient. Late pivots may instead be block-limited
as their active rectangles shrink inside the unchanged grid. For small n
launch and synchronization latency can dominate. No pivot search, sparsity
test or convergence exit depends on the generated matrix values.
"""

import argparse
import json
import math


INPUTS = {"s1024": 1024, "s2896": 2896, "s5024": 5024}
GIGA = 1e9
US = 1e-6
FLOAT_BYTES = 4


def pivot_seconds(r, fan1_blocks, fan2_blocks, h):
    """default.cu Fan1/Fan2. At pivot t, r = n-1-t rows remain."""
    # Each Fan1 lane reads a column element and the pivot, divides, stores m.
    fan1 = max(r / (GIGA * h.gpu_gdiv_s),
               FLOAT_BYTES * 3 * r / (GIGA * h.fan1_gb_s),
               fan1_blocks / (1e6 * h.mblocks_s))
    # Columns include the pivot column. yidx == 0 also updates b once/row.
    # Each update reads target, multiplier and pivot operand, writes target.
    updates = r * (r + 1) + r
    fan2 = max(2 * updates / (GIGA * h.gpu_gflop_s),
               FLOAT_BYTES * 4 * updates / (GIGA * h.fan2_gb_s),
               fan2_blocks / (1e6 * h.mblocks_s))
    overhead = 2 * (h.launch_us + h.sync_us) + h.check_us
    return fan1 + fan2 + US * overhead


def backsub_seconds(n, h):
    """BackSub processes n dependent rows with 0..n-1 products per row."""
    terms = n * (n - 1) // 2
    # Assume a register accumulator and a cache-resident x vector. Stream
    # the upper triangle (terms + n floats), read n RHS, write n solutions.
    # The terms additional reads of x are cache hits. The effective CPU rate
    # includes their cost and the single-thread accumulation dependency.
    host_bytes = FLOAT_BYTES * (terms + 3 * n)
    arithmetic = 2 * terms / (GIGA * h.cpu_gflop_s) + n * h.cpu_div_ns * 1e-9
    return max(arithmetic, host_bytes / (GIGA * h.host_gb_s))


def default_seconds(n, h):
    """Sum InitPerRun, ForwardSub and BackSub in impl_run order."""
    zero = FLOAT_BYTES * n * n / (GIGA * h.zero_gb_s)
    # cudaMalloc(m,a,b), then cudaMemcpy for each object in each direction.
    # Effective link rates include pageable-buffer staging.
    payload = FLOAT_BYTES * (2 * n * n + n)
    alloc = 3 * h.malloc_us * US
    upload = 3 * h.copy_us * US + payload / (GIGA * h.h2d_gb_s)
    download = 3 * h.copy_us * US + payload / (GIGA * h.d2h_gb_s)
    # ForwardSub uses the default 512-thread and 4x4-thread block shapes.
    fan1_blocks = (n + 511) // 512
    fan2_blocks = ((n + 3) // 4) ** 2
    forward = math.fsum(pivot_seconds(r, fan1_blocks, fan2_blocks, h)
                        for r in range(n - 1, 0, -1))
    return zero + alloc + upload + forward + download + backsub_seconds(n, h)


VARIANTS = {"default": default_seconds}


def main():
    parser = argparse.ArgumentParser(
        description="Predict Gaussian elimination CUDA ROI seconds. Hardware defaults are illustrative, unmeasured.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default="s1024", help="registered input")
    parser.add_argument("--variant", choices=VARIANTS, default="default", help="CUDA implementation")
    rates = (
        ("fan1-gb-s", 80, "Fan1 logical operand GB/s"),
        ("fan2-gb-s", 400, "Fan2 logical operand GB/s"),
        ("gpu-gdiv-s", 50, "Fan1 billion FP32 divisions/s"),
        ("gpu-gflop-s", 5000, "Fan2 FP32 GFLOP/s"),
        ("mblocks-s", 600, "GPU million blocks/s for grid dispatch and guards"),
        ("zero-gb-s", 15, "host first-touch zero-fill GB/s of payload"),
        ("host-gb-s", 20, "single-thread BackSub streaming GB/s"),
        ("cpu-gflop-s", 2, "single-thread BackSub multiply/subtract GFLOP/s"),
        ("h2d-gb-s", 12, "host-to-device payload GB/s"),
        ("d2h-gb-s", 12, "device-to-host payload GB/s"),
    )
    latencies = (
        ("cpu-div-ns", 12, "serial CPU division ns/row"),
        ("malloc-us", 15, "device allocation us/call"),
        ("copy-us", 4, "copy setup us/call"),
        ("launch-us", 5, "kernel launch us/call"),
        ("sync-us", 3, "device synchronization overhead us/call"),
        ("check-us", 0.2, "successful cudaGetLastError us/pivot"),
    )
    for name, default, units in rates + latencies:
        parser.add_argument("--" + name, type=float, default=default, help=units)
    args = parser.parse_args()
    for spec in rates + latencies:
        name = spec[0]
        value = getattr(args, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0 or (spec in rates and value == 0):
            parser.error("invalid value for --" + name)
    prediction = VARIANTS[args.variant](INPUTS[args.input], args)
    if not math.isfinite(prediction) or prediction <= 0:
        parser.error("prediction outside representable range")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=prediction)))


if __name__ == "__main__":
    main()
