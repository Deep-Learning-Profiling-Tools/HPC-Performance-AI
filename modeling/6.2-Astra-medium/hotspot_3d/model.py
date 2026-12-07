#!/usr/bin/env python3
"""Analytical wall time of the hotspot_3d CUDA ROI, in seconds.

Evidence paths are relative to level1/hotspot_3d. CMakeLists.txt builds one
BACKEND=CUDA target, hotspot_3d_cuda, from cuda/3D.cu and cuda/impl/default.cu.
cuda/impl/impl.h defines its host-array interface. In cuda/3D.cu main, the
BEGIN_SYNC/END_SYNC pair brackets one impl_run. Reading/generating grids,
deriving Cap/Rx/Ry/Rz/dt, poisoning output, saving input and warming the CUDA
context precede it. Error checks, impl_release, CPU reference and I/O follow it.

inputs.yaml specifies square grids on one GPU. All size tiers use --gen 1.
The fourth input is the file-based correctness probe with amplified initial
temperatures. Its prediction describes the same ROI if timed. Neither the seed
nor the values change control flow or addresses. There is no convergence test.

hotspotOpt1 assigns one thread to an (x,y) column, in (64,4,1) blocks.
All registered dimensions tile exactly. For L layers the sliding z window
loads two initial temperatures and L-2 more. Each layer also reads W,E,S,N
and power and stores one float. Clamped boundaries can alias addresses but
retain the same source terms. This gives 28 logical bytes/cell, including the
store. The 9 products (7 temperature, power, ambient) and 8 additions give
17 source FLOPs/cell, counting an FMA as two. Effective rates absorb compiler
hoisting, integer addressing, loop instructions and imperfect utilization.

The kernel roofline overlaps arithmetic with memory service. Cache throughput
uses logical bytes (including neighbor reuse), so calibrate it as an effective
rate across the on-chip hierarchy. For streaming DRAM, a unique input temp,
power and output cost 12 bytes/cell assuming coalescing and full spatial reuse.
The neighbor-miss fraction adds up to 16 bytes/cell. These are payload estimates,
ignoring transaction amplification. A simple capacity test gives temporal reuse
only when all three arrays fit the effective cache budget. Charge a streaming
first sweep even then, and assume subsequent sweeps hit on chip. This idealized
fit threshold ignores partial residency, DMA cache warming and writeback timing.

Large streaming grids favor the DRAM roof when its byte demand divided by
bandwidth exceeds both the cache and compute times. Fitting grids can instead
reach the cache or compute roof on repeated steps. Small grids expose fewer
blocks and can spend most of their time on launches. Transfers scale with grid
volume once, while stencil work scales with volume times iteration count.

All hardware defaults are illustrative, unmeasured inputs. For calibration use
sustained FP32 and memory rates for this access pattern, pageable host transfer
rates by direction (including staging), and warm-context allocation, copy,
dispatch and host submission latencies. Use effective cache capacity available
to this kernel and the number of blocks needed to reach sustained rates.
"""

import argparse
import json
import math
from typing import NamedTuple


class Workload(NamedTuple):
    grid: int        # cells along each horizontal axis
    layers: int      # cells vertically
    iterations: int  # stencil time steps


DEFAULT_INPUT = "g320-l8-i100-gen1"
INPUTS = {
    DEFAULT_INPUT: Workload(320, 8, 100),
    "g832-l8-i100-gen1": Workload(832, 8, 100),
    "g1344-l8-i100-gen1": Workload(1344, 8, 100),
    "g64-l8-i50-amp10": Workload(64, 8, 50),
}


def kernel_seconds(work, hw, warm):
    cells = work.grid ** 2 * work.layers
    blocks = (work.grid // 64) * (work.grid // 4)
    utilization = min(1.0, blocks / hw.saturation_blocks)
    resident = 12 * cells <= hw.cache_mib * 2**20
    dram_bytes = 0 if warm and resident else cells * (12 + 16 * hw.neighbor_miss)
    compute = 17 * cells / (hw.fp32_tflops * 1e12)
    cache = 28 * cells / (hw.cache_gbs * 1e9)
    dram = dram_bytes / (hw.dram_gbs * 1e9)
    return hw.dispatch_us * 1e-6 + max(compute, cache, dram) / utilization


def launch_train_seconds(work, hw):
    """Default stream serializes dependent sweeps. Host can enqueue ahead.

    Model submit, pointer swap and loop bookkeeping as one host service slot.
    Kernel i starts once both its slot and kernel i-1 have completed.
    """
    cold = kernel_seconds(work, hw, warm=False)
    warm = kernel_seconds(work, hw, warm=True)
    finished = 0.0
    for step in range(1, work.iterations + 1):
        submitted = step * hw.submit_us * 1e-6
        finished = max(finished, submitted) + (cold if step == 1 else warm)
    return finished


def roi_seconds(work, hw):
    """impl_run: 4 host divides, 3 multiplies, 2 adds and 1 subtraction
    for stepDivCap, ce/cn/ct and cc. setup_us bundles these, dimension setup
    and one cudaFuncSetCacheConfig call. Three equal cudaMalloc calls precede
    two H2D copies and one launch train. Blocking D2H returns final tIn_d
    after the last host pointer swap, draining the stream. Charge no second
    kernel wait at END_SYNC. Assume negligible overlap at the copy boundaries.
    """
    field_bytes = 4 * work.grid ** 2 * work.layers
    overhead = (hw.setup_us + 3 * hw.alloc_us + 3 * hw.copy_us) * 1e-6
    upload = 2 * field_bytes / (hw.h2d_gbs * 1e9)
    download = field_bytes / (hw.d2h_gbs * 1e9)
    return overhead + upload + launch_train_seconds(work, hw) + download


def main():
    parser = argparse.ArgumentParser(
        description="Predict hotspot_3d CUDA ROI seconds. Hardware defaults are illustrative and unmeasured.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT, help="registered input ID")
    parser.add_argument("--variant", choices=["default"], default="default", help="CUDA implementation")
    parameters = [
        ("fp32-tflops", 20, "sustained FP32 TFLOP/s"),
        ("dram-gbs", 1000, "sustained device DRAM GB/s"),
        ("cache-gbs", 4000, "on-chip logical payload GB/s"),
        ("cache-mib", 32, "effective persistent cache capacity in MiB"),
        ("neighbor-miss", 0, "fraction of four lateral loads adding DRAM traffic, 0 to 1"),
        ("saturation-blocks", 128, "blocks per grid needed to saturate device rates"),
        ("h2d-gbs", 20, "effective host-to-device GB/s"),
        ("d2h-gbs", 18, "effective device-to-host GB/s"),
        ("setup-us", 2, "host scalar and cache configuration setup in us per run"),
        ("alloc-us", 10, "allocation latency in us per cudaMalloc"),
        ("copy-us", 3, "fixed latency in us per cudaMemcpy"),
        ("submit-us", 3, "host submission and bookkeeping in us per iteration"),
        ("dispatch-us", 2, "device-side fixed cost in us per kernel"),
    ]
    for name, default, help_text in parameters:
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    args = parser.parse_args()
    for name, _, _ in parameters:
        value = getattr(args, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name} must be finite and nonnegative")
        if (name.endswith(("-tflops", "-gbs")) or name == "saturation-blocks") and value == 0:
            parser.error(f"--{name} must be positive")
    if args.neighbor_miss > 1:
        parser.error("--neighbor-miss must be at most 1")
    seconds = roi_seconds(INPUTS[args.input], args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("hardware values exceed the numerical range of the model")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
