#!/usr/bin/env python3
"""Elapsed-time model for jacobi_2d_cuda on one GPU. All defaults are illustrative.

Evidence paths below are relative to level1/jacobi_2d. inputs.yaml supplies
the grid edge (including boundary) and repetition count. CMakeLists.txt builds
cuda/main.cu with cuda/impl/default.cu for BACKEND=CUDA. cuda/impl/impl.h
defines the host input and output arrays. common/rp_common.hpp uses double
and ordinary new[] host buffers. Effective directional copy bandwidths include
pageable staging and any device cache drain needed for readback.

cuda/main.cu places the sync ROI markers around impl_run. Host initialization,
output poisoning and context creation precede it. impl_release, the driver's
additional device checks, golden capture and optional CPU reference follow it.
Inside impl_run, cudaMalloc and the four cudaMemcpy calls have fixed per-call
costs. The small fixed host term covers argument/grid setup, successful status
checks and residual ROI overhead. Launch submission includes host loop work.

cuda/impl/default.cu maps j to x in 32x8 blocks. Both kernels cover
ceil((N-2)/32) x ceil((N-2)/8) blocks. Edge lanes are predicated. Only the
(N-2)^2 interior lanes each execute four FP64 additions and one multiply,
request five double loads and store one double. Values never change the work.
Integer indexing, edge inefficiency, transaction alignment and occupancy are
folded into effective throughput parameters. Supply sustainable FP64 rates
and effective cache rates expressed in *requested* bytes/s for this access
pattern. DRAM bandwidth uses estimated bytes reaching memory after reuse.

Streaming sweeps with ideal spatial reuse read each input except four corners
once and store each interior once. The extra-read fraction interpolates to
five reads per update as spatial reuse degrades. This payload approximation
omits sector amplification and write allocation. For temporal reuse, assume
an abrupt capacity threshold at two full arrays. If they fit, charge one
streaming sweep for warming the cache and assume subsequent sweeps are
cache-resident. Real replacement and writeback can produce partial residency.
Calibrate the usable capacity or set it to zero for a streaming scenario.

Each sweep takes a device dispatch latency plus the largest of FP64, cache
and DRAM service times (roofline overlap). Larger streaming grids tend toward
DRAM limitation when bytes/DRAM bandwidth exceeds FLOPs/FP64 throughput.
Resident grids instead face the cache or arithmetic ceiling. Short sweeps can
be limited by device dispatch or by the host's launch rate. Transfers grow
with N^2 once per run, while stencil work grows with reps*(N-2)^2.
"""

import argparse
import json
import math


# inputs.yaml input IDs, mapped to (grid edge in points, two-sweep repetitions).
INPUTS = {"size1002": (1002, 2000), "size2048": (2048, 2000),
          "size3548": (3548, 2000)}
US = 1e-6
GB = 1e9


def copy_seconds(array_bytes, bandwidth_gbs, call_us):
    """Two serial full-array copies in one direction, including host API cost."""
    return 2 * (call_us * US + array_bytes / GB / bandwidth_gbs)


def sweep_seconds(n, hw, resident):
    updates = (n - 2) ** 2
    arithmetic = 5 * updates / 1e12 / hw.fp64_tflops
    cache = 48 * updates / GB / hw.cache_gbs
    unique_reads = n * n - 4
    reads = unique_reads + hw.extra_read_fraction * (5 * updates - unique_reads)
    dram = 0 if resident else 8 * (reads + updates) / GB / hw.dram_gbs
    return hw.dispatch_us * US + max(arithmetic, cache, dram)


def predict_seconds(n, reps, hw):
    array_bytes = 8 * n * n
    upload = copy_seconds(array_bytes, hw.h2d_gbs, hw.copy_us)
    download = copy_seconds(array_bytes, hw.d2h_gbs, hw.copy_us)
    cold = sweep_seconds(n, hw, False)
    fits = 2 * array_bytes <= hw.cache_mib * 2**20
    steady = sweep_seconds(n, hw, fits)

    # Default stream: launch k starts once submitted AND launch k-1 finishes.
    # With uniform submission interval h, launch 1 finishes at h+cold.
    # Unrolling that recurrence gives the larger of continuous device work
    # and the last host submission time plus the final sweep's service time.
    launches = 2 * reps
    issue = hw.submit_us * US
    device_finish = max(issue + cold + (launches - 1) * steady,
                        launches * issue + steady)
    # cudaDeviceSynchronize waits for this finish. Only its fixed overhead
    # is additive. D2H copies follow the barrier with no asynchronous overlap.
    return (2 * hw.malloc_us * US + upload + device_finish
            + hw.sync_us * US + download + hw.host_us * US)


def main():
    parser = argparse.ArgumentParser(
        description="Predict jacobi_2d CUDA ROI seconds. Hardware defaults are illustrative, unmeasured.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default="size1002", help="registered grid")
    parser.add_argument("--variant", choices=["default"], default="default",
                        help="CUDA implementation")
    parameters = [
        ("fp64-tflops", 10, "effective FP64 throughput (10^12 FLOP/s)"),
        ("dram-gbs", 1000, "sustainable device DRAM bandwidth (GB/s)"),
        ("cache-gbs", 4000, "effective cache bandwidth (requested GB/s)"),
        ("h2d-gbs", 20, "effective pageable host-to-device bandwidth (GB/s)"),
        ("d2h-gbs", 20, "effective pageable device-to-host bandwidth (GB/s)"),
        ("cache-mib", 32, "usable device cache capacity (MiB)"),
        ("extra-read-fraction", 0, "fraction of redundant loads reaching DRAM in streaming sweeps [0,1]"),
        ("submit-us", 4, "host issue interval (us/launch)"),
        ("dispatch-us", 2, "fixed device overhead (us/kernel)"),
        ("malloc-us", 10, "device allocation latency (us/call)"),
        ("copy-us", 3, "fixed copy latency (us/call)"),
        ("sync-us", 3, "synchronization overhead beyond waiting (us/call)"),
        ("host-us", 1, "residual fixed host overhead (us/ROI)"),
    ]
    for name, default, description in parameters:
        parser.add_argument("--" + name, type=float, default=default, help=description)
    args = parser.parse_args()
    for name, _, _ in parameters:
        value = getattr(args, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0:
            parser.error("--" + name + " requires a finite nonnegative value")
        if name.endswith(("-gbs", "-tflops")) and value == 0:
            parser.error("--" + name + " requires a positive throughput")
    if args.extra_read_fraction > 1:
        parser.error("--extra-read-fraction must be at most 1")
    seconds = predict_seconds(*INPUTS[args.input], args)
    if not math.isfinite(seconds):
        parser.error("parameters exceed the finite prediction range")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
