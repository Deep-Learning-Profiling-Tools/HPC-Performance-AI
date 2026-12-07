#!/usr/bin/env python3
"""Offline elapsed-time model for floyd_warshall_cuda (seconds, one GPU).

Evidence paths below are relative to level1/floyd_warshall. CMakeLists.txt
links cuda/main.cu and cuda/impl/default.cu. cuda/impl/impl.h specifies the
host-to-host interface. inputs.yaml supplies N (vertices) and R (full passes).
cuda/main.cu brackets impl_run with HPCPERF_ROI_BEGIN_SYNC / END_SYNC. Weight
generation, result poisoning and context initialization precede the interval.
Device frees, driver error checks, golden capture and CPU verification follow it.

common/rp_common.hpp defines double elements and allocates pageable host arrays
with new[]. Use effective pageable copy rates including host staging. Calibrate
fixed API costs on a warm context. Separate host enqueue time (including loop
and pointer bookkeeping) from device dispatch time. Fixed finish cost covers
the successful error query, sync API overhead and residual ROI/host bookkeeping.
The actual GPU drain time is already included in the launch pipeline.

All hardware defaults are illustrative assumptions. Calibrate sustained rates
for the actual add/min instruction mix, cache path and DRAM streams. Each matrix
sweep has a compute, cache and DRAM service time; the largest limits the kernel.
Small N can expose dispatch or host issue latency. If both matrices fit in
usable L2, cache throughput or compute can dominate. Beyond capacity, matrix
streaming adds a DRAM floor per pivot. Kernel work grows as R*N^3, launches as
R*N and host transfer volume as (R+1)*N^2.
"""
import argparse
import json
import math

INPUTS = {"n1000-r1": (1000, 1), "n2048-r1": (2048, 1), "n3544-r1": (3544, 1)}
US = 1e-6


def step_seconds(n, hw):
    """One poly_floyd_warshall launch in cuda/impl/default.cu.

    Grid ceil(N/32) by ceil(N/8), 32x8 threads per block. Each active
    (i,j) reads src[i,j], src[i,k], src[k,j] and always writes dst[i,j].
    Per step: 3*N^2 logical double loads, N^2 stores, N^2 FP64 additions
    and N^2 compare/select operations. Assume common subexpression reuse
    and branchless selection; weights change results but never loop counts.
    Charge full issued warps on partial rows of lanes; wholly inactive warps
    execute only the guard, whose small cost is folded into effective rates.

    Cache-path estimate assumes each active warp fetches two contiguous
    vectors and stores one, plus one 32-byte sector for the broadcast src[i,k].
    Registered row widths are multiples of four doubles (sector aligned).
    L1 hits and issue inefficiencies can be folded into effective cache rate.
    Assume the pivot row and column fetches reuse matrix lines in cache, so
    bulk DRAM traffic for a streaming step is one matrix read and one write.
    Use an idealized fit threshold for inter-step reuse. For a resident pass,
    amortize one cold read and one final write over N steps. This smooths the
    boundary steps and assumes write-back. Cache conflicts, scheduling and
    replacement near capacity can shift the threshold; use *usable* L2 size.
    """
    matrix_bytes = 8 * n * n
    active_warps = n * ((n + 31) // 32)
    compute = 2 * 32 * active_warps / hw.gops / 1e9
    cache = (3 * matrix_bytes + 32 * active_warps) / hw.cache_gbs / 1e9
    resident = 2 * matrix_bytes <= hw.l2_mib * 2**20
    dram_bytes = 2 * matrix_bytes / n if resident else 2 * matrix_bytes
    dram = dram_bytes / hw.dram_gbs / 1e9
    return hw.dispatch_us * US + max(compute, cache, dram)


def predict(n, reps, hw):
    """Two cudaMalloc calls; R ordered uploads/passes; one blocking download.

    Within a pass, the first device step starts after one host enqueue.
    The remaining N-1 launches proceed at the slower of host and GPU cadence.
    Same-stream pointer-swapped steps serialize on the device. Treat the
    synchronous upload as complete before launch submission. The explicit
    cudaDeviceSynchronize precedes D2H; no kernel/copy overlap is credited.
    """
    matrix_bytes = 8 * n * n
    upload = hw.copy_us * US + matrix_bytes / hw.h2d_gbs / 1e9
    download = hw.copy_us * US + matrix_bytes / hw.d2h_gbs / 1e9
    host = hw.enqueue_us * US
    device = step_seconds(n, hw)
    kernels = host + device + (n - 1) * max(host, device)
    return (2 * hw.alloc_us + hw.finish_us) * US + reps * (upload + kernels) + download


def main():
    parser = argparse.ArgumentParser(
        description="CUDA Floyd-Warshall ROI estimate using illustrative, unmeasured hardware defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default="n1000-r1", help="registered workload")
    parser.add_argument("--variant", choices=["default"], default="default", help="CUDA implementation")
    for name, default, help_text in [
        ("gops", 12000, "sustained FP64 add/min rate (billion operations/s)"),
        ("cache-gbs", 6000, "effective cache-path bandwidth (decimal GB/s)"),
        ("dram-gbs", 1500, "sustained device DRAM bandwidth (decimal GB/s)"),
        ("l2-mib", 40, "usable L2 capacity (MiB)"),
        ("h2d-gbs", 24, "pageable upload bandwidth (decimal GB/s)"),
        ("d2h-gbs", 24, "pageable download bandwidth (decimal GB/s)"),
        ("alloc-us", 15, "time per device allocation (microseconds)"),
        ("copy-us", 5, "fixed cost per copy (microseconds)"),
        ("enqueue-us", 4, "host submission time per kernel (microseconds)"),
        ("dispatch-us", 2, "device dispatch overhead per kernel (microseconds)"),
        ("finish-us", 5, "fixed sync, check and host bookkeeping cost per ROI (microseconds)"),
    ]:
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if name in ("input", "variant"):
            continue
        rate = name.endswith("gbs") or name == "gops"
        if not math.isfinite(value) or value < 0 or (rate and value == 0):
            parser.error("--" + name.replace("_", "-") + " requires a finite "
                         + ("positive rate" if rate else "nonnegative value"))
    seconds = predict(*INPUTS[args.input], args)
    if not math.isfinite(seconds):
        parser.error("predicted duration exceeds floating-point range")
    print(json.dumps({"input": args.input, "variant": args.variant, "predicted_seconds": seconds}))


if __name__ == "__main__":
    main()
