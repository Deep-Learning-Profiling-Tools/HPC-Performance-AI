#!/usr/bin/env python3
"""Predict seconds inside the CUDA block_scan ROI. All defaults are illustrative.

Evidence paths below are relative to level1/block_scan. CMakeLists.txt builds
block_scan_<variant>_cuda from cuda/main.cu and cuda/impl/<variant>.cu.
inputs.yaml supplies (grid_size in tiles, repeat in launches) and default_input.
cuda/impl/impl.h fixes 1024 i32 items/tile. The probe changes Initialize's
splitmix64 seed only. The signed values affect neither addresses nor control
flow in BlockPrefixSumKernel, including its threadIdx.x == 0 aggregate store.

cuda/main.cu brackets impl_run with HPCPERF_ROI_BEGIN_SYNC/END_SYNC. Host new[],
Initialize (including the CPU scan), memset and cudaFree(0) precede the ROI.
The device error check, impl_release, comparison, capture and deletes follow.
Host API and launch costs inside impl_run are included. The final synchronous
D2H already waits for the kernel, so there is no second device execution charge.

Calibration: use effective pageable-copy payload rates for new[] buffers (host
staging included), fixed runtime intercepts for warm-context allocations/copies
and launch dispatch, and sustained GPU rates appropriate to a 1024-thread CTA.
Global GB/s is useful payload bandwidth, absorbing transaction inflation (e.g.
the scalar aggregate store), cache effects and occupancy. Adjust rates per
variant if register pressure or shared-memory bank conflicts limit throughput.
The CUB headers are external to the benchmark. scan_cost estimates collective
work, rather than claiming compiler instruction counts.

At small grid sizes fixed API costs become important. At larger sizes compare
4096/H2D_rate + 4100/D2H_rate seconds/tile (rates in B/s) with kernel time/tile.
The largest roofline term identifies the modeled kernel throughput limit. A
slow host link can hide most variant differences in end-to-end time.
"""
import argparse
import json
import math

INPUTS = {
    "g1024-r1": (1024, 1),
    "g8192-r1": (8192, 1),
    "g24576-r1": (24576, 1),
    "probe-randsigned": (8192, 1),
}
VARIANTS = ("raking", "raking_memoize", "warp_scans")
TILE, WARP, INT_BYTES = 1024, 32, 4


def scan_cost(variant):
    """Return estimated (active-lane adds, shared bytes) per block.

    Use a five-step shuffle prefix over W=32 lanes: at distance d, W-d
    lanes add. Shuffles/shift to exclusive are folded into effective rates.
    Warp scans: model 32 local scans, one scan of 32 totals and one prefix
    correction per lane outside warp zero. Budget one shared write and one
    broadcast read per warp total (ideal broadcast, expressed in words).
    Raking: one raking warp reduces 32 segments of 32 words (31 adds each),
    scans segment totals, then sweeps each segment from its incoming prefix
    (31 adds to produce the remaining prefixes). Budget all-thread placement,
    rake read, swept-prefix write and all-thread read; ordinary raking rereads
    the segment during the sweep, while memoization retains it in registers.
    Both estimates omit small scratch/broadcast costs and assume the warp
    transpose load/store degenerates to direct access at one item/thread.
    """
    warps = TILE // WARP
    warp_adds = sum(WARP - d for d in (1, 2, 4, 8, 16))
    if variant == "warp_scans":
        return (warps + 1) * warp_adds + TILE - WARP, 2 * warps * INT_BYTES
    adds = 2 * (TILE - warps) + warp_adds
    shared_passes = 5 if variant == "raking" else 4
    return adds, shared_passes * TILE * INT_BYTES


def kernel_seconds(grid, variant, hw):
    """One default-stream grid. Independent CTAs allow overlap of resources."""
    adds, shared_bytes = scan_cost(variant)
    # BlockLoad + BlockStore on distinct tiles, plus thread zero's aggregate.
    global_bytes = (2 * TILE + 1) * INT_BYTES
    service = grid * max(global_bytes / hw.device_gbps,
                         shared_bytes / hw.shared_gbps,
                         adds / hw.add_gops) * 1e-9
    # Two explicit __syncthreads for union reuse. Model residual stall in
    # waves of concurrently resident CTAs after latency hiding. CUB-internal
    # synchronization/dependencies are folded into effective collective rates.
    waves = math.ceil(grid / hw.concurrent_blocks)
    return service + waves * 2 * hw.barrier_ns * 1e-9


def predict(input_id, variant, hw):
    """Sum allocation, ordered copies, and repeat dispatch/execution times."""
    grid, repeat = INPUTS[input_id]
    upload = grid * TILE * INT_BYTES
    download = upload + grid * INT_BYTES
    # cudaMalloc x2, cudaMemcpy x2; successful checks and host bookkeeping
    # included in API intercepts. No allocation memset in impl_run.
    fixed = (2 * hw.malloc_us + 2 * hw.copy_us) * 1e-6
    copies = (upload / hw.h2d_gbps + download / hw.d2h_gbps) * 1e-9
    # No explicit streams or pipelining. Launch overhead is exposed dispatch
    # time; all registered runs launch once. D2H serializes with that launch.
    return fixed + copies + repeat * (hw.launch_us * 1e-6 +
                                      kernel_seconds(grid, variant, hw))


def main():
    parser = argparse.ArgumentParser(
        description="CUDA block_scan ROI model with illustrative, unmeasured hardware defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default="g8192-r1", help="registered workload")
    parser.add_argument("--variant", choices=VARIANTS, default="raking", help="linked CUDA implementation")
    for name, default, description in (
        ("h2d-gbps", 20., "pageable host to device payload GB/s"),
        ("d2h-gbps", 18., "device to pageable host payload GB/s"),
        ("device-gbps", 1200., "GPU global payload GB/s"),
        ("shared-gbps", 2500., "GPU shared-memory effective GB/s"),
        ("add-gops", 2500., "effective billion scan lane additions/s"),
        ("concurrent-blocks", 100, "concurrently resident 1024-thread blocks across the GPU"),
        ("barrier-ns", 40., "exposed ns per block barrier per wave"),
        ("malloc-us", 12., "microseconds per device allocation"),
        ("copy-us", 3., "fixed microseconds per copy"),
        ("launch-us", 5., "exposed microseconds per launch"),
    ):
        parser.add_argument("--" + name, type=type(default), default=default, help=description)
    hw = parser.parse_args()
    for name, value in vars(hw).items():
        if name in ("input", "variant"):
            continue
        latency = name.endswith(("_us", "_ns"))
        if not math.isfinite(value) or value < 0 or (value == 0 and not latency):
            parser.error("invalid value for --" + name.replace("_", "-"))
    seconds = predict(hw.input, hw.variant, hw)
    if not math.isfinite(seconds):
        parser.error("hardware parameters produced a time outside floating-point range")
    print(json.dumps(dict(input=hw.input, variant=hw.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
