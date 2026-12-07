#!/usr/bin/env python3
"""Predict the pathfinder CUDA ROI in seconds. All default rates are illustrative.

Evidence relative to level1/pathfinder: inputs.yaml supplies the cases below.
CMakeLists.txt builds pathfinder_cuda from cuda/pathfinder.cu and
cuda/impl/default.cu. cuda/impl/impl.h specifies row-major int32 buffers.
The driver brackets one impl_run with HPCPERF_ROI_BEGIN_SYNC/END_SYNC.
Generation, printing, poisoning the output and context setup precede the ROI.
The explicit error check, impl_release (three cudaFree calls), golden capture
and final prints follow it. The blocking final copy delivers the host result.

Calibration: use effective pageable-host copy rates (including staging),
fixed copy call cost, warm-context allocation costs at comparable sizes,
host submission times, and sustained kernel resource rates for comparable
grids. No measurement or device discovery is performed. Allocation latency
is an average per call, with no modeled initialization pass. Kernel rates
are device aggregates. For small grids lower the rates to reflect occupancy
and tail effects. Integer throughput is in useful min/add operations; its
effective rate should allow for index, predicate, loop and instruction costs.

At fixed height the copy payload and DP work grow roughly with cols*rows.
Small grids are more sensitive to fixed API costs and underutilization.
For larger grids, compare the link times with the sum of device times.
Within each launch the largest resource time predicts the limiting resource.
"""

import argparse
import json
import math


# (columns in cells, rows including the initial row, maximum rows per launch)
INPUTS = {
    "c21000-r100-p20": (21000, 100, 20),
    "c170000-r100-p20": (170000, 100, 20),
    "c500000-r100-p20": (500000, 100, 20),
}
DEFAULT_INPUT = "c170000-r100-p20"
BLOCK = 256  # threads, HALO = 1 cell per side per step
WORD = 4  # bytes/int


def launch_counts(cols, height, depth):
    """Return source-level (DP ops, global bytes, shared bytes, barrier arrivals).

    impl_run fixes grid size and border using height. dynproc_kernel uses
    actual depth for its stride. At step j (1-based), its surviving tx range
    is [j, BLOCK-1-j], intersected with valid global columns. Step zero
    counts initial loads. Even empty blocks execute the block barriers.
    Wall values affect the minimum selected but never the amount of DP work.
    """
    grid_stride = BLOCK - 2 * height
    blocks = (cols + grid_stride - 1) // grid_stride
    loads = updates = stores = 0
    for bx in range(blocks):
        origin = (BLOCK - 2 * depth) * bx - height
        lo = max(0, -origin)
        hi = min(BLOCK, cols - origin)  # exclusive
        loads += max(0, hi - lo)
        for j in range(1, depth + 1):
            active = max(0, min(hi, BLOCK - j) - max(lo, j))
            updates += active
        stores += active

    # Each update reads a wall word, takes two minima and adds once.
    # Shared: seed prev, read three neighbors + write result per update,
    # read result + write prev on nonfinal steps, read result for final store.
    shared_words = loads + 4 * updates + 2 * (updates - stores) + stores
    # Initial barrier + depth post-update + (depth-1) post-copy barriers.
    arrivals = blocks * BLOCK * 2 * depth
    return 3 * updates, WORD * (loads + updates + stores), WORD * shared_words, arrivals


def kernel_seconds(counts, hw):
    """Throughput roofline; overlap resource service within a kernel.

    Count logical global and shared traffic. Global GB/s is effective for
    these requested bytes, folding in cache reuse of halos and transaction
    waste. Shared GB/s similarly absorbs broadcasts and compiler forwarding.
    Barrier throughput counts participating threads, including inactive DP
    lanes. This is a throughput approximation to barrier stalls.
    """
    ops, global_bytes, shared_bytes, arrivals = counts
    return max(ops / hw.dp_gops, global_bytes / hw.global_gbs,
               shared_bytes / hw.shared_gbs, arrivals / hw.barrier_garrivals) * 1e-9


def copy_seconds(nbytes, rate_gbs, fixed_us):
    return fixed_us * 1e-6 + nbytes / (rate_gbs * 1e9)


def predict(workload, hw):
    """impl_run allocates two rows, uploads row 0, allocates and uploads wall.

    Treat these calls as serial effective costs. calc_path queues dependent
    ping-pong kernels in one stream. CPU loop/swap/submission may overlap the
    previous GPU execution. A kernel can start once submitted and its
    predecessor has finished. Assume negligible queue backpressure. Charge
    the blocking download once after drain, with no extra kernel wait term.
    """
    cols, rows, height = workload
    row_bytes = WORD * cols
    setup = (hw.host_setup_us + 3 * hw.malloc_us) * 1e-6
    setup += copy_seconds(row_bytes, hw.h2d_gbs, hw.copy_us)
    setup += copy_seconds((rows - 1) * row_bytes, hw.h2d_gbs, hw.copy_us)
    host = device = 0.0
    durations = {}
    for start in range(0, rows - 1, height):
        depth = min(height, rows - 1 - start)
        if depth not in durations:
            durations[depth] = kernel_seconds(launch_counts(cols, height, depth), hw)
        host += hw.submit_us * 1e-6
        device = max(host, device) + hw.dispatch_us * 1e-6 + durations[depth]
    return setup + device + copy_seconds(row_bytes, hw.d2h_gbs, hw.copy_us)


def main():
    parser = argparse.ArgumentParser(description="CUDA pathfinder ROI prediction",
        epilog="All hardware defaults are illustrative assumptions, in decimal SI units.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT)
    parser.add_argument("--variant", choices=["default"], default="default")
    for name, value, description in (
        ("h2d-gbs", 24, "pageable upload GB/s"),
        ("d2h-gbs", 22, "pageable download GB/s"),
        ("global-gbs", 900, "effective device global GB/s"),
        ("shared-gbs", 8000, "effective device shared GB/s"),
        ("dp-gops", 5000, "billion useful integer min/add operations/s"),
        ("barrier-garrivals", 1000, "billion thread barrier arrivals/s"),
        ("malloc-us", 12, "microseconds per cudaMalloc"),
        ("copy-us", 3, "fixed microseconds per cudaMemcpy"),
        ("submit-us", 4, "host loop and launch submission microseconds per launch"),
        ("dispatch-us", 1, "fixed device dispatch microseconds per launch"),
        ("host-setup-us", 0.2, "fixed host geometry, setup and return microseconds"),
    ):
        parser.add_argument("--" + name, type=float, default=value, help=description)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if name in ("input", "variant"):
            continue
        latency = name.endswith("_us")
        if not math.isfinite(value) or value < 0 or (value == 0 and not latency):
            parser.error("--" + name.replace("_", "-") + " must be finite and " +
                         ("nonnegative" if latency else "positive"))
    seconds = predict(INPUTS[args.input], args)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("hardware parameters produced an unrepresentable time")
    print(json.dumps(dict(input=args.input, variant=args.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
