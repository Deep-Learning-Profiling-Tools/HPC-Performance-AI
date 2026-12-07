#!/usr/bin/env python3
"""Analytical elapsed time for nearest_neighbor_cuda on one GPU, in seconds.

Source paths below are relative to level1/nearest_neighbor. CMakeLists.txt
builds cuda/nn_cuda.cu and cuda/impl/default.cu for BACKEND=CUDA.
In the driver's main, HPCPERF_ROI_BEGIN_SYNC / END_SYNC surround one impl_run.
Parsing, genData/loadData, poisoning records, querying device limits and
warming the context precede the timer. Error checks after the end marker,
impl_release, golden capture and printing follow it.

Inputs are embedded from inputs.yaml. N counts records, k counts reported
neighbors, and (lat,lng) are coordinates in degrees. Seed and query affect
which records win. They do not change the number of scans. cane4-all uses
four database files and is registered for correctness. Its prediction is for
the same impl_run region if timed.

All default rates and latencies are illustrative calibration inputs. GB and
G mean 10**9. Use effective rates for the target device, interconnect and
single CPU thread. For pageable copies use end-to-end rates including host
staging and first touch. Fixed call costs should exclude payload service
and waiting already charged to another stage. For repeated scans select a
host bandwidth appropriate to the 4*N byte distance working set and its
cache residency. Branch behavior and dependent minimum loads belong in the
effective comparison rate.

For fixed k the size-dependent stages grow approximately linearly in N.
Fixed overheads matter more at small N. Compare 8/B_up + 4/B_down seconds
per record with kernel service time and roughly k times the host scan cost
per element (all rates here in base units/s). Higher GPU throughput helps
only the kernel stage. At k=N the host executes N*(N+1)/2 comparisons even
when the distances fit in cache.
"""

import argparse
import json
import math
from typing import NamedTuple, Optional


class Workload(NamedTuple):
    records: int
    k: int
    seed: Optional[int]
    lat: float
    lng: float


DEFAULT_INPUT = "cane512k-s1-k5"
INPUTS = {
    DEFAULT_INPUT: Workload(524288, 5, 1, 30, 90),
    "cane4096k-s1-k5": Workload(4194304, 5, 1, 30, 90),
    "cane16384k-s1-k5": Workload(16777216, 5, 1, 30, 90),
    "cane4-all": Workload(42764, 42764, None, 30, 90),
}


def ceil_div(n, d):
    return (n + d - 1) // d


def kernel_seconds(n, hw):
    """impl_run grid and euclid roofline. Rates model concurrent pipelines.

    Each active lane reads two adjacent floats and writes one (12 bytes).
    Reuse the two coordinate differences: two subtractions, two squares,
    one addition (5 conventional FLOPs even with FMA), then one sqrt.
    Scalar query arguments are uniform. The launch also incurs indexing and
    a bounds test for every lane, including padding in the final block/grid.
    The lane rate represents aggregate index/guard issue capacity. Effective
    rates absorb instruction lowering, transaction efficiency and occupancy.
    """
    threads = min(256, hw.max_threads_per_block)
    blocks = ceil_div(n, threads)
    grid_y = ceil_div(blocks, hw.max_grid_x)
    grid_x = ceil_div(blocks, grid_y)
    lanes = grid_x * grid_y * threads
    return 1e-9 * max(12 * n / hw.device_gbps, 5 * n / hw.fp_gflops,
                      n / hw.sqrt_gops, lanes / hw.index_glanes)


def selection_seconds(n, k, hw):
    """findLowest scans j=i..N-1, including the initial self-comparison.

    C=sum(N-i,i=0..k-1). The number of strict minimum updates ranges
    from zero to C-k. The calibrated comparison rate includes their cost.
    Each iteration streams 4 bytes. Its second operand distances[minLoc]
    can be register/cache resident. Count between 4*C and 8*C effective
    scan bytes via min_reload_fraction at the modeled memory level.

    impl.h Record is 53 chars, 3 padding bytes and a 4-byte float on the
    assumed ABI. Per pass model two record reads and two writes (240 B),
    two float reads and two writes (16 B), and a 4 B result-field store.
    Assume register temporaries, reuse of the swapped distance, and full
    logical swap traffic even for a self-swap. swap_ns covers additional
    serial latency for non-streaming accesses and outer-loop control.
    """
    comparisons = k * n - k * (k - 1) // 2
    scan_bytes = 4 * comparisons * (1 + hw.min_reload_fraction)
    scan_ns = max(scan_bytes / hw.host_gbps, comparisons / hw.compare_gops)
    return 1e-9 * (scan_ns + k * (260 / hw.host_gbps + hw.swap_ns))


def predict(workload, hw):
    """impl_run uses blocking copies and one launch with an explicit sync.

    The sync waits for euclid, so only its residual API overhead is added.
    D2H completes before findLowest starts. Stage service times add.
    """
    n = workload.records
    if 12 * n > hw.free_device_bytes * 85 // 100:
        raise ValueError("input exceeds impl_run's 85% free-device-memory limit")
    overhead_us = (hw.setup_us + hw.host_malloc_us + 2 * hw.cuda_malloc_us
                   + 2 * hw.copy_us + hw.launch_us + hw.sync_us)
    transfer_s = 1e-9 * (8 * n / hw.h2d_gbps + 4 * n / hw.d2h_gbps)
    return (overhead_us * 1e-6 + transfer_s + kernel_seconds(n, hw)
            + selection_seconds(n, min(workload.k, n), hw))


def main():
    parser = argparse.ArgumentParser(
        description="CUDA ROI prediction using illustrative, unmeasured hardware defaults.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default=DEFAULT_INPUT,
                        help="registered workload")
    parser.add_argument("--variant", choices=["default"], default="default",
                        help="CUDA implementation")
    for name, default, help_text in [
        ("h2d-gbps", 12., "pageable upload GB/s"),
        ("d2h-gbps", 12., "pageable download GB/s"),
        ("device-gbps", 500., "effective kernel memory GB/s"),
        ("fp-gflops", 10000., "basic floating-point GFLOP/s"),
        ("sqrt-gops", 200., "billion completed square roots/s"),
        ("index-glanes", 1000., "billion indexed lanes/s"),
        ("host-gbps", 16., "single-thread effective data bandwidth in GB/s"),
        ("compare-gops", 0.5, "billion serial scan comparisons/s"),
        ("min-reload-fraction", 0., "fraction of minimum operand loads charged as scan traffic"),
        ("swap-ns", 40., "residual host latency in ns per selected neighbor"),
        ("setup-us", 0.2, "input-size check and grid calculation in us"),
        ("host-malloc-us", 2., "host distance allocation in us"),
        ("cuda-malloc-us", 10., "device allocation in us per call"),
        ("copy-us", 3., "fixed copy cost in us per call"),
        ("launch-us", 5., "one kernel launch overhead in us"),
        ("sync-us", 3., "residual cudaDeviceSynchronize overhead in us"),
        ("free-device-bytes", 8 * 1024**3, "free device bytes at entry"),
        ("max-threads-per-block", 1024, "device limit in threads/block"),
        ("max-grid-x", 2147483647, "device x dimension limit in blocks"),
    ]:
        parser.add_argument("--" + name, type=type(default), default=default, help=help_text)
    hw = parser.parse_args()
    for name, value in vars(hw).items():
        if isinstance(value, str):
            continue
        zero_ok = name.endswith(("_us", "_ns")) or name == "min_reload_fraction"
        if ((isinstance(value, float) and not math.isfinite(value))
                or value < 0 or (value == 0 and not zero_ok)):
            parser.error(f"invalid value for --{name.replace('_', '-')}")
    if hw.min_reload_fraction > 1:
        parser.error("--min-reload-fraction must be between 0 and 1")
    try:
        seconds = predict(INPUTS[hw.input], hw)
    except ValueError as error:
        parser.error(str(error))
    if not math.isfinite(seconds):
        parser.error("prediction exceeds floating-point range")
    print(json.dumps(dict(input=hw.input, variant=hw.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
