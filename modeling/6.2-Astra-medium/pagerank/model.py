#!/usr/bin/env python3
"""Estimate elapsed seconds for the PageRank CUDA ROI (one GPU).

Source paths are relative to level1/pagerank. CMakeLists.txt builds pagerank_cuda
from cuda/main.cc, common/pr_benchmark.cc and cuda/impl/default.cu. The driver
times impl_run between HPCPERF_ROI_BEGIN_SYNC and HPCPERF_ROI_END_SYNC.
PrBenchmark::Initialize (file read or graph generation and output poisoning)
and cudaFree(0) precede the ROI. CheckDeviceErrors, impl_release, capture,
verification and cleanup follow it.

inputs.yaml gives n (nodes), m (iterations), seed and device footprint F (bytes).
InitializeDevice allocates uint32 row[n+1], col[e], float value[e], x[n], y[n].
Thus e (directed links) = (F - 12*n - 4)/8 exactly. For the file probe, replay
data/gen_input.py: Random(20260831), for each of 16384 sources draw randint(8,24)
then randrange(n) until that many distinct destinations are seen. Summing the
degrees gives 262016. The nominal mean out-degree is 16 on all four inputs.
Incoming CSR rows have variable length and the same matrix is reused each step.

Rates are illustrative effective sustained rates, in decimal GB/s and GFLOP/s.
Calibrate copy rates on pageable buffers (including staging), fill rate on fresh
host pages, CUDA API latencies on a warmed context, and kernel rates on comparable
irregular row lengths and launch sizes. Effective GPU rates absorb warp divergence,
strided CSR accesses, dependent gather latency, loop/index work and occupancy.
The cache model uses an effective capacity threshold. Small resident graphs can
be cache-bandwidth or submission limited. For streaming graphs the bottleneck
depends on off-chip bytes per edge and DRAM bandwidth. Compute dominates only
when the FP time exceeds both memory times. Fixed setup weighs more at m=5.
"""

import argparse
import json
import math
from typing import NamedTuple


class Graph(NamedTuple):
    nodes: int
    iterations: int
    seed: int
    footprint: int  # bytes across five device allocations

    @property
    def edges(self):
        return (self.footprint - 12 * self.nodes - 4) // 8


INPUTS = {
    "nodes65536": Graph(65536, 500, 20326367, 9163092),
    "nodes524288": Graph(524288, 500, 20785119, 73420316),
    "nodes1572864": Graph(1572864, 500, 21833695, 220143580),
    "nodes16384-m5": Graph(16384, 5, 20260831, 12 * 16384 + 4 + 8 * 262016),
}


def setup_seconds(g, h):
    """InitializeDevice and Run through free(temp_mtx), in source order.

    Treat the ordinary default-stream copies as serialized stages. Neglect
    possible short host overlap with the tail of a staged pageable upload.
    The host allocates, writes n floats (assume loop-invariant 1.0/n), then
    frees its temporary after upload. Fill bandwidth includes first touch.
    """
    csr_bytes = 4 * (g.nodes + 1) + 8 * g.edges
    vector_bytes = 4 * g.nodes
    fixed_us = 5 * h.malloc_us + 4 * h.copy_us + h.host_alloc_free_us
    return (fixed_us * 1e-6 + vector_bytes / (1e9 * h.host_fill_gbs)
            + (csr_bytes + vector_bytes) / (1e9 * h.h2d_gbs))


def kernel_seconds(g, h, first):
    """One pr_cuda launch: n/64 blocks x 64 threads, one complete row/thread.

    Each edge costs one mul and add (2 FLOPs for an FMA), one column, one
    value and one indirectly indexed rank load. Each row reads two offsets
    and stores one result. Estimate on-chip time using logical request bytes.
    For off-chip traffic assume adjacent offsets share cache, CSR streams
    transfer their unique bytes, and streaming stores write one word/node.
    A fitting graph pays one cold sweep then stays resident (deferred dirty
    evictions ignored). Otherwise CSR streams every iteration. For the input
    rank vector assume one compulsory sweep if it fits, otherwise use the
    configurable average DRAM bytes/gather, e.g. 32 for one sector per miss.
    This is a locality scenario: actual residency depends on eviction by CSR,
    reuse within sectors, and the initial upload's cache state.
    """
    n, e = g.nodes, g.edges
    requested = 12 * n + 12 * e
    capacity = h.cache_mib * 2**20
    dram = 0
    if first or g.footprint > capacity:
        rank_reads = 4 * n if 4 * n <= capacity else e * h.gather_bytes
        dram = 4 * (n + 1) + 8 * e + rank_reads + 4 * n
    return h.dispatch_us * 1e-6 + max(
        2 * e / (1e9 * h.fp32_gflops),
        requested / (1e9 * h.cache_gbs),
        dram / (1e9 * h.dram_gbs),
    )


def predict_seconds(g, h):
    """Single-stream ping-pong: device steps serialize, host can queue ahead.

    Launch i becomes ready at i*submit (1-based). Start it when both the host
    submission and the previous kernel finish. Submission includes host loop
    control, parity and argument setup. Final blocking memcpy reads x for even
    m or y for odd m and drains the queue, so add only the actual download
    after the last completion. No per-step synchronization.
    """
    finished = 0.0
    for step in range(1, g.iterations + 1):
        ready = step * h.submit_us * 1e-6
        finished = max(ready, finished) + kernel_seconds(g, h, step == 1)
    download = h.copy_us * 1e-6 + 4 * g.nodes / (1e9 * h.d2h_gbs)
    return setup_seconds(g, h) + finished + download


def main():
    parser = argparse.ArgumentParser(
        description="CUDA PageRank ROI estimate. Hardware defaults are illustrative, unmeasured.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", choices=INPUTS, default="nodes65536")
    parser.add_argument("--variant", choices=["default"], default="default")
    parameters = [
        ("fp32-gflops", 10000, "effective FP32 GFLOP/s"),
        ("dram-gbs", 900, "effective DRAM GB/s for CSR streaming"),
        ("cache-gbs", 2500, "effective on-chip logical request GB/s"),
        ("cache-mib", 32, "usable device cache capacity in MiB"),
        ("gather-bytes", 24, "mean DRAM bytes per nonresident-vector gather"),
        ("h2d-gbs", 20, "host-to-device payload GB/s"),
        ("d2h-gbs", 20, "device-to-host payload GB/s"),
        ("host-fill-gbs", 12, "host initial-vector fill GB/s"),
        ("host-alloc-free-us", 4, "host malloc and free combined, microseconds"),
        ("malloc-us", 12, "microseconds per cudaMalloc"),
        ("copy-us", 4, "fixed microseconds per cudaMemcpy"),
        ("submit-us", 4, "host microseconds per kernel submission"),
        ("dispatch-us", 2, "device microseconds per grid beyond kernel work"),
    ]
    for name, default, help_text in parameters:
        parser.add_argument("--" + name, type=float, default=default, help=help_text)
    h = parser.parse_args()
    for name, _, _ in parameters:
        value = getattr(h, name.replace("-", "_"))
        if not math.isfinite(value) or value < 0 or (name.endswith(("gbs", "gflops")) and value == 0):
            parser.error("invalid value for --" + name)
    seconds = predict_seconds(INPUTS[h.input], h)
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error("hardware parameters exceed numeric range")
    print(json.dumps(dict(input=h.input, variant=h.variant, predicted_seconds=seconds)))


if __name__ == "__main__":
    main()
