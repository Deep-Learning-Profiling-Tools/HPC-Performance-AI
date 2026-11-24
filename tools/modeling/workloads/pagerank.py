"""pagerank: Hetero-Mark PageRank, CSR sparse matrix-vector product per sweep, one thread per node
(level1/pagerank/cuda/pr_cuda_benchmark.cu, common/pr_benchmark.cc; params: nodes, max_iterations
(default 500, cuda/main.cc:20); data_stats: edges, the first number of the input file).

ROI (Level 1 rule): cudaFree(0) before (pr_cuda_benchmark.cu:47); BEGIN_SYNC in PrBenchmark::Initialize after the
graph file is loaded (pr_benchmark.cc:52); the host result new[]'d (:54); five cudaMalloc (pr_cuda_benchmark.cu:50-54:
row offsets, columns, values, the two rank vectors); Run() once (common/benchmark_runner.cc:56-58, repeat_time_ = 1;
pr_cuda_benchmark.cu:71-115): row offsets, columns and values uploaded (:74-79), the start vector 1 / nodes filled
in a malloc'd host buffer, uploaded and freed (:84-91), max_iterations launches of pr_cuda on nodes / 64 blocks of
64 threads (:81-82, :94-104; integer division: rows beyond 64 floor(nodes / 64) are never computed; every
registered size is a multiple of 64), no convergence test, the last vector copied back (:106-112), the logger's
stderr line (:114); END_SYNC (benchmark_runner.cc:59).
Each thread loops over its row: one fma per edge (:64-67). Even launches read mtx_1 and write mtx_2, odd launches
the reverse (:95-103).
"""


def it(p):
    return p["max_iterations"]


def n(p):
    return p["nodes"]


def E(p):
    return p["edges"]


ARRAYS = {"row_offsets": lambda p: 4 * (n(p) + 1), "columns": lambda p: 4 * E(p), "values": lambda p: 4 * E(p),
          "mtx_1": lambda p: 4 * n(p), "mtx_2": lambda p: 4 * n(p)}
ALLOCS = ["row_offsets", "columns", "values", "mtx_1", "mtx_2"]   # cudaMalloc'd inside the ROI (:50-54)


def sweep_read_B(p):
    """One launch reads all n + 1 row offsets (n a multiple of 64), every column index and value once, and the input
    vector (a gather by column: every node has in-edges in these graphs, so all of it)."""
    assert n(p) % 64 == 0, "rows beyond 64 floor(n / 64) are skipped: the footprint assumes none"
    return 4 * (n(p) + 1) + 8 * E(p) + 4 * n(p)


KERNELS = {
    "pr_cuda": {
        "where": "level1/pagerank/cuda/pr_cuda_benchmark.cu:57-69, launched at :96 / :100",
        "launches": it,
        "blocks": lambda p: it(p) * (n(p) // 64),
        "units": lambda p: it(p) * E(p),
        "ops": {"fma32": lambda p: it(p) * E(p)},
        # the column gather follows the generated graph: no sector formula
        # launches alternate the vector they read / write (mtx_1 <-> mtx_2), so the footprint is given as totals
        "read_B": lambda p: it(p) * sweep_read_B(p),
        "write_B": lambda p: it(p) * 4 * n(p),
    },
}

ROI = {
    "sync_calls": lambda p: 1,                                   # END_SYNC's cuCtxSynchronize (benchmark_runner.cc:59)
    "memcpy_calls": lambda p: 5,                                 # :74, :76, :78, :89 uploads; :107 / :110 copy-back
    "copy_h2d_count": lambda p: 4,
    "copy_h2d_B": lambda p: 4 * ((n(p) + 1) + 2 * E(p) + n(p)),
    "copy_d2h_count": lambda p: 1,
    "copy_d2h_B": lambda p: 4 * n(p),
    "copy_d2h_first_touch": lambda p: [4 * n(p)],   # page_rank_ new float[] (common/pr_benchmark.cc:54), never written
    "free_calls": lambda p: 0,                                   # cudaFree in Cleanup (:117-125), after the window
}
