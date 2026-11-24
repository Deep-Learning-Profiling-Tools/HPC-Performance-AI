"""bfs: Rodinia breadth-first search (Harish & Narayanan, HiPC'07), one thread per node, frontier masks
(level1/bfs/cuda/bfs.cu; params: nodes = V; MAX_THREADS_PER_BLOCK 512 (:26), so ceil(V / 512) blocks of 512
threads, bfs.cu:85-94). No floating point.

The graph is read from the file before the window, and so are the host masks with the source node set
(bfs.cu:97-135: input provision). ROI bfs.cu:138-212 (BEGIN_SYNC .. END_SYNC):
  cudaMalloc + upload nodes (8 V B), edges (4 E B), mask, updating mask, visited (V B each) (:141-162)
  host: h_cost = -1 (V stores, :165-168); cudaMalloc + upload cost (4 V B, :171-173); cudaMalloc over (:177)
  do { upload stop = false (1 B, :193); Kernel; Kernel2; copy stop back (1 B, :202) } while (stop)
  cost copied back (4 V B, :211); END_SYNC (:212)
The loop runs L = (depth of the BFS tree from node 0) + 1 times: the last pass finds no new node (measured:
L = 8 at graph4096, 10 at graph65536). E is the edge-list length the file states (24576 / 393216; problem.py
data_stats `edges`). L is NOT computed before the run (owner decision 2026-11-10: a host BFS of the file costs
more than the GPU run), so both kernels are `dynamic` and the L-dependent ROI quantities are reported through
ROI_DYNAMIC. With L they would be: launches L per kernel, blocks L ceil(V / 512), memcpy_calls 2 L + 7,
copy_h2d_count L + 6, copy_h2d_B 15 V + 4 E + L, copy_d2h_count L + 1, copy_d2h_B 4 V + L.
Kernel (kernel.cu:21-38): every thread reads mask[tid]; frontier nodes clear it, read their node record
and their edges, and for every unvisited neighbour store cost and the updating mask (a data-dependent
gather). Kernel2 (kernel2.cu:21-33): every thread reads updating[tid]; the newly reached nodes set mask,
visited and over and clear updating.
"""

T = 512             # MAX_THREADS_PER_BLOCK, bfs.cu:26; grid at :85-94

DYN = ("the frontier loop (bfs.cu:189-205) runs until a pass reaches no new node: L = BFS depth from node 0 "
       "+ 1 passes, a property of the graph that is not computed before the run")


def v(p):
    return p["nodes"]


# device buffers (bfs.cu:141-177)
ARRAYS = {
    "edges": lambda p: 4 * p["edges"],
    "nodes": lambda p: 8 * v(p),             # Node {int starting; int no_of_edges}
    "mask": lambda p: v(p),
    "updating_mask": lambda p: v(p),
    "visited": lambda p: v(p),
    "cost": lambda p: 4 * v(p),
    "over": lambda p: 1,
}
ALLOCS = ["nodes", "edges", "mask", "updating_mask", "visited", "cost", "over"]

KERNELS = {
    "Kernel": {
        "where": "level1/bfs/cuda/kernel.cu:21-38, launched at bfs.cu:194",
        "dynamic": DYN,
        # blocks L ceil(V / 512); every thread tests its mask each pass, each reached node is a frontier node
        # once and scans its edges (kernel.cu:25-36): instructions = threads + frontier nodes + edges terms
        "ops": {},                  # integer only
        # reads: mask (all), and for the frontier nodes their records, edges, the neighbours' visited flags
        # and the node's cost: a data-dependent gather
    },
    "Kernel2": {
        "where": "level1/bfs/cuda/kernel2.cu:21-33, launched at bfs.cu:198",
        "dynamic": DYN,
        # every thread tests updating[tid]; each node is newly reached once (kernel2.cu:25-31)
        "ops": {},
    },
}

ROI = {
    "sync_calls": lambda p: 1,      # the END_SYNC marker (:212); every copy is a synchronous cudaMemcpy
    "free_calls": lambda p: 0,      # cudaFree at :230-235, after the window
}

# one stop-flag upload (:193) and copy-back (:202) per pass: 2 L + 7 copies, L + 6 up (15 V + 4 E + L bytes),
# L + 1 down (4 V + L bytes)
ROI_DYNAMIC = {q: "per frontier pass; the passes (BFS depth + 1) are not computed before the run"
               for q in ("memcpy_calls", "copy_h2d_count", "copy_h2d_B", "copy_d2h_count", "copy_d2h_B")}
