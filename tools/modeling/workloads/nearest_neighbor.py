"""nearest_neighbor: Rodinia nearest neighbour, the k records closest to (lat, lng): one distance per record
on the GPU, the k smallest selected on the host (level1/nearest_neighbor/cuda/nn_cuda.cu; params:
db_files, k, lat, lng; DEFAULT_THREADS_PER_BLOCK 256, :27).

The record count N is a property of the data files (one 48-character line per record, loadData
:222-321): problem.py has no data_stats for nearest_neighbor, and the registry's `records` param is the
text "4 x cane4_*.db". records() below takes N from data_stats when it is ever provided and otherwise
from the line counts of the vendored upstream files (data/cane4_0..3.db: 10691 lines each; the only
record set vendored, inputs.yaml coverage BLOCKED).

The records are loaded from the files before the window (:102: input provision). ROI (Level 1 rule)
nn_cuda.cu:105-182: cudaGetDeviceProperties + cudaDeviceSynchronize (:120-121), cudaMemGetInfo +
cudaDeviceSynchronize (:126-127), host malloc of the distances (:158), cudaMalloc d_locations,
d_distances (:163-164), upload the locations (:169), euclid on ceil(N / 256) blocks of 256 threads (grid
(ceil(N / 256), 1): maxGridSize[0] is far larger, :135-139), cudaDeviceSynchronize (:175), the distances
copied back (:178), findLowest on the host (:181), END_SYNC (:182); cudaFree after the window (:217-218).

euclid (:66-75): thread r < N loads lat and lng of its 8-byte record (two 4-byte loads, 8 sectors each
per full warp) and stores sqrt((lat - .lat)^2 + (lng - .lng)^2) (4 sectors per full warp). FLOPs:
"compiled" (sqrt): SASS 2 FADD + FMUL + FFMA, and the sqrt fast path MUFU.RSQ + 2 FMUL + 2 FFMA (outside
[2^-100, 2^126) a called slow path): 11 FP32 FLOPs per record.
"""
from workloads import ceil_div, contiguous_sectors

T = 256
CANE4_RECORDS_PER_FILE = 10691          # wc -l level1/nearest_neighbor/data/cane4_{0..3}.db


def records(p):
    return int(p["records"]) if isinstance(p.get("records"), (int, float)) else \
        CANE4_RECORDS_PER_FILE * p["db_files"]


def k(p):
    return min(p["k"], records(p))      # resultsCount clipped at :103


def global_bytes(p):
    full, tail = divmod(records(p), 32)
    sec = full * (8 + 8 + 4)            # .lat and .lng (8-byte stride), the 4-byte distance
    if tail:                            # warp bases are 256-byte (records) / 128-byte (distances) aligned
        sec += 2 * contiguous_sectors(tail, 8) + contiguous_sectors(tail, 4)
    return 32 * sec


ARRAYS = {"locations": lambda p: 8 * records(p), "distances": lambda p: 4 * records(p)}   # :163-164
ALLOCS = ["locations", "distances"]

KERNELS = {
    "euclid": {
        "where": "level1/nearest_neighbor/cuda/nn_cuda.cu:66-75, launched at :174",
        "launches": lambda p: 1,
        "blocks": lambda p: ceil_div(records(p), T),
        "units": records,
        "ops": "compiled",
        "global_B": global_bytes,
        "reads": ["locations"],
        "writes": ["distances"],
    },
}

ROI = {"sync_calls": lambda p: 4,      # cudaDeviceSynchronize :121, :127, :175 and the END_SYNC marker (:182)
       "memcpy_calls": lambda p: 2,
       "copy_h2d_count": lambda p: 1, "copy_h2d_B": lambda p: 8 * records(p),   # :169
       "copy_d2h_count": lambda p: 1, "copy_d2h_B": lambda p: 4 * records(p),   # :178
       "copy_d2h_first_touch": lambda p: [4 * records(p)],   # distances malloc'd in the ROI (nn_cuda.cu:158), never written
       "free_calls": lambda p: 0}      # cudaFree :217-218, after the window

# host work inside the window outside the CUDA calls: findLowest (nsys: 236 of 262 us outside the calls)
HOST = {"comparisons": lambda p: k(p) * records(p) - k(p) * (k(p) - 1) // 2}
HOST_WHERE = {
    "comparisons": "nn_cuda.cu:323-355 findLowest, called at :181: k selection passes, pass i scanning the "
                   "N - i distances from i on (:332-335), then one swap of the 60-byte Record and of the "
                   "distance (:344-353)",
}
