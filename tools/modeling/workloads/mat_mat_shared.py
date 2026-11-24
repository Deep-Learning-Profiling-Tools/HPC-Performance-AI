"""mat_mat_shared: MAT_MAT_SHARED from the RAJA Performance Suite, Base_CUDA variant: shared-memory tiled
C = A B on doubles, 16 x 16 tiles (level1/mat_mat_shared/cuda/main.cu, TL_SZ = 16 at :14; params:
size = N, reps).

ROI (Level 1 rule, main.cu:107-127): cudaMalloc A, B, C (:109-111), three uploads (:112-114), reps launches
of mat_mat_shared on nb x nb blocks of 16 x 16 threads, nb = ceil(N / 16) (:117-122),
cudaDeviceSynchronize (:125), C copied back (:126), END_SYNC (:127). Each block loops over
k = 0 .. nb - 1 (:63): every thread loads one A and one B element into shared memory (zero when outside the
matrix, :30-40), then 16 Cs += As * Bs (:42-44, 16 DFMA in the SASS), and finally stores its C element
when inside the matrix (:46-50). Padding threads of the edge blocks do the fmas on zeros too.
"""
from workloads import ceil_div, contiguous_sectors

T = 16


def nb(p):
    return ceil_div(p["size"], T)


def row_tile_sectors(p):
    """S = sum over the N matrix rows and the nb column tiles of the sectors of one half-warp access
    (16 lanes, consecutive doubles, the tile's valid columns only). A warp is two consecutive ty rows of a
    tile: two half-warps on rows 8 N bytes apart, never sharing a sector."""
    N = p["size"]
    rows_by_offset = [0, 0, 0, 0]
    for r in range(N):
        rows_by_offset[(r * N) % 4] += 1       # row start mod 32 bytes = 8 ((r N) mod 4); tiles add 128 t
    per_offset = [sum(contiguous_sectors(min(T, N - T * t), 8, 8 * o) for t in range(nb(p))) for o in range(4)]
    return sum(c * s for c, s in zip(rows_by_offset, per_offset))


def sectors_per_launch(p):
    """A tiles: every block column bx reloads row tile (by, k) -> nb S; B tiles: every block row reloads
    them -> nb S (B row r, column tile bx); C: each valid element stored once -> S."""
    return (2 * nb(p) + 1) * row_tile_sectors(p)


KERNELS = {
    "mat_mat_shared": {
        "where": "level1/mat_mat_shared/cuda/main.cu:53-70, launched at :121",
        "launches": lambda p: p["reps"],
        "blocks": lambda p: p["reps"] * nb(p) ** 2,
        # a block runs nb tile steps: the (block, k) tile step is the unit of work
        "units": lambda p: p["reps"] * nb(p) ** 3,
        "ops": {"fma64": lambda p: p["reps"] * nb(p) ** 3 * T * T * T},
        "global_B": lambda p: p["reps"] * 32 * sectors_per_launch(p),
        "reads": ["A", "B"],
        "writes": ["C"],
        "footprint_note": "every A row tile is loaded by the nb blocks of its block row and every B column "
                          "tile by the nb blocks of its block column (sectors_per_launch); a launch reads A "
                          "and B once from DRAM only while 16 N^2 bytes fit the L2: measured 1.0003 at N = "
                          "1000 (16 MB), 1.0030 at N = 2000 (64 MB), 106 at N = 4000 (256 MB > 126.5 MiB: "
                          "on average each tile comes from DRAM 106 times for the nb = 250 blocks that load "
                          "it)",
    },
}

# device buffers (bytes), main.cu:91-92, :108-111
ARRAYS = {"A": lambda p: 8 * p["size"] ** 2, "B": lambda p: 8 * p["size"] ** 2, "C": lambda p: 8 * p["size"] ** 2}
ALLOCS = ["A", "B", "C"]               # all cudaMalloc'd inside the ROI (:109-111)

ROI = {"sync_calls": lambda p: 2,      # :125 cudaDeviceSynchronize + END_SYNC's (:127; BEGIN_SYNC syncs before the window)
       "memcpy_calls": lambda p: 4,    # :112-114 uploads, :126 copy-back
       "copy_h2d_count": lambda p: 3, "copy_h2d_B": lambda p: 3 * 8 * p["size"] ** 2,
       "copy_d2h_count": lambda p: 1, "copy_d2h_B": lambda p: 8 * p["size"] ** 2,
       "free_calls": lambda p: 0}      # cudaFree at :129, after the window
