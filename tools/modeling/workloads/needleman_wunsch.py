"""needleman_wunsch: Rodinia Needleman-Wunsch global alignment of two generated sequences, the
(N + 1) x (N + 1) DP matrix in 16 x 16 tiles swept along anti-diagonals of tiles
(level1/needleman_wunsch/cuda/needle.cu, needle_kernel.cu; params: max_rows = N (a multiple of 16),
penalty; BLOCK_SIZE 16, needle.h:1-9; the build defines TRACEBACK, CMakeLists.txt:26). No floating point.

The two random sequences are generated before the window (needle.cu:111-127: input provision). ROI
(Level 1 rule) needle.cu:129-247:
  host: the BLOSUM62 reference matrix, N^2 lookups (:132-136); the gap boundary, 2 N stores (:138-141)
  cudaMalloc referrence_cuda, matrix_cuda, (N + 1)^2 ints each (:145-146), both uploaded (:148-149)
  needle_cuda_shared_1 <<<i, 16>>> for i = 1 .. B (B = N / 16, :157-162), the top-left triangle of tiles
  needle_cuda_shared_2 <<<i, 16>>> for i = B-1 .. 1 (:165-170), the bottom-right triangle
  the DP matrix copied back (:173); host traceback from (N - 1, N - 1) to (0, 0): N - 1 .. 2 (N - 1)
  steps (data-dependent), each an fprintf to result.txt (:182-243); END_SYNC (:247)
cudaFree after the window (:248-249).

Kernels (needle_kernel.cu:26-104 and :107-188; one block = one 16 x 16 tile, 16 threads = half a warp):
loads the 16 x 16 reference tile (16 rows of 16 ints, :52-53 / :131-132), the north-west corner (tx == 0,
:48-49 / :136-137), the left column (one int of 16 rows, :57 / :140) and the top row (16 ints, :61 /
:144); 31 anti-diagonal steps in shared memory; stores the 16 x 16 tile (:101-102 / :185-186). With
cols = N + 1 and N a multiple of 8, the 16-int row segment of tile row ty starts at element
cols (16 by + 1 + ty) + 16 bx + 1 = ty + 2 (mod 8): 2 sectors for ty = 6, 14, else 3 (46 per tile for the
reference rows and again for the stores); the top row starts at 1 (mod 8): 3 sectors; the corner 1, the
left column 16: 112 sectors per block whatever the tile.

Footprint (flushed DRAM reads, whole 128-byte lines; N a multiple of 32, so cols = 1 (mod 32)): the
tiles of one launch lie on the anti-diagonal bx + by = d (d = i - 1 for shared_1, 2 B - i - 1 for
shared_2). Tile row ty of the reference starts at offset 16 d + 2 + ty (mod 32) inside its line: for even
d only ty = 15 crosses a line (17 lines), for odd d ty = 0 .. 13 do (30 lines). The top row (17 ints from
offset 16 d mod 32) takes 1 / 2 lines, the left column 16; the left column's last row and the next tile's
top row share a line (one per neighbouring pair).
"""

BS = 16
LINE = 128


def N(p):
    return p["max_rows"]


def cols(p):
    return N(p) + 1


def bw(p):
    return N(p) // BS                     # block_width, needle.cu:153


def _diag_lines(m, d):
    """128-byte lines a launch of m tiles on anti-diagonal d reads (module docstring)."""
    per = (17 + 1 + 16) if d % 2 == 0 else (30 + 2 + 16)
    return m * per - (m - 1)


def read_lines_1(p):
    assert N(p) % 32 == 0, "line offsets derived for cols = 1 (mod 32)"
    return sum(_diag_lines(i, i - 1) for i in range(1, bw(p) + 1))


def read_lines_2(p):
    assert N(p) % 32 == 0, "line offsets derived for cols = 1 (mod 32)"
    return sum(_diag_lines(i, 2 * bw(p) - i - 1) for i in range(1, bw(p)))


SECTORS_PER_BLOCK = 1 + 46 + 16 + 3 + 46      # corner, reference rows, left column, top row, tile stores

MAT = lambda p: 4 * cols(p) ** 2                                   # noqa: E731
ARRAYS = {"reference": MAT, "matrix": MAT}                        # needle.cu:145-146
ALLOCS = ["reference", "matrix"]

KERNELS = {
    "needle_cuda_shared_1": {
        "where": "level1/needleman_wunsch/cuda/needle_kernel.cu:26-104, launched at needle.cu:160",
        "launches": bw,
        "blocks": lambda p: bw(p) * (bw(p) + 1) // 2,
        "ops": {},                         # integer max / add
        "global_B": lambda p: 32 * SECTORS_PER_BLOCK * bw(p) * (bw(p) + 1) // 2,
        "read_B": lambda p: LINE * read_lines_1(p),
    },
    "needle_cuda_shared_2": {
        "where": "level1/needleman_wunsch/cuda/needle_kernel.cu:107-188, launched at needle.cu:168",
        "launches": lambda p: bw(p) - 1,
        "blocks": lambda p: bw(p) * (bw(p) - 1) // 2,
        "ops": {},
        "global_B": lambda p: 32 * SECTORS_PER_BLOCK * bw(p) * (bw(p) - 1) // 2,
        "read_B": lambda p: LINE * read_lines_2(p),
    },
}

ROI = {"sync_calls": lambda p: 1,      # the END_SYNC marker (:247)
       "memcpy_calls": lambda p: 3,
       "copy_h2d_count": lambda p: 2, "copy_h2d_B": lambda p: 2 * MAT(p),   # :148-149
       "copy_d2h_count": lambda p: 1, "copy_d2h_B": MAT,                     # :173
       "copy_d2h_first_touch": lambda p: [MAT(p)],   # output_itemsets malloc'd (needle.cu:105), never written
       "free_calls": lambda p: 0}      # cudaFree :248-249, after the window

# host work inside the window outside the CUDA calls (nsys: 33 % of the ROI)
HOST = {"reference_cells": lambda p: N(p) ** 2, "sequence_length": N}
HOST_WHERE = {
    "reference_cells": "needle.cu:132-136: N x N BLOSUM62 lookups blosum62[seq1[i]][seq2[j]] into the host "
                       "reference matrix (98 % of the host time at every N)",
    "sequence_length": "needle.cu:182-243: the traceback, between N - 1 and 2 (N - 1) steps (the path follows "
                       "the data), each three DP reads and an fprintf to result.txt; :138-141 the 2 N gap "
                       "stores; the loop overhead of the 2 B - 1 = N / 8 - 1 launches (:157-170)",
}
