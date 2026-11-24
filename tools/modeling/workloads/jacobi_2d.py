"""jacobi_2d: POLYBENCH_JACOBI_2D from the RAJA Performance Suite, Base_CUDA variant
(level1/jacobi_2d/cuda/main.cu; params: size = N, reps; doubles, N x N row-major arrays A and B).

ROI (Level 1 rule, main.cu:60-78): cudaMalloc A, B (:62-63), both uploaded (:64-65), per repetition
poly_jacobi_2D_1 (B from A) and poly_jacobi_2D_2 (A from B), each on a ceil((N-2)/32) x ceil((N-2)/8)
grid of (32, 8) threads (:21-22, :67-73), cudaDeviceSynchronize (:75), A and B copied back (:76-77),
END_SYNC (:78).

Footprint: a launch reads every element of its input array except the four corners (rows 0 and N-1 from
column 1 on, columns 0 and N-1 of the interior rows): all of it at sector granularity; it writes the
interior of the other array.

Each thread with 1 <= i, j < N-1 (:27-29) evaluates out[j + iN] = 0.2 * (in[j + iN] + in[j-1 + iN] +
in[j+1 + iN] + in[j + (i+1)N] + in[j + (i-1)N]) (:13-17): 4 adds and 1 mul (SASS: 5 LDG, 4 DADD, DMUL,
1 STG), over (N-2)^2 interior points per launch.
"""
from collections import Counter

from workloads import ceil_div, contiguous_sectors


def reps(p):
    return p["reps"]


def interior(p):
    return (p["size"] - 2) ** 2


def grid(p):
    return ceil_div(p["size"] - 2, 32) * ceil_div(p["size"] - 2, 8)


def sectors_per_launch(p):
    """A warp is 32 consecutive j = 1 + 32 bx + lane of one row i; lanes with j >= N-1 inactive, warps
    with i >= N-1 do nothing. Accesses (row shift, column shift): the five loads (0,0) (0,-1) (0,+1)
    (+1,0) (-1,0) and the store (0,0), each an 8-byte run starting at element (i + di) N + j0 + dj of a
    32-byte aligned (cudaMalloc) array. The count of a row depends only on (i N) mod 4."""
    n = p["size"]
    acc = ((0, 0), (0, -1), (0, 1), (1, 0), (-1, 0), (0, 0))
    def row(i):
        tot = 0
        for bx in range(ceil_div(n - 2, 32)):
            j0 = 1 + 32 * bx
            ln = min(j0 + 32, n - 1) - j0
            for di, dj in acc:
                tot += contiguous_sectors(ln, 8, 8 * (((i + di) * n + j0 + dj) % 4))
        return tot
    classes = Counter((i * n) % 4 for i in range(1, n - 1))
    rep = {c: next(i for i in range(1, n - 1) if (i * n) % 4 == c) for c in classes}
    return sum(cnt * row(rep[c]) for c, cnt in classes.items())


def kernel(launch_line, src, dst):
    return {
        "where": f"level1/jacobi_2d/cuda/main.cu:13-42, launched at :{launch_line}",
        "launches": reps,
        "blocks": lambda p: reps(p) * grid(p),
        "ops": {"add64": lambda p: reps(p) * 4 * interior(p), "mul64": lambda p: reps(p) * interior(p)},
        "global_B": lambda p: reps(p) * 32 * sectors_per_launch(p),
        "reads": [src],
        "writes": {dst: lambda p: 8 * interior(p)},
    }


KERNELS = {"poly_jacobi_2D_1": kernel(71, "A", "B"), "poly_jacobi_2D_2": kernel(72, "B", "A")}

# device buffers (bytes), main.cu:50-51, :61-63
ARRAYS = {"A": lambda p: 8 * p["size"] ** 2, "B": lambda p: 8 * p["size"] ** 2}
ALLOCS = ["A", "B"]                    # both cudaMalloc'd inside the ROI (:62-63)

ROI = {"sync_calls": lambda p: 2,      # :75 cudaDeviceSynchronize + END_SYNC's (:78; BEGIN_SYNC syncs before the window)
       "memcpy_calls": lambda p: 4,    # :64-65 uploads, :76-77 copy-back
       "copy_h2d_count": lambda p: 2, "copy_h2d_B": lambda p: 2 * 8 * p["size"] ** 2,
       "copy_d2h_count": lambda p: 2, "copy_d2h_B": lambda p: 2 * 8 * p["size"] ** 2,
       "free_calls": lambda p: 0}      # cudaFree at :81, after the window
