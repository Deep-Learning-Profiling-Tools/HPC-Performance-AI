"""fdtd_2d: POLYBENCH_FDTD_2D from the RAJA Performance Suite, Base_CUDA variant
(level1/fdtd_2d/cuda/main.cu; params: size = nx = ny (:72), reps; doubles, nx x ny row-major ex, ey, hz).

ROI (Level 1 rule, main.cu:87-117): cudaMalloc hz, ex, ey, fict (:89-92), their uploads (:93-96), then
per repetition (:103-110)
  poly_fdtd2d_1 <<<ceil(ny/256), 256>>>          ey[j] = fict[t]                         (:13-14, :31-37)
  poly_fdtd2d_2 <<<(ceil(ny/32), ceil(nx/8)), (32, 8)>>>  i in 1..nx-1, j in 0..ny-1:
                ey -= 0.5 (hz[i][j] - hz[i-1][j])                                            (:16-17, :39-46)
  poly_fdtd2d_3 (same grid)  i in 0..nx-1, j in 1..ny-1:  ex -= 0.5 (hz[i][j] - hz[i][j-1])   (:19-20, :48-55)
  poly_fdtd2d_4 (same grid)  i, j < n-1:  hz -= 0.7 (ex[i][j+1] - ex[i][j] + ey[i+1][j] - ey[i][j])
                                                                                            (:22-24, :57-64)
then cudaDeviceSynchronize (:113), hz, ex, ey copied back (:114-116), END_SYNC (:117). FP ops from the
SASS of the build: kernels 2 and 3 one DADD + one DFMA, kernel 4 three DADD + one DFMA, kernel 1 none.
"""
from collections import Counter

from workloads import ceil_div, contiguous_sectors


def reps(p):
    return p["reps"]


def n(p):
    return p["size"]


def grid234(p):
    return ceil_div(n(p), 32) * ceil_div(n(p), 8)


def stream_sectors(cnt, elem=8):
    full, tail = divmod(cnt, 32)
    return full * contiguous_sectors(32, elem) + (contiguous_sectors(tail, elem) if tail else 0)


def grid_sectors(ny, rows, j_lo, j_hi, acc):
    """Sectors of one launch of a (32, 8)-block kernel: a warp is j = 32 bx + lane of one row i, active
    for j_lo <= j < j_hi; rows outside `rows` do nothing. acc lists the accesses as (row shift, column
    shift), each an 8-byte run starting at element (i + di) ny + j + dj of a 32-byte aligned (cudaMalloc)
    array. A row's count depends only on (i ny) mod 4."""
    def row(i):
        tot = 0
        for bx in range(ceil_div(ny, 32)):
            a, b = max(j_lo, 32 * bx), min(j_hi, 32 * bx + 32)
            if a >= b:
                continue
            for di, dj in acc:
                tot += contiguous_sectors(b - a, 8, 8 * (((i + di) * ny + a + dj) % 4))
        return tot
    classes = Counter((i * ny) % 4 for i in rows)
    rep = {}
    for i in rows:
        rep.setdefault((i * ny) % 4, i)
        if len(rep) == len(classes):
            break
    return sum(cnt * row(rep[c]) for c, cnt in classes.items())


def rows_B(p, rows):
    """Bytes of `rows` full rows of an nx x ny doubles array (whole 32-byte sectors when 8 ny is a multiple
    of 32, as at every registered size)."""
    return 8 * rows * n(p)


# device buffers (bytes), main.cu:74-76, :88-92
ARRAYS = {"hz": lambda p: 8 * n(p) ** 2, "ex": lambda p: 8 * n(p) ** 2, "ey": lambda p: 8 * n(p) ** 2,
          "fict": lambda p: 8 * 40}            # m_tsteps = 40 (:68)
ALLOCS = ["hz", "ex", "ey", "fict"]            # all cudaMalloc'd inside the ROI (:89-92)


KERNELS = {
    "poly_fdtd2d_1": {
        "where": "level1/fdtd_2d/cuda/main.cu:31-37, launched at :105",
        "launches": reps,
        "blocks": lambda p: reps(p) * ceil_div(n(p), 256),
        "ops": {},
        # fict[t] is warp-uniform (1 sector per active warp); ey[0 .. ny-1] stored
        "global_B": lambda p: reps(p) * 32 * (ceil_div(n(p), 32) + stream_sectors(n(p))),
        "reads": {"fict": lambda p: 32},          # fict[t]: one sector
        "writes": {"ey": lambda p: 8 * n(p)},      # row 0
        "footprint_note": "one 32-byte sector of fict per launch; the rest of the flushed DRAM reads (2528 / "
                          "3040 / 2784 B per launch at size1000 / 2000 / 4000) is the launch's code and "
                          "constant refetch, which the checker allows as 2 x (16 B x SASS + constant bank 0) "
                          "= 2880 B per launch: size2000 is 160 B per launch above that estimate (the other "
                          "kernels of this binary read 2.8-5.1 KB per launch beyond their arrays at size1000 "
                          "/ 2000)",
    },
    "poly_fdtd2d_2": {
        "where": "level1/fdtd_2d/cuda/main.cu:39-46, launched at :106",
        "launches": reps,
        "blocks": lambda p: reps(p) * grid234(p),
        "ops": {"add64": lambda p: reps(p) * (n(p) - 1) * n(p), "fma64": lambda p: reps(p) * (n(p) - 1) * n(p)},
        # loads hz[i][j], hz[i-1][j], ey[i][j]; stores ey[i][j]
        "global_B": lambda p: reps(p) * 32 * grid_sectors(n(p), range(1, n(p)), 0, n(p),
                                                          ((0, 0), (-1, 0), (0, 0), (0, 0))),
        "reads": {"hz": "all", "ey": lambda p: rows_B(p, n(p) - 1)},     # hz rows 0 .. nx-1, ey rows 1 .. nx-1
        "writes": {"ey": lambda p: rows_B(p, n(p) - 1)},
    },
    "poly_fdtd2d_3": {
        "where": "level1/fdtd_2d/cuda/main.cu:48-55, launched at :107",
        "launches": reps,
        "blocks": lambda p: reps(p) * grid234(p),
        "ops": {"add64": lambda p: reps(p) * n(p) * (n(p) - 1), "fma64": lambda p: reps(p) * n(p) * (n(p) - 1)},
        # loads hz[i][j], hz[i][j-1], ex[i][j]; stores ex[i][j]
        "global_B": lambda p: reps(p) * 32 * grid_sectors(n(p), range(0, n(p)), 1, n(p),
                                                          ((0, 0), (0, -1), (0, 0), (0, 0))),
        # hz all; ex columns 1 .. ny-1 of every row: the skipped column 0 shares its sector with the
        # previous row's end, so the whole array
        "reads": ["hz", "ex"],
        "writes": ["ex"],
    },
    "poly_fdtd2d_4": {
        "where": "level1/fdtd_2d/cuda/main.cu:57-64, launched at :108",
        "launches": reps,
        "blocks": lambda p: reps(p) * grid234(p),
        "ops": {"add64": lambda p: reps(p) * 3 * (n(p) - 1) ** 2, "fma64": lambda p: reps(p) * (n(p) - 1) ** 2},
        # loads ex[i][j+1], ex[i][j], ey[i+1][j], ey[i][j], hz[i][j]; stores hz[i][j]
        "global_B": lambda p: reps(p) * 32 * grid_sectors(n(p), range(0, n(p) - 1), 0, n(p) - 1,
                                                          ((0, 1), (0, 0), (1, 0), (0, 0), (0, 0), (0, 0))),
        # ex rows 0 .. nx-2 (all columns), ey all rows (column ny-1 skipped: shares sectors), hz rows
        # 0 .. nx-2 (column ny-1 likewise)
        "reads": {"ex": lambda p: rows_B(p, n(p) - 1), "ey": "all", "hz": lambda p: rows_B(p, n(p) - 1)},
        "writes": {"hz": lambda p: rows_B(p, n(p) - 1)},
    },
}

ROI = {"sync_calls": lambda p: 2,      # :113 cudaDeviceSynchronize + END_SYNC's (:117; BEGIN_SYNC syncs before the window)
       "memcpy_calls": lambda p: 7,    # :93-96 uploads, :114-116 copy-back
       "copy_h2d_count": lambda p: 4, "copy_h2d_B": lambda p: 3 * 8 * n(p) ** 2 + 8 * 40,
       "copy_d2h_count": lambda p: 3, "copy_d2h_B": lambda p: 3 * 8 * n(p) ** 2,
       "free_calls": lambda p: 0}      # cudaFree at :121, after the window
