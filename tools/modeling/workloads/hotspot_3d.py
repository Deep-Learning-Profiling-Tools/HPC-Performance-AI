"""hotspot_3d: Rodinia HotSpot3D, transient 3-D chip temperature by an explicit 7-point stencil, one thread
per (x, y) column marching over the z layers (level1/hotspot_3d/cuda/opt1.cu, 3D.cu; params: grid =
nx = ny (both argv[1], 3D.cu:179-180), layers = nz, iterations = numiter).

The power and temperature grids are read from the files before the window (3D.cu:207-210: input
provision). ROI (Level 1 rule) opt1.cu:64-102 inside hotspot_opt1: the coefficients on the host (:65-71),
cudaMalloc p, tIn, tOut (:75-77), upload the temperature and the power (:78-79), cudaFuncSetCacheConfig
(:81), numiter launches of hotspotOpt1 on (nx / 64, ny / 4) blocks of 64 x 4 threads with the tIn / tOut
pointers swapped after each (:83-93), cudaDeviceSynchronize (:94), the final iterate copied back (:101),
END_SYNC (:102); cudaFree after the window (:103-105).

hotspotOpt1 (opt1.cu:7-55): thread (i, j) computes c = i + nx j in every layer: 9 products summed per
point (:30-31, :42-43, :52-53; SASS: 1 FMUL + 8 FFMA). Global accesses per layer: the first layer loads
tIn[c] and tIn[c + xy] (temp1 = temp2 = tIn[c], :28-29), the middle layers tIn[c + xy] (:41), the last
none of the centre column; every layer loads tIn[W], tIn[E], tIn[S], tIn[N], p[c] and stores tOut[c]
(:30, :42, :52). A warp is 32 consecutive i of one row j; rows start sector-aligned (4 nx a multiple of
32), so the centre, N, S and p accesses touch 4 sectors per warp and W / E (shifted by one float,
clamped at i = 0 / nx - 1) 5 sectors, 4 for the warp at the clamped edge.
"""
from workloads import ceil_div

BX, BY = 64, 4          # block_dim, opt1.cu:83


def nx(p):
    return p["grid"]


def nz(p):
    return p["layers"]


def it(p):
    return p["iterations"]


def points(p):
    return nx(p) * nx(p) * nz(p)


def _row_sectors(n):
    """(centre-row sectors, W sectors, E sectors) of one grid row of n floats, summed over its warps."""
    plain = w = e = 0
    for i0 in range(0, n, 32):
        lanes = range(i0, min(i0 + 32, n))
        plain += len({4 * i // 32 for i in lanes})
        w += len({4 * (i - 1 if i > 0 else i) // 32 for i in lanes})
        e += len({4 * (i + 1 if i < n - 1 else i) // 32 for i in lanes})
    return plain, w, e


def global_bytes(p):
    n, z = nx(p), nz(p)
    assert n % BX == 0 and n % BY == 0 and z >= 2, "the grid covers nx x ny only for nx % 64 == ny % 4 == 0"
    plain, w, e = _row_sectors(n)
    # per row: first layer 6 plain accesses (c, c + xy, N, S, p, store), middle 5, last 4; W and E every layer
    per_row = plain * (6 + 5 * (z - 2) + 4) + (w + e) * z
    return 32 * it(p) * n * per_row


FIELD = lambda p: 4 * points(p)                                    # noqa: E731
ARRAYS = {"p": FIELD, "t0": FIELD, "t1": FIELD}                   # opt1.cu:75-77 (t0 = tIn_d, t1 = tOut_d)
ALLOCS = ["p", "t0", "t1"]

KERNELS = {
    "hotspotOpt1": {
        "where": "level1/hotspot_3d/cuda/opt1.cu:7-55, launched at :88",
        "launches": it,
        "blocks": lambda p: it(p) * ceil_div(nx(p), BX) * ceil_div(nx(p), BY),
        "units": lambda p: it(p) * points(p),               # point updates: every thread walks all nz layers
        "ops": {"mul32": lambda p: it(p) * points(p), "fma32": lambda p: it(p) * 8 * points(p)},
        "global_B": global_bytes,
        # every launch reads its input field and the power whole, writes its output field
        "read_B": lambda p: it(p) * 2 * FIELD(p),
        "write_B": lambda p: it(p) * FIELD(p),
    },
}

ROI = {"sync_calls": lambda p: 2,      # cudaDeviceSynchronize (:94), the END_SYNC marker (:102)
       "memcpy_calls": lambda p: 3,
       "copy_h2d_count": lambda p: 2, "copy_h2d_B": lambda p: 2 * FIELD(p),   # :78-79
       "copy_d2h_count": lambda p: 1, "copy_d2h_B": FIELD,                     # :101
       "copy_d2h_first_touch": lambda p: [FIELD(p)],   # tempOut calloc'd (3D.cu:204): lazily zero-filled pages
       "free_calls": lambda p: 0}      # cudaFree :103-105, after the window
