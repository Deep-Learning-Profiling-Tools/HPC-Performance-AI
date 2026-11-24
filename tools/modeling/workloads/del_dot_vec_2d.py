"""del_dot_vec_2d: DEL_DOT_VEC_2D from the RAJA Performance Suite, Base_CUDA variant
(level1/del_dot_vec_2d/cuda/main.cu; params: size = target zones, reps; doubles, 8-byte Index_type).

Mesh (main.cu:23-45, :166-171): rzmax = (Index_type)(sqrt(size) + 1 + sqrt(2) - 1), n = rzmax - 1 real
zones per dimension, iend = n^2 zones, row pitch jp = rzmax + 3 (NPNL 2 + NPNR 1 ghost nodes), arrays of
nnalls = jp^2 nodes; the real-zone list (:65-78) maps zone il = c + n j to node i = 2 + c + (2 + j) jp.
ROI (Level 1 rule, main.cu:176-206): cudaMalloc x, y, xdot, ydot, div, real_zones (:178-180), six uploads
(:181-186), reps launches of deldotvec2d on ceil(iend / 256) blocks of 256 (:195-201),
cudaDeviceSynchronize (:204), div copied back (:205), END_SYNC (:206).

Each thread ii < iend (:127) reads real_zones[ii], then the 16 node values x1..x4, y1..y4, fx1..fx4,
fy1..fy4 at i (NDSET2D :17-21: v4 = v, v1 = v + 1, v2 = v + 1 + jp, v3 = v + jp of the four arrays
x, y, xdot, ydot, :190-194), and stores div[i] (:84-107); the SASS loads each pointer once (17 LDG, 1 STG).
FLOPs: two fp64 divisions (rarea = 1.0 / (...), affine = (...) / (...)): reciprocal + refinement
sequences with no div64 constant in COMPILER, so "compiled" per zone.
"""
import math

from workloads import ceil_div, contiguous_sectors

T = 256


def mesh(p):
    """(n, jp) of main.cu:166 and the ADomain constructor."""
    rzmax = int(math.sqrt(float(p["size"])) + 1 + math.sqrt(2.0) - 1)
    return rzmax - 1, rzmax + 3


def iend(p):
    return mesh(p)[0] ** 2


def reps(p):
    return p["reps"]


def stream_sectors(cnt, elem=8):
    full, tail = divmod(cnt, 32)
    return full * contiguous_sectors(32, elem) + (contiguous_sectors(tail, elem) if tail else 0)


def zone_sectors(n, rows, row_base, offsets):
    """Sectors of the node accesses of one launch. Warps are 32 consecutive zones il; a zone row (n zones
    of consecutive nodes) splits into runs at warp boundaries; a run of L zones starting at node i is,
    for an access at element offset o of a 32-byte aligned array, contiguous_sectors(L, 8, 8 ((o + i) mod
    4)). Consecutive rows are >= 5 nodes apart, so two runs of one warp never share a sector. A row's
    count depends only on (its first zone mod 32, its first node mod 4): cached on that."""
    cache, tot = {}, 0
    for r in range(rows):
        key = ((r * n) % 32, row_base(r) % 4)
        if key not in cache:
            s, b = key
            c, pos, acc = 0, s, 0
            while c < n:
                ln = min(32 - pos, n - c)
                acc += sum(contiguous_sectors(ln, 8, 8 * ((o + b + c) % 4)) for o in offsets)
                c, pos = c + ln, 0
            cache[key] = acc
        tot += cache[key]
    return tot


def sectors_per_launch(p):
    n, jp = mesh(p)
    offs = [0, 1, jp, jp + 1] * 4 + [0]          # x, y, xdot, ydot at v4 v1 v3 v2; the div store
    return stream_sectors(n * n) + zone_sectors(n, n, lambda j: 2 + (2 + j) * jp, offs)


def nodes(p):
    """nnalls = jp^2: the length of x, y, xdot, ydot and div (main.cu:30-36, :168)."""
    return mesh(p)[1] ** 2


def node_rows_B(p, rows, cols):
    """Sector bytes of `rows` node rows j = 2 .. 1 + rows, each the `cols` nodes from column 2 on, of a
    32-byte aligned (cudaMalloc) array: runs of `cols` consecutive doubles starting at element 2 + j jp.
    Consecutive runs are jp - cols >= 3 nodes (24 B) apart, so no two runs share a sector."""
    n, jp = mesh(p)
    return 32 * sum(contiguous_sectors(cols, 8, 8 * ((2 + j * jp) % 4)) for j in range(2, 2 + rows))


# device buffers (bytes), main.cu:168-171, :177-180
ARRAYS = {"x": lambda p: 8 * nodes(p), "y": lambda p: 8 * nodes(p), "xdot": lambda p: 8 * nodes(p),
          "ydot": lambda p: 8 * nodes(p), "div": lambda p: 8 * nodes(p),
          "real_zones": lambda p: 8 * iend(p)}
ALLOCS = ["x", "y", "xdot", "ydot", "div", "real_zones"]   # all cudaMalloc'd inside the ROI (:178-180)


def stencil_B(p):
    """x, y, xdot, ydot are read at i, i + 1, i + jp, i + jp + 1 of every zone node i (:17-21): node rows
    2 .. n + 2, columns 2 .. n + 2 ((n + 1)^2 of the jp^2 nodes); real_zones streamed once."""
    n, _ = mesh(p)
    return node_rows_B(p, n + 1, n + 1)


KERNELS = {
    "deldotvec2d": {
        "where": "level1/del_dot_vec_2d/cuda/main.cu:111-131, launched at :197",
        "launches": reps,
        "blocks": lambda p: reps(p) * ceil_div(iend(p), T),
        "units": lambda p: reps(p) * iend(p),
        "ops": "compiled",
        "global_B": lambda p: reps(p) * 32 * sectors_per_launch(p),
        "reads": {"real_zones": "all", "x": stencil_B, "y": stencil_B, "xdot": stencil_B, "ydot": stencil_B},
        "writes": {"div": lambda p: node_rows_B(p, mesh(p)[0], mesh(p)[0])},   # the zone nodes only
    },
}

ROI = {"sync_calls": lambda p: 2,      # :204 cudaDeviceSynchronize + END_SYNC's (:206; BEGIN_SYNC syncs before the window)
       "memcpy_calls": lambda p: 7,    # :181-186 uploads, :205 copy-back
       "copy_h2d_count": lambda p: 6, "copy_h2d_B": lambda p: 5 * 8 * nodes(p) + 8 * iend(p),
       "copy_d2h_count": lambda p: 1, "copy_d2h_B": lambda p: 8 * nodes(p),
       "free_calls": lambda p: 0}      # cudaFree at :208-209, after the window
