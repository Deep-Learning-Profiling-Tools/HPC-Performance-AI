"""matvec_3d_stencil: MATVEC_3D_STENCIL from the RAJA Performance Suite, Base_CUDA variant
(level1/matvec_3d_stencil/cuda/main.cu; params: size = target zones, reps; doubles, 8-byte Index_type).

Mesh (main.cu:16-48, :164-169): rzmax = (Index_type)(cbrt(size) + 1 + cbrt(3) - 1), n = rzmax - 1 real
zones per dimension, iend = n^3, pitches jp = rzmax + 3 and kp = jp^2, arrays of len = lpz + 1 =
(rzmax + 1)(kp + jp + 1) + 1 nodes (:40-41, :166); the real-zone list (:51-68) maps zone
il = c + n j + n^2 k to node i = 2 + c + (2 + j) jp + (2 + k) kp.
ROI (Level 1 rule, :189-218): cudaMalloc + upload of b and x (:191-194), of the 14 allocated matrix arrays
(:195-198) and of real_zones (:201-202); reps launches of matvec_3d on ceil(iend / 256) blocks of 256
(:206-212), cudaDeviceSynchronize (:216), b copied back (:217), END_SYNC (:218).

Each thread ii < iend (:111) reads real_zones[ii] and evaluates b[i] = sum of 27 products m[i] * x[i]
(:84-95): in the SASS one DMUL and 26 DFMA (left-to-right sum contracted), 55 LDG, 1 STG. The 27 x
pointers are d_x shifted by a kp + b jp + c, a, b, c in {-1, 0, 1} (:126-137); 14 matrix arrays are
allocated (:76-78, :195-198), the other 13 are aliases shifted by the element offsets of :140-155.

Footprint (reads): real_zones once; per array the nodes the zone nodes reach through its offsets, counted
in 32-byte sectors (touched_B): x the (n + 2)^3 nodes around the zones, an allocated matrix array the zone
nodes and the zone nodes shifted by its alias offset (ccl and ccr = ccl + 1, ..., dcc and ucc = dcc + kp),
ccc the zone nodes only. A sector is reused at most about two zone planes later (two planes of the 16
arrays: ~16 MB at size16000000), well inside the L2, so each comes from DRAM once per launch.
"""
import math
from functools import lru_cache

from workloads import ceil_div, contiguous_sectors

T = 256


def mesh(p):
    """(n, jp, kp) of main.cu:164 and the ADomain constructor."""
    rzmax = int(math.cbrt(float(p["size"])) + 1 + math.cbrt(3.0) - 1)
    jp = rzmax + 3
    return rzmax - 1, jp, jp * jp


def iend(p):
    return mesh(p)[0] ** 3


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


def offsets(jp, kp):
    x = [a * kp + b * jp + c for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    allocated = [0] * 14                                                    # dbl .. ccc
    aliases = [1, jp - 1, jp, jp + 1,                                       # ccr cfl cfc cfr
               kp - jp - 1, kp - jp, kp - jp + 1, kp - 1, kp, kp + 1,       # ubl ubc ubr ucl ucc ucr
               kp + jp - 1, kp + jp, kp + jp + 1]                           # ufl ufc ufr
    return x + allocated + aliases + [0]                                    # and the b store


def sectors_per_launch(p):
    n, jp, kp = mesh(p)
    base = lambda r: 2 + (2 + r % n) * jp + (2 + r // n) * kp
    return stream_sectors(n ** 3) + zone_sectors(n, n * n, base, offsets(jp, kp))


def nodes(p):
    """len = lpz + 1 (:40-41, :166): the node count of b, x and every matrix array."""
    n, jp, kp = mesh(p)
    return (n + 2) * (kp + jp + 1) + 1


# the 14 allocated matrix arrays (MV3D_ALLOC, :76-78) with the offsets (a, b, c) = a kp + b jp + c at which
# the kernel reads them: the array itself at the zone node, and its alias of set_matrix_aliases (:140-155)
MATRIX = {"dbl": [(1, 1, 1)], "dbc": [(1, 1, 0)], "dbr": [(1, 1, -1)],          # ufr ufc ufl
          "dcl": [(1, 0, 1)], "dcc": [(1, 0, 0)], "dcr": [(1, 0, -1)],          # ucr ucc ucl
          "dfl": [(1, -1, 1)], "dfc": [(1, -1, 0)], "dfr": [(1, -1, -1)],       # ubr ubc ubl
          "cbl": [(0, 1, 1)], "cbc": [(0, 1, 0)], "cbr": [(0, 1, -1)],          # cfr cfc cfl
          "ccl": [(0, 0, 1)], "ccc": []}                                        # ccr; ccc has no alias


def touched_B(n, jp, kp, offs):
    """32-byte sectors (x 32 B) of the nodes i + a kp + b jp + c over the zone nodes i and the offsets
    (a, b, c) in offs, of a 32-byte aligned (cudaMalloc) array: per node row (k', j') the column interval
    the offsets reach, rows in address order, a sector shared by two consecutive rows counted once."""
    import numpy as np
    K = np.arange(1, n + 3)
    kk, jj = np.meshgrid(K, K, indexing="ij")
    lo = np.full(kk.shape, 1 << 40, dtype=np.int64)
    hi = np.full(kk.shape, -1, dtype=np.int64)
    for a, b, c in offs:
        m = (kk - 2 - a >= 0) & (kk - 2 - a < n) & (jj - 2 - b >= 0) & (jj - 2 - b < n)
        lo[m] = np.minimum(lo[m], 2 + c)
        hi[m] = np.maximum(hi[m], 2 + c + n)
    sel = hi >= 0
    base = (kk.astype(np.int64) * kp + jj.astype(np.int64) * jp)[sel]
    first, last = (base + lo[sel]) // 4, (base + hi[sel] - 1) // 4
    return 32 * (int((last - first + 1).sum()) - int((first[1:] == last[:-1]).sum()))


@lru_cache(maxsize=None)
def _touched(size):
    n, jp, kp = mesh({"size": size})
    out = {"x": touched_B(n, jp, kp, [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]),
           "b": touched_B(n, jp, kp, [(0, 0, 0)])}
    for arr, alias in MATRIX.items():
        out[arr] = touched_B(n, jp, kp, [(0, 0, 0)] + alias)
    return out


def touched(p):
    """{array: bytes a launch reads (writes, for b) at least once}, see touched_B."""
    return _touched(p["size"])


# device buffers (bytes), main.cu:166-169, :190-202
ARRAYS = dict({"b": lambda p: 8 * nodes(p), "x": lambda p: 8 * nodes(p), "real_zones": lambda p: 8 * iend(p)},
              **{a: (lambda p: 8 * nodes(p)) for a in MATRIX})
ALLOCS = ["b", "x"] + list(MATRIX) + ["real_zones"]     # all cudaMalloc'd inside the ROI (:191-201)


KERNELS = {
    "matvec_3d": {
        "where": "level1/matvec_3d_stencil/cuda/main.cu:103-115, launched at :208",
        "launches": reps,
        "blocks": lambda p: reps(p) * ceil_div(iend(p), T),
        "ops": {"mul64": lambda p: reps(p) * iend(p), "fma64": lambda p: reps(p) * 26 * iend(p)},
        "global_B": lambda p: reps(p) * 32 * sectors_per_launch(p),
        "reads": dict({"real_zones": "all", "x": lambda p: touched(p)["x"]},
                      **{a: (lambda p, a=a: touched(p)[a]) for a in MATRIX}),
        "writes": {"b": lambda p: touched(p)["b"]},
    },
}

ROI = {"sync_calls": lambda p: 2,      # :216 cudaDeviceSynchronize + END_SYNC's (:218; BEGIN_SYNC syncs before the window)
       "memcpy_calls": lambda p: 18,   # 17 uploads (:193-194, :195-198, :202), b copied back (:217)
       "copy_h2d_count": lambda p: 17, "copy_h2d_B": lambda p: 16 * 8 * nodes(p) + 8 * iend(p),
       "copy_d2h_count": lambda p: 1, "copy_d2h_B": lambda p: 8 * nodes(p),
       "free_calls": lambda p: 0}      # cudaFree at :220-223, after the window
