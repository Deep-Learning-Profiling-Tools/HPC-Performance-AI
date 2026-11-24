"""mg: NPB-GPU MultiGrid V-cycles on a periodic 3-D grid of doubles (level1/mg/cuda/mg.cu; params from the
class header: NX_DEFAULT, NY_DEFAULT, NZ_DEFAULT, NIT_DEFAULT, LM; every class header sets LT_DEFAULT = LM,
which problem.py leaves out of the params, so lt = LM; lb = 1, mg.cu:450).

Levels (setup, mg.cu:1915-1970): ng(k) = N >> (lt - k) per axis, a level-k array is m1 x m2 x m3 =
(ng + 2)^3 with one ghost layer; level k starts at ir[k] (ir[lt] = 0, ir[j] = ir[j+1] + m1 m2 m3 of
level j+1) in the u and r arrays (mg.cu:1959-1962). Every level size (2^j + 2)^3 is a multiple of 8, so every
level starts 64-byte aligned from the cudaMalloc base.

ROI (Level 1 rule, mg.cu:471-495), from the generated input (zran3 :468, before BEGIN_SYNC :471) in host
memory: setup_gpu (:472, :1972-2084: cudaMalloc a, c, u, v, r at :2074-2078, all five uploaded at
:2079-2083), resid at lt, norm2u3, then NIT_DEFAULT x (mg3P_gpu, resid at lt), norm2u3 (:487-493),
HPCPERF_ROI_END_SYNC (:495); NPB's untimed start-up sequence (host norms, resid and one host mg3P) is
removed (:462-463), release_gpu (:610) runs after the window. mg3P_gpu (mg.cu:1129-1184): rprj3 k -> k-1 for
k = lt .. 2; zero3 + psinv at level 1; for k = 2 .. lt-1 zero3, interp k-1 -> k, resid, psinv; interp
lt-1 -> lt, resid, psinv at lt. resid_gpu, psinv_gpu and rprj3_gpu (on the coarse level) end with
comm3_gpu, three halo-copy kernels (mg.cu:712-774). That is 14 lt - 6 launches per iteration plus 6
(class D: 50 x 134 + 6 = 6706). norm2u3_gpu (mg.cu:1228-1300) cudaMallocs a (n2-2)(n3-2) x 2 double buffer
(:1265), copies it to the host with a synchronous cudaMemcpy (:1282), reduces it on the host (:1286-1289)
and cudaFrees it (:1291): twice in the ROI.

Launch shapes (thread counts MG_THREADS_PER_BLOCK_ON_* of npbparams.hpp, the same in every class header,
kept by setup_gpu mg.cu:2018-2061 since all are <= 1024):
  resid    min(n1, 512) threads, (n2-2)(n3-2) blocks, one block per (i2, i3) row        mg.cu:1634-1644
  psinv    min(n1, 1024) threads, (n2-2)(n3-2) blocks                                    mg.cu:1454-1464
  rprj3    m1j-1 threads (32 if m1j-1 == 512, never: m1j-1 = 2^j + 1), (m2j-2)(m3j-2) blocks  mg.cu:1818-1833
  interp   mm1 threads (coarse level), (mm2-1)(mm3-1) blocks                             mg.cu:994-1009
  norm2u3  32 threads, (n2-2)(n3-2) blocks                                               mg.cu:1253-1262
  zero3    128 threads, ceil(n1 n2 n3 / 128) blocks                                      mg.cu:2136-2138
  comm3    1024 threads; ceil((n2-2)/1024) x (n3-2), ceil(n1/1024) x (n3-2), ceil(n1/1024) x n2

FLOPs (exact, FP64; Nsight Compute counts DADD, DMUL, DFMA): resid, psinv, rprj3 and interp first sum
neighbour pairs into shared memory for every point of the row (6 adds per point in resid / psinv /
rprj3, 4 in interp), then update the interior with the coefficient products contracted into fmas.
norm2u3 does one fma per interior point (s + r*r) and one more add: nvcc compiles fabs of a double to
DADD R, -RZ, |R| (cuobjdump -sass of the build), counted as an fp64 add; plus a 31-add tree per block.
The class-D counters match every per-shape count of these formulas exactly.

Global sector bytes are given for zero3 and comm3 (contiguous rows; their offsets are multiples of
32 bytes or 16 bytes off, simulated per warp). The stencil kernels (resid, psinv, rprj3, interp,
norm2u3) are left without global_B: each block streams 8-12 neighbour rows whose 32-byte alignment
alternates with the row index and whose thread loops wrap at 512 / 1024 threads; not derived.

Footprint ("read_B" / "write_B" totals: the launches differ by level): the 32-byte sectors a launch reads
at least once, from the access pattern of each kernel (_footprint). resid and psinv read one whole level
plus the interior of another, interp two whole levels, rprj3 the fine level without plane / row / column
0, norm2u3 the interior of r: these match the flushed DRAM reads within 1 %. comm3_1 / comm3_2 read
isolated doubles / single rows: the DRAM reads are whole 128-byte lines (footprint_note, verified in line
units); zero3 reads nothing.

units: the grid points a launch updates (interior points for resid / psinv / norm2u3, coarse interior
points for rprj3, all fine points for interp, all points for zero3, halo points for comm3). The block
shape changes with the level (resid: 512 threads at n1 >= 514, n1 below), so the per-unit instruction
counts are averages over a class's level mix, not constants of the build.
"""
from functools import lru_cache

from workloads import ceil_div, contiguous_sectors

T_COMM3, T_INTERP, T_NORM2U3, T_PSINV, T_RESID, T_RPRJ3, T_ZERO3 = 1024, 32, 32, 1024, 512, 512, 128


def _key(p):
    return (p["NX_DEFAULT"], p["NY_DEFAULT"], p["NZ_DEFAULT"], p["LM"], p["NIT_DEFAULT"])


@lru_cache(maxsize=None)
def _levels(nx, ny, nz, lt):
    """{k: ((m1, m2, m3), ir[k])} for k = 1 .. lt (mg.cu:1924-1962)."""
    m = {k: (2 + (nx >> (lt - k)), 2 + (ny >> (lt - k)), 2 + (nz >> (lt - k))) for k in range(1, lt + 1)}
    ir = {lt: 0}
    for j in range(lt - 1, 0, -1):
        a, b, c = m[j + 1]
        ir[j] = ir[j + 1] + a * b * c
    return {k: (m[k], ir[k]) for k in m}


@lru_cache(maxsize=None)
def _calls(key):
    """The launches of the ROI in order: (kernel, dims, extra)."""
    nx, ny, nz, lt, nit = key
    lv = _levels(nx, ny, nz, lt)
    out = []

    def comm3(k):                                   # on the array at level k, base ir[k]
        for i in (1, 2, 3):
            out.append((f"comm3_gpu_kernel_{i}", lv[k][0], lv[k][1]))

    def resid(k):
        out.append(("resid_gpu_kernel", lv[k][0], None))
        comm3(k)

    def psinv(k):
        out.append(("psinv_gpu_kernel", lv[k][0], None))
        comm3(k)

    def rprj3(k):                                   # fine k -> coarse k-1, comm3 on the coarse level
        out.append(("rprj3_gpu_kernel", lv[k][0], lv[k - 1][0]))
        comm3(k - 1)

    def interp(k):                                  # coarse k-1 -> fine k; skipped if a fine dim is 3
        if 3 not in lv[k][0]:
            out.append(("interp_gpu_kernel", lv[k][0], lv[k - 1][0]))

    def zero3(k):
        out.append(("zero3_gpu_kernel", lv[k][0], lv[k][1]))

    resid(lt)
    out.append(("norm2u3_gpu_kernel", lv[lt][0], None))
    for _ in range(nit):
        for k in range(lt, 1, -1):
            rprj3(k)
        zero3(1)
        psinv(1)
        for k in range(2, lt):
            zero3(k)
            interp(k)
            resid(k)
            psinv(k)
        interp(lt)
        resid(lt)
        psinv(lt)
        resid(lt)
    out.append(("norm2u3_gpu_kernel", lv[lt][0], None))
    return tuple(out)


def _row_sectors(start_mod32, n):
    """Sectors of one row of n doubles starting at a byte offset = start_mod32 (mod 32), read or written by
    consecutive threads, warps of 32 starting at element 0 (blocks of 1024 threads)."""
    tot, w = 0, 0
    while 32 * w < n:
        tot += contiguous_sectors(min(32, n - 32 * w), 8, (start_mod32 + 256 * w) % 32)
        w += 1
    return tot


@lru_cache(maxsize=None)
def _launch(kernel, dims, extra):
    """(blocks, units, {op: count}, global sectors or None) of one launch."""
    n1, n2, n3 = dims
    if kernel == "resid_gpu_kernel":                 # mg.cu:1670-1705
        b = (n2 - 2) * (n3 - 2)
        assert ceil_div((n2 - 2) * min(n1, T_RESID), min(n1, T_RESID)) == n2 - 2
        return b, (n1 - 2) * b, {"add64": b * (6 * n1 + 3 * (n1 - 2)), "fma64": b * 3 * (n1 - 2)}, None
    if kernel == "psinv_gpu_kernel":                 # mg.cu:1489-1525
        b = (n2 - 2) * (n3 - 2)
        return b, (n1 - 2) * b, {"add64": b * (6 * n1 + 4 * (n1 - 2)), "fma64": b * 3 * (n1 - 2)}, None
    if kernel == "rprj3_gpu_kernel":                 # mg.cu:1859-1913; dims = fine, extra = coarse
        m1j, m2j, m3j = extra
        t = m1j - 1 if T_RPRJ3 != m1j - 1 else T_INTERP
        assert t == m1j - 1, "rprj3 with 32 threads (m1j - 1 == 512): the per-block counts below do not apply"
        b = ceil_div((m2j - 2) * (m1j - 1), t) * (m3j - 2)
        c = m1j - 2
        return b, c * (m2j - 2) * (m3j - 2), {"add64": b * (6 * (m1j - 1) + 11 * c), "mul64": b * c,
                                             "fma64": b * 3 * c}, None
    if kernel == "interp_gpu_kernel":                # mg.cu:1029-1065; dims = fine, extra = coarse
        mm1, mm2, mm3 = extra
        b = ceil_div((mm2 - 1) * mm1, mm1) * (mm3 - 1)
        return b, 8 * (mm1 - 1) * b, {"add64": b * (4 * mm1 + 5 * (mm1 - 1)), "fma64": b * 7 * (mm1 - 1)}, None
    if kernel == "norm2u3_gpu_kernel":               # mg.cu:1302-1349
        b = (n2 - 2) * (n3 - 2)
        pts = (n1 - 2) * b
        return b, pts, {"fma64": pts, "add64": pts + b * (T_NORM2U3 - 1)}, None
    if kernel == "zero3_gpu_kernel":                 # mg.cu:2151-2159, base ir[k]
        n = n1 * n2 * n3
        assert (8 * extra) % 32 == 0
        return ceil_div(n, T_ZERO3), n, {}, _row_sectors(0, n)
    base = 8 * extra                                 # comm3, mg.cu:776-816
    assert n1 >= 4 and base % 32 == 0
    if kernel == "comm3_gpu_kernel_1":
        # thread i2 copies u[i3][i2][n1-2] -> [0] and [1] -> [n1-1]: rows 8 n1 >= 32 bytes apart, so each
        # of the 2 loads and 2 stores is one sector per thread
        rows = (n2 - 2) * (n3 - 2)
        return ceil_div(n2 - 2, T_COMM3) * (n3 - 2), 2 * rows, {}, 4 * rows
    if kernel == "comm3_gpu_kernel_2":               # rows n2-2, 1 -> 0, n2-1 of every plane i3 = 1 .. n3-2
        s = sum(_row_sectors((base + 8 * (i3 * n2 + r) * n1) % 32, n1)
                for i3 in range(1, n3 - 1) for r in (n2 - 2, 1, 0, n2 - 1))
        return ceil_div(n1, T_COMM3) * (n3 - 2), 2 * n1 * (n3 - 2), {}, s
    if kernel == "comm3_gpu_kernel_3":               # row i2 of planes n3-2, 1 -> 0, n3-1, i2 = 0 .. n2-1
        s = sum(_row_sectors((base + 8 * (pl * n2 + i2) * n1) % 32, n1)
                for i2 in range(n2) for pl in (n3 - 2, 1, 0, n3 - 1))
        return ceil_div(n1, T_COMM3) * n2, 2 * n1 * n2, {}, s
    raise KeyError(kernel)


# ---- footprint: the 32-byte sectors a launch reads / writes at least once. Every level array starts 64-byte
# aligned (see the docstring), as do the separate allocations v, a, c (cudaMalloc), so a run of elements
# e0 .. e1 of a level covers _span(e0, e1) sectors.
def _span(e0, e1):
    """Sectors of the doubles e0 .. e1 (inclusive) of a 32-byte aligned array."""
    return (8 * e1 + 7) // 32 - (8 * e0) // 32 + 1


def _full(n1, n2, n3):
    return ceil_div(8 * n1 * n2 * n3, 32)


def _interior(n1, n2, n3):
    """Rows 1 .. n2-2, columns 1 .. n1-2 of the planes 1 .. n3-2. Inside a plane consecutive rows leave 2 doubles
    (16 B) untouched, never a whole sector, so a plane is one run; between planes 2 rows + 2 doubles (>= 80 B)
    always hold a whole sector, so the planes are separate runs."""
    return sum(_span((p * n2 + 1) * n1 + 1, (p * n2 + n2 - 2) * n1 + n1 - 2) for p in range(1, n3 - 1))


def _rprj3_fine(m1, m2, m3):
    """rprj3 reads the fine level at planes 1 .. m3-1, rows 1 .. m2-1, columns 1 .. m1-1 (i = 2 j - 1 and its
    +1 / +2 neighbours, mg.cu:1884-1911): one run per plane (the 8-byte column 0 between rows never holds a
    sector; row 0 + 1 double between planes, >= 56 B, always does)."""
    return sum(_span((p * m2 + 1) * m1 + 1, (p * m2 + m2 - 1) * m1 + m1 - 1) for p in range(1, m3))


def _rows(n1, rows):
    return sum(_span(r * n1, r * n1 + n1 - 1) for r in rows)


def _comm3_1(n1, n2, n3):
    """comm3_gpu_kernel_1 reads columns 1 and n1-2 and writes columns 0 and n1-1 of the interior rows
    R = p n2 + i2. n1 = 4 (level 1): a row is one aligned sector. n1 = 2^j + 2 >= 6 (= 2 mod 4): the two
    columns of a row are in different sectors, and column n1-2 (n1-1) of row R shares its sector with column 1
    (0) of row R + 1 exactly when R is even, i.e. i2 even (n2 even): i2 = 2, 4, .., n2-4 per plane."""
    if n1 == 4:
        return (n2 - 2) * (n3 - 2)
    return (n3 - 2) * (2 * (n2 - 2) - (n2 - 4) // 2)


@lru_cache(maxsize=None)
def _footprint(kernel, dims, extra):
    """(sectors read, sectors written) of one launch (mg.cu kernel lines at KERNELS)."""
    n1, n2, n3 = dims
    if kernel == "resid_gpu_kernel":    # u whole level, v (= r below lt) interior, a (one sector); writes r interior
        return _full(*dims) + _interior(*dims) + 1, _interior(*dims)
    if kernel == "psinv_gpu_kernel":    # r whole level, u interior (u += ...), c; writes u interior
        return _full(*dims) + _interior(*dims) + 1, _interior(*dims)
    if kernel == "rprj3_gpu_kernel":    # fine r -> coarse s interior
        return _rprj3_fine(*dims), _interior(*extra)
    if kernel == "interp_gpu_kernel":   # coarse z whole level, fine u whole level (u += ...)
        return _full(*extra) + _full(*dims), _full(*dims)
    if kernel == "norm2u3_gpu_kernel":  # r interior; writes the per-block sums and maxima
        return _interior(*dims), ceil_div(16 * (n2 - 2) * (n3 - 2), 32)
    if kernel == "zero3_gpu_kernel":
        return 0, _full(*dims)
    if kernel == "comm3_gpu_kernel_1":
        return _comm3_1(*dims), _comm3_1(*dims)
    if kernel == "comm3_gpu_kernel_2":  # rows n2-2, 1 -> 0, n2-1 of the planes 1 .. n3-2
        return (_rows(n1, [p * n2 + r for p in range(1, n3 - 1) for r in (n2 - 2, 1)]),
                _rows(n1, [p * n2 + r for p in range(1, n3 - 1) for r in (0, n2 - 1)]))
    if kernel == "comm3_gpu_kernel_3":  # planes n3-2, 1 -> 0, n3-1
        plane = lambda q: _span(q * n2 * n1, (q + 1) * n2 * n1 - 1)
        return plane(n3 - 2) + plane(1), plane(0) + plane(n3 - 1)
    raise KeyError(kernel)


@lru_cache(maxsize=None)
def _totals(key):
    """{kernel: {"launches", "blocks", "units", "global_B", "read_B", "write_B", op: count}} over the ROI."""
    tot = {}
    for kernel, dims, extra in _calls(key):
        b, u, ops, sec = _launch(kernel, dims, extra)
        rd, wr = _footprint(kernel, dims, extra)
        t = tot.setdefault(kernel, {"launches": 0, "blocks": 0, "units": 0, "global_B": 0, "read_B": 0, "write_B": 0})
        t["launches"] += 1
        t["blocks"] += b
        t["units"] += u
        t["read_B"] += 32 * rd
        t["write_B"] += 32 * wr
        if sec is not None:
            t["global_B"] += 32 * sec
        for op, v in ops.items():
            t[op] = t.get(op, 0) + v
    return tot


def _q(kernel, q):
    return lambda p: _totals(_key(p)).get(kernel, {}).get(q, 0)


def _entry(kernel, where, ops, sectors, note=None):
    e = {"where": where, "launches": _q(kernel, "launches"), "blocks": _q(kernel, "blocks"),
         "units": _q(kernel, "units"), "ops": {op: _q(kernel, op) for op in ops},
         "read_B": _q(kernel, "read_B"), "write_B": _q(kernel, "write_B")}   # launches differ by level: totals
    if sectors:
        e["global_B"] = _q(kernel, "global_B")
    if note:
        e["footprint_note"] = note
    return e


NOTE_ZERO3 = ("reads no array: the ~2.7 KB per launch (2.7-2.9 KB in A-C, 10.8 KB in D) are the launch's own "
              "DRAM reads after the flush (code, parameters), not data")
NOTE_COMM3_1 = ("two isolated doubles per interior row (~1.75 sectors per row): after the flush every miss "
                "fetches its whole 128-byte line from DRAM, 3.0x the 32-byte sectors in every class; counted "
                "as the union of 128-byte lines plus ~3 KB per launch the reads match within 0.02 % (A, B)")
NOTE_COMM3_2 = ("two rows per plane, each starting and ending inside a 128-byte line: the flushed DRAM reads "
                "(whole lines) exceed the 32-byte sectors by 2-8 %, most at the small levels of A and B; "
                "counted in 128-byte lines plus ~3 KB per launch they match within 1 % (A, B)")

KERNELS = {
    "resid_gpu_kernel": _entry("resid_gpu_kernel", "level1/mg/cuda/mg.cu:1670-1705, launched at :1646 (resid_gpu)",
                               ("add64", "fma64"), False),
    "psinv_gpu_kernel": _entry("psinv_gpu_kernel", "level1/mg/cuda/mg.cu:1489-1525, launched at :1466 (psinv_gpu)",
                               ("add64", "fma64"), False),
    "rprj3_gpu_kernel": _entry("rprj3_gpu_kernel", "level1/mg/cuda/mg.cu:1859-1913, launched at :1835 (rprj3_gpu)",
                               ("add64", "mul64", "fma64"), False),
    "interp_gpu_kernel": _entry("interp_gpu_kernel", "level1/mg/cuda/mg.cu:1029-1065, launched at :1010 (interp_gpu)",
                                ("add64", "fma64"), False),
    "norm2u3_gpu_kernel": _entry("norm2u3_gpu_kernel",
                                 "level1/mg/cuda/mg.cu:1302-1349, launched at :1269 (norm2u3_gpu)",
                                 ("add64", "fma64"), False),
    "zero3_gpu_kernel": _entry("zero3_gpu_kernel", "level1/mg/cuda/mg.cu:2151-2159, launched at :2140 (zero3_gpu)",
                               (), True, NOTE_ZERO3),
    "comm3_gpu_kernel_1": _entry("comm3_gpu_kernel_1", "level1/mg/cuda/mg.cu:776-788, launched at :732 (comm3_gpu)",
                                 (), True, NOTE_COMM3_1),
    "comm3_gpu_kernel_2": _entry("comm3_gpu_kernel_2", "level1/mg/cuda/mg.cu:790-802, launched at :748 (comm3_gpu)",
                                 (), True, NOTE_COMM3_2),
    "comm3_gpu_kernel_3": _entry("comm3_gpu_kernel_3", "level1/mg/cuda/mg.cu:804-816, launched at :764 (comm3_gpu)",
                                 (), True),
}


def _norm_copy_B(p):
    """One norm2u3_gpu copy: sum and max per block, (n2-2)(n3-2) blocks, doubles (mg.cu:1264-1265, :1282)."""
    (n1, n2, n3), _ = _levels(p["NX_DEFAULT"], p["NY_DEFAULT"], p["NZ_DEFAULT"], p["LM"])[p["LM"]]
    return 2 * 8 * (n2 - 2) * (n3 - 2)


def NV(p):
    """(2 + 2^NDIM1)(2 + 2^NDIM2)(2 + 2^NDIM3) doubles (mg.cu:68); every class header sets NDIMi = LM with
    NX_DEFAULT = 2^LM, so 2 + 2^NDIMi = NX_DEFAULT + 2 (problem.py leaves NDIMi out of the params)."""
    return (p["NX_DEFAULT"] + 2) * (p["NY_DEFAULT"] + 2) * (p["NZ_DEFAULT"] + 2)


def NR(p):
    """((NV + NM^2 + 5 NM + 7 LM + 6) / 7) x 8 doubles, NM = 2 + 2^LM (mg.cu:67, :69)."""
    nm = 2 + (1 << p["LM"])
    return ((NV(p) + nm * nm + 5 * nm + 7 * p["LM"] + 6) // 7) * 8


# device buffers (bytes), mg.cu:2063-2067 and norm2u3_gpu's data_device (:1264-1265, at level lt)
ARRAYS = {"a": lambda p: 32, "c": lambda p: 32, "u": lambda p: 8 * NR(p), "v": lambda p: 8 * NV(p),
          "r": lambda p: 8 * NR(p), "data": lambda p: _norm_copy_B(p)}
# setup_gpu's five (mg.cu:2074-2078) and norm2u3_gpu's buffer, allocated (:1265) and freed (:1291) per call
ALLOCS = {"a": lambda p: 1, "c": lambda p: 1, "u": lambda p: 1, "v": lambda p: 1, "r": lambda p: 1,
          "data": lambda p: 2}
FREES = {"data": lambda p: 2}                           # norm2u3_gpu's cudaFree (:1291), once per call

ROI = {"sync_calls": lambda p: 1,                       # the ROI END_SYNC marker (mg.cu:495)
       "memcpy_calls": lambda p: 7,                     # setup_gpu's 5 uploads (:2079-2083), norm2u3_gpu's copy twice (:1282)
       "copy_h2d_count": lambda p: 5, "copy_h2d_B": lambda p: 2 * 32 + 8 * (2 * NR(p) + NV(p)),
       "copy_d2h_count": lambda p: 2, "copy_d2h_B": lambda p: 2 * _norm_copy_B(p),
       "copy_d2h_first_touch": lambda p: [_norm_copy_B(p)] * 2,   # data_host malloc'd per call (mg.cu:1281), never written
       "free_calls": lambda p: 2}                       # norm2u3_gpu's cudaFree (:1291), twice
