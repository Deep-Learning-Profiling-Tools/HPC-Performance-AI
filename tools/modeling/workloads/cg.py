"""cg: NPB-GPU Conjugate Gradient, inverse power method on a random sparse SPD matrix
(level1/cg/cuda/cg.cu; params from the class header: NA, NONZER, NITER, SHIFT, RCOND).

ROI (Level 1 rule, cg.cu:442-497), from the generated matrix (makea :411-423 and the column shift
:435-439 stay before BEGIN_SYNC :442) in host memory: the start vectors x = 1, q = z = r = p = 0 (:445-454,
:460-462; NPB's untimed start-up iteration, one host conj_grad, is removed, :456-457), setup_gpu (:465,
:1366-1579: 17 cudaMalloc at :1529-1545, 8 uploads at :1547-1554: colidx, rowstr, a, p, q, r, x, z), then
NITER x (conj_grad_gpu, gpu_kernel_ten, gpu_kernel_eleven) (:475-495) and HPCPERF_ROI_END_SYNC (:497).
The arrays are freed after the window (release_gpu :618, :1346-1364). conj_grad_gpu (cg.cu:779-822):
kernel one, two, then 25 x (three, four, five_1, five_2, six, seven), then eight, nine. Every reduction
kernel (two, four, six, nine, ten_1 + ten_2) writes one partial sum per block and its host wrapper copies
the blocks' partial sums back with a synchronous cudaMemcpy (cg.cu:865, 951, 1027, 1129, 1168-1169): 54
copies per outer iteration.

Launch shapes (CG_THREADS_PER_BLOCK_ON_KERNEL_* of npbparams.hpp, the same in every class header;
setup_gpu cg.cu:1413-1489 keeps them): one 1024 threads, two / four / six / ten 256, three / eight 64
(one block per matrix row: NA blocks), five 64, seven / nine / eleven 512; ceil(NA / threads) blocks
for all but three and eight (cg.cu:1491-1501).

FLOPs (exact, FP64):
  one         copies only
  two, six    r*r (1 mul) per row, then the block's shared-memory tree: per block sum over i = T/2 .. 1
              of min(i, active threads) adds (threads >= NA return before it, cg.cu:881-890)
  four, ten_1 p*q / x*z (1 mul) + tree;  ten_2 z*z + tree;  nine (x - r)^2: 1 add + 1 mul + tree
  five_1/_2   z += alpha p / r -= alpha q: 1 fma;  seven p = r + beta p: 1 fma;  eleven 1 mul
  three, eight  sum + a[k] * p[colidx[k]]: one fma per stored nonzero, then a 63-add tree per row (all
              64 threads take part: no early return, cg.cu:913-937)
The nonzero count nnz is a property of the generated matrix: makea (cg.cu:1279-1344) draws, for each of
the NA outer iterations, NONZER distinct random positions (sprnvc, cg.cu:1774-1809, randlc of
common/c_randdp.cpp, seed 314159265 after the one draw at cg.cu:409) plus the diagonal (vecset), and
sparse (cg.cu:1587-1761) stores the distinct (row, col) pairs of their outer products. nnz() computes
exactly that; NNZ caches its value for the registered classes (the same count came from the
benchmark's own makea + sparse compiled for the CPU, rowstr[NA] after sparse; a CPU-only run, no GPU).

Global sectors are exact for the streaming kernels (vectors of doubles from 256-byte aligned cudaMalloc
bases, warps of 32 consecutive elements; per block one 8-byte partial sum). three and eight are left
without global_B: they gather p[colidx[k]] at the generated columns and read rows whose 32-byte alignment
follows the generated row lengths.
units: blocks (default). For three / eight a block is one matrix row of nnz / NA ~ (NONZER + 1)^2
entries on average, so their per-block instructions grow with the class: not a build constant.

Footprint: the streaming and reduction kernels read their NA-element vectors once (x, p, q, r, z are
NA + 2 doubles, the kernels touch NA); three and eight read the row pointers, the nnz stored values and
column indices (of NZ = NA (NONZER + 1)^2 allocated, cg.cu:82) and every element of the gathered vector
(each column holds at least its diagonal entry), the vector staying in the L2 (12 MB in class D).
"""
from functools import lru_cache

from workloads import ceil_div, contiguous_sectors

T = {"one": 1024, "two": 256, "three": 64, "four": 256, "five": 64, "six": 256, "seven": 512,
     "eight": 64, "nine": 512, "ten": 256, "eleven": 512}
CGIT = 25                                           # cgitmax, cg.cu:781

# nnz() of the registered classes, keyed by (NA, NONZER); the pattern does not depend on SHIFT / RCOND
NNZ = {(14000, 11): 1853104, (75000, 13): 13708072, (150000, 15): 36121058, (1500000, 21): 694392620}


def nnz(p):
    """Stored nonzeros of the matrix makea / sparse build (cg.cu:1279-1344, 1587-1761)."""
    k = (p["NA"], p["NONZER"])
    return NNZ[k] if k in NNZ else _generate_nnz(*k)


@lru_cache(maxsize=None)
def _generate_nnz(na, nonzer):
    """The generator in Python: randlc is x <- 1220703125 x mod 2^46 (returns x 2^-46); icnvrt(v, nn1) =
    floor(nn1 v). Slow and memory-hungry beyond class C; NNZ holds the registered classes."""
    a, mask = 1220703125, (1 << 46) - 1
    x = (a * 314159265) & mask                      # zeta = randlc(&tran, amult), cg.cu:409
    nn1 = 1
    while True:                                     # do { nn1 *= 2 } while (nn1 < n), cg.cu:1330-1332
        nn1 *= 2
        if nn1 >= na:
            break
    shift = 46 - (nn1.bit_length() - 1)
    cols = [set() for _ in range(na)]
    for io in range(na):
        iv = []
        while len(iv) < nonzer:                     # sprnvc
            x = (a * x) & mask                      # vecelt
            x = (a * x) & mask                      # vecloc
            i = (x >> shift) + 1
            if i > na or i in iv:
                continue
            iv.append(i)
        if io + 1 not in iv:                        # vecset(.., iouter+1, 0.5)
            iv.append(io + 1)
        for j in iv:
            cols[j - 1].update(iv)
    return sum(len(c) for c in cols)


def stream_sectors(n, elem=8):
    """n consecutive elements, one per thread, warps of 32 from an aligned base."""
    full, tail = divmod(n, 32)
    return full * contiguous_sectors(32, elem) + (contiguous_sectors(tail, elem) if tail else 0)


def blocks(p, k):
    return p["NA"] if k in ("three", "eight") else ceil_div(p["NA"], T[k])


def tree_adds(na, t):
    """Adds of the shared-memory tree over all ceil(na / t) blocks of t threads, threads >= na gone."""
    full, rest = divmod(na, t)
    per = lambda nv: sum(min(i, nv) for i in (t >> s for s in range(1, t.bit_length())) if i)
    return full * per(t) + (per(rest) if rest else 0)


def it(p):
    return p["NITER"]


def alive(na, t):
    """Threads with an element per block (threads >= NA return), over the ceil(na / t) blocks."""
    full, rest = divmod(na, t)
    return [t] * full + ([rest] if rest else [])


def tree_warp_steps(na, t):
    """Warp-steps of the shared tree: at level i the threads below min(i, alive) of a block take part."""
    lv = [t >> s for s in range(1, t.bit_length()) if t >> s]
    return sum(ceil_div(min(i, a), 32) for a in alive(na, t) for i in lv)


def per_it(k):
    """Launches of kernel k per outer iteration."""
    return CGIT if k in ("three", "four", "five", "six", "seven") else 1


def launches(k):
    return lambda p: it(p) * per_it(k)


def nblocks(k):
    return lambda p: it(p) * per_it(k) * blocks(p, k)


def reduction(k, extra_ops, streams):
    """A kernel with per-row ops extra_ops ({op: per row}), a shared tree, `streams` vectors read."""
    ops = {op: (lambda p, c=c: it(p) * per_it(k) * c * p["NA"]) for op, c in extra_ops.items()}
    add = ops.get("add64")
    ops["add64"] = lambda p: it(p) * per_it(k) * tree_adds(p["NA"], T[k]) + (add(p) if add else 0)
    # threads >= NA return before the tree (cg.cu, e.g. :1145): the last block's idle warps cost only the
    # prologue, so instructions = c1 blocks + c2 warps with an element
    return {"launches": launches(k), "blocks": nblocks(k), "ops": ops,
            "inst_terms": {"blocks": nblocks(k),
                           "active_warps": lambda p: it(p) * per_it(k) * ceil_div(p["NA"], 32)},
            # shared-memory wavefronts: per block (units = blocks). A three-term form (warps launched, warps
            # with an element, tree warp-steps) fitted A-D within 0.6 % but with negative constants -- the terms
            # are collinear except in the last, partial block -- so it was rejected; the exact count per access
            # is the open alternative.
            "global_B": lambda p: it(p) * per_it(k) * 32 * (streams * stream_sectors(p["NA"]) + blocks(p, k))}


def streaming(k, ops, streams):
    return {"launches": launches(k), "blocks": nblocks(k),
            "ops": {op: (lambda p, c=c: it(p) * per_it(k) * c * p["NA"]) for op, c in ops.items()},
            "global_B": lambda p: it(p) * per_it(k) * 32 * streams * stream_sectors(p["NA"])}


def spmv(k):
    # one row per block (cg.cu:913-937): row pointers and the T-thread tree are per block, the k loop
    # walks the row's entries 32 per warp-iteration: instructions = c1 rows + c2 nnz / 32
    return {"launches": launches(k), "blocks": nblocks(k),
            "inst_terms": {"rows": nblocks(k), "nnz_warp_slots": lambda p: it(p) * per_it(k) * nnz(p) / 32},
            "smem_terms": {"rows": nblocks(k), "nnz_warp_slots": lambda p: it(p) * per_it(k) * nnz(p) / 32},
            "ops": {"fma64": lambda p: it(p) * per_it(k) * nnz(p),
                    "add64": lambda p: it(p) * per_it(k) * (T[k] - 1) * p["NA"]}}


def NZ(p):
    """Allocated nonzeros, NA (NONZER + 1)^2 (cg.cu:82): the size of colidx and a, of which nnz are used."""
    return p["NA"] * (p["NONZER"] + 1) ** 2


def vec_B(p):
    """x, z, p, q, r: NA + 2 doubles each (cg.cu:1513-1517)."""
    return 8 * (p["NA"] + 2)


def partials_B(p):
    """global_data / global_data_two: ceil(NA / warpSize) doubles (cg.cu:1503-1505; warpSize 32)."""
    return 8 * ceil_div(p["NA"], 32)


SCALARS = ("rho", "d", "alpha", "beta", "sum", "norm_temp1", "norm_temp2")

# device buffers (bytes), cg.cu:1505-1524; the seven scalars are allocated but no kernel touches them
ARRAYS = dict({"colidx": lambda p: 4 * NZ(p), "rowstr": lambda p: 4 * (p["NA"] + 1), "a": lambda p: 8 * NZ(p),
               "p": vec_B, "q": vec_B, "r": vec_B, "x": vec_B, "z": vec_B,
               "global_data": partials_B, "global_data_two": partials_B},
              **{s: (lambda p: 8) for s in SCALARS})
# cudaMalloc'd in setup_gpu inside the ROI, in this order (cg.cu:1529-1545)
ALLOCS = ["colidx", "rowstr", "a", "p", "q", "r", "x", "z"] + list(SCALARS) + ["global_data", "global_data_two"]


def na_B(p):
    """The NA elements a kernel touches of an (NA + 2)-double vector."""
    return 8 * p["NA"]


def vec_reads(*names):
    return {n: na_B for n in names}


def spmv_reads(vec):
    """Row pointers, the nnz used entries of colidx and a, the gathered vector (all NA columns)."""
    return {"rowstr": "all", "colidx": lambda p: 4 * nnz(p), "a": lambda p: 8 * nnz(p), vec: na_B}


def part_writes(k, arr="global_data"):
    return {arr: lambda p: 8 * blocks(p, k)}


W = "level1/cg/cuda/cg.cu:"
KERNELS = {
    "gpu_kernel_one": dict(streaming("one", {}, 5), where=W + "840-852, launched at :828",          # x load, q z r p stores
                           reads=vec_reads("x"), writes=vec_reads("q", "z", "r", "p")),
    "gpu_kernel_two": dict(reduction("two", {"mul64": 1}, 1), where=W + "873-894, launched at :858",
                           reads=vec_reads("r"), writes=part_writes("two")),
    "gpu_kernel_three": dict(spmv("three"), where=W + "913-937, launched at :900",
                             reads=spmv_reads("p"), writes=vec_reads("q")),
    "gpu_kernel_four": dict(reduction("four", {"mul64": 1}, 2), where=W + "959-980, launched at :943",
                            reads=vec_reads("p", "q"), writes=part_writes("four")),
    "gpu_kernel_five_1": dict(streaming("five", {"fma64": 1}, 3), where=W + "1001-1007, launched at :986",
                              reads=vec_reads("p", "z"), writes=vec_reads("z")),
    "gpu_kernel_five_2": dict(streaming("five", {"fma64": 1}, 3), where=W + "1009-1015, launched at :991",
                              reads=vec_reads("q", "r"), writes=vec_reads("r")),
    "gpu_kernel_six": dict(reduction("six", {"mul64": 1}, 1), where=W + "1035-1050, launched at :1021",
                           reads=vec_reads("r"), writes=part_writes("six")),
    "gpu_kernel_seven": dict(streaming("seven", {"fma64": 1}, 3), where=W + "1066-1072, launched at :1056",
                             reads=vec_reads("r", "p"), writes=vec_reads("p")),
    "gpu_kernel_eight": dict(spmv("eight"), where=W + "1091-1115, launched at :1078",
                             reads=spmv_reads("z"), writes=vec_reads("r")),
    "gpu_kernel_nine": dict(reduction("nine", {"add64": 1, "mul64": 1}, 2), where=W + "1137-1156, launched at :1121",
                            reads=vec_reads("x", "r"), writes=part_writes("nine")),
    "gpu_kernel_ten_1": dict(reduction("ten", {"mul64": 1}, 2), where=W + "1179-1199, launched at :1163",
                             reads=vec_reads("x", "z"), writes=part_writes("ten")),
    "gpu_kernel_ten_2": dict(reduction("ten", {"mul64": 1}, 1), where=W + "1201-1221, launched at :1164",  # z loaded once
                             reads=vec_reads("z"), writes=part_writes("ten", "global_data_two")),
    "gpu_kernel_eleven": dict(streaming("eleven", {"mul64": 1}, 2), where=W + "1237-1241, launched at :1227",
                              reads=vec_reads("z"), writes=vec_reads("x")),
}


def copy_d2h_B(p):
    """Per outer iteration the partial sums of two, 25 x four, 25 x six, nine and ten (twice), doubles."""
    b = lambda k: blocks(p, k)
    return it(p) * 8 * (b("two") + CGIT * (b("four") + b("six")) + b("nine") + 2 * b("ten"))


def copy_h2d_B(p):
    """setup_gpu's uploads (cg.cu:1547-1554): colidx and a at their allocated NZ size, rowstr, five vectors."""
    return 12 * NZ(p) + 4 * (p["NA"] + 1) + 5 * vec_B(p)


ROI = {"sync_calls": lambda p: 1,                       # the ROI END_SYNC marker (cg.cu:497); no other synchronize
       "memcpy_calls": lambda p: 8 + it(p) * (2 * CGIT + 4),
       "copy_h2d_count": lambda p: 8, "copy_h2d_B": copy_h2d_B,
       "copy_d2h_count": lambda p: it(p) * (2 * CGIT + 4), "copy_d2h_B": copy_d2h_B,
       # the host buffers global_data / global_data_two are malloc'd in setup_gpu inside the ROI (cg.cu:1526-1527,
       # ceil(NA / 32) doubles each) and never written before the first copy into each: kernel two's partial sums
       # (:865 via :787, the first reduction of the first conj_grad_gpu, blocks_two doubles, :1569) and kernel ten's
       # second array (:1169 via :487, blocks_ten doubles, :1577); every later copy lands in pages already touched.
       # Lines of cg.cu as committed (f89a2f6).
       "copy_d2h_first_touch": lambda p: [8 * blocks(p, "two"), 8 * blocks(p, "ten")],
       "free_calls": lambda p: 0}                       # release_gpu (:618) runs after the window
