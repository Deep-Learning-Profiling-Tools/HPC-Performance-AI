"""srad_v1: Rodinia speckle-reducing anisotropic diffusion, one thread per pixel, 512-thread blocks
(level1/srad_v1/cuda; params: rows = Nr, cols = Nc, iterations = niter; float image, NUMBER_THREADS 512
in define.c:7-9). Pixels are column-major: ei = row + Nr col (srad_kernel.cu row/col computation).

ROI (Level 1 rule) main.cu:202-442; the image read and resized to Nr x Nc (:170-198) is input provision
before it. Inside: the host N/S/W/E index tables (Nr + Nc entries, :217-238), cudaMalloc d_I, the four
index tables (each uploaded right after, :246-256), d_sums, d_sums2, dN, dS, dW, dE, d_c (:259-269), the
image upload (:293); extract once (:301), then per iteration prepare (:321), the reduce cascade
(ceil(no / 512) blocks per level until one block is left, :329-364), two 4-byte copies of the sums to the
host (:370-371), srad (:382) and srad2 (:401); compress once (:428), the image copied back (:439),
END_SYNC (:442); cudaFree after the window (:471-482). G = ceil(Ne / 512) blocks for every per-pixel
kernel.

Footprint (flushed DRAM reads, whole 128-byte lines): the per-pixel kernels read their arrays whole; the
reduce cascade reads both sum arrays whole at level 0 and, from level 1 on, its `no` elements at a stride
of 512^l floats (>= 2 KB), one line each: 2 no x 128 bytes.

FLOPs: prepare (one multiply per pixel) and reduce (each level adds its no elements into its blocks'
totals: 2 (no - blocks) adds over both arrays, so 2 (Ne - 1) per iteration over the cascade) are exact.
extract / compress (exp, log), srad (double literals 0.5, 1.0/16.0, 0.25, 1.0 promote parts of the
expression to FP64; three divisions) and srad2 (0.25 * lambda in FP64) compile into sequences whose
FLOP count per pixel is the compiler's: "compiled", a constant per pixel checked across inputs.
"""
from workloads import ceil_div

T = 512


def ne(p):
    return p["rows"] * p["cols"]


def G(p):
    return ceil_div(ne(p), T)


def levels(p):
    """[(no, blocks)] of the reduce cascade of one iteration."""
    out, no, g = [], ne(p), G(p)
    while True:
        out.append((no, g))
        if g == 1:
            return out
        no, g = g, ceil_div(g, T)


def stream_sectors(n, elem=4):
    """n contiguous elements read (or written) by consecutive threads, 32 per warp, base aligned."""
    full, tail = divmod(n, 32)
    s = full * ceil_div(32 * elem, 32)
    if tail:
        s += ceil_div(tail * elem, 32)
    return s


def neighbor_sectors(p, kernel, force_simulation=False):
    """Sectors of srad / srad2 per launch, by simulating every warp (exact for any Nr; the per-column
    closed form applies when Nr is a multiple of 32 and is used then)."""
    Nr, Nc = p["rows"], p["cols"]
    n = Nr * Nc
    if Nr % 32 == 0 and not force_simulation:
        w = Nr // 32                                     # warps per column, none straddles columns
        ns = Nc * (4 + 5 * (w - 1))                      # north / south rows shifted by one: 5 sectors
        per_col_plain = Nc * w * 4                       # an access of 32 consecutive rows of one column
        if kernel == "srad":
            # I[ei], iN[row], iS[row], I[west], I[east], 5 stores: plain; jW[col], jE[col]: 1 sector each
            return 2 * ns + 3 * per_col_plain + 2 * per_col_plain + 2 * Nc * w + 5 * per_col_plain
        # srad2: c[ei], iS[row], c[east], dN, dS, dW, dE, I[ei] loads and the I[ei] store plain, c[south],
        # jE[col]
        return ns + 9 * per_col_plain + Nc * w
    tot = 0
    for w0 in range(0, n, 32):
        eis = range(w0, min(w0 + 32, n))
        rows = [e % Nr for e in eis]
        cols = [e // Nr for e in eis]
        iN = [max(r - 1, 0) for r in rows]
        iS = [min(r + 1, Nr - 1) for r in rows]
        jW = [max(c - 1, 0) for c in cols]
        jE = [min(c + 1, Nc - 1) for c in cols]
        sec = lambda addrs: len({a // 32 for a in addrs})
        el = lambda idx: sec(4 * i for i in idx)
        own = el(eis)
        # the index arrays are read at [row] / [col]; their values address the image
        if kernel == "srad":
            tot += (own + el(rows) + el(a + Nr * c for a, c in zip(iN, cols)) + el(rows)
                    + el(a + Nr * c for a, c in zip(iS, cols)) + el(cols) + el(r + Nr * j for r, j in zip(rows, jW))
                    + el(cols) + el(r + Nr * j for r, j in zip(rows, jE)) + 5 * own)
        else:
            tot += (own + el(rows) + el(a + Nr * c for a, c in zip(iS, cols)) + el(cols)
                    + el(r + Nr * j for r, j in zip(rows, jE)) + 4 * own + 2 * own)
    return tot


def serial_adds(p):
    """Elements the last, partial block of each level adds one by one (nf - df)."""
    tot = 0
    for no, g in levels(p):
        nf = no - (g - 1) * T
        if nf != T:
            df = 1
            while df * 2 <= nf:
                df *= 2
            tot += nf - df
    return tot


def reduce_sectors(p):
    """One iteration's cascade: level 0 reads the sums contiguously, higher levels with a stride of
    512^l elements (one sector per thread); per block one thread stores both totals; the last, partial
    block's thread df-1 also reads the nf - df elements beyond the largest power of two df <= nf one by
    one (one sector each)."""
    tot, mul = 0, 1
    for no, g in levels(p):
        loads = stream_sectors(no) if mul == 1 else no
        nf = no - (g - 1) * T
        serial = 0
        if nf != T:
            df = 1
            while df * 2 <= nf:
                df *= 2
            serial = nf - df
        tot += 2 * loads + 2 * serial + 2 * g
        mul *= T
    return tot


def it(p):
    return p["iterations"]


LINE = 128


def reduce_read_bytes(p):
    """One iteration's cascade: level 0 reads d_sums and d_sums2 whole, every later level one line per
    element of each (the serial adds of the last block re-read elements its threads loaded)."""
    tot = 0
    for lvl, (no, g) in enumerate(levels(p)):
        tot += 2 * (4 * no if lvl == 0 else LINE * no)
    return tot


IMG = lambda p: 4 * ne(p)                                    # noqa: E731
# device buffers, main.cu:246-269 (index tables: Nr / Nc ints)
ARRAYS = {"I": IMG, "iN": lambda p: 4 * p["rows"], "iS": lambda p: 4 * p["rows"],
          "jE": lambda p: 4 * p["cols"], "jW": lambda p: 4 * p["cols"],
          "sums": IMG, "sums2": IMG, "dN": IMG, "dS": IMG, "dW": IMG, "dE": IMG, "c": IMG}
ALLOCS = ["I", "iN", "iS", "jE", "jW", "sums", "sums2", "dN", "dS", "dW", "dE", "c"]


KERNELS = {
    "extract": {
        "where": "level1/srad_v1/cuda/extract_kernel.cu, launched at main.cu:301",
        "launches": lambda p: 1, "blocks": G, "units": ne, "ops": "compiled",
        "global_B": lambda p: 32 * 2 * stream_sectors(ne(p)),
        "reads": ["I"], "writes": ["I"],
    },
    "prepare": {
        "where": "level1/srad_v1/cuda/prepare_kernel.cu, launched at main.cu:321",
        "launches": it, "blocks": lambda p: it(p) * G(p),
        "ops": {"mul32": lambda p: it(p) * ne(p)},
        # d_I[ei] read once (a store of the value just loaded cannot change it, even through an alias:
        # nvcc reuses it), d_sums and d_sums2 stored
        "global_B": lambda p: it(p) * 32 * 3 * stream_sectors(ne(p)),
        "reads": ["I"], "writes": ["sums", "sums2"],
    },
    "reduce": {
        "where": "level1/srad_v1/cuda/reduce_kernel.cu, launched at main.cu:339",
        "launches": lambda p: it(p) * len(levels(p)),
        "blocks": lambda p: it(p) * sum(g for _, g in levels(p)),
        # a tree per block, plus the last partial block's single thread adding the nf - df elements beyond
        # the largest power of two one by one (reduce_kernel.cu, the `tx == df - 1` loop)
        "inst_terms": {"blocks": lambda p: it(p) * sum(g for _, g in levels(p)),
                       "serial_adds": lambda p: it(p) * serial_adds(p)},
        "ops": {"add32": lambda p: it(p) * 2 * (ne(p) - 1)},
        "global_B": lambda p: it(p) * 32 * reduce_sectors(p),
        "read_B": lambda p: it(p) * reduce_read_bytes(p),
        "write_B": lambda p: it(p) * 2 * LINE * sum(g for _, g in levels(p)),   # one total per block and array
    },
    "srad": {
        "where": "level1/srad_v1/cuda/srad_kernel.cu, launched at main.cu:382",
        "launches": it, "blocks": lambda p: it(p) * G(p), "units": lambda p: it(p) * ne(p), "ops": "compiled",
        "global_B": lambda p: it(p) * 32 * neighbor_sectors(p, "srad"),
        "reads": ["I", "iN", "iS", "jW", "jE"], "writes": ["dN", "dS", "dW", "dE", "c"],
    },
    "srad2": {
        "where": "level1/srad_v1/cuda/srad2_kernel.cu, launched at main.cu:401",
        "launches": it, "blocks": lambda p: it(p) * G(p), "units": lambda p: it(p) * ne(p), "ops": "compiled",
        "global_B": lambda p: it(p) * 32 * neighbor_sectors(p, "srad2"),
        "reads": ["c", "iS", "jE", "dN", "dS", "dW", "dE", "I"], "writes": ["I"],   # srad2_kernel.cu:35-42
    },
    "compress": {
        "where": "level1/srad_v1/cuda/compress_kernel.cu, launched at main.cu:428",
        "launches": lambda p: 1, "blocks": G, "units": ne, "ops": "compiled",
        "global_B": lambda p: 32 * 2 * stream_sectors(ne(p)),
        "reads": ["I"], "writes": ["I"],
    },
}

ROI = {"sync_calls": lambda p: 1,                         # the END_SYNC marker (:442)
       "memcpy_calls": lambda p: 2 * it(p) + 6,
       # the four index tables (:250-256) and the image (:293)
       "copy_h2d_count": lambda p: 5,
       "copy_h2d_B": lambda p: 4 * (2 * p["rows"] + 2 * p["cols"]) + 4 * ne(p),
       # per iteration the two 4-byte sums (:370-371), then the image (:439)
       "copy_d2h_count": lambda p: 2 * it(p) + 1,
       "copy_d2h_B": lambda p: 8 * it(p) + 4 * ne(p),
       "free_calls": lambda p: 0}                         # cudaFree :471-482, after the window
