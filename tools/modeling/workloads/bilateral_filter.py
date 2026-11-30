"""bilateral_filter: bilateral filter of a w x h float image with window radius R = 3, 6, 9, one thread
per pixel (level1/bilateral_filter/cuda/main.cu; params: width = w, height = h, intensity, spatial,
repeat).

ROI (Level 1 rule): four BEGIN_SYNC .. END_SYNC entries.
  set-up (:112-129)   cudaMalloc d_dst, d_src (:114-115), the image (its generation :122-126 excluded)
                      uploaded (:128)
  R = 3, 6, 9         (:136-148, :167-179, :195-207) `repeat` launches of bilateralFilter<R> on a
                      ceil(w / 16) x ceil(h / 16) grid of 16 x 16 threads (:131-132; launched at :139,
                      :170, :198), cudaDeviceSynchronize (:142, :173, :201), the image copied back (:147,
                      :178, :206)
The cudaDeviceSynchronize before each variant entry (:134, :165, :193) precedes its BEGIN_SYNC. The three
instantiations share the demangled name bilateralFilter, so they are one entry here. Thread (idx, idy)
loads its pixel (:37) and, for every tap (i, j) in
[-R, R]^2, the neighbour in[idl w + idk] with idk = idx + i, idl = idy + j mirrored at the edges
(:51-58: a negative index is negated, an index beyond the last is replaced by w - 1 - i / h - 1 - j),
then two divisions, expf and the weighted sums (:64-75); one division and one store per pixel (:78).

FLOPs: expf and IEEE divisions (with data-dependent slow paths): "compiled", per unit = one tap
(sum over R of (2R + 1)^2 = 579 taps per pixel and launch set).

Global sectors, from the SASS of build/bilateral_filter/cuda/bilateral_filter_cuda (cuobjdump, nvcc
13.2, sm_100; LOOP_UNROLL is not defined, the inner loop is peeled / unrolled by 4 but keeps one
LDG.E.CONSTANT per tap, no loads are shared between taps): a warp is 2 image rows x 16 columns; for a
tap the lanes touch the Cartesian product of {mirrored rows} x {mirrored columns}, so with rows 32-byte
aligned (4 w a multiple of 32) a warp touches |distinct rows| x |distinct column sectors| sectors, and
the sum over all warps factors into (sum over column groups) x (sum over row pairs), computed below.
The centre load and the store are 2 rows x 64 aligned bytes: 4 sectors each per warp.

Footprint: every launch reads the whole input image once (4 w h bytes; the mirrored taps stay inside it)
and writes the output image (measured 1.0006 / 1.003 x the footprint, 2026-11-03 counters).
"""
from workloads import ceil_div

RADII = (3, 6, 9)        # main.cu:139, :170, :198
B = 16                   # dim3 threads (16, 16), main.cu:131

# device buffers (bytes), main.cu:114-115
ARRAYS = {"src": lambda p: 4 * w(p) * h(p), "dst": lambda p: 4 * w(p) * h(p)}
ALLOCS = ["dst", "src"]


def w(p):
    return p["width"]


def h(p):
    return p["height"]


def grid(p):
    return ceil_div(w(p), B) * ceil_div(h(p), B)


def col_sectors(W, i):
    """Sum over the W / 16 column groups of the distinct 32-byte sectors (8 floats) the 16 lanes touch."""
    tot = 0
    for bx in range(W // B):
        s = set()
        for l in range(B):
            k = bx * B + l + i
            if k < 0:
                k = -k
            if k > W - 1:
                k = W - 1 - i
            s.add(k // 8)
        tot += len(s)
    return tot


def row_count(H, j):
    """Sum over the H / 2 warp row pairs (2r, 2r + 1) of the distinct rows they read."""
    tot = 0
    for r in range(H // 2):
        rows = set()
        for y in (2 * r, 2 * r + 1):
            l = y + j
            if l < 0:
                l = -l
            if l > H - 1:
                l = H - 1 - j
            rows.add(l)
        tot += len(rows)
    return tot


def sectors_per_launch_set(p):
    W, H = w(p), h(p)
    assert W % B == 0 and H % B == 0 and (4 * W) % 32 == 0, "derived for full blocks and 32-byte aligned rows"
    warps = W * H // 32
    tot = 0
    for R in RADII:
        taps = sum(col_sectors(W, i) for i in range(-R, R + 1)) * sum(row_count(H, j) for j in range(-R, R + 1))
        tot += taps + 8 * warps            # + centre load and store, 4 sectors each
    return tot


def reps(p):
    return p["repeat"]


KERNELS = {
    "bilateralFilter": {
        "where": "level1/bilateral_filter/cuda/main.cu:21-79, launched at :139, :170, :198",
        "launches": lambda p: len(RADII) * reps(p),
        "blocks": lambda p: len(RADII) * reps(p) * grid(p),
        "units": lambda p: reps(p) * w(p) * h(p) * sum((2 * R + 1) ** 2 for R in RADII),
        "ops": "compiled",
        "global_B": lambda p: reps(p) * 32 * sectors_per_launch_set(p),
        "reads": ["src"],
        "writes": ["dst"],
    },
}

ROI = {"sync_calls": lambda p: 1 + 2 * len(RADII),   # set-up END_SYNC (:129); per radius cudaDeviceSynchronize
                                                    # (:142, :173, :201) and END_SYNC (:148, :179, :207)
       "memcpy_calls": lambda p: 1 + len(RADII),     # upload :128, copy-backs :147, :178, :206
       "copy_h2d_count": lambda p: 1, "copy_h2d_B": lambda p: 4 * w(p) * h(p),
       "copy_d2h_count": lambda p: len(RADII), "copy_d2h_B": lambda p: len(RADII) * 4 * w(p) * h(p),
       "copy_d2h_first_touch": lambda p: [4 * w(p) * h(p)],   # h_dst malloc'd (main.cu:119), never written: r3 maps it, r6 / r9 reuse it
       "free_calls": lambda p: 0}                    # cudaFree (:225-226) after the last entry
