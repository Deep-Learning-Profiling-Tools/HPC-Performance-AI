"""hotspot: Rodinia HotSpot, transient 2-D chip temperature by an explicit 5-point stencil, pyramid
(ghost-zone) blocking: P = pyramid_height time steps per launch inside one 16 x 16 block
(level1/hotspot/cuda/hotspot.cu; params: grid = rows = cols (both argv[1], :288-289),
pyramid_height = P, sim_time; BLOCK_SIZE 16, :8-16).

The temperature and power grids are read from the files before the window (:319-320: input provision).
ROI (Level 1 rule) hotspot.cu:322-336: cudaMalloc MatrixTemp[0], MatrixTemp[1] (:325-326), upload the
temperature (:327), cudaMalloc + upload the power (:329-330), compute_tran_temp (:332), the field copied
back (:335), END_SYNC (:336); cudaFree after the window (:341-343). compute_tran_temp (:223-253): for
t = 0, P, 2P, ... < sim_time one launch of calculate_temp with iteration = min(P, sim_time - t) (:245-251)
on (blockCols, blockRows) = ceil(grid / (16 - 2 P)) blocks of 16 x 16 threads (:306-307).

calculate_temp (:106-217): block (bx, by) covers rows / cols small bx - P .. + 15 with
small = 16 - 2 iteration (:147-155); every thread inside the grid loads its temperature and power (:165-168);
iteration i (0 .. iteration-1) updates the threads with tx, ty in [i+1, 14-i] inside the grid
(:190-209); after the last one the threads in [iteration, 15-iteration] store their value (:214-216).
A warp is two block rows of 16 threads; with 4 grid a multiple of 32 every grid row starts
sector-aligned, so a warp access is two independent row segments.

FLOPs: "compiled". The update (:197-200) mixes FP32 and FP64 (the literal 2.0 promotes the two
second differences); the SASS per updated point and iteration is 3 FADD + 1 FMUL in FP32 and 4 DADD +
3 DFMA in FP64 (10 FP64 FLOPs), and every thread first computes step / Cap (one division) and the
reciprocals 1 / Rx, 1 / Ry, 1 / Rz (MUFU.RCP + 2 FFMA + 1 FADD each), :135-139: 25 FP32 FLOPs per thread.
Every registered input runs P = 2 iterations in every launch, so the FLOPs per block are the same at
every input. Checked against the counters: 25 x 256 FP32 FLOPs per block + 4 per updated point-iteration
(point_iterations below) and 10 FP64 FLOPs per point-iteration give 14303040 / 6173600 at g512-p2-t2,
exactly the measured values (and x10 / x100 at t20 / t200); as explicit ops they would need a reciprocal
entry in workloads.COMPILER (1 / x: 5 FP32 FLOPs).
"""
from functools import lru_cache

from workloads import ceil_div, contiguous_sectors

BS = 16
LINE = 128


def g(p):
    return p["grid"]


def P(p):
    return p["pyramid_height"]


def launch_iterations(p):
    return [min(P(p), p["sim_time"] - t) for t in range(0, p["sim_time"], P(p))]


def nblk(p):
    return ceil_div(g(p), BS - 2 * P(p))          # blockCols = blockRows, hotspot.cu:306-307


def _valid(b, small, border, n):
    """[vmin, vmax] of the threads of block index b that lie inside 0 .. n-1 (hotspot.cu:174-177)."""
    blk = small * b - border
    return blk, (-blk if blk < 0 else 0), (BS - 1 - (blk + BS - 1 - n + 1) if blk + BS - 1 > n - 1 else BS - 1)


@lru_cache(maxsize=None)
def axis(n, border, it):
    """Per launch with `iteration` = it, summed over the block indices along one axis: (valid threads,
    sectors of the valid row segments, stored threads, sectors of the stored segments, updated
    thread-iterations)."""
    small = BS - 2 * it
    out = [0, 0, 0, 0, [0] * it]
    for b in range(ceil_div(n, BS - 2 * border)):
        blk, vmin, vmax = _valid(b, small, border, n)
        if vmax >= vmin:
            out[0] += vmax - vmin + 1
            out[1] += contiguous_sectors(vmax - vmin + 1, 4, 4 * (blk + vmin) % 32)
        lo, hi = max(it, vmin), min(BS - 1 - it, vmax)
        if hi >= lo:
            out[2] += hi - lo + 1
            out[3] += contiguous_sectors(hi - lo + 1, 4, 4 * (blk + lo) % 32)
        for i in range(it):
            lo, hi = max(i + 1, vmin), min(BS - 2 - i, vmax)
            out[4][i] += max(0, hi - lo + 1)
    return out


def global_bytes(p):
    n = g(p)
    assert (4 * n) % 32 == 0, "grid rows assumed to start sector-aligned (grid a multiple of 8)"
    tot = 0
    for it in launch_iterations(p):
        rows, rsec, srows, ssec, _ = axis(n, P(p), it)
        tot += 2 * rows * rsec + srows * ssec       # temperature + power loads, temperature stores
    return 32 * tot


def point_iterations(p):
    """Updated (thread, iteration) pairs over all launches: the stencil evaluations of :197-200."""
    tot = 0
    for it in launch_iterations(p):
        per = axis(g(p), P(p), it)[4]
        tot += sum(c * c for c in per)              # square grid: the same count along both axes
    return tot


def launches(p):
    return len(launch_iterations(p))


FIELD = lambda p: 4 * g(p) ** 2                                         # noqa: E731
ARRAYS = {"temp0": FIELD, "temp1": FIELD, "power": FIELD}             # hotspot.cu:325-329
ALLOCS = ["temp0", "temp1", "power"]

KERNELS = {
    "calculate_temp": {
        "where": "level1/hotspot/cuda/hotspot.cu:106-217, launched at :249",
        "launches": launches,
        "blocks": lambda p: launches(p) * nblk(p) ** 2,
        "ops": "compiled",
        "global_B": global_bytes,
        # every launch reads its source field and the power whole (the halo rows / columns neighbouring
        # blocks share hit the L2) and writes the destination field once
        "read_B": lambda p: launches(p) * 2 * FIELD(p),
        "write_B": lambda p: launches(p) * FIELD(p),
    },
}

ROI = {"sync_calls": lambda p: 1,      # the END_SYNC marker (:336)
       "memcpy_calls": lambda p: 3,
       "copy_h2d_count": lambda p: 2, "copy_h2d_B": lambda p: 2 * FIELD(p),   # :327, :330
       "copy_d2h_count": lambda p: 1, "copy_d2h_B": FIELD,                     # :335
       "copy_d2h_first_touch": lambda p: [FIELD(p)],   # MatrixOut calloc'd (:311): lazily zero-filled pages
       "free_calls": lambda p: 0}      # cudaFree :341-343, after the window
