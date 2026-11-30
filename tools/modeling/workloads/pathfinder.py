"""pathfinder: Rodinia dynamic programming over a rows x cols wall of ints, pyramid_height rows per launch
(level1/pathfinder/cuda/pathfinder.cu; params: cols, rows, pyramid_height). No floating point.

ROI (Level 1 rule) pathfinder.cu:195-219: cudaMalloc gpuResult[0], gpuResult[1] (:208-209), upload the
first wall row into gpuResult[0] (:210), cudaMalloc gpuWall (:211) and upload the other rows - 1 rows
(:212), calc_path (:215), the final row copied back (:218), END_SYNC (:219); the device buffers are freed
after the window (:233-235). Host loop pathfinder.cu:168-176: for t = 0, P, 2P, ... < rows - 1 one launch
of dynproc_kernel with iteration = min(P, rows - 1 - t) on blockCols = ceil(cols / (256 - 2P)) blocks of
256 threads (:198-200). Inside (:99-155): small_block_cols = 256 - 2 iteration (so the last, shorter launch places
its blocks differently), blkX = small_block_cols bx - P; every thread with 0 <= xidx < cols loads one
gpuSrc int; iteration i lets threads i+1 .. 254-i inside the valid range load one gpuWall int; after
the last iteration threads iteration .. 255-iteration store one result.
"""
from functools import lru_cache

from workloads import ceil_div, contiguous_sectors

BS = 256


def launch_iterations(p):
    rows, P = p["rows"], p["pyramid_height"]
    return [min(P, rows - 1 - t) for t in range(0, rows - 1, P)]


# device buffers, pathfinder.cu:208-211
ARRAYS = {"result0": lambda p: 4 * p["cols"], "result1": lambda p: 4 * p["cols"],
          "wall": lambda p: 4 * (p["rows"] - 1) * p["cols"]}
ALLOCS = ["result0", "result1", "wall"]


def grid(p):
    return ceil_div(p["cols"], BS - 2 * p["pyramid_height"])


@lru_cache(maxsize=None)
def block_sectors(blkX, cols, iteration):
    """Sectors one block touches: per warp-level access, the 32-byte sectors of its active threads'
    4-byte elements (rows of gpuWall start 32-byte aligned when 4 cols is a multiple of 32)."""
    blkXmax = blkX + BS - 1
    vmin = -blkX if blkX < 0 else 0
    vmax = BS - 1 - (blkXmax - cols + 1) if blkXmax > cols - 1 else BS - 1

    def warps(lo, hi):            # threads lo..hi (block-local tx) active: sectors summed over warps
        tot = 0
        for w in range(BS // 32):
            a, b = max(lo, 32 * w), min(hi, 32 * w + 31)
            if a <= b:
                tot += contiguous_sectors(b - a + 1, 4, 4 * (blkX + a) % 32)
        return tot
    s = warps(max(0, -blkX), min(BS - 1, cols - 1 - blkX))                         # gpuSrc load
    for i in range(iteration):
        s += warps(max(i + 1, vmin), min(BS - i - 2, vmax))                        # gpuWall load
    s += warps(max(iteration, vmin), min(BS - iteration - 1, vmax))                # result store
    return s


def global_bytes(p):
    cols, P = p["cols"], p["pyramid_height"]
    assert (4 * cols) % 32 == 0, "gpuWall rows not 32-byte aligned: the sector count assumes they are"
    tot = 0
    for it in launch_iterations(p):
        small = BS - 2 * it
        tot += sum(block_sectors(small * bx - P, cols, it) for bx in range(grid(p)))
    return 32 * tot


KERNELS = {
    "dynproc_kernel": {
        "where": "level1/pathfinder/cuda/pathfinder.cu:76-156, launched at :172",
        "launches": lambda p: len(launch_iterations(p)),
        "blocks": lambda p: len(launch_iterations(p)) * grid(p),
        "units": lambda p: sum(launch_iterations(p)) * grid(p),   # block-iterations: launches differ in rows
        "ops": {},
        "global_B": global_bytes,
        # every launch reads its source row (gpuResult[src], all cols) and its `iteration` wall rows once (the
        # halo columns the neighbouring blocks share hit the L2); it writes the destination row
        "read_B": lambda p: 4 * p["cols"] * (len(launch_iterations(p)) + p["rows"] - 1),
        "write_B": lambda p: 4 * p["cols"] * len(launch_iterations(p)),
    },
}

ROI = {"sync_calls": lambda p: 1,   # the END_SYNC marker (:219); BEGIN_SYNC (:195) syncs before the window opens
       "memcpy_calls": lambda p: 3,
       "copy_h2d_count": lambda p: 2, "copy_h2d_B": lambda p: 4 * p["rows"] * p["cols"],   # :210 + :212
       "copy_d2h_count": lambda p: 1, "copy_d2h_B": lambda p: 4 * p["cols"],               # :218
       "copy_d2h_first_touch": lambda p: [4 * p["cols"]],   # result new int[cols] (:41), never written
       "free_calls": lambda p: 0}
