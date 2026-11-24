"""floyd_warshall: POLYBENCH_FLOYD_WARSHALL from the RAJA Performance Suite, Base_CUDA variant
(level1/floyd_warshall/cuda/main.cu; params: size = N, reps).

ROI (Level 1 rule, main.cu:50-68): cudaMalloc pin, pout (:52-53), both uploaded (:54-55), reps x N launches
(k = 0 .. N-1) of poly_floyd_warshall on a ceil(N/32) x ceil(N/8) grid of 32 x 8 threads (:18-20, :57-64),
cudaDeviceSynchronize (:66), pout copied back (:67), END_SYNC (:68). Each thread with i, j < N (:29)
evaluates :13-15 on doubles: pout[i][j] = min(pin[i][j], pin[i][k] + pin[k][j]), one add (the compiler
computes the sum once) and a compare, which is not a FLOP.

Footprint: every launch reads all of pin (pin[i][j], the row pin[k][*], and pin[i][k], which lies in row
i's sectors) and writes all of pout. The row pin[k][*] is the only data a launch reuses, so the N^2
doubles are read once per launch even when they exceed the L2 (N = 6000: 288 MB, measured 1.0001).
"""
from workloads import ceil_div, contiguous_sectors


def launches(p):
    return p["size"] * p["reps"]


def grid(p):
    return ceil_div(p["size"], 32) * ceil_div(p["size"], 8)


def sectors_per_launch(p):
    """Per row i < N: every warp (32 consecutive j) reads pin[i][j] and writes pout[i][j] (8-byte
    elements, rows start 32-byte aligned when 8 N is a multiple of 32), reads pin[k][j], and reads the
    warp-uniform pin[i][k] (one sector)."""
    n = p["size"]
    assert (8 * n) % 32 == 0, "rows not 32-byte aligned: the sector count below assumes they are"
    full, tail = divmod(n, 32)
    per_row = full * (3 * contiguous_sectors(32, 8) + 1)
    if tail:
        per_row += 3 * contiguous_sectors(tail, 8) + 1
    return n * per_row


KERNELS = {
    "poly_floyd_warshall": {
        "where": "level1/floyd_warshall/cuda/main.cu:13-32, launched at :62",
        "launches": launches,
        "blocks": lambda p: launches(p) * grid(p),
        "ops": {"add64": lambda p: launches(p) * p["size"] ** 2},
        "global_B": lambda p: launches(p) * 32 * sectors_per_launch(p),
        "reads": ["pin"],
        "writes": ["pout"],
    },
}

# device buffers (bytes), main.cu:40-41, :51-53
ARRAYS = {"pin": lambda p: 8 * p["size"] ** 2, "pout": lambda p: 8 * p["size"] ** 2}
ALLOCS = ["pin", "pout"]               # both cudaMalloc'd inside the ROI (:52-53)

ROI = {"sync_calls": lambda p: 2,      # :66 cudaDeviceSynchronize + END_SYNC's (:68; BEGIN_SYNC syncs before the window)
       "memcpy_calls": lambda p: 3,    # :54-55 uploads, :67 copy-back
       "copy_h2d_count": lambda p: 2, "copy_h2d_B": lambda p: 2 * 8 * p["size"] ** 2,
       "copy_d2h_count": lambda p: 1, "copy_d2h_B": lambda p: 8 * p["size"] ** 2,
       "free_calls": lambda p: 0}      # cudaFree at :70, after the window
