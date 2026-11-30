"""ltimes: LTIMES from the RAJA Performance Suite, Base_CUDA variant (level1/ltimes/cuda/main.cu;
params: size = target_size, reps; doubles).

Sizes (main.cu:49-60): num_d = 6, num_g = 32, num_m = 25 are constants of the code; num_z =
max((size + 96) // 192, 1); phi 25 x 32 num_z, ell 6 x 25, psi 6 x 32 num_z doubles. ROI (Level 1 rule,
:70-92): cudaMalloc phi, ell, psi (:72-74), three uploads (:75-77), reps launches of ltimes on a
(ceil(25/32), ceil(32/4), ceil(num_z/2)) grid of (32, 4, 2) threads (:26-28, :80-87),
cudaDeviceSynchronize (:90), phi copied back (:91), END_SYNC (:92).

Each thread with m < 25, g < 32, z < num_z (:39) runs d = 0 .. num_d-1 (:40-42) of
phi[m + 25 (g + 32 z)] += ell[d + 6 m] * psi[d + 6 (g + 32 z)]: one fp64 fma per d. The SASS (num_d is a
run-time argument; the loop is unrolled by 8 / 4 / 2 / 1 with remainder blocks) loads phi once, then per
d loads ell and psi, fmas and STORES phi (no __restrict__: the store may alias ell / psi).
"""
from workloads import ceil_div, contiguous_sectors

ND, NG, NM = 6, 32, 25        # main.cu:49-51


def nz(p):
    return max((p["size"] + ND * NG // 2) // (ND * NG), 1)


def reps(p):
    return p["reps"]


def grid(p):
    return ceil_div(NM, 32) * ceil_div(NG, 4) * ceil_div(nz(p), 2)


def sectors_per_launch(p):
    """A warp is the 32 x-lanes (m) of one (g, z), lanes m < 25 active; warps with z >= num_z do nothing.
    Per warp: phi (25 consecutive doubles at element 25 (g + 32 z), byte offset 200 (g + 32 z) mod 32)
    loaded once and stored num_d times; per d, ell[d + 6 m] (lanes 48 bytes apart: one sector per lane,
    counted below) and the warp-uniform psi (1 sector)."""
    assert NM <= 32, "one warp per (g, z) assumed"
    ell = sum(len({(8 * d + 48 * m) // 32 for m in range(NM)}) for d in range(ND))
    per_z = sum(contiguous_sectors(NM, 8, (8 * NM * g) % 32) * (1 + ND) + ell + ND for g in range(NG))
    return nz(p) * per_z


KERNELS = {
    "ltimes": {
        "where": "level1/ltimes/cuda/main.cu:30-44, launched at :85",
        "launches": reps,
        "blocks": lambda p: reps(p) * grid(p),
        "ops": {"fma64": lambda p: reps(p) * ND * NM * NG * nz(p)},
        "global_B": lambda p: reps(p) * 32 * sectors_per_launch(p),
        "reads": ["phi", "ell", "psi"],               # every element of the three arrays, once per launch
        "writes": ["phi"],
    },
}

# device buffers (bytes), main.cu:58-60, :71-74
ARRAYS = {"phi": lambda p: 8 * NM * NG * nz(p), "ell": lambda p: 8 * ND * NM, "psi": lambda p: 8 * ND * NG * nz(p)}
ALLOCS = ["phi", "ell", "psi"]         # all cudaMalloc'd inside the ROI (:72-74)

ROI = {"sync_calls": lambda p: 2,      # :90 cudaDeviceSynchronize + END_SYNC's (:92; BEGIN_SYNC syncs before the window)
       "memcpy_calls": lambda p: 4,    # :75-77 uploads, :91 copy-back
       "copy_h2d_count": lambda p: 3, "copy_h2d_B": lambda p: sum(ARRAYS[a](p) for a in ALLOCS),
       "copy_d2h_count": lambda p: 1, "copy_d2h_B": lambda p: ARRAYS["phi"](p),
       "free_calls": lambda p: 0}      # cudaFree at :94, after the window
