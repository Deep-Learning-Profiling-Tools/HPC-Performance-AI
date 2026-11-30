"""daxpy: DAXPY from the RAJA Performance Suite, Base_CUDA variant (level1/daxpy/cuda/main.cu;
params: size = n, reps; Real_type double, common/rp_common.hpp:19).

ROI (Level 1 rule, main.cu:47-61): cudaMalloc dy, dx (:49-50), upload y, x (:51-52), reps launches of
daxpy on ceil(n / 256) blocks of 256 threads (:54-57), cudaDeviceSynchronize (:59), y copied back (:60),
HPCPERF_ROI_END_SYNC (:61). Each thread with i < n (:25) evaluates y[i] += a * x[i] (:13-14): one fp64
fma (SASS: LDG x, LDG y, DFMA, STG y; `a` is a kernel parameter in constant memory, not a global load).
"""
from workloads import ceil_div, contiguous_sectors

T = 256

# device buffers (bytes), main.cu:48-50
ARRAYS = {"x": lambda p: 8 * p["size"], "y": lambda p: 8 * p["size"]}
ALLOCS = ["y", "x"]                                   # both cudaMalloc'd inside the ROI (:49-50)


def reps(p):
    return p["reps"]


def stream_sectors(n, elem=8):
    """n consecutive elements accessed by consecutive threads, 32 per warp, base 32-byte aligned
    (cudaMalloc)."""
    full, tail = divmod(n, 32)
    return full * contiguous_sectors(32, elem) + (contiguous_sectors(tail, elem) if tail else 0)


KERNELS = {
    "daxpy": {
        "where": "level1/daxpy/cuda/main.cu:20-28, launched at :56",
        "launches": reps,
        "blocks": lambda p: reps(p) * ceil_div(p["size"], T),
        "ops": {"fma64": lambda p: reps(p) * p["size"]},
        # x[i] and y[i] loaded, y[i] stored: three coalesced 8-byte streams
        "global_B": lambda p: reps(p) * 32 * 3 * stream_sectors(p["size"]),
        "reads": ["x", "y"],                          # every launch reads both arrays once
        "writes": ["y"],
    },
}

ROI = {"sync_calls": lambda p: 2,      # :59 cudaDeviceSynchronize + END_SYNC's (BEGIN_SYNC syncs before the window)
       "memcpy_calls": lambda p: 3,    # :51-52 uploads, :60 copy-back
       "copy_h2d_count": lambda p: 2, "copy_h2d_B": lambda p: 16 * p["size"],
       "copy_d2h_count": lambda p: 1, "copy_d2h_B": lambda p: 8 * p["size"],
       "free_calls": lambda p: 0}      # cudaFree dx, dy at :63-64, after the window
