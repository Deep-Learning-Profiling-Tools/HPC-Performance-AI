"""atomic_reduction: integer sum of an array by grid-stride loops and one atomicAdd per thread, five
vector widths v = 1, 2, 4, 8, 16 x four block sizes (level1/atomic_reduction/cuda/reduction.cu,
common/kernels.h; params: repeat; the array is a compile-time default: arrayLength = 52428800 ints,
N = 100 repetitions at reduction.cu:45-47, overridden only by two arguments, and the registered input
passes none).

ROI (Level 1 rule): 21 BEGIN_SYNC .. END_SYNC entries.
  set-up (:64-84)   cudaGetDeviceProperties (:73), cudaMalloc in (:77) and out (:78), the array uploaded
                    (:80), cudaDeviceSynchronize (:81); upstream's warm-up launches are removed (:83)
  20 variants       for each block size bs in {128, 256, 512, 1024} (:46, :123-131) and each kernel
                    atomic_reduction, _v2, _v4, _v8, _v16 the benchmark macro (:94-121): the golden poison
                    (:95-97) before BEGIN_SYNC (:99), N x (cudaMemset of out + one launch) (:100-103),
                    cudaDeviceSynchronize (:104), the 4-byte sum copied back (:109), END_SYNC (:110)
Grid: blocks / v with blocks = min(ceil(L / bs), 2048) = 2048 (:125), so 2048 / v blocks of bs threads.
Thread idx sums in[idx v + k + s (2048 bs)] (k < v, s = 0, 1, ...) (kernels.h:1-45): the bs x 2048
elements a sweep covers divide L exactly (25600 / bs sweeps), every thread runs the same number of
iterations. Integer adds only: no FLOPs.

Global sectors, from the SASS of build/atomic_reduction/cuda/atomic_reduction_cuda (cuobjdump,
nvcc 13.2, sm_100): v separate 4-byte LDG.E per iteration (no vector loads: in + idx v is not known to
be 4v-aligned), the loop not unrolled. Lanes of a warp are 4v bytes apart, so one warp-level load
touches min(4v, 32) sectors (v = 1: 4; 2: 8; 4: 16; 8 and 16: 32, one per lane); L / 32 warp-level
loads per launch. atomicAdd(out, sum) is warp-aggregated (REDUX.SUM, one elected REDG.E.ADD per warp:
1 sector per warp).

Footprint: every launch reads the whole array (200 MiB) once, and its atomics read the 4-byte out word the
cudaMemset before it left (measured: 1.0001 x, 2026-11-03 counters).
"""
L = 52428800                       # reduction.cu:45
BLOCK_SIZES = (128, 256, 512, 1024)
MAX_BLOCKS = 2048                  # reduction.cu:125
VARIANTS = 5 * len(BLOCK_SIZES)    # benchmark() calls :126-130 per block size

# device buffers (bytes), reduction.cu:77-78
ARRAYS = {"in": lambda p: 4 * L, "out": lambda p: 4}
ALLOCS = ["in", "out"]             # both cudaMalloc'd in the set-up entry


def grid(bs, v):
    return min((L + bs - 1) // bs, MAX_BLOCKS) // v


def reps(p):
    return p["repeat"]


def kernel(v, lines, launch_line):
    assert all(L % (bs * MAX_BLOCKS) == 0 for bs in BLOCK_SIZES), "derived for whole sweeps"
    per_set = sum((L // 32) * min(4 * v, 32) + bs * grid(bs, v) // 32 for bs in BLOCK_SIZES)
    return {
        "where": f"level1/atomic_reduction/common/kernels.h:{lines}, launched at reduction.cu:102 "
                 f"via the benchmark macro (:{launch_line})",
        "launches": lambda p: reps(p) * len(BLOCK_SIZES),
        "blocks": lambda p: reps(p) * sum(grid(bs, v) for bs in BLOCK_SIZES),
        # the block is not the unit (grid-stride loop): one unit = one array element summed
        "units": lambda p: reps(p) * len(BLOCK_SIZES) * L,
        "ops": {},
        "global_B": lambda p: reps(p) * 32 * per_set,
        "reads": ["in", "out"],
        "writes": ["out"],
    }


KERNELS = {
    "atomic_reduction": kernel(1, "1-8", 126),
    "atomic_reduction_v2": kernel(2, "10-17", 127),
    "atomic_reduction_v4": kernel(4, "19-26", 128),
    "atomic_reduction_v8": kernel(8, "28-35", 129),
    "atomic_reduction_v16": kernel(16, "37-45", 130),
}

ROI = {"sync_calls": lambda p: 2 + 2 * VARIANTS,   # set-up :81 + END_SYNC (:84); per variant :104 + END_SYNC (:110)
       "memcpy_calls": lambda p: 1 + VARIANTS,      # upload :80, one 4-byte copy-back per variant (:109)
       "copy_h2d_count": lambda p: 1, "copy_h2d_B": lambda p: 4 * L,
       "copy_d2h_count": lambda p: VARIANTS, "copy_d2h_B": lambda p: 4 * VARIANTS,
       "free_calls": lambda p: 0}                   # cudaFree (:133-134) after the last entry
