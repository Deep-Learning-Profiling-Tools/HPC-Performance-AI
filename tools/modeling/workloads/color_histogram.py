"""color_histogram: Hetero-Mark color histogram, per-thread private histograms in local memory merged with
warp-aggregated atomics (level1/color_histogram/cuda/hist_cuda_benchmark.cu, common/hist_benchmark.cc; params:
pixels = N, seed; 256 colors, the driver default, cuda/main.cc:20, no flag in the registered args).

ROI (Level 1 rule): cudaFree(0) before (hist_cuda_benchmark.cu:78); BEGIN_SYNC in HistBenchmark::Initialize after
the pixels are generated (hist_benchmark.cc:57); the host histogram new[]'d and zeroed (:59); two cudaMalloc
(hist_cuda_benchmark.cu:81-82: pixels 4 N, histogram 1 KiB); Run() once (benchmark_runner.cc:56-58,
repeat_time_ = 1; hist_cuda_benchmark.cu:85-95): the pixels uploaded (:86-87), cudaMemset of the device histogram
(:88), one launch of Histogram <<<8192 / 64, 64>>> (:90), the 1 KiB histogram copied back (:91-92), the logger's
stderr line (:94); END_SYNC (benchmark_runner.cc:59).

Kernel (:45-75), 8192 threads = 256 warps, all active for every registered N (a multiple of 8192): each thread
zeroes uint32_t priv_hist[256] (:54-57, local memory: 64 STL.128 in the SASS, nvcc 13.2 sm_100), walks the pixels
index = tid + k 8192 (:60-65: per iteration one coalesced LDG of the pixel, an LDL and an STL of priv_hist[color],
9 instructions), then for each of the 256 bins (:70-74, unrolled, 64 LDL.128) the warp sums the lanes' nonzero
counts (REDUX.SUM) and one lane issues a REDG.ADD: 256 global reductions per warp whenever every bin occurs in the
warp's 32 x N / 8192 pixels (Nsight Compute red_global = 65536 = 256 x 256 at all three sizes).
Local memory is interleaved per 4-byte word across the lanes of a warp: lane t's priv_hist[c] lies in the 32-byte
sector (32 c + t) / 8 of the warp's slice, so a uniform index (the zeroing, the flush) touches full sectors and the
data-dependent priv_hist[color] touches, for each group of 8 lanes, as many sectors as distinct colors (<= 8).
"""

THREADS = 8192           # 128 blocks x 64 (:90)
T = 64
COLORS = 256             # cuda/main.cc:20
WARPS = THREADS // 32


def iters(p):
    """pixel-loop iterations per thread (every thread the same when N is a multiple of 8192)"""
    assert p["pixels"] % THREADS == 0, "threads with different trip counts: the per-warp counts assume equal ones"
    return p["pixels"] // THREADS


ARRAYS = {
    "pixels": lambda p: 4 * p["pixels"],
    "histogram": lambda p: 4 * COLORS,
    "priv_hist": lambda p: 4 * COLORS * THREADS,      # local memory (8 MiB), written before it is read
}
ALLOCS = ["pixels", "histogram"]                      # cudaMalloc'd inside the ROI (:81-82)

# Sectors per warp (32 B each):
#   zeroing 64 STL.128 + flush 64 LDL.128, 512 B per instruction: 2 x 64 x 16
#   per pixel iteration: the pixel LDG (32 consecutive uint32: 4) + LDL and STL of priv_hist[color]: at most 8 per
#     group of 8 lanes, 32 each -> an upper bound; for uniform colors the expectation is 4 x 256 (1 - (255/256)^8)
#     = 31.566, which the counters reproduce at all three sizes (31.566-31.567 from l1tex__t_bytes)
#   256 REDG, one lane each: 1 sector
SECTORS_FIXED = 2 * 64 * 16 + COLORS
SECTORS_PER_ITER_BOUND = 4 + 2 * 32

KERNELS = {
    "Histogram": {
        "where": "level1/color_histogram/cuda/hist_cuda_benchmark.cu:45-75, launched at :90",
        "launches": lambda p: 1,
        "blocks": lambda p: THREADS // T,
        "units": lambda p: p["pixels"],
        # a fixed cost per warp (zeroing 256 bins, the 256-bin flush with REDUX + REDG) plus 9 instructions per
        # warp-iteration of the pixel loop. The flush costs one instruction more per bin where only some of the
        # warp's lanes hold a nonzero count (divergent branch, :71): all 256 bins at 2^20 pixels, none at 2^24
        # (rand_r's low byte, strided by 8192, gives every lane each color 8 times), a few at 2^22 -- a data
        # effect of at most 256 instructions per warp (1.2 % at 2^24)
        "inst_terms": {"warps": lambda p: WARPS, "pixel_warp_iters": lambda p: WARPS * iters(p)},
        "ops": {},                                    # integer counts only
        "global_B": lambda p: WARPS * 32 * (SECTORS_FIXED + iters(p) * SECTORS_PER_ITER_BOUND),
        "global_B_bound": "upper",                    # priv_hist[color]: data-dependent sectors
        # the pixels once; the histogram's lines for the reductions; priv_hist is written (zeroed) before it is
        # read, so it adds no DRAM reads
        "reads": ["pixels", "histogram"],
        "writes": ["histogram", "priv_hist"],
    },
}

ROI = {"sync_calls": lambda p: 1,       # END_SYNC's cuCtxSynchronize (benchmark_runner.cc:59)
       "memcpy_calls": lambda p: 2,     # :86 upload, :91 copy-back (the cudaMemset at :88 is not a copy)
       "copy_h2d_count": lambda p: 1, "copy_h2d_B": lambda p: 4 * p["pixels"],
       "copy_d2h_count": lambda p: 1, "copy_d2h_B": lambda p: 4 * COLORS,
       "free_calls": lambda p: 0}       # cudaFree in Cleanup (:97-101), after the window
