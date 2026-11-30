"""fir: Hetero-Mark FIR filter, 16 taps, the signal streamed block by block through one device buffer
(level1/fir/cuda/fir_cuda_benchmark.cu, common/fir_benchmark.cc; params: blocks = Y (-y), block_size = x (-x),
seed; num_tap_ = 16, fir_benchmark.h:49).

ROI (Level 1 rule): cudaFree(0) before (fir_cuda_benchmark.cu:65); BEGIN_SYNC in FirBenchmark::Initialize after the
signal and the coefficients are generated (fir_benchmark.cc:75; input_ / output_ new[]'d before it, :52-53);
InitializeBuffers (fir_cuda_benchmark.cu:67 -> :71-77): the host history (16 floats) malloc'd, four cudaMalloc
(input and output block buffers 4 x B, coefficients and history 64 B); InitializeData (:68 -> :79-88): history
zeroed, history and coefficients uploaded; Run() once (benchmark_runner.cc:56-58, repeat_time_ = 1;
fir_cuda_benchmark.cu:90-124): history zeroed and uploaded (:93-97), then per signal block (:102-121) the block
uploaded (:103-104), the history uploaded (:105-106), one launch of fir_cuda on x / 64 blocks of 64 threads
(:99-100, :108-110), the filtered block copied back (:111-112), the last 16 inputs copied into the host history
(:115-118); the logger's stderr line (:123); END_SYNC (benchmark_runner.cc:59). Y blocks = Y launches and 3 Y + 3
synchronous copies: per block a 16 KiB upload, a 64-byte upload and a 16 KiB copy-back at x = 4096.

Kernel (:47-62): thread tid sums coeff[i] * (tid >= i ? input[tid - i] : history[16 - (i - tid)]) over the 16
taps, one FFMA each, and stores output[tid]. nvcc 13.2 (sm_100) splits the tap loop at min(tid + 1, 16): taps
[0, n1) read input, taps [n1, 16) read history, each part a loop of 16-tap bodies followed by one 8-tap body, one
4-tap body and a 1-tap loop (SASS: unrolled bodies at 0x1b0 / 0x7a0 / 0xae0 / 0xd00 and 0xea0 / 0x14a0 / 0x17e0 /
...). Every warp but the first runs the 16-tap body once with all lanes; warp 0 diverges (lanes 0-14 have
n1 = tid + 1 < 16) and its sectors follow that structure (warp_sectors below; ld_global 4156 per launch at
x = 4096 = 127 x 32 + 92, as counted).
"""
from workloads import contiguous_sectors

TAPS = 16                # num_tap_, common/fir_benchmark.h:49
T = 64                   # threads per block (:100)


def x(p):
    return p["block_size"]


def Y(p):
    return p["blocks"]


def _unrolled(trips, start, loads):
    """Distinct 32-byte sectors over the warp-level loads of one split part of the tap loop as compiled: a loop of
    16-tap bodies (lanes with trips >= 16), then one 8-tap body (lanes with trips & 8), one 4-tap body (trips & 4),
    then a 1-tap loop (trips & 3 iterations). trips / start: {lane: taps, first tap}; loads: [f(lane, tap) -> byte
    address], one load instruction per tap each."""
    sec, cur = 0, dict(start)

    def body(act, size):
        nonlocal sec
        for k in range(size):
            for f in loads:
                sec += len({f(t, cur[t] + k) // 32 for t in act})
        for t in act:
            cur[t] += size

    j = 0
    while True:
        act = [t for t in trips if trips[t] // 16 > j]
        if not act:
            break
        body(act, 16)
        j += 1
    for size in (8, 4):
        act = [t for t in trips if trips[t] & size]
        if act:
            body(act, size)
    for j in range(3):
        act = [t for t in trips if (trips[t] & 3) > j]
        if act:
            body(act, 1)
    return sec


def warp_sectors(w, taps=TAPS):
    """Sectors of warp w's global loads and stores in one launch (lanes tid = 32 w + 0..31, all active: x is a
    multiple of 64). Byte addresses relative to each cudaMalloc'd (aligned) buffer."""
    lanes = range(32 * w, 32 * w + 32)
    n1 = {t: min(t + 1, taps) for t in lanes}
    coeff = lambda t, i: 4 * i                                  # noqa: E731
    inp = lambda t, i: 4 * (t - i)                              # noqa: E731
    hist = lambda t, i: 4 * (taps - (i - t))                    # noqa: E731
    sec = _unrolled(n1, {t: 0 for t in lanes}, [coeff, inp])
    part2 = {t: taps - n1[t] for t in lanes if t + 1 < taps}    # the history part (:58), only while tid < taps - 1
    if part2:
        sec += _unrolled(part2, {t: n1[t] for t in part2}, [coeff, hist])
    return sec + contiguous_sectors(32, 4)                      # output[tid] (:61)


def launch_sectors(p):
    assert x(p) % T == 0 and x(p) >= 64, "the grid covers x exactly in full warps (:99)"
    return warp_sectors(0) + (x(p) // 32 - 1) * warp_sectors(1)  # warps >= 1 all alike: 16 + 78 + 4


ARRAYS = {"input_buffer": lambda p: 4 * x(p), "output_buffer": lambda p: 4 * x(p),
          "coeff": lambda p: 4 * TAPS, "history": lambda p: 4 * TAPS}
ALLOCS = ["input_buffer", "output_buffer", "coeff", "history"]  # cudaMalloc'd inside the ROI (:73-76)

KERNELS = {
    "fir_cuda": {
        "where": "level1/fir/cuda/fir_cuda_benchmark.cu:47-62, launched at :108-110 once per signal block (:102-121)",
        "launches": Y,
        "blocks": lambda p: Y(p) * (x(p) // T),
        "ops": {"fma32": lambda p: Y(p) * x(p) * TAPS},          # one FFMA per tap and output (:56 / :58)
        "global_B": lambda p: Y(p) * 32 * launch_sectors(p),
        "reads": ["input_buffer", "coeff", "history"],           # every launch: the block, all taps, the history
        "writes": ["output_buffer"],
        "footprint_note": "each launch reads 16.1 KiB of data (x = 4096); after the flush it also fetches the kernel's "
                          "code and constant bank from DRAM (.text 7168 B + .nv.constant0 936 B, cuobjdump -elf; "
                          "9.1-9.4 KiB measured): 25856-26112 B of DRAM reads per launch, 1.57-1.58x the data "
                          "footprint",
    },
}

ROI = {"sync_calls": lambda p: 1,                                # END_SYNC's cuCtxSynchronize (benchmark_runner.cc:59)
       "memcpy_calls": lambda p: 3 + 3 * Y(p),                   # :84, :86, :96, and per block :103, :105, :111
       "copy_h2d_count": lambda p: 3 + 2 * Y(p),
       "copy_h2d_B": lambda p: 3 * 4 * TAPS + Y(p) * (4 * x(p) + 4 * TAPS),
       "copy_d2h_count": Y, "copy_d2h_B": lambda p: Y(p) * 4 * x(p),
       "free_calls": lambda p: 0}                                # Cleanup's frees (:126-133): after the window

# Host time inside the ROI outside every CUDA call (nsys: 2.4-2.6 % of the window, 1.1 us per signal block).
HOST = {
    "blocks": Y,
    "fixed": lambda p: 1,
}
HOST_WHERE = {
    "blocks": "level1/fir/cuda/fir_cuda_benchmark.cu:102-121: per signal block the loop, the logger's GPUOn / GPUOff "
              "(:107, :113; common/cpu_gpu_activity_logger.h:108-118, a mutex and a clock read each) and the 16-float "
              "history copy (:115-118)",
    "fixed": "level1/fir/cuda/fir_cuda_benchmark.cu:72 (history malloc), :80-82 / :93-95 (history zeroing), :123 "
             "(common/cpu_gpu_activity_logger.h:120-123, one std::cerr line)",
}
