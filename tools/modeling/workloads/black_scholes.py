"""black_scholes: Hetero-Mark Black-Scholes, one thread per option (level1/black_scholes/cuda/bs_cuda_benchmark.cu,
common/bs_benchmark.cc; params: options = N).

Tiles: tile_size_ = GetWorkGroupSize() = 256 (common/benchmark.h:63), num_tiles_ = ceil(N / 256)
(bs_benchmark.cc:73-74); all arrays hold P = 256 num_tiles_ floats (the padded size). gpu_chunk_ =
GetNumComputeUnits() = 8 tiles (SetGpuChunk(0), cuda/main.cc:30 -> bs_benchmark.h:108-110, benchmark.h:66).

Upstream's collaborative mode lets the CPU price tiles from the end while the GPU works (Run(), :127-179: when
cudaStreamQuery reports the stream busy and active_cpu_ is set, the CPU takes tile last_tile_ - 1), which would
make the GPU / CPU split a run-time race. This driver sets active_cpu_ = false (cuda/main.cc:29): the CPU takes no
tile, the busy branch does nothing, and the loop just polls IsGpuCompleted (:181-188, cudaStreamQuery) until the
previous launch has finished, then launches the next section of min(8, tiles left) tiles. The split is therefore
NOT dynamic: every tile goes to the GPU, launches = ceil(num_tiles_ / 8) (measured 512 / 2048 / 8192 at
N = 2^20 / 2^22 / 2^24 = N / 2048), and the launches are serialized by the polling.

ROI (Level 1 rule): cudaFree(0) before (:99); BEGIN_SYNC in BsBenchmark::Initialize after the random array is
generated (bs_benchmark.cc:97); new[] of the call / put arrays (:100-103, not touched until the copy-back); three
cudaMalloc (bs_cuda_benchmark.cu:102-104); the random array uploaded (:106-107); two host buffers malloc'd,
zero-filled and uploaded to initialize the device outputs, then freed (:109-122); cudaStreamCreate (:124); Run()
once (benchmark_runner.cc:56-58, repeat_time_ = 1): the launch loop (:133-169), cudaDeviceSynchronize (:171), the
call and put prices copied back (:174-177), the logger's stderr line (:178); END_SYNC (benchmark_runner.cc:59).
"""
from workloads import ceil_div

TILE = 256               # work_group_size, common/benchmark.h:63
CHUNK = 8                # num_compute_units_, common/benchmark.h:66 (gpu_chunk_ in tiles)
T = 64                   # threads per block (:154)


def tiles(p):
    return ceil_div(p["options"], TILE)


def padded(p):
    return tiles(p) * TILE


ARRAYS = {"rand_array": lambda p: 4 * padded(p), "call_price": lambda p: 4 * padded(p),
          "put_price": lambda p: 4 * padded(p)}
ALLOCS = ["rand_array", "call_price", "put_price"]       # cudaMalloc'd inside the ROI (:102-104)

KERNELS = {
    "bs_cuda": {
        "where": "level1/black_scholes/cuda/bs_cuda_benchmark.cu:69-96 (Phi :47-67), launched at :158 in the "
                 "polling loop :133-169",
        "launches": lambda p: ceil_div(tiles(p), CHUNK),
        "blocks": lambda p: tiles(p) * TILE // T,      # a section of s tiles: s * 256 / 64 blocks (:155)
        # log / exp / sqrt, divisions, and FP64 literals (10.0 * i_rand, :77-81) in FP32 expressions: the
        # compiler decides the count; per option (per block of 64) a constant of the build
        "ops": "compiled",
        # rand_array[tid] loaded, call / put stored (:74, :94-95): three coalesced 4-byte streams, every warp full
        # and 128-byte aligned (section offsets are multiples of 8 x 256 floats)
        "global_B": lambda p: 32 * 3 * 4 * padded(p) // 32,
        "read_B": lambda p: 4 * padded(p),             # each launch reads its own 8 KiB slice of rand_array
        "write_B": lambda p: 8 * padded(p),            # and writes its slices of call / put
        "footprint_note": "each launch reads only its 8 KiB slice of rand_array; after the flush the launch also "
                          "fetches the kernel's code and constant bank from DRAM (.text 7040 B + .nv.constant0 "
                          "920 B, cuobjdump -elf): 17408 B of DRAM reads per launch at all three sizes, 2.1x the "
                          "data footprint (aes and color_histogram show the same ~8-9 KiB per launch, under 1 % "
                          "of their megabyte launches)",
    },
}

ROI = {"sync_calls": lambda p: 2,      # :171 cudaDeviceSynchronize + END_SYNC's cuCtxSynchronize
       "memcpy_calls": lambda p: 5,    # :106, :117, :119 uploads; :174, :176 copy-back
       "copy_h2d_count": lambda p: 3, "copy_h2d_B": lambda p: 3 * 4 * padded(p),
       "copy_d2h_count": lambda p: 2, "copy_d2h_B": lambda p: 2 * 4 * padded(p),   # done_tiles_ = num_tiles_
       "copy_d2h_first_touch": lambda p: [4 * padded(p)] * 2,   # call / put new float[] (common/bs_benchmark.cc:100, :103), never written
       "free_calls": lambda p: 0}      # cudaFree in Cleanup (:190-196), after the window

# Host time inside the ROI outside every CUDA call (nsys profiled run: 50-51 % of the window, 49.7 % at 2^22). Two
# mechanisms, both proportional to the options in this driver (fixed tile size and chunk), so the registered inputs
# cannot separate them and they share one term:
#   the polling loop (:133-160): nsys does not trace cudaStreamQuery, so each wait for the previous launch to
#     finish shows as host time between launches: 8.3-8.6 us per launch (4.3 / 17.0 / 70.8 ms at 512 / 2048 / 8192
#     launches, 62-74 % of the outside time); a device-latency round trip (launch latency + the 2 us kernel +
#     completion detection), not CPU work;
#   the zero-fill of the two temporary output buffers (:109-116, 8 B per option into fresh pages) and their free
#     (:121-122): 2.3 / 6.4 / 23.5 ms + 0.15 / 0.21 / 0.40 ms.
HOST = {
    "options": padded,
    "fixed": lambda p: 1,
}
HOST_WHERE = {
    "options": "level1/black_scholes/cuda/bs_cuda_benchmark.cu:133-160 + :181-188 (one cudaStreamQuery polling "
               "round trip per launch = per 2048 options) and :109-122 (malloc + zero-fill + free of 2 x 4 B per "
               "option)",
    "fixed": "level1/black_scholes/common/bs_benchmark.cc:100-103 (two new[]), cuda/bs_cuda_benchmark.cu:124-135 "
             "(stream creation to the first launch) and :178 (common/cpu_gpu_activity_logger.h:120-123, one "
             "std::cerr line)",
}
