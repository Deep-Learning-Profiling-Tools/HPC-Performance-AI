"""adam: HeCBench Adam optimizer update, one thread per element, FP32 (level1/adam/cuda/main.cu;
params: vector_size = N, time_steps = T, repeat).

ROI (Level 1 rule, main.cu:88-140, BEGIN_SYNC .. END_SYNC): cudaMalloc + upload of m, v, g, p, one pair per
array (:92-102), cudaDeviceSynchronize (:118), `repeat` launches (:121-132) of adam<float, float> on
ceil(N / 256) blocks of 256 threads (:112-114), cudaDeviceSynchronize (:134), p copied back (:139),
END_SYNC (:140); the cudaFrees (:143-146) follow the window. Every thread has at most one element (the grid
covers N, so the grid-stride loop :42 runs once or not at all) and runs T time steps on it (:43-56): a
division by grad_scale, powf(b1, t) and powf(b2, t), two divisions by 1 - pow, sqrtf, a division by denom
(:44-55). Mode ADAM_MODE_0 (:116).

FLOPs: powf / sqrtf / the IEEE division sequences are library code, and nvcc hoists the
step-invariant parts out of the t loop (log2 of b1 and b2 for powf, (1 - b1) * g / grad_scale and
(1 - b2) * (g / grad_scale)^2: SASS of build/adam/cuda/adam_cuda, cuobjdump), so the count per
element-step is the compiler's: "compiled", per unit = one element and one time step of one launch.

Global traffic, from that SASS (nvcc 13.2, sm_100): with __restrict__ the compiler keeps m[j], v[j],
p[j] in registers across the t loop: per element g (LDG.E.CONSTANT), m, v, p are loaded once before
the t loop and m, v, p stored once after it (7 accesses), independent of T. Threads j >= N exit at
the first bounds check (no access). A time_steps < 1 exits before any load (SASS @!P0 EXIT).

Footprint: every launch reads all four arrays once (16 N bytes). The flushed DRAM reads add a fixed ~10 KB
per launch (the kernel's 480 SASS instructions = 7.7 KB of code fetched after the flush, plus parameters):
measured 1.063 / 1.006 / 1.0007 x the footprint at N = 1e4 / 1e5 / 1e6 (2026-11-03 counters).
"""
from workloads import ceil_div, contiguous_sectors

T = 256   # threadsPerBlock, main.cu:112

# device buffers (bytes), main.cu:92-101
ARRAYS = {a: (lambda p: 4 * p["vector_size"]) for a in ("m", "v", "g", "p")}
ALLOCS = ["m", "v", "g", "p"]                      # all cudaMalloc'd inside the ROI (:92, :95, :98, :101)


def stream_sectors(n, elem=4):
    """Sectors of n consecutive elements accessed by consecutive threads, 32 per warp, base aligned
    (cudaMalloc)."""
    full, tail = divmod(n, 32)
    return full * contiguous_sectors(32, elem) + (contiguous_sectors(tail, elem) if tail else 0)


def reps(p):
    return p["repeat"]


KERNELS = {
    "adam": {
        "where": "level1/adam/cuda/main.cu:22-58, launched at :122 (host loop :121-132)",
        "launches": reps,
        "blocks": lambda p: reps(p) * ceil_div(p["vector_size"], T),
        "units": lambda p: reps(p) * p["vector_size"] * p["time_steps"],
        "ops": "compiled",
        # 4 loads + 3 stores per element and launch (see docstring); none when time_steps < 1
        "global_B": lambda p: reps(p) * 32 * 7 * stream_sectors(p["vector_size"]) if p["time_steps"] >= 1 else 0,
        # m, v, g, p loaded and m, v, p stored once per element and launch (a time_steps < 1 would touch
        # nothing: every registered input has 200)
        "reads": ["m", "v", "g", "p"],
        "writes": ["m", "v", "p"],
        "footprint_note": "a fixed ~10 KB of flushed DRAM reads per launch on top of the 16 N-byte footprint: the "
                          "kernel's 7.7 KB of SASS fetched after every flush, plus parameters (1.063 x at N = 1e4, "
                          "1.006 x at 1e5, 1.0007 x at 1e6)",
    },
}

ROI = {"sync_calls": lambda p: 3,      # cudaDeviceSynchronize (:118, :134) and END_SYNC's (:140)
       "memcpy_calls": lambda p: 5,    # uploads :93, :96, :99, :102 and the copy-back :139
       "copy_h2d_count": lambda p: 4, "copy_h2d_B": lambda p: 16 * p["vector_size"],
       "copy_d2h_count": lambda p: 1, "copy_d2h_B": lambda p: 4 * p["vector_size"],
       "free_calls": lambda p: 0}      # cudaFree (:143-146) after the window
