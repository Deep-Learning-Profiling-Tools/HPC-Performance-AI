"""ao_bench: ambient-occlusion ray tracer of a fixed scene (3 spheres, 1 plane) into a 256 x 256 RGB
byte image (level1/ao_bench/cuda/ao.cu; params: iterations; image and sample counts are compile-time
constants: WIDTH = HEIGHT = 256, NSUBSAMPLES 2, NAO_SAMPLES 8, BLOCK_SIZE 16 at ao.cu:9-13).

ROI (Level 1 rule, ao.cu:405-413, one BEGIN_SYNC .. END_SYNC entry): main calls render() `iterations` times
(:410-412). Each render (:361-389) cudaMallocs the image and the spheres (:368-369), uploads the 48-byte
spheres (:370), cudaDeviceSynchronize (:372), one render_kernel launch on a 16 x 16 grid of 16 x 16 threads
(:375-376), cudaDeviceSynchronize (:378), copies the 196608-byte image back (:385) and cudaFrees both
buffers (:386-387). One thread per pixel, all 65536 in range: 2 x 2 subsamples, each a primary ray against
the scene and, on a hit, 8 x 8 occlusion rays (:202-234).

FLOPs: sqrtf, sinf / cosf, IEEE divisions and the hit / miss branches of the fixed scene: the count is
the compiler's and the scene's ("compiled"); every launch renders the same image with the same
per-pixel RNG seeds (:306), so it is a constant per pixel and launch.

Global sectors per warp (2 image rows x 16 pixels), from the SASS of build/ao_bench/cuda/ao_bench_cuda
(cuobjdump, nvcc 13.2, sm_100): the 12 sphere floats (3 x {center, radius}) are loaded once at kernel
start at warp-uniform addresses (12 LDG.E, 1 sector each); the plane is a kernel parameter (constant
bank). The 16 LDG.E.CONSTANT of sinf / cosf's Payne-Hanek table sit behind |phi| >= 105615, never
taken (phi = 2 pi rng() < 2 pi). Three STG.E.U8 per thread (:344-346), executed converged: per
instruction the 16 lanes of a row touch bytes 3 (256 y + x) + c, simulated below.

Footprint: the only array a launch reads is the 48-byte sphere buffer; the flushed DRAM reads (68.6 KB per
launch, iter100) are the kernel's own code: render_kernel is 4096 SASS instructions = 64 KiB, fetched
after every flush.
"""
WIDTH = HEIGHT = 256
BS = 16


def grid():
    return ((WIDTH + BS - 1) // BS) * ((HEIGHT + BS - 1) // BS)


def store_sectors():
    """Sectors of the three byte stores over all warps of one launch (simulated: d_img is cudaMalloc'd,
    256-byte aligned)."""
    assert WIDTH % BS == 0 and HEIGHT % BS == 0, "simulation assumes full blocks"
    tot = 0
    for by in range(HEIGHT // BS):
        for bx in range(WIDTH // BS):
            for w in range(BS * BS // 32):
                lanes = [(bx * BS + t % BS, by * BS + t // BS) for t in range(32 * w, 32 * w + 32)]
                for c in range(3):
                    tot += len({(3 * (y * WIDTH + x) + c) // 32 for x, y in lanes})
    return tot


# device buffers (bytes), ao.cu:366-369; both cudaMalloc'd (and cudaFree'd) once per render
ARRAYS = {"img": lambda p: 3 * WIDTH * HEIGHT, "spheres": lambda p: 48}
ALLOCS = {"img": lambda p: it(p), "spheres": lambda p: it(p)}
FREES = {"img": lambda p: it(p), "spheres": lambda p: it(p)}   # per render cudaFree of both (ao.cu:386-387)

STORE_SECTORS = store_sectors()                      # 2048 warps x 3 stores x 4 sectors
LOAD_SECTORS = 12 * (WIDTH * HEIGHT // 32)          # 12 warp-uniform sphere loads per warp


def it(p):
    return p["iterations"]


KERNELS = {
    "render_kernel": {
        "where": "level1/ao_bench/cuda/ao.cu:298-348, launched at :375-376 (render() :361-389)",
        "launches": it,
        "blocks": lambda p: it(p) * grid(),
        "units": lambda p: it(p) * WIDTH * HEIGHT,
        "ops": "compiled",
        "global_B": lambda p: it(p) * 32 * (LOAD_SECTORS + STORE_SECTORS),
        "reads": ["spheres"],
        "writes": ["img"],
        "footprint_note": "the 48-byte sphere buffer is all a launch reads; the flushed DRAM reads (68.6 KB per "
                          "launch) are the kernel's 64 KiB of SASS (4096 instructions) fetched after every flush",
    },
}

ROI = {"sync_calls": lambda p: 2 * it(p) + 1,   # per render cudaDeviceSynchronize (:372, :378); END_SYNC (:413)
       "memcpy_calls": lambda p: 2 * it(p),       # per render the spheres up (:370), the image back (:385)
       "copy_h2d_count": it, "copy_h2d_B": lambda p: 48 * it(p),
       "copy_d2h_count": it, "copy_d2h_B": lambda p: 3 * WIDTH * HEIGHT * it(p),
       "copy_d2h_first_touch": lambda p: [3 * WIDTH * HEIGHT],   # img malloc'd in the ROI (ao.cu:407), never written: the first render maps its pages
       "free_calls": lambda p: 2 * it(p)}         # per render cudaFree of the image and the spheres (:386-387)
