"""block_scan: CUB BlockScan exclusive prefix sum of one 1024-int tile per thread block, 18 variants
(level1/block_scan/cuda/main.cu; params: grid_size, repeat). No floating point (int adds).

main.cu:321-344 runs Test<T, I, ALG>() for (T, I) in (1024,1) (512,2) (256,4) (128,8) (64,16) (32,32) and
ALG in RAKING, RAKING_MEMOIZE, WARP_SCANS: 18 instantiations of BlockPrefixSumKernel, all reported under
that one name. ROI (Level 1 rule): one BEGIN_SYNC .. END_SYNC entry per Test (:212-265): cudaMalloc d_in,
d_out (:217-218), the tile uploaded (:230), the golden poison of d_out (cudaMemset + cudaDeviceSynchronize
:243-245) carved out by EXCLUDE_BEGIN_SYNC (:238, whose device sync is inside the window) .. EXCLUDE_END
(:246), repeat launches on grid_size blocks of T threads (:250-256, launched at :253), cudaDeviceSynchronize
(:257), d_out (TILE + 1 ints) copied back (:264), END_SYNC (:265); the cudaFrees (:299-300) follow it.
Upstream's 100 warm-up launches are removed (:236).

Every block of every variant scans the same TILE = T x I = 1024 ints (:89-134): BlockLoad
WARP_TRANSPOSE (warp-striped 4-byte loads: per item a warp loads 32 consecutive ints, LDG.E x I in
the SASS), BlockStore WARP_TRANSPOSE (the same 1024 ints, STG.E x I) and thread 0 storing the aggregate at
d_out[1024] (:130-133). d_in and d_out are separate cudaMallocs (:217-218), so 256-byte aligned.

Footprint: every block reads the same 4 KiB tile, so a launch's footprint is 4096 bytes; the flushed DRAM
reads per launch are 8 KB to 7 MB (2026-11-03 counters, per variant): the kernels' 1.7-8 KB of SASS fetched
after the flush plus traffic that differs 100-fold between variants of the same shape and is not the tile.
"""

VARIANTS = 18
TILE = 1024

# device buffers (bytes), main.cu:217-218; allocated once per Test
ARRAYS = {"in": lambda p: 4 * TILE, "out": lambda p: 4 * (TILE + 1)}
ALLOCS = {"in": lambda p: VARIANTS, "out": lambda p: VARIANTS}


def launches(p):
    return VARIANTS * p["repeat"]


def blocks(p):
    return launches(p) * p["grid_size"]


# per block: 1024 ints loaded (128 sectors), 1024 stored (128 sectors), the aggregate (1 sector at byte 4096)
SECTORS_PER_BLOCK = TILE * 4 // 32 + TILE * 4 // 32 + 1

KERNELS = {
    "BlockPrefixSumKernel": {
        "where": "level1/block_scan/cuda/main.cu:86-134, launched at :253 by the 18 Test<> of :321-344",
        "launches": launches,
        "blocks": blocks,
        "ops": {},                                  # int adds
        "global_B": lambda p: blocks(p) * 32 * SECTORS_PER_BLOCK,
        "reads": ["in"],
        "writes": ["out"],
        "footprint_note": "all blocks read the same 4 KiB tile: the flushed DRAM reads (8 KB - 7 MB per launch) are "
                          "dominated by the kernels' code fetch and traffic unrelated to the tile",
    },
}

ROI = {"sync_calls": lambda p: VARIANTS * 3,       # per Test the EXCLUDE_BEGIN_SYNC device sync (:238), :257, END_SYNC
                                                   # (:265); the cudaDeviceSynchronize :245 is inside the excluded range
       "memcpy_calls": lambda p: VARIANTS * 2,     # per Test the tile up (:230), d_out back (:264)
       "copy_h2d_count": lambda p: VARIANTS, "copy_h2d_B": lambda p: VARIANTS * 4 * TILE,
       "copy_d2h_count": lambda p: VARIANTS, "copy_d2h_B": lambda p: VARIANTS * 4 * (TILE + 1),
       "free_calls": lambda p: 0}                  # cudaFree (:299-300) after each entry
