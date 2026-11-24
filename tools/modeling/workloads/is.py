"""is: NPB IS (integer sort, bucket-free counting ranks), NPB-GPU CUDA port (level1/is/cuda/is.cu; params:
TOTAL_KEYS_LOG_2 and MAX_KEY_LOG_2 of the class, is.cu:108-133 via problem.IS_CLASSES: A 23 / 19, B 25 / 21,
C 27 / 23). NUM_KEYS = 2^TOTAL_KEYS_LOG_2, MAX_KEY = 2^MAX_KEY_LOG_2 (:145-151), MAX_ITERATIONS 10 (:154),
TEST_ARRAY_SIZE 5 (:155); INT_TYPE int. IS_THREADS_PER_BLOCK_ON_RANK 512 in all three class headers (a
launch-configuration #define, not in the params) -> T = 512.

ROI (Level 1 rule, is.cu:393-435): setup_gpu (:394, :1023-1152: 9 cudaMalloc at :1140-1148, the test index
and rank arrays uploaded at :1150-1151); the key generation create_seq_gpu (:401-402, its kernel and its
cudaDeviceSynchronize at :518) is excluded from the window (HPCPERF_ROI_EXCLUDE_BEGIN_SYNC :400, whose
synchronize runs inside the window, tools/timing/roi/hpcperf_roi.h:341; EXCLUDE_END :403); the
passed_verification counter uploaded (:414); rank_gpu(iteration) for iteration = 1 .. 10 (:424-427; NPB's
untimed start-up iteration rank_gpu(1) is removed, :408-409); timer_stop (:431, cudaDeviceSynchronize at
common/c_timers.cu:90); the counter copied back (:434); HPCPERF_ROI_END_SYNC (:435). full_verify and the
frees (release_gpu :506) run after the window. Each rank_gpu (:728-785, configuration setup_gpu :1089-1121)
is seven launches in order, without synchronization or copy; rank_gpu_kernel_7 is NPB's partial
verification of the iteration, inside the ROI as in NPB's own timer:
  rank_gpu_kernel_1 <<<1, 1>>>                     two key_array stores, the 5 test keys (unrolled)
  rank_gpu_kernel_2 <<<MAX_KEY / T, T>>>           key_buff1 = 0
  rank_gpu_kernel_3 <<<NUM_KEYS / T, T>>>          atomicAdd(&key_buff1[key], 1) per key (the histogram)
  rank_gpu_kernel_4 <<<G, T, 2 T 4 B>>>            per block a factor = MAX_KEY / G slice in chunks of T:
                                                   Hillis-Steele scan in shared memory + the running carry
  rank_gpu_kernel_5 <<<1, T, 2 T 4 B>>>            scan of the G block sums
  rank_gpu_kernel_6 <<<G, T>>>                     adds the scanned block sum to the slice
  rank_gpu_kernel_7 <<<1, 1>>>                     partial verification of the 5 test keys
with G = min(T^2, MAX_KEY) / T = 512 for A, B, C, so every block of 4 / 6 handles I = MAX_KEY / T^2 chunks
(2, 8, 32). No floating point in any kernel ("ops" empty; nvcc's HFMA2 constant moves are the INFO case).

global_B (32 B x sectors, read from the SASS; one thread: one sector per access):
  1: 2 stores + 5 x (test_index load, key load, partial_verify store) = 17 sectors.
  2: MAX_KEY ints stored, 32 per warp: MAX_KEY / 8 sectors.
  3: omitted -- the atomic's address is the key (random data): its distinct sectors per warp are data.
  4: per chunk 16 warps load and store 32 ints each (4 + 4 sectors) and, except in a block's first chunk
     (the load is predicated off), load destiny[i-1] at a warp-uniform address (1); per block thread 0
     loads destiny[end-1] and stores sum[block] (2).
  5: T ints loaded and stored: 2 x T / 8.
  6: per warp the block's offset (1 sector, loaded once per thread before the loop), per chunk 16 warps
     load + store 32 ints each (4 + 4).
  7: per test key k = partial_verify_vals[i] (1), and when 0 < k <= NUM_KEYS - 1: key_buff[k-1] and
     test_rank_array[i] (2); then the passed counter load + store (2): 17 sectors when all five keys are in
     range, which a SUCCESSFUL partial verification (5 per iteration) implies.
Per-unit constants: kernels 4 and 6 are counted per chunk (I G per launch). Their blocks also do a fixed
prologue (the integer division MAX_KEY / number_of_blocks, the shared zero) once per block: shared-memory
wavefronts per chunk stay within ~2 % from I = 2 to 32 (kernel 4: 448 per chunk + 16 per block), instructions
per chunk do not (per warp, SASS: kernel 4's prologue ~40 instructions against ~120 per chunk, kernel 6's ~38
against 9); neither blocks nor chunks make them constant across the classes.

Footprint (sectors of the arrays each launch reads at least once): 3 reads the keys and, through the
atomics, key_buff1; 4 reads key_buff1; 6 reads key_buff1 and the G block sums; 1, 5 and 7 read a few
sectors (the test indices / keys, the T block sums, the test ranks) and 2 reads nothing. Every launch also
reads ~2.6-3.6 KB from DRAM that is no array of the program (rank_gpu_kernel_2, which reads no array,
measures 2636.8 B per launch in every class: after the flush the launch's code and parameters come from
DRAM), so the footprints of 1, 2, 5 and 7 are INFO (footprint_note), the others PASS.
"""
from workloads import ceil_div

T = 512                 # IS_THREADS_PER_BLOCK_ON_RANK, cuda/npbparams.hpp and inputs/npbparams.{A,C}.hpp
ITER = 10               # MAX_ITERATIONS, is.cu:154
TEST = 5                # TEST_ARRAY_SIZE, is.cu:155
SECTOR = 32
FIXED_NOTE = ("a footprint of a few sectors: the ~2.6-3.6 KB every launch reads from DRAM after the flush "
              "(code, parameters; 2636.8 B per launch for rank_gpu_kernel_2, which reads no array) dominate")


def nkeys(p):
    return 2 ** p["TOTAL_KEYS_LOG_2"]


def maxkey(p):
    return 2 ** p["MAX_KEY_LOG_2"]


def G(p):
    """blocks_per_grid_on_rank_4 / _6, is.cu:1104-1120."""
    return ceil_div(min(T * T, maxkey(p)), T)


def chunks(p):
    """Chunks of T keys per launch of kernel 4 / 6: G blocks x (MAX_KEY / G) / T."""
    assert maxkey(p) % (G(p) * T) == 0, "the slice loop assumes whole chunks per block"
    return maxkey(p) // T


# device buffers (bytes), is.cu:1126-1135 (SIZE_OF_BUFFERS = NUM_KEYS, :152)
ARRAYS = {"key_array": lambda p: 4 * nkeys(p), "key_buff1": lambda p: 4 * maxkey(p),
          "key_buff2": lambda p: 4 * nkeys(p), "index_array": lambda p: 4 * TEST, "rank_array": lambda p: 4 * TEST,
          "partial_verify_vals": lambda p: 4 * TEST, "passed_verification": lambda p: 4,
          "key_scan": lambda p: 4 * maxkey(p), "sum": lambda p: 4 * T}
ALLOCS = list(ARRAYS)          # all nine cudaMalloc'd in setup_gpu inside the ROI (:1140-1148)


def k4_sectors(p):
    g, c = G(p), chunks(p)
    w = T // 32
    return c * w * 8 + (c - g) * w + 2 * g


def k6_sectors(p):
    return G(p) * (T // 32) + chunks(p) * (T // 32) * 8


KERNELS = {
    "rank_gpu_kernel_1": {
        "where": "level1/is/cuda/is.cu:787-806, launched at :730",
        "launches": lambda p: ITER, "blocks": lambda p: ITER, "ops": {},
        "global_B": lambda p: ITER * 32 * 17,
        # test_index_array (one sector), the 5 test keys key_array[test_index[i]] (a sector each)
        "reads": {"index_array": "all", "key_array": lambda p: TEST * SECTOR},
        "writes": {"key_array": lambda p: 2 * SECTOR, "partial_verify_vals": "all"},
        "footprint_note": FIXED_NOTE,
    },
    "rank_gpu_kernel_2": {
        "where": "level1/is/cuda/is.cu:808-812, launched at :739",
        "launches": lambda p: ITER, "blocks": lambda p: ITER * ceil_div(maxkey(p), T), "ops": {},
        "global_B": lambda p: ITER * 32 * maxkey(p) // 8,
        "reads": [], "writes": ["key_buff1"],
        "footprint_note": "reads no array: " + FIXED_NOTE,
    },
    "rank_gpu_kernel_3": {
        "where": "level1/is/cuda/is.cu:814-830, launched at :745",
        "launches": lambda p: ITER, "blocks": lambda p: ITER * ceil_div(nkeys(p), T), "ops": {},
        # global_B omitted: atomics at key-valued addresses (data)
        # the keys, and key_buff1 through the atomics (every sector that holds a drawn key: all but a few at
        # the tails of the key distribution)
        "reads": ["key_array", "key_buff1"], "writes": ["key_buff1"],
    },
    "rank_gpu_kernel_4": {
        "where": "level1/is/cuda/is.cu:832-862, launched at :752",
        "launches": lambda p: ITER, "blocks": lambda p: ITER * G(p), "ops": {},
        "units": lambda p: ITER * chunks(p),
        # a per-block prologue plus the per-chunk loop over the block's MAX_KEY / G slice
        "inst_terms": {"blocks": lambda p: ITER * G(p), "chunks": lambda p: ITER * chunks(p)},
        "global_B": lambda p: ITER * 32 * k4_sectors(p),
        "reads": ["key_buff1"], "writes": ["key_buff1", "sum"],     # source == destiny (is.cu:754-755)
    },
    "rank_gpu_kernel_5": {
        "where": "level1/is/cuda/is.cu:864-884, launched at :761",
        "launches": lambda p: ITER, "blocks": lambda p: ITER, "ops": {},
        "global_B": lambda p: ITER * 32 * 2 * T // 8,
        "reads": ["sum"], "writes": ["sum"],                        # source == destiny (is.cu:763-764)
        "footprint_note": FIXED_NOTE,
    },
    "rank_gpu_kernel_6": {
        "where": "level1/is/cuda/is.cu:886-898, launched at :769",
        "launches": lambda p: ITER, "blocks": lambda p: ITER * G(p), "ops": {},
        "units": lambda p: ITER * chunks(p),
        # a per-block prologue plus the per-chunk loop over the block's MAX_KEY / G slice
        "inst_terms": {"blocks": lambda p: ITER * G(p), "chunks": lambda p: ITER * chunks(p)},
        "global_B": lambda p: ITER * 32 * k6_sectors(p),
        "reads": ["key_buff1", "sum"], "writes": ["key_buff1"],     # sum[blockIdx.x], G = T blocks
    },
    "rank_gpu_kernel_7": {
        "where": "level1/is/cuda/is.cu:900-1009, launched at :777",
        "launches": lambda p: ITER, "blocks": lambda p: ITER, "ops": {},
        "global_B": lambda p: ITER * 32 * 17,
        # partial_verify_vals, key_buff1[k - 1] of the 5 test keys (a sector each), test_rank_array, the counter
        "reads": {"partial_verify_vals": "all", "key_buff1": lambda p: TEST * SECTOR, "rank_array": "all",
                  "passed_verification": "all"},
        "writes": ["passed_verification"],
        "footprint_note": FIXED_NOTE,
    },
}

ROI = {"sync_calls": lambda p: 3,        # EXCLUDE_BEGIN_SYNC (:400), timer_stop (:431 -> common/c_timers.cu:90), END_SYNC (:435)
       "memcpy_calls": lambda p: 4,      # :1150-1151 (setup_gpu), :414, :434; create_seq_gpu copies nothing
       "copy_h2d_count": lambda p: 3, "copy_h2d_B": lambda p: 2 * 4 * TEST + 4,
       "copy_d2h_count": lambda p: 1, "copy_d2h_B": lambda p: 4,
       "free_calls": lambda p: 0}        # release_gpu (:506) runs after the window
