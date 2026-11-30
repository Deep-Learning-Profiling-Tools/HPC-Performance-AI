"""aes: Hetero-Mark AES-256 ECB encryption, one thread per 16-byte AES block (level1/aes/cuda/aes_cuda_benchmark.cu,
common/aes_benchmark.cc; params: plaintext_mib, key_bytes = 32). The plaintext is N = plaintext_mib x 2^20 bytes
(data/gen_input.py writes 2 hex characters per byte; LoadPlaintext reads file_size / 2 bytes,
aes_benchmark.cc:58-63).

ROI (Level 1 rule): cudaFree(0) before (aes_cuda_benchmark.cu:41); BEGIN_SYNC in AesBenchmark::Initialize after
the plaintext and the key are loaded (aes_benchmark.cc:46); then InitiateCiphertext (:47 -> :95-98: malloc N bytes
and memcpy the plaintext into them, host), three cudaMalloc (aes_cuda_benchmark.cu:44-46: ciphertext N, expanded
key 240 B, S-box 256 B); BenchmarkRunner::Run (common/benchmark_runner.cc:56-59, repeat_time_ = 1,
benchmark_runner.h:105) calls Run() once (aes_cuda_benchmark.cu:173-193): ExpandKey on the host (:174,
aes_benchmark.cc:233-256: 52 words), three uploads (plaintext, expanded key, S-box, :176-179), one launch of
aes_cuda on N / 16 / 64 blocks of 64 threads (:181-187), the ciphertext copied back (:189), the activity
logger's summary line written to stderr (:192, common/cpu_gpu_activity_logger.h:120-123); END_SYNC
(benchmark_runner.cc:59). No in-process warm-up (removed, benchmark_runner.cc:49-53).

Kernel (:146-171): each thread loads its 16 state bytes (16 byte loads), AddRoundKey with round key 0, 13 rounds
of SubBytes / ShiftRows / MixColumns / AddRoundKey, a last SubBytes / ShiftRows / AddRoundKey(14), 16 byte stores.
Per warp: 16 + 15 x 16 key-byte + 14 x 16 S-box loads = 480 LDG (Nsight Compute ld_global 983040 / 2048 warps
at 1 MiB) and 16 STG. No floating point.
"""

AES_BLOCK = 16           # bytes per AES block = per thread (aes_benchmark.h:52-53)
T = 64                   # threads per block (aes_cuda_benchmark.cu:184)
EXP_KEY_B = 240          # kExpandedKeyLengthInBytes, 60 words (aes_benchmark.h:54-56)
SBOX_B = 256             # S-box bytes (:46, :179)


def text_B(p):
    return p["plaintext_mib"] << 20


def warps(p):
    return text_B(p) // AES_BLOCK // 32


# device buffers (bytes), aes_cuda_benchmark.cu:44-46
ARRAYS = {"ciphertext": text_B, "key": lambda p: EXP_KEY_B, "sbox": lambda p: SBOX_B}
ALLOCS = ["ciphertext", "key", "sbox"]                # all three cudaMalloc'd inside the ROI (:44-46)

# Sector bytes per warp (32 B x distinct 32-byte sectors per warp-level access):
#   16 state-byte loads + 16 stores: lanes 16 B apart (input[tid * 16 + i], :152 / :169) -> 512 B span, 16 sectors each
#   240 expanded-key byte loads (15 AddRoundKey x 16, :50-66): warp-uniform address -> 1 sector each
#   224 S-box lookups (14 SubBytes x 16, :69-86): s[state[i]] over a 256-byte table = 8 sectors; the lanes' bytes
#   decide how many of the 8 a lookup touches -> at most 8 (an upper bound). For random state bytes the expected
#   count is 8 (1 - (7/8)^32) = 7.888, and the bound / expectation ratio 0.9902 is what the 1 MiB counters
#   measure (80608 B per warp vs the 81408 B bound).
SECTORS_PER_WARP_BOUND = 16 * 16 + 16 * 16 + 15 * 16 + 14 * 16 * 8

KERNELS = {
    "aes_cuda": {
        "where": "level1/aes/cuda/aes_cuda_benchmark.cu:146-171 (device helpers :49-144), launched at :187",
        "launches": lambda p: 1,
        "blocks": lambda p: text_B(p) // AES_BLOCK // T,          # num_blocks / 64.00, truncated (:181-183)
        "ops": {},                                                # XOR / shifts / table lookups only
        "global_B": lambda p: warps(p) * 32 * SECTORS_PER_WARP_BOUND,
        "global_B_bound": "upper",                                # S-box lookups: data-dependent sectors
        "reads": ["ciphertext", "key", "sbox"],                   # the plaintext (uploaded into ciphertext),
        "writes": ["ciphertext"],                                 # the round keys and the S-box, all of them
    },
}

ROI = {"sync_calls": lambda p: 1,       # END_SYNC's cuCtxSynchronize (benchmark_runner.cc:59); no sync in Run()
       "memcpy_calls": lambda p: 4,     # :176-179 uploads, :189 copy-back
       "copy_h2d_count": lambda p: 3, "copy_h2d_B": lambda p: text_B(p) + EXP_KEY_B + SBOX_B,
       "copy_d2h_count": lambda p: 1, "copy_d2h_B": text_B,
       "free_calls": lambda p: 0}       # cudaFree in Cleanup (:195-199), after the window

# Host work inside the ROI outside every CUDA call (nsys: 45-57 % of the window).
HOST = {
    "ciphertext_B": text_B,             # InitiateCiphertext: malloc(N) + memcpy of the plaintext into it
    "fixed": lambda p: 1,               # per Run(): ExpandKey, the logger's stderr summary line, loop overhead
}
HOST_WHERE = {
    "ciphertext_B": "level1/aes/common/aes_benchmark.cc:47 -> :95-98 (malloc(text_length_) + memcpy, first touch of "
                    "a fresh N-byte buffer); the gap before the first cudaMalloc in the trace: 660 / 999 / 4015 us at "
                    "1 / 4 / 16 MiB: the code does the same work per byte, but the first touch costs 2.6x more per "
                    "byte at 1 MiB than at 4-16 MiB (host allocator / page faulting, not modeled; the fit's worst "
                    "residual, -21 % at 1 MiB, is this)",
    "fixed": "level1/aes/cuda/aes_cuda_benchmark.cu:174 (ExpandKey, aes_benchmark.cc:233-256, 52 words, ~15 us gap "
             "before the first cudaMemcpy) and :192 (cpu_gpu_activity_logger.h:120-123, one std::cerr line, ~50-60 us "
             "gap before END_SYNC)",
}
