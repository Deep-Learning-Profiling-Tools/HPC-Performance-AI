"""lud: blocked right-looking LU decomposition without pivoting, block size B = 16
(level1/lud/cuda/lud_kernel.cu, BLOCK_SIZE 16 at line 11; params: n).

ROI (Level 1 rule) lud.cu:154-167: cudaMalloc d_m (:155), upload the n x n matrix (:160), lud_cuda (:163),
the factors copied back (:165), END_SYNC (:167); cudaFree after the window (:173). lud_cuda's host loop,
lud_kernel.cu:199-205, with N = n / B blocks per side: for k = 0 .. N - 2 (i = k B)
  lud_diagonal  <<<1, B>>>                       factor the diagonal block
  lud_perimeter <<<N - k - 1, 2 B>>>             the row and column panels
  lud_internal  <<<(N - k - 1)^2, (B, B)>>>      the trailing update
and one more lud_diagonal for the last diagonal block.

Footprint (flushed DRAM reads, in whole 128-byte lines: after the flush DRAM moves whole lines; every
registered n is a multiple of 32, so every matrix row starts line-aligned). At step k (offset o = 16 k,
R = N - k - 1 trailing blocks), each 16-float (64-byte) block row lies inside one line:
  lud_diagonal   the diagonal block: 16 lines
  lud_perimeter  rows o .. o+15 from column o to the end (diagonal block + row panel, which share a line
                 when k is even): n / 32 - floor(k / 2) lines each; the 16 R column-panel rows one line
                 each (its other 64 bytes are not read, so the column panel costs 2 KB per block)
  lud_internal   rows o .. o+15 from column o + 16 (row panel): n / 32 - floor((k + 1) / 2) lines each;
                 the 16 R rows below from column o (column panel + trailing matrix): n / 32 - floor(k / 2)
Beyond the data every launch reads a constant few KB (the code and constant bank after the flush,
measured: lud_diagonal 9.2 - 11.0 KB on 2 KB of data, lud_perimeter 15.7 - 15.9 KB, lud_internal 3.7 KB):
it dominates lud_diagonal at every n and lud_perimeter at s256 / s2048 (61 % / 7.9 %), footprint_note.
"""
from workloads import sum_squares

B = 16
LINE = 128


def n(p):
    return p["n"]


def N(p):
    return p["n"] // B


# lud_diagonal, lud_kernel.cu:27-42: at step i (0 .. B-2) the B-1-i threads below the diagonal do
# i fmas and one division (column update), then i+1 fmas (row update).
DIAG_FMA = sum((B - 1 - i) * (2 * i + 1) for i in range(B - 1))       # 1240
DIAG_DIV = sum(B - 1 - i for i in range(B - 1))                       # 120


def _aligned(p):
    assert n(p) % 32 == 0, "matrix rows assumed to start 128-byte aligned (n a multiple of 32)"


def diagonal_lines(p):
    _aligned(p)
    return 16 * N(p)


def perimeter_lines(p):
    _aligned(p)
    return sum(16 * (n(p) // 32 - k // 2) + 16 * (N(p) - k - 1) for k in range(N(p) - 1))


def internal_lines(p):
    _aligned(p)
    return sum(16 * (n(p) // 32 - (k + 1) // 2) + 16 * (N(p) - k - 1) * (n(p) // 32 - k // 2)
               for k in range(N(p) - 1))


ARRAYS = {"m": lambda p: 4 * n(p) ** 2}       # d_m, lud.cu:155
ALLOCS = ["m"]

KERNELS = {
    "lud_diagonal": {
        "where": "level1/lud/cuda/lud_kernel.cu:15-55, launched at :200 and :205",
        "launches": lambda p: N(p),
        "blocks": lambda p: N(p),
        "ops": {"fma32": lambda p: N(p) * DIAG_FMA, "div32": lambda p: N(p) * DIAG_DIV},
        # loads the B x B block (:22-25), stores rows 1 .. B-1 (:50-54)
        "global_B": lambda p: N(p) * 4 * (B * B + (B - 1) * B),
        "read_B": lambda p: LINE * diagonal_lines(p),
        "write_B": lambda p: LINE * 15 * N(p),
        "footprint_note": "the 2 KB diagonal block is a sixth of what a launch reads: 9.2 - 11.0 KB per launch "
                          "more (the code, 488 SASS instructions = 7.8 KB, and the constant bank, fetched after "
                          "every flush)",
    },
    # lud_perimeter, lud_kernel.cu:132-145: per block, B threads do the row panel (sum_{i<B} i fmas each),
    # B threads the column panel (the same fmas plus B divisions each).
    "lud_perimeter": {
        "where": "level1/lud/cuda/lud_kernel.cu:57-165, launched at :201",
        "launches": lambda p: N(p) - 1,
        "blocks": lambda p: N(p) * (N(p) - 1) // 2,
        "ops": {"fma32": lambda p: N(p) * (N(p) - 1) // 2 * B * B * (B - 1),
                "div32": lambda p: N(p) * (N(p) - 1) // 2 * B * B},
        # loads the diagonal block, the row and the column panel (:67-97), stores B-1 panel rows and the
        # B column-panel rows (:149-163)
        "global_B": lambda p: N(p) * (N(p) - 1) // 2 * 4 * (3 * B * B + (B - 1) * B + B * B),
        "read_B": lambda p: LINE * perimeter_lines(p),
        "footprint_note": "a constant 15.7 - 15.9 KB per launch beyond the data (the code, 840 SASS instructions "
                          "= 13.4 KB, and the constant bank after the flush): 61 % of the data at s256 (R <= 15 "
                          "blocks per launch), 7.9 % at s2048, under 2 % from s8192 on",
    },
    # lud_internal, lud_kernel.cu:184-187: every thread of a B x B block does B fmas and one subtraction.
    "lud_internal": {
        "where": "level1/lud/cuda/lud_kernel.cu:167-190, launched at :203",
        "launches": lambda p: N(p) - 1,
        "blocks": lambda p: sum_squares(N(p) - 1),
        "ops": {"fma32": lambda p: sum_squares(N(p) - 1) * B ** 3,
                "add32": lambda p: sum_squares(N(p) - 1) * B ** 2},
        # loads one row-panel and one column-panel element and reads + writes one matrix element (:179-187)
        "global_B": lambda p: sum_squares(N(p) - 1) * 4 * 4 * B * B,
        "read_B": lambda p: LINE * internal_lines(p),
    },
}

ROI = {"sync_calls": lambda p: 1,              # only the END_SYNC marker's synchronize (lud.cu:167)
       "memcpy_calls": lambda p: 2,
       "copy_h2d_count": lambda p: 1, "copy_h2d_B": lambda p: 4 * n(p) ** 2,   # :160
       "copy_d2h_count": lambda p: 1, "copy_d2h_B": lambda p: 4 * n(p) ** 2,   # :165
       "free_calls": lambda p: 0}                # cudaFree(d_m) at :173, after the window
