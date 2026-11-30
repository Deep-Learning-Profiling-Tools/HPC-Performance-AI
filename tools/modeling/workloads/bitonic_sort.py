"""bitonic_sort: oneAPI-sample bitonic sorting network over 2^n ints, one launch per (step, stage)
(level1/bitonic_sort/cuda/main.cu; params: exponent = n, elements = 2^n, k = seed). No floating point.

ROI (Level 1 rule, ParallelBitonicSort, main.cu:92-120, BEGIN_SYNC .. END_SYNC): cudaMalloc d_input (:94),
the array uploaded (:95), the network, cudaDeviceSynchronize (:114), the sorted array copied back (:119),
END_SYNC (:120); the cudaFree (:121) follows the window.
Host loop main.cu:100-112: for step = 0 .. n-1, stage = step .. 0, one launch of bitonic_sort on
size / 256 blocks of 256 threads (BLOCK_SIZE, :46; launched at :110): n (n + 1) / 2 launches, independent of
the data. Kernel (:48-83): the thread i in the first half of its seq_len = 2^(stage+1) sequence loads a[i]
and a[i + seq_len / 2] and swaps them when they are out of order for its direction.

Footprint: every launch reads every element once (each pair (i, i + seq_len / 2) belongs to one thread):
4 x 2^n bytes, measured 1.0003 / 1.0001 / 1.0000 x at n = 22 / 25 / 27 (2026-11-03 counters); the swap
stores follow the data.
"""

def n(p):
    return p["exponent"]


def launches(p):
    return n(p) * (n(p) + 1) // 2


# device buffer (bytes), main.cu:89, :94
ARRAYS = {"a": lambda p: 4 * 2 ** n(p)}
ALLOCS = ["a"]


KERNELS = {
    "bitonic_sort": {
        "where": "level1/bitonic_sort/cuda/main.cu:48-83, launched at :110",
        "launches": launches,
        "blocks": lambda p: launches(p) * (2 ** n(p) // 256),
        "ops": {},                                  # int compares and swaps
        # no global_B: the two loads per active thread are data-independent (8 sectors per active warp once
        # seq_len >= 64; 16 active lanes per warp below: 4 + 4 sectors at seq_len 2, 4, 8 and 2 + 2 at
        # 16, 32), but the two swap stores happen only where
        # the comparison holds, which follows the rand() % 1000 data (srand(k), :221-224) and the state of
        # the network at that stage: not derivable without sorting 2^22 .. 2^27 glibc rand() values
        "reads": ["a"],
        "writes": ["a"],                            # the swapped pairs only (data-dependent)
    },
}

ROI = {"sync_calls": lambda p: 2,    # cudaDeviceSynchronize (:114) and END_SYNC's (:120)
       "memcpy_calls": lambda p: 2,  # upload :95, copy-back :119
       "copy_h2d_count": lambda p: 1, "copy_h2d_B": lambda p: 4 * 2 ** n(p),
       "copy_d2h_count": lambda p: 1, "copy_d2h_B": lambda p: 4 * 2 ** n(p),
       "free_calls": lambda p: 0}    # cudaFree (:121) after the window
