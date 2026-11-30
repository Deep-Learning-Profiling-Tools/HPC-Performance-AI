"""binary_search: four variants of a batched binary search of float keys in a sorted float array
(level1/binary_search/cuda/main.cu; params: elements = aSize, repeat). No floating-point arithmetic:
the keys are only compared (FSETP), so every variant has zero FLOPs.

Data (main.cu:299-328): a[i] = i for aSize = elements values, zSize = 2 aSize queries z = rand() % N
(glibc srand(2)), N = aSize - 1 is the kernels' n.
ROI (Level 1 rule): five BEGIN_SYNC .. END_SYNC entries.
  set-up (:330-340)   cudaMalloc d_a, d_z, d_r (:335-337), a and z uploaded (:338-339)
  bs, bs2, bs3, bs4   each opened in bs*() (BEGIN_SYNC :134, :157, :180, :203): repeat launches on
                      ceil(zSize / 256) blocks of 256 threads (:131-132; launched at :137, :160, :183, :206),
                      cudaDeviceSynchronize (:139, :162, :185, :208); closed in main after the result r is
                      copied back (:351/:352, :359/:360, :367/:368, :375/:376)
The golden poison of d_r (hpcperf_poison_r, :346, :356, :364, :372) and verify() run between the entries.

Probes per query: kernel_BS (:24-36) halves [0, n) while high - low > 1; for n = 2^k - 1 (every
registered input: elements = 2^k) every path takes k = bit_length(n) steps, except the all-left path
(z < a[1], i.e. z = 0: k - 1 steps). kernel_BS2/3/4 (:47-60, :71-85, :98-119) find nbits = bit_length(n)
in a loop, probe a[2^(nbits-1)] once and then nbits - 1 times (BS2 skips the load when r == n).

Footprint: every launch reads z (8 aSize bytes) and probes a (4 aSize bytes) at data-dependent addresses
(2 aSize uniform keys reach every sector of a); it writes r. At 2^23 elements (a = 32 MiB) the flushed DRAM
reads match (1.005 x); from 2^25 elements a is 128 MiB, more than the 126.5 MiB L2: the top levels of the
search stay cached, but the deep probes land at random positions of a and sectors evicted since an earlier
query are read from DRAM again: 31 x the footprint at 2^25 and 88 x at 2^27 (2026-11-03 counters), a reuse the
footprint does not model.
"""
from workloads import ceil_div


def z_size(p):
    return 2 * p["elements"]


def grid(p):
    return ceil_div(z_size(p), 256)


def probes(p):
    """acc_a loads per query, the same for the four variants (see the module docstring)."""
    return (p["elements"] - 1).bit_length()


# device buffers (bytes), main.cu:335-337 (Real_t = float)
ARRAYS = {"a": lambda p: 4 * p["elements"], "z": lambda p: 4 * z_size(p), "r": lambda p: 8 * z_size(p)}
ALLOCS = ["a", "z", "r"]


def _variant(lines, launch_line):
    return {
        "where": f"level1/binary_search/cuda/main.cu:{lines}, launched at :{launch_line}",
        "launches": lambda p: p["repeat"],
        "blocks": lambda p: p["repeat"] * grid(p),
        # one thread per query does `probes` dependent probes plus the same number of nbits-loop steps
        # (BS2-4): the block is not the unit of work across inputs, the probe is
        "units": lambda p: p["repeat"] * z_size(p) * probes(p),
        "ops": {},
        # no global_B: z and r are coalesced (4 and 8 sectors per warp), but the acc_a probes gather at
        # addresses set by the rand() keys of the warp's 32 queries; their distinct-sector count needs the
        # 2^24 .. 2^28 glibc rand() values of the input and is not derived here
        "reads": ["a", "z"],
        "writes": ["r"],
        "footprint_note": "a (4 aSize B) is probed at data-dependent addresses; once it exceeds the 126.5 MiB L2 "
                          "(2^25 elements and up) its probes are re-read from DRAM within one launch: 31 x / 88 x "
                          "the footprint at 2^25 / 2^27, 1.005 x at 2^23",
    }


KERNELS = {
    "kernel_BS": _variant("16-37", 137),
    "kernel_BS2": _variant("39-61", 160),
    "kernel_BS3": _variant("63-86", 183),
    "kernel_BS4": _variant("88-120", 206),
}

ROI = {"sync_calls": lambda p: 1 + 4 * 2,      # set-up END_SYNC (:340); per variant :139/:162/:185/:208 + END_SYNC
       "memcpy_calls": lambda p: 2 + 4,         # uploads :338-339, one copy-back of r per variant
       "copy_h2d_count": lambda p: 2, "copy_h2d_B": lambda p: 4 * p["elements"] + 4 * z_size(p),
       "copy_d2h_count": lambda p: 4, "copy_d2h_B": lambda p: 4 * 8 * z_size(p),
       "free_calls": lambda p: 0}               # cudaFree (:389-391) after the last entry
