"""burrows_wheeler_transform: BWT of a random ATCG string by a bitonic sort of all its rotations
(level1/burrows_wheeler_transform/cuda/bwt.cu, common/main.cpp; params: string_length = N). No floating
point.

n = N: main.cpp:61-67 appends ETX = '\\0' (bwt.hpp:6) and passes the char* to bwt(std::string), whose
const char* constructor stops at that NUL, so the string the GPU sorts has N characters (the reconstruct
grid ceil(n / 256) = 156250 at N = 4e7 confirms n = N, not N + 1). table_size T = the power of two >= n
(bwt.cu:62-70); the T - n padding entries are -1 and compare without reading the text (:17-18).

ROI (Level 1 rule, main.cpp:79-82, BEGIN_SYNC .. END_SYNC around the whole bwt() call, bwt.cu:114-118 ->
bwt_with_suffix_array :59-107): cudaMalloc d_table (:76), generate_table on T / 256 blocks of 256 (:79-80),
cudaMalloc d_sequence (:83) and the text uploaded (:84); for k = 2, 4, .., T and j = k/2 .. 1 one
bitonic_sort_step on T / 256 blocks (:85-89): log2(T) (log2(T) + 1) / 2 launches; cudaMalloc
d_transformed_sequence (:92), one reconstruct_sequence on ceil(n / 256) blocks (:93-94), whose grid-stride
loop runs once per thread; the transform (n bytes, :97) and the table (4 T bytes, :101) copied back;
cudaFree d_table, d_sequence (:102-103; d_transformed_sequence is never freed). No synchronize call but
END_SYNC's: the synchronous cudaMemcpys order the host after the kernels.

Host work inside the ROI outside CUDA calls (nsys, 2026-11-10: 14.4 ms of 68.5 at N = 1e7, 54.1 ms of 322 at
4e7): five copies of n-byte std::strings into freshly allocated memory (page faults included) -- the
temporary std::string built from the char* (main.cpp:81, strlen + copy), the by-value parameter of
bwt_with_suffix_array (bwt.cu:115 -> :59), the transform string (:99), its copy into the returned pair
(:106) and the copy of data.first returned by bwt (:117, a member of a local: copied, not moved) -- plus the
frees of the host table and the strings (:104, :116, the destructors). In the trace: 6.0 / 22.3 ms before the
first cudaMalloc (two copies), 2.6 / 10.4 ms between the two copy-backs (one copy), 5.8 / 21.2 ms after the
cudaFrees (two copies and the frees). The registered inputs have the same T / n (2^24 / 1e7 = 2^26 / 4e7), so a
separate term for the 4 T-byte table free cannot be told apart from the n-byte copies: one term.
"""
from workloads import ceil_div


def table_size(p):
    t = 1
    while t < p["string_length"]:
        t *= 2
    return t


def sort_launches(p):
    lg = table_size(p).bit_length() - 1
    return lg * (lg + 1) // 2


def n(p):
    return p["string_length"]


# device buffers (bytes), bwt.cu:76, :83, :92
ARRAYS = {"table": lambda p: 4 * table_size(p), "sequence": n, "transformed": n}
ALLOCS = ["table", "sequence", "transformed"]
FREES = ["table", "sequence"]           # cudaFree d_table, d_sequence inside the ROI (bwt.cu:102-103)


KERNELS = {
    "generate_table": {
        "where": "level1/burrows_wheeler_transform/cuda/bwt.cu:9-14, launched at :80",
        "launches": lambda p: 1,
        "blocks": lambda p: ceil_div(table_size(p), 256),
        "ops": {},                                  # table[i] = i < n ? i : -1
        # the grid covers T exactly (T a power of two >= 256), so the grid-stride loop runs once per thread:
        # one coalesced 4-byte store per thread, 32 consecutive ints = 4 sectors per warp
        "global_B": lambda p: 32 * (table_size(p) // 8),
        "reads": [],
        "writes": ["table"],
        "footprint_note": "reads no array: its flushed DRAM reads are the kernel's code fetch only",
    },
    "bitonic_sort_step": {
        "where": "level1/burrows_wheeler_transform/cuda/bwt.cu:27-40 (compare_rotations :16-25), launched at :87",
        "launches": sort_launches,
        "blocks": lambda p: sort_launches(p) * ceil_div(table_size(p), 256),
        "ops": {},                                  # int index arithmetic, char compares
        # no global_B: compare_rotations (:16-25) reads the text until the first differing character and
        # the swap stores happen only where the comparison holds -- both follow the rand() text (srand(123),
        # main.cpp:61-65) and the order the network has reached. Instructions per block are data-dependent
        # for the same reason (longer common prefixes between nearly sorted rotations in later stages, the
        # padding fraction 1 - n / T differs per input), so the per-block constant is not guaranteed
        # every launch loads the whole table (each pair (i, i ^ j) belongs to one thread) and its T / 2
        # comparisons start at random text positions, touching every sector of the text (measured 1.0001 x)
        "reads": ["table", "sequence"],
        "writes": ["table"],                        # the swapped pairs only (data-dependent)
    },
    "reconstruct_sequence": {
        "where": "level1/burrows_wheeler_transform/cuda/bwt.cu:42-49, launched at :94",
        "launches": lambda p: 1,
        "blocks": lambda p: ceil_div(n(p), 256),
        "ops": {},
        # no global_B: table[i] (coalesced) and the 1-byte store (1 sector per warp) are exact, but
        # sequence[(n + table[i] - 1) % n] gathers through the suffix order of the text
        "reads": {"table": lambda p: 4 * n(p), "sequence": "all"},     # table[0 .. n-1], the text gathered
        "writes": ["transformed"],
    },
}

ROI = {"sync_calls": lambda p: 1,    # END_SYNC's (main.cpp:82) only
       "memcpy_calls": lambda p: 3,  # text up (bwt.cu:84), transform (:97) and table (:101) back
       "copy_h2d_count": lambda p: 1, "copy_h2d_B": n,
       "copy_d2h_count": lambda p: 2, "copy_d2h_B": lambda p: n(p) + 4 * table_size(p),
       "copy_d2h_first_touch": lambda p: [n(p), 4 * table_size(p)],   # both malloc'd in the ROI (bwt.cu:95, :77), never written
       "free_calls": lambda p: 2}    # cudaFree d_table, d_sequence (:102-103)

# host work inside the ROI outside CUDA calls (see the docstring): the bytes copied into new std::strings
HOST = {"string_copy_B": lambda p: 5 * n(p)}
HOST_WHERE = {"string_copy_B": "level1/burrows_wheeler_transform/common/main.cpp:81 (std::string from the char*), "
                               "cuda/bwt.cu:115 (by-value parameter of bwt_with_suffix_array), :99 (transform string), "
                               ":106 (make_pair copy), :117 (return data.first, copied); frees :104, :116"}
