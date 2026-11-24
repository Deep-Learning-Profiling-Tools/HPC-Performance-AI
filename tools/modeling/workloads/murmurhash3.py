"""murmurhash3: MurmurHash3_x64_128 of `keys` byte strings, one thread per key (level1/murmurhash3/cuda/
murmurhash3.cu; params: keys, repeat). Integer hashing only: no FLOPs.

Keys (murmurhash3.cu:154-175, before the ROI): glibc srand(3), key i has length[i] = rand() % 10000 bytes
(:164, one rand() call per key, nothing else draws), malloc'd separately (:165). total_length = sum of the
lengths, derived below by replaying glibc rand() (500108394 / 998504303 / 1999489753 bytes at 1e5 / 2e5 / 4e5
keys: the H2D bytes of the trace, exactly).

ROI (Level 1 rule, :178-236, BEGIN_SYNC .. END_SYNC, the sanity check :198-203 carved out by EXCLUDE): host
packing of the keys into 1-D arrays (:180-196: malloc of d_out, d_length, d_keys, the prefix sum of the
lengths :184-189, one memcpy per key into the freshly allocated d_keys :192-196); cudaMalloc + upload of the
packed keys (:206-207), the offsets (:210-211, numKeys + 1 ints) and the lengths (:214-215, numKeys ints into a
numKeys + 1 allocation); cudaMalloc of the output (:218); cudaDeviceSynchronize (:223); `repeat` launches
(:226-228) of MurmurHash3_x64_128_kernel on ceil(keys / 256) blocks of 256 threads (BLOCK_SIZE, :27,
:220-221); cudaDeviceSynchronize (:230); the 2 x uint64 hashes copied back (:235); END_SYNC (:236). The
frees (:256-269) follow the window. Thread i < keys hashes key i: its offset and length (:142), len / 16 rounds
of two 8-byte blocks read byte by byte (getblock64, :42-49, :76-88), the len & 15 tail bytes (:95-115), and
stores two uint64 (:128-129).

global_B is omitted: the per-warp loop trip count (the warp runs its longest key) and the sectors of the
per-lane byte loads (keys packed back to back, sectors shared only by short neighbouring keys) follow the
generated lengths, not the params. For the same reason the per-block instruction count is a statistical
constant (the mean over the warps' longest keys), not an exact one.

Footprint: every launch reads all packed key bytes, the offsets and the lengths once and writes the hashes.
The flushed DRAM reads exceed it by 3.5 / 4.6 / 5.7 % at 1e5 / 2e5 / 4e5 keys (2026-11-03 counters), growing
with the number of keys streamed concurrently (one 5 KB byte stream per thread, up to the whole grid resident):
lines of a stream evicted from the L2 before the thread has consumed them are fetched again; not modeled.

Host work (HOST): the packing (:184-196) is the ROI's host time outside CUDA calls. Clean runs (no profiler,
2026-11-10) spend 125 / 246 / 500 ms on it at 1e5 / 2e5 / 4e5 keys (the ROI minus the profiled run's CUDA
part): 0.25 ns per packed byte, linear. The profiled run that the HOST check reads (segments.outside_s) spends
126 / 566 / 1270 ms: the same at 1e5 keys, 2.3 / 2.5 x slower at 2e5 / 4e5 keys (its whole ROI is 861 / 1823 ms
against 541 / 1052 ms clean), so a one-term fit of it cannot pass. A per-key term (the prefix sum, the memcpy
calls) is not separable from the bytes over these inputs (5000 bytes per key on average in all three).
"""
from functools import lru_cache

from workloads import ceil_div

BLOCK = 256   # BLOCK_SIZE, murmurhash3.cu:27


class _GlibcRand:
    """glibc rand() after srand(seed): the TYPE_3 additive feedback generator of stdlib/random_r.c
    (r[i] = r[i-3] + r[i-31] mod 2^32, output r >> 1, the first 310 outputs discarded)."""

    def __init__(self, seed):
        r = [seed if seed else 1]
        for i in range(1, 31):
            hi, lo = divmod(r[i - 1], 127773)
            w = 16807 * lo - 2836 * hi
            r.append(w + 2147483647 if w < 0 else w)
        r += r[0:3]
        for i in range(34, 344):                     # discard 310 outputs
            r.append((r[i - 3] + r[i - 31]) & 0xFFFFFFFF)
        self.r = r[-34:]

    def __call__(self):
        r = self.r
        v = (r[-3] + r[-31]) & 0xFFFFFFFF
        r.append(v)
        del r[0]
        return v >> 1


@lru_cache(maxsize=None)
def total_length(keys):
    """Bytes of all keys: sum of rand() % 10000 over the keys after srand(3) (murmurhash3.cu:154, :164)."""
    g = _GlibcRand(3)
    return sum(g() % 10000 for _ in range(keys))


def reps(p):
    return p["repeat"]


def nk(p):
    return p["keys"]


# device buffers (bytes), murmurhash3.cu:206, :210, :214, :218
ARRAYS = {"keys": lambda p: total_length(nk(p)), "offsets": lambda p: 4 * (nk(p) + 1),
          "lengths": lambda p: 4 * (nk(p) + 1), "out": lambda p: 16 * nk(p)}
ALLOCS = ["keys", "offsets", "lengths", "out"]


KERNELS = {
    "MurmurHash3_x64_128_kernel": {
        "where": "level1/murmurhash3/cuda/murmurhash3.cu:132-143 (hash :63-130), launched at :227",
        "launches": reps,
        "blocks": lambda p: reps(p) * ceil_div(nk(p), BLOCK),
        "ops": {},
        # every key byte, offsets[0 .. keys-1] and lengths[0 .. keys-1] read once per launch
        "reads": {"keys": "all", "offsets": lambda p: 4 * nk(p), "lengths": lambda p: 4 * nk(p)},
        "writes": ["out"],
        "footprint_note": "flushed DRAM reads 3.5 / 4.6 / 5.7 % above the footprint at 1e5 / 2e5 / 4e5 keys: lines of "
                          "the per-thread byte streams evicted from the L2 before they are consumed are fetched again",
    },
}

ROI = {"sync_calls": lambda p: 3,      # cudaDeviceSynchronize (:223, :230) and END_SYNC's (:236)
       "memcpy_calls": lambda p: 4,    # uploads :207, :211, :215, the hashes back :235
       "copy_h2d_count": lambda p: 3,
       "copy_h2d_B": lambda p: total_length(nk(p)) + 4 * (nk(p) + 1) + 4 * nk(p),
       "copy_d2h_count": lambda p: 1, "copy_d2h_B": lambda p: 16 * nk(p),
       "copy_d2h_first_touch": lambda p: [16 * nk(p)],   # d_out malloc'd in the ROI (murmurhash3.cu:180), never written
       "free_calls": lambda p: 0}      # cudaFree (:266-269) after the window

# host packing inside the ROI (see the docstring): the key bytes copied into the freshly malloc'd d_keys
HOST = {"key_B": lambda p: total_length(nk(p))}
HOST_WHERE = {"key_B": "level1/murmurhash3/cuda/murmurhash3.cu:180-196 (malloc of the 1-D arrays, prefix sum of "
                       "the lengths :184-189, one memcpy per key into d_keys :194-196)"}
