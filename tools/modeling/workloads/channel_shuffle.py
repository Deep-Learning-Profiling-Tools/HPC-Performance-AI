"""channel_shuffle: Caffe2 channel shuffle of float tensors in NHWC and NCHW layout, a sweep of 12
tensor shapes (level1/channel_shuffle/cuda/main.cu; params: group = G, width = W, height = H, repeat).
Pure data movement: no FLOPs.

main (main.cu:143-219): for N in {1, 4, 16, 64} and C in {32, 128, 512} (numel = N C W H, at most
2.13e9 < 2^31 for the registered inputs) two ROI entries (Level 1 rule), 24 in all. HxW = W H.
  entry 1 (:151-174)  cudaMalloc d_X, d_Y (:152-153), the input (its generation :162-165 excluded) uploaded
                      (:170), ChannelShuffleNHWC (:172: `repeat` launches :94-106, cudaDeviceSynchronize :108),
                      d_Y copied back (:173)
  entry 2 (:192-195)  ChannelShuffleNCHW (:193: `repeat` launches :63-67, cudaDeviceSynchronize :75), d_Y
                      copied back (:194)
The cudaFrees (:213-214) follow entry 2.
  NHWC (:33-49, launched at :96-97 / :100-101 / :104-105): N HxW blocks of 256 threads, one per pixel; the
    instantiation by C (kSharedSize 32 / 128 / 512) shares the demangled name. Each block loads its C
    contiguous floats into shared memory and stores them permuted to the same C contiguous floats.
  NCHW (:13-31, launched at :66-67; N <= 65536 so always kNFirst = false): grid (S, N, C) with
    S = ceil(HxW / 256) (:59, :64); thread offset = s 256 + tid < HxW copies one float of plane
    n C + g K + k to plane n C + z (z = blockIdx.z, g = z % G, k = z / G): over z every plane is read
    once and written once.

Global sectors, from the SASS of build/channel_shuffle/cuda/channel_shuffle_cuda (cuobjdump, nvcc 13.2,
sm_100: one scalar LDG.E.CONSTANT and one STG.E per element in both kernels): NHWC blocks start at
4 C bx bytes (128-byte aligned): C / 8 sectors loaded and C / 8 stored per block. NCHW: per plane p the
warps cover offsets [32 w, 32 w + 32) from byte 4 p HxW, which is 32-byte aligned only when HxW is a
multiple of 8 (224^2 is, 255^2 is not: then a run of 32 floats touches 5 sectors), and the last warp
of a plane is partial; lanes beyond HxW do not access. Loads and stores cover the same planes.

Footprint: every launch of either kernel reads its configuration's whole input (4 N C HxW bytes) once and
writes the whole output (measured 1.0002 x, 2026-11-03 counters). Each configuration allocates its own d_X,
d_Y: the arrays below are per (N, C).
"""
from workloads import ceil_div, contiguous_sectors

NS = (1, 4, 16, 64)          # main.cu:143
CS = (32, 128, 512)          # main.cu:144
T = 256                      # NUM_THREADS, main.cu:10


def hw(p):
    return p["width"] * p["height"]


def reps(p):
    return p["repeat"]


def configs():
    return [(n, c) for n in NS for c in CS]


def config_bytes(p, n, c):
    return 4 * n * c * hw(p)


# device buffers (bytes), main.cu:152-153, one pair per (N, C) configuration
ARRAYS = {f"{a}.N{n}.C{c}": (lambda p, n=n, c=c: config_bytes(p, n, c)) for a in ("X", "Y") for n in NS for c in CS}
ALLOCS = list(ARRAYS)


def plane_sectors(n_el, start):
    full, tail = divmod(n_el, 32)
    return full * contiguous_sectors(32, 4, start) + (contiguous_sectors(tail, 4, start) if tail else 0)


def nchw_sectors(p):
    """Loads + stores of one launch of every (N, C) configuration."""
    HW = hw(p)
    by_res = [plane_sectors(HW, (4 * r * HW) % 32) for r in range(8)]   # 4 p HW mod 32 depends on p mod 8
    tot = 0
    for n, c in configs():
        planes = n * c
        tot += 2 * sum(by_res[r] * len(range(r, planes, 8)) for r in range(8))
    return tot


def nhwc_sectors(p):
    tot = 0
    for n, c in configs():
        assert (4 * c) % 32 == 0
        per_block = sum(contiguous_sectors(min(32, c - i), 4) for i in range(0, c, 32))
        tot += 2 * n * hw(p) * per_block
    return tot


def elements(p):
    return sum(n * c for n, c in configs()) * hw(p)


def all_configs_B(p):
    """repeat launches per configuration, each reading (or writing) that configuration's tensor once."""
    return reps(p) * sum(config_bytes(p, n, c) for n, c in configs())


KERNELS = {
    "ChannelShuffleNHWCKernel": {
        "where": "level1/channel_shuffle/cuda/main.cu:33-49, launched at :96-97, :100-101, :104-105",
        "launches": lambda p: reps(p) * len(configs()),
        "blocks": lambda p: reps(p) * sum(n for n, _ in configs()) * hw(p),
        "units": lambda p: reps(p) * elements(p),           # one unit = one float moved
        "ops": {},
        "global_B": lambda p: reps(p) * 32 * nhwc_sectors(p),
        "read_B": all_configs_B,                            # X.N*.C* of the launch's configuration
        "write_B": all_configs_B,                           # Y.N*.C*
    },
    "ChannelShuffleNCHWKernel": {
        "where": "level1/channel_shuffle/cuda/main.cu:13-31, launched at :66-67",
        "launches": lambda p: reps(p) * len(configs()),
        "blocks": lambda p: reps(p) * ceil_div(hw(p), T) * sum(n * c for n, c in configs()),
        "units": lambda p: reps(p) * elements(p),
        "ops": {},
        "global_B": lambda p: reps(p) * 32 * nchw_sectors(p),
        "read_B": all_configs_B,
        "write_B": all_configs_B,
    },
}

ROI = {"sync_calls": lambda p: 4 * len(configs()),     # per configuration :108 + END_SYNC (:174), :75 + END_SYNC (:195)
       "memcpy_calls": lambda p: 3 * len(configs()),   # per configuration X up (:170), Y back twice (:173, :194)
       "copy_h2d_count": lambda p: len(configs()),
       "copy_h2d_B": lambda p: sum(config_bytes(p, n, c) for n, c in configs()),
       "copy_d2h_count": lambda p: 2 * len(configs()),
       "copy_d2h_B": lambda p: 2 * sum(config_bytes(p, n, c) for n, c in configs()),
       "copy_d2h_first_touch": lambda p: [config_bytes(p, n, c) for n, c in configs()],   # h_Y malloc'd per configuration (main.cu:167), never written: the NHWC copy (:173) maps it, the NCHW copy (:194) reuses it
       "free_calls": lambda p: 0}                      # cudaFree (:213-214) after entry 2 of each configuration
