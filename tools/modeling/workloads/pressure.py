"""pressure: PRESSURE from the RAJA Performance Suite, Base_CUDA variant (level1/pressure/cuda/main.cu;
params: size = n, reps; doubles).

ROI (Level 1 rule, main.cu:103-126): cudaMalloc compression, bvc, p_new, e_old, vnewc (:105-109), five
uploads (:110-114), per repetition pressurecalc1 and pressurecalc2, each on ceil(n / 256) blocks of 256
threads (:116-121), cudaDeviceSynchronize (:123), p_new and bvc copied back (:124-125), END_SYNC (:126).

pressurecalc1 (:26-35, body :14-15): bvc[i] = cls * (compression[i] + 1.0): one add, one mul
(SASS: DADD, DMUL); one load, one store.
pressurecalc2 (:37-48, body :17-21): p_new[i] = bvc[i] * e_old[i] (one mul) and three compare/selects,
no further FP ops. The SASS loads bvc and e_old, stores p_new, then loads vnewc (it may alias p_new, so
it is read after the store) and stores p_new a SECOND time only when vnewc[i] >= eosvmax or the
result is < pmin. With the registered size inputs' data that second store happens for every element:
vnewc[i] = 0.2 (i + 1.1) / (i + 1.12345) (initData, init count 4, rp_common.hpp:53-60) is >= eosvmax =
0.2 * 1.1 / 1.12345 (init count 8, :96-101) for every i (equal at i = 0, increasing in i), as the
probe comment at main.cu:56-57 states. Each repetition recomputes the same values (bvc from
compression, p_new from bvc, e_old, vnewc; none of those inputs is written), so every launch is alike.

Data-dependent: the registry's probe inputs (probe-randvalue, probe-cutoffs: vnewc from
initDataRandValue) skip the second store for part of the elements, and problem.py drops their
non-numeric `probe_data`, so their params equal size1000000's: global_B below holds for the size
inputs only (the probes are not timing inputs). FLOPs and launches hold for all inputs.
"""
from workloads import ceil_div, contiguous_sectors

T = 256


def reps(p):
    return p["reps"]


def G(p):
    return ceil_div(p["size"], T)


def stream_sectors(n, elem=8):
    """n consecutive elements accessed by consecutive threads, 32 per warp, base 32-byte aligned."""
    full, tail = divmod(n, 32)
    return full * contiguous_sectors(32, elem) + (contiguous_sectors(tail, elem) if tail else 0)


KERNELS = {
    "pressurecalc1": {
        "where": "level1/pressure/cuda/main.cu:26-35, launched at :118",
        "launches": reps,
        "blocks": lambda p: reps(p) * G(p),
        "ops": {"add64": lambda p: reps(p) * p["size"], "mul64": lambda p: reps(p) * p["size"]},
        # compression[i] loaded, bvc[i] stored
        "global_B": lambda p: reps(p) * 32 * 2 * stream_sectors(p["size"]),
        "reads": ["compression"],
        "writes": ["bvc"],
    },
    "pressurecalc2": {
        "where": "level1/pressure/cuda/main.cu:37-48, launched at :119",
        "launches": reps,
        "blocks": lambda p: reps(p) * G(p),
        "ops": {"mul64": lambda p: reps(p) * p["size"]},
        # bvc, e_old, vnewc loaded; p_new stored twice (the clamp store runs for every element of the
        # size inputs, see above)
        "global_B": lambda p: reps(p) * 32 * 5 * stream_sectors(p["size"]),
        "reads": ["bvc", "e_old", "vnewc"],
        "writes": ["p_new"],
    },
}

# device buffers (bytes), main.cu:98, :104-109
NAMES = ("compression", "bvc", "p_new", "e_old", "vnewc")
ARRAYS = {a: (lambda p: 8 * p["size"]) for a in NAMES}
ALLOCS = list(NAMES)                   # all cudaMalloc'd inside the ROI (:105-109)

ROI = {"sync_calls": lambda p: 2,      # :123 cudaDeviceSynchronize + END_SYNC's (:126; BEGIN_SYNC syncs before the window)
       "memcpy_calls": lambda p: 7,    # :110-114 uploads, :124-125 copy-back
       "copy_h2d_count": lambda p: 5, "copy_h2d_B": lambda p: 5 * 8 * p["size"],
       "copy_d2h_count": lambda p: 2, "copy_d2h_B": lambda p: 2 * 8 * p["size"],
       "free_calls": lambda p: 0}      # cudaFree at :129-130, after the window
