"""energy: ENERGY from the RAJA Performance Suite, Base_CUDA variant (level1/energy/cuda/main.cu;
params: size = n, reps; doubles).

ROI (Level 1 rule, main.cu:226-258): per array of ENERGY_ARRAYS (:152-155, 15 doubles arrays of n) a
cudaMalloc and an upload (:230-233), then per repetition energycalc1 .. energycalc6, each on ceil(n / 256)
blocks of 256 threads (:235-253), cudaDeviceSynchronize (:255), e_new and q_new copied back (:256-257),
END_SYNC (:258).

Data (setUp :175-202, initData rp_common.hpp:53-60 / :96-101, factor 0.2 at even and 0.1 at odd init
counts; r(i) = (i + 1.1) / (i + 1.12345) in [0.979, 1)): delvc = 0.2 r > 0 for every i, so every
`delvc > 0` test takes the cheap branch (q_new = 0 in body 2, q_tilde = 0 in body 5, nothing in body 6);
the division / sqrt branches never run. Per element, e_new after body 4 is 0.2 r + 0.04 r^2 in
[0.234, 0.24), above e_cut = 0.196 and emin = 0.098 (no clamp), and after body 5 is 0.2 r - 0.03 r^2 in
[0.167, 0.17), below e_cut, so it is set to 0 and then to emin (the probe comment at :165-167 says the
same). No kernel writes an array that body 1 reads, so every repetition is alike.

Per element, from the SASS of the build (cuobjdump; nvcc contracts a * b + c into one DFMA):
  energycalc1 (:14-16)  e_old - 0.5 delvc (p_old + q_old) + 0.5 work: add, mul, 2 fma; 5 loads, 1 store
  energycalc2 (:18-32)  delvc > 0: load delvc, store q_new = 0; no FP op
  energycalc3 (:34-37)  2 add, 2 mul, 2 fma; loads e_new delvc p_old q_old pHalfStep q_new, 1 store
  energycalc4 (:39-42)  e_new += 0.5 work: 1 fma; loads work, e_new; stores e_new once (the emin
                        store is conditional and never taken here)
  energycalc5 (:44-67)  delvc > 0: loads delvc, e_new, p_new, pHalfStep, q_new, p_old, q_old; the
                        `/ 6.0` is an fp64 division (reciprocal + refinement, no div64 constant in
                        COMPILER): "compiled"; stores e_new, then emin (always, see above)
  energycalc6 (:69-80)  delvc > 0: load delvc only; no FP op

Data-dependent: the registry's probe inputs (probe-randsign, probe-cutoffs) run the delvc <= 0
branches for part of the elements, and problem.py drops their non-numeric `probe_data`, so their
params equal size1000000's. The ops, global_B and reads below hold for the size inputs only (the probes are
not timing inputs); launches and blocks hold for all.
"""
from workloads import ceil_div, contiguous_sectors

T = 256


def reps(p):
    return p["reps"]


def G(p):
    return ceil_div(p["size"], T)


def elems(p):
    return reps(p) * p["size"]


def stream_sectors(n, elem=8):
    """n consecutive elements accessed by consecutive threads, 32 per warp, base 32-byte aligned."""
    full, tail = divmod(n, 32)
    return full * contiguous_sectors(32, elem) + (contiguous_sectors(tail, elem) if tail else 0)


def streams(k):
    """global_B of a kernel making k coalesced 8-byte accesses per element."""
    return lambda p: reps(p) * 32 * k * stream_sectors(p["size"])


def kernel(lines, launch_line, ops, accesses, **extra):
    d = {"where": f"level1/energy/cuda/main.cu:{lines}, launched at :{launch_line}",
         "launches": reps, "blocks": lambda p: reps(p) * G(p), "ops": ops, "global_B": streams(accesses)}
    d.update(extra)
    return d


KERNELS = {
    # reads / writes: the arrays the body reads / writes for the size inputs' data (delvc > 0 everywhere,
    # see above): every launch touches each of them in full
    "energycalc1": kernel("85-92", 237, {"add64": elems, "mul64": elems, "fma64": lambda p: 2 * elems(p)}, 6,
                          reads=["e_old", "delvc", "p_old", "q_old", "work"], writes=["e_new"]),
    "energycalc2": kernel("94-104", 239, {}, 2, reads=["delvc"], writes=["q_new"]),
    "energycalc3": kernel("106-114", 243, {"add64": lambda p: 2 * elems(p), "mul64": lambda p: 2 * elems(p),
                                           "fma64": lambda p: 2 * elems(p)}, 7,
                          reads=["e_new", "delvc", "p_old", "q_old", "pHalfStep", "q_new"], writes=["e_new"]),
    "energycalc4": kernel("116-123", 245, {"fma64": elems}, 3, reads=["work", "e_new"], writes=["e_new"]),
    "energycalc5": kernel("125-137", 246, "compiled", 9, units=elems,
                          reads=["delvc", "e_new", "p_new", "pHalfStep", "q_new", "p_old", "q_old"],
                          writes=["e_new"]),
    "energycalc6": kernel("139-150", 250, {}, 1, reads=["delvc"]),
}

# device buffers (bytes): the 15 ENERGY_ARRAYS (:152-155), each n doubles (:221), each cudaMalloc'd once
# inside the ROI (:230-233)
NAMES = ("e_new", "e_old", "delvc", "p_new", "p_old", "q_new", "q_old", "work", "compHalfStep", "pHalfStep",
         "bvc", "pbvc", "ql_old", "qq_old", "vnewc")
ARRAYS = {a: (lambda p: 8 * p["size"]) for a in NAMES}
ALLOCS = list(NAMES)

ROI = {"sync_calls": lambda p: 2,      # :255 cudaDeviceSynchronize + END_SYNC's (:258; BEGIN_SYNC syncs before the window)
       "memcpy_calls": lambda p: 17,   # 15 uploads (:230-233), e_new and q_new copied back (:256-257)
       "copy_h2d_count": lambda p: 15, "copy_h2d_B": lambda p: 15 * 8 * p["size"],
       "copy_d2h_count": lambda p: 2, "copy_d2h_B": lambda p: 2 * 8 * p["size"],
       "free_calls": lambda p: 0}      # cudaFree at :261-263, after the window
