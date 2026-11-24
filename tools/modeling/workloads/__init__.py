"""Workload registry: per Level 1 benchmark and per kernel, the work of a registered input as formulas
of the input's params, read from the code. workload_check.py checks every formula against the counters
of every registered input; nothing here is fitted.

A module workloads/<benchmark>.py defines

  KERNELS  {kernel name, as features.launch_shapes / counters.py report it: {
               "where":    "file:lines" of the kernel and of the host code that launches it,
               "launches": f(p) -> launches inside the ROI,
               "blocks":   f(p) -> thread blocks over all those launches,
               "ops":      {op: f(p)} source-level floating-point operations over all launches, op one of
                           fma32 add32 mul32 div32 fma64 add64 mul64 div64 fma16 add16 mul16
                           (`a -= b * c` is one fma; a compare or min/max is not a FLOP); or "compiled"
                           when the compiler decides the count (library calls such as exp / log, mixed
                           FP32 / FP64 expressions): the FLOPs per unit are then a constant of the build,
                           checked to be the same at every input,
               "dynamic":  "reason" -> optional: the launch count is decided at run time (iterate until a
                           condition holds), so no formula is checked for this kernel (INFO),
               "units":    f(p) -> optional: the work units the per-unit constants (instructions, shared-memory
                           wavefronts) are counted per, when a block is not the unit (a single block
                           looping over chunks); default: blocks,
               "warp_units": f(p) -> optional: the units for the warp-level constants (instructions,
                           shared-memory wavefronts) when partial warps make them differ from the
                           thread-level "units" (bezier_surface: ceil(n / 32) x n warp-iterations vs n^2
                           points); default: "units",
               "global_B_bound": "upper" -> optional: global_B is an upper bound (a gather whose lanes may
                           share sectors depending on the data); the check passes when measured <= bound,
               "inst_terms": {name: f(p)} -> optional: instructions are a sum of terms with build constants
                           (a fixed cost per block plus work per unit), e.g. {"rows": ..., "nnz_warp_slots":
                           ...}; the checker solves the constants and checks the residuals (replaces
                           "units" / "warp_units" for instructions),
               "smem_terms": {name: f(p)} -> optional: the same for shared-memory wavefronts, whose terms can
                           differ (a reduction tree: warps launched, warps with an element, tree warp-steps),
               "global_B": f(p) -> sector bytes of the global loads and stores over all launches: for every
                           warp-level access, 32 B x the distinct 32-byte sectors its active threads touch
                           (a coalesced 32 x 8-byte load is 8 sectors, a warp-uniform address 1 sector).
                           Nsight Compute's L1 traffic (l1tex__t_bytes) counts exactly these (lud: 4096 /
                           1984 / 5056 bytes per block),
           }}
               "reads":  ["array", ...] or {"array": "all" | f(p) bytes per launch} -> optional: the device
                           arrays (module ARRAYS) EACH launch reads at least once; "read_B": f(p) instead gives
                           the total over all launches when launches differ. Checked against the DRAM reads of the
                           kernels pass, whose caches are flushed before every launch (= the bytes a launch
                           reads at least once, while they fit in the L2),
               "writes": the same for the arrays each launch writes ("write_B": total); reported only,
               "footprint_note": "reason" -> optional: the flushed DRAM reads differ from the footprint for a
                           stated reason (reuse beyond the L2 inside one launch, a data-dependent touch): INFO,
           }}
  ARRAYS   {array: f(p) -> bytes} the device buffers the kernels touch, by a name used in "reads" / "writes"
           (the cache model takes the working sets of a loop and the arrays an upload leaves in the L2 from
           these)
  ALLOCS   [array, ...] or {array: f(p) allocations inside the ROI}: the arrays cudaMalloc'd inside the ROI, in
           the order the code allocates them (roi_model.py prices the first at the fresh-process first-call cost);
           their count is checked against the cudaMalloc-family calls of the trace, their bytes reported
  FREES    optional, the same form: the arrays cudaFree'd inside the ROI (roi_model.py prices each at its size;
           without FREES it assumes the last allocations); its count is checked against ROI free_calls
  HOST     {term: f(p)} optional: host work inside the ROI outside every CUDA call (sorting, packing, a host
           part of the algorithm), as terms whose time constants are solved over the inputs; HOST_WHERE
           documents each term with file:lines
  ROI      {quantity: f(p)} optional, per ROI, each checked against the nsys trace of the timing run:
           sync_calls (the END_SYNC marker synchronizes inside the window, through cuCtxSynchronize;
           BEGIN_SYNC before it opens; plain BEGIN / END do not, tools/timing/roi/hpcperf_roi.h:334-337),
           memcpy_calls (every cudaMemcpy* call), copy_h2d_count / copy_h2d_B / copy_d2h_count / copy_d2h_B /
           copy_d2d_count / copy_d2d_B (copy activities and their bytes), memset_calls (memset
           activities), alloc_calls (default: from ALLOCS), free_calls, pinned_alloc_calls, pinned_free_calls,
           stream_create_calls, event_create_calls.
  ROI_DYNAMIC {quantity: "reason"} optional: ROI quantities decided at run time (bfs's copies per
           frontier level): reported (INFO) with the measured value, never checked. Not traced by nsys: cudaStreamQuery / cudaEventQuery
           polling (black_scholes) -- a wait that polls shows up as host time outside CUDA calls

p is the input's params as problem.py reports them (registry params, NPB class headers).

FLOPs: an fma counts 2, add / mul 1. A division is not one instruction: the compiler emits a reciprocal
and a refinement sequence, and Nsight Compute counts the FP adds / muls / fmas of that sequence. That
count is a property of the compiler, not of the algorithm: COMPILER holds it per precision, measured
once (lud_diagonal and lud_perimeter, nvcc 13.2, sm_100: 10 FP32 FLOPs per division) and the same
for every kernel of the build.
"""
import importlib
import os

# per source-level division, the FLOPs Nsight Compute counts in the compiled sequence (nvcc 13.2, sm_100):
#   div32       10 FP32  (lud_diagonal / lud_perimeter: 120 and 256 divisions per launch / block)
#   div64       15 FP64 + 2 FP32 (one FFMA of the fast-path test): burgers_equation core, 4 divisions per
#               point, x8200-y8100-t1000: 95.0 FP64 FLOPs per point = 35 outside the divisions + 4 x 15,
#               and 4.0 FFMA per point; the SASS fast path is 7 DFMA + 1 DMUL (2026-11-03)
COMPILER = {"fma": 2, "add": 1, "mul": 1, "div32": 10, "div64": 15, "div64_fp32": 2}
OPS = ("fma32", "add32", "mul32", "div32", "fma64", "add64", "mul64", "div64", "fma16", "add16", "mul16")


def flops(ops, p):
    """{flop_fp32, flop_fp64, flop_fp16} of a kernel's ops at params p; None for a precision whose
    division count is nonzero but whose per-division FLOPs are not measured yet."""
    out = {}
    extra32 = 0                                  # FP32 FLOPs inside the FP64 division sequences
    if ops.get("div64") and "div64_fp32" in COMPILER:
        extra32 = COMPILER["div64_fp32"] * ops["div64"](p)
    for bits, name in (("32", "flop_fp32"), ("64", "flop_fp64"), ("16", "flop_fp16")):
        tot = 0
        for kind in ("fma", "add", "mul"):
            f = ops.get(kind + bits)
            if f:
                tot += COMPILER[kind] * f(p)
        f = ops.get("div" + bits)
        if f and f(p):
            if "div" + bits not in COMPILER:
                out[name] = None
                continue
            tot += COMPILER["div" + bits] * f(p)
        out[name] = tot + (extra32 if bits == "32" else 0)
    return out


def load(bench):
    """The registry module of a benchmark, or None when none is written yet."""
    if not os.path.isfile(os.path.join(os.path.dirname(__file__), f"{bench}.py")):
        return None
    return importlib.import_module(f"workloads.{bench}")


LEVEL1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                      "level1")


def retired(bench):
    """True for a benchmark removed from Level 1 (no registry module and no level1/<benchmark>: the Kokkos Kernels
    ports graph_coloring, spadd, spgemm, spmv and NPB is, all since 2026-11-24): its old records are skipped, not checked."""
    return load(bench) is None and not os.path.isdir(os.path.join(LEVEL1, bench))


def sum_squares(m):
    """1^2 + 2^2 + ... + m^2"""
    return m * (m + 1) * (2 * m + 1) // 6


def ceil_div(a, b):
    return -(-a // b)


def contiguous_sectors(threads, elem_bytes, start_byte=0):
    """32-byte sectors touched by `threads` consecutive elements of `elem_bytes` starting at `start_byte`."""
    if threads <= 0:
        return 0
    end = start_byte + threads * elem_bytes
    return ceil_div(end, 32) - start_byte // 32
