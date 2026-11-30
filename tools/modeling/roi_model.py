#!/usr/bin/env python3
"""Time model of the Level 1 ROI under the Level 1 rule (2026-11-09: allocation, uploads, the computation and
the copy-back inside the ROI), built on time_model.py's per-kernel model.

    roi_model.py RECORDS.jsonl [--detail] [--no-first-call] [--d2h-untouched-only]   (records from record.py --list)

    T = max(launches x (host launch cost + loop overhead), sum_k kernel time_k)       kernels and their issue
        + marker syncs x c_end + other syncs x c_loop                                 synchronizations
        + sum over copies t_copy(direction, size, place in issue order, host pages)   uploads, copy-backs
        + sum over allocations / frees t(size, first call or not)                     set-up inside the ROI
        + memsets x t0 + the first launch's extra cost                                memsets, first launch
        + sum_j c_j x HOST term_j                                                     host code inside the ROI

What each term takes, and from where:
  kernel time_k  F3 of time_model.py (every resource, waves, dispatch, t0) / eps_k, eps_k carried from the OTHER
                 inputs of the same benchmark (time-weighted per kernel name). The DRAM term of F3 is the kernels
                 pass's flushed DRAM bytes x r_k, r_k = the DRAM reads the cache model predicts for the kernel
                 (cache_model.py: registry footprints, measured L2 curves; no run) / its flushed reads.
  counts         launches, synchronizing calls, copies (count, sizes, issue order), allocations, frees, memsets:
                 the record's structure block (the input's nsys trace). The counter model reproduces them
                 (workload_check.py ROI checks) except for benchmarks whose counts are decided at run time
                 (`dynamic` kernels / ROI_DYNAMIC: bfs), whose rows say "counts_from_run": true.
  syncs          the ROI markers' cuCtxSynchronize (END_SYNC: nothing is relaunched after it inside the window) at
                 sync_cost.cu's 1.69 us on an idle GPU (the wait for the device's remaining work is in the max);
                 every other synchronize at loop_gap.cu's 8.7 us, the gap a launch + synchronize loop adds per
                 iteration beyond device time (the device idles from a kernel's end to the next one's start).
  copies         pageable host memory: no Level 1 source uses cudaMallocHost / cudaHostAlloc / cudaHostRegister.
                 Per direction in issue order (structure.copies.<dir>.first_sizes, record.py since 2026-11-24):
                   uploads     the first two at microbench/first_call.cu's fresh-process first / second-call cost,
                               every later one at copy_alloc.cu's cost of one copy of a host buffer just written
                               (h2d_pageable_first: the copy path keeps speeding up after its first calls --
                               background_subtraction's 1000 frame uploads run at the long-lived rate);
                   copy-backs  into host pages never touched before (the registry's ROI copy_d2h_first_touch: a
                               result buffer malloc'd / calloc'd / new'd and never written before the copy, a code
                               property, matched size by size against the trace) or into touched pages, each as the
                               process's first copy-back or a later one (the curves below).
  set-up         the first cudaMalloc and the first cudaFree at first_call.cu's first-call cost, every other one at
                 copy_alloc.cu's cost with other allocations alive (cudaMalloc_live / cudaFree_live: small
                 allocations are carved out of an already mapped chunk), each at its array's size (registry
                 ALLOCS / ARRAYS in ALLOCS order; frees: FREES, else the last allocations).
  first launch   first_call.cu: the first launch + synchronize minus the second.
  HOST           constants c_j solved over the OTHER inputs' host time (workload_check.host_time: the profiled
                 run's time with no device activity and no CUDA call in flight, scaled by clean / profiled ROI).

Copy-back curves, each a chain (the first curve that covers the size is used):
  first touch, first copy-back   first_call.cu d2h[0] into untouched destinations (schema-1 files: calloc'd
                                 destinations -- GCC folded malloc + memset(0) into calloc -- lazily zero-filled
                                 pages the copy faults in; schema 2: mode untouched, mmap'd pages), then copy_alloc.cu
                                 d2h_pageable_untouched (a long-lived process)
  first touch, later             first_call.cu d2h[1] of the same, then copy_alloc.cu d2h_pageable_untouched
  touched, first copy-back       d2h_dest.cu d2h[0] (modes written / uploaded, d2h_dest-*.jsonl), then first_call.cu
                                 d2h[0] of mode written (schema 2), then copy_alloc.cu d2h_pageable (a buffer copied
                                 into repeatedly in a long-lived process: PROVISIONAL, faster than a first copy)
  touched, later                 d2h_dest.cu d2h[1], then first_call.cu d2h[1] of mode written, then d2h_pageable
A curve covers sizes from its smallest point up (linear in bytes beyond its largest point); below its smallest
point only when that point is <= 4 KiB, where copy_alloc.cu measures the cost of a copy flat (latency-bound:
H2D 3.0-3.7 us, D2H 12.4-13.4 us from 4 B to 4 KiB). The platform files are the newest VALID ones
(trace_lib.newest_file; a sweep file that is empty, unparsable or partial -- unequal records per configuration --
is skipped with a message, never hiding an older valid file). Every row names the curves it used ("sources").

NOT a no-run prediction yet: every level uses stages S and C of the evaluated input itself -- its nsys structure
(counts, copy sizes and order) and its ncu kernels pass (per-launch instructions, pipe counts, L1 / L2 bytes,
shared-memory wavefronts, atomics, occupancy limits, grid; flushed DRAM writes; the flushed DRAM reads of kernels
the registry gives no footprint) -- but never its outcome (ROI, kernel or host time), except the R2_host oracle.
Rows list these in "measured_from_target" ("prediction_stage": "S+C"); the summary spells them out. The counter
model (workloads/<b>.py) has the counts, FLOPs and sector bytes as formulas, but the per-launch instruction, L2 and
shared-memory counters are not yet carried from other inputs.

Levels (each adds to the one before; error = predicted / measured clean ROI median - 1):
  R0  kernels only (F5): what the model of the old ROI predicts
  R1  + issue / max, synchronizations, copies, allocations, frees, memsets, first launch
  R2  + host code (HOST terms, constants from the other inputs)
Oracle variants (measured inputs in place of one model, to show what each model costs):
  R2_dram   R2 with the real pass's measured DRAM reads (r_k measured)
  R2_host   R2 with the input's own host time (workload_check.host_time)
Options (the same in roi_breakdown.py):
  --no-first-call       copies, allocations, frees at the long-lived costs only (copy_alloc.cu); the split of the
                        copy-backs into first-touch / touched pages stays (copy_alloc.cu's untouched / warm curves)
  --d2h-untouched-only  every copy-back at the first-touch cost (the model before 2026-11-13)
A row without a prediction says why ("why_no_prediction"): a kernel without eps from another input, a registry
formula that raises (its message), HOST terms without constants. A row whose record lacks per-launch counters for
some launch shapes lists them ("kernel_shapes_without_counters") and is not complete ("complete": false: left out of
the summary's error statistics). Approximations a row needed are listed in "fallbacks". Records of benchmarks
removed from Level 1 are skipped with a message.
"""
import argparse
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cache_model as CM  # noqa: E402
import time_model as TM  # noqa: E402
import trace_lib as T  # noqa: E402
import workload_check as WC  # noqa: E402
import workloads as W  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PLATFORM = os.path.join(REPO, "build", "modeling", "platform")
SYNC_LOOP_S = TM.SYNC_US * 1e-6          # an in-code synchronize between launches (loop_gap.cu)
SYNC_MARKER_S = TM.SYNC_IDLE_US * 1e-6   # the markers' cuCtxSynchronize (sync_cost.cu)
LOOP_S = 0.4e-6
FLAT_BELOW_B = 4096
FC1, FC2 = "hpcperf-model-first-call-1", "hpcperf-model-first-call-2"
D2H1 = "hpcperf-model-d2h-dest-1"
CA1 = "hpcperf-model-copy-alloc-1"
MEASURED_FROM_TARGET = {
    "structure": "nsys trace of this input: launch shapes and counts, synchronizing calls (the markers' apart), "
                 "copy counts, sizes and issue order, cudaMalloc / cudaFree / memset counts",
    "kernel_counters": "ncu kernels pass of this input: per-launch instructions (total, per pipe), L1 / L2 bytes, "
                       "shared-memory wavefronts, global atomics, occupancy limits and grid of every launch shape",
    "flushed_dram_writes": "ncu kernels pass of this input: flushed-cache DRAM writes per launch (scaled by r_k)",
    "flushed_dram_reads": "ncu kernels pass of this input: flushed-cache DRAM reads per launch of the kernels the "
                          "registry gives no footprint (listed per row in dram_reads_from_target)",
    "own_host_time": "R2_host only: this input's own host time (oracle)",
}


class FormulaError(Exception):
    """A registry formula raised: the input cannot be predicted."""


def params(rec):
    return dict(rec["problem"]["params"], **(rec["problem"].get("data_stats") or {}))


def call(what, f, *a):
    """f(*a), a registry formula: FormulaError with `what` and the message when it raises."""
    try:
        return f(*a)
    except Exception as exc:                  # an assertion of the registry (outside its derivation) or a bug
        raise FormulaError(f"{what}: {type(exc).__name__}: {exc}") from exc


# ---------------------------------------------------------------------------- curves
def curve(points, source):
    """{"pts": [(bytes, seconds), ...], "source"} of a measured cost curve; None without points."""
    pts = sorted((p["bytes"], p["median_s"]) for p in points if p["bytes"] > 0 and p["median_s"] > 0)
    return {"pts": pts, "source": source} if pts else None


def at(cv, x):
    """Seconds of a call of x bytes on curve cv: log-log interpolation, linear in bytes beyond the last point,
    flat below the first point only when that point is <= FLAT_BELOW_B; None when cv does not cover x."""
    pts = cv["pts"]
    x = max(x, 1)
    if x < pts[0][0]:
        return pts[0][1] if pts[0][0] <= FLAT_BELOW_B else None
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            f = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
            return math.exp(math.log(y0) + f * (math.log(y1) - math.log(y0)))
    return pts[-1][1] * x / pts[-1][0]


def price(chain, x, log, n=1):
    """n calls of x bytes at the first curve of `chain` that covers x; `log` counts the calls per curve (a size
    beyond the curve's largest point, priced linearly in bytes, is counted as such)."""
    for cv in chain:
        if cv is None:
            continue
        t = at(cv, x)
        if t is not None:
            top = cv["pts"][-1][0]
            log[cv["source"] + (f" (extrapolated beyond {top} B)" if x > top else "")] += n
            return n * t
    raise ValueError(f"no platform curve covers {x:.0f} B ({', '.join(c['source'] for c in chain if c) or 'none'})")


def load_sweep(path, schemas, key, ok):
    """(records, dropped) of a fresh-process sweep file (one JSON line per process). ValueError(why) when a line
    does not parse or has another schema, when the configurations (`key`) hold unequal numbers of records (a sweep
    interrupted part way), or when no record passed its own check (`ok`); records failing it are dropped."""
    recs = []
    with open(path) as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                raise ValueError(f"line {i} is not JSON (an interrupted write?)") from None
            if r.get("schema") not in schemas:
                raise ValueError(f"line {i}: schema {r.get('schema')!r}, expected one of {', '.join(schemas)}")
            recs.append(r)
    if not recs:
        raise ValueError("no records")
    groups = Counter(key(r) for r in recs)
    if len(set(groups.values())) > 1:
        raise ValueError(f"partial sweep: {min(groups.values())} to {max(groups.values())} records per configuration")
    good = [r for r in recs if ok(r)]
    if not good:
        raise ValueError("no record passed its own check")
    return good, len(recs) - len(good)


def _validator(schemas, key, ok):
    def valid(path):
        try:
            load_sweep(path, schemas, key, ok)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return f"{type(exc).__name__}: {exc}" if not isinstance(exc, ValueError) else str(exc)
        return None
    return valid


def newest(pattern, valid=None, log=sys.stderr):
    return T.newest_file(os.path.join(PLATFORM, pattern), valid, log)


def _fc_ok(r):
    """first_call.cu's own check: schema 1 printed d1[0] + d2[0] (2 + 3 = 5), schema 2 prints 1 when every sampled
    byte copied back is right."""
    return r.get("check") == (5 if r["schema"] == FC1 else 1)


def _fc_dest(r):
    """The copy-back destinations of a first_call record: schema 1 calloc'd them (untouched pages)."""
    return "untouched" if r["schema"] == FC1 else r.get("mode")


def _medians(by, kind, i):
    return [{"bytes": b, "median_s": statistics.median(r[kind][i] for r in rs)} for b, rs in sorted(by.items())]


def first_call_curves(log=sys.stderr):
    """{kind: (first-call curve, second-call curve)} of microbench/first_call.cu (newest valid first_call-*.jsonl),
    medians per size: malloc, h2d, launch_sync, free over all records; d2h_untouched / d2h_written by the state of
    the copy-back destinations. None without a valid file."""
    path = newest("first_call-*.jsonl", _validator((FC1, FC2), lambda r: (r["bytes"], _fc_dest(r)), _fc_ok), log)
    if not path:
        return None
    recs, bad = load_sweep(path, (FC1, FC2), lambda r: (r["bytes"], _fc_dest(r)), _fc_ok)
    name = os.path.basename(path)
    if bad:
        print(f"{name}: {bad} record(s) failed their own check, dropped", file=log)
    by = defaultdict(list)
    for r in recs:
        by[r["bytes"]].append(r)
    out = {"_source": name}
    for kind in ("malloc", "h2d", "launch_sync", "free"):
        out[kind] = tuple(curve(_medians(by, kind, i), f"{name} {kind}[{i}]") for i in (0, 1))
    for dest in ("untouched", "written"):
        sel = {b: [r for r in rs if _fc_dest(r) == dest] for b, rs in by.items()}
        sel = {b: rs for b, rs in sel.items() if rs}
        if sel:
            tag = "calloc'd destinations" if any(r["schema"] == FC1 for rs in sel.values() for r in rs) else dest
            out[f"d2h_{dest}"] = tuple(curve(_medians(sel, "d2h", i), f"{name} d2h[{i}] {tag}") for i in (0, 1))
    return out


def d2h_dest_curves(log=sys.stderr):
    """(first copy-back curve, later copy-back curve) into touched host pages: microbench/d2h_dest.cu modes written
    and uploaded, d2h[0] (the process's first copy-back) and d2h[1] (the second, into the same buffer); None
    without a valid d2h_dest-*.jsonl."""
    key = lambda r: (r["bytes"], r["mode"])
    ok = lambda r: bool(r.get("check"))
    path = newest("d2h_dest-*.jsonl", _validator((D2H1,), key, ok), log)
    if not path:
        return None
    recs, bad = load_sweep(path, (D2H1,), key, ok)
    name = os.path.basename(path)
    if bad:
        print(f"{name}: {bad} record(s) failed their own check, dropped", file=log)
    by = defaultdict(list)
    for r in recs:
        if r["mode"] in ("written", "uploaded"):
            by[r["bytes"]].append(r)
    if not by:
        return None
    return tuple(curve(_medians(by, "d2h", i), f"{name} d2h[{i}] written/uploaded") for i in (0, 1))


def add_model_args(ap):
    ap.add_argument("--no-first-call", action="store_true",
                    help="copies, allocations and frees at the long-lived costs only (copy_alloc-*.json)")
    ap.add_argument("--d2h-untouched-only", action="store_true",
                    help="every copy-back at the first-touch cost (the model before 2026-11-13)")


def load_platform(a, log=sys.stderr):
    """Every platform constant the ROI model reads: {"cp": copy_alloc JSON, "curves": L2 curves, "chains": {call:
    [curves]}, "first_launch_s", "sources": {what: file}}, from the newest valid files of build/modeling/platform."""
    path = newest("copy_alloc-*.json", log=log)
    if not path:
        raise SystemExit("no valid build/modeling/platform/copy_alloc-*.json (microbench/copy_alloc.cu)")
    with open(path) as f:
        cp = json.load(f)
    ca = os.path.basename(path)
    lpath = newest("l2_curves-*.json", log=log)
    if not lpath:
        raise SystemExit("no valid build/modeling/platform/l2_curves-*.json (microbench/l2_cache.cu state mode)")
    with open(lpath) as f:
        curves = json.load(f)
    fc = None if a.no_first_call else first_call_curves(log)
    dd = None if a.no_first_call else d2h_dest_curves(log)

    def cc(k, note=""):
        return curve(cp[k], f"{ca} {k}{note}") if cp.get(k) else None
    untouched = cc("d2h_pageable_untouched", " (schema 1: heap pages reused below 32 MiB)"
                   if cp.get("schema", CA1) == CA1 else "")
    warm = cc("d2h_pageable", " (warm buffer; provisional)")
    h2d_later = cc("h2d_pageable_first") or cc("h2d_pageable")
    malloc_live = cc("cudaMalloc_live") or cc("cudaMalloc")
    free_live = cc("cudaFree_live") or cc("cudaFree")
    f = lambda kind, i: (fc or {}).get(kind, (None, None))[i]
    chains = {
        "h2d_first": [f("h2d", 0), h2d_later], "h2d_second": [f("h2d", 1), h2d_later], "h2d_later": [h2d_later],
        "d2h_ft_first": [f("d2h_untouched", 0), untouched], "d2h_ft_later": [f("d2h_untouched", 1), untouched],
        "d2h_t_first": [dd[0] if dd else None, f("d2h_written", 0), warm],
        "d2h_t_later": [dd[1] if dd else None, f("d2h_written", 1), warm],
        "malloc_first": [f("malloc", 0), malloc_live], "malloc_later": [malloc_live],
        "free_first": [f("free", 0), free_live], "free_later": [free_live],
    }
    if a.d2h_untouched_only:
        chains["d2h_t_first"], chains["d2h_t_later"] = chains["d2h_ft_first"], chains["d2h_ft_later"]
    ls = (fc or {}).get("launch_sync")
    first_launch = max(0.0, ls[0]["pts"][0][1] - ls[1]["pts"][0][1]) if ls and ls[0] and ls[1] else 0.0
    sources = {"copy_alloc": ca, "l2_curves": os.path.basename(lpath),
               "first_call": fc["_source"] if fc else ("not used (--no-first-call)" if a.no_first_call else "none"),
               "d2h_dest": dd[0]["source"].split()[0] if dd else ("not used (--no-first-call)" if a.no_first_call
                                                                   else "none (touched copy-backs: copy_alloc)")}
    for k, v in sources.items():
        print(f"platform {k}: {v}", file=log)
    return {"cp": cp, "curves": curves, "chains": chains, "first_launch_s": first_launch, "sources": sources}


# ---------------------------------------------------------------------------- kernels
def dram_ratios(rec, mod, curves, oracle=False):
    """({kernel: r_k}, [kernels whose flushed reads stay unscaled]) with r_k = predicted (oracle: measured real-pass)
    DRAM reads per launch / flushed DRAM reads per launch. A kernel without a footprint in the registry keeps r = 1
    (its flushed reads, measured on this input). FormulaError when a registry formula raises."""
    fl = CM.flushed(rec)
    out = {}
    if oracle:
        for k, (n, b) in CM.profiled_real(rec).items():
            if n and fl.get(k):
                out[k] = (b / n) / fl[k]
        return out, []
    if mod is None:
        return out, sorted(fl)
    p = params(rec)
    arrays = getattr(mod, "ARRAYS", {})
    ws = call("ARRAYS", lambda: sum(f(p) for f in arrays.values()))
    roi = getattr(mod, "ROI", {})
    up = call("ROI copy_h2d_B", roi["copy_h2d_B"], p) if "copy_h2d_B" in roi else 0
    fresh = CM.FRESH_CURVES[CM.FRESH_DEFAULT]
    m_fresh = CM.interp(curves[fresh], min(up, ws) if ws else up)
    m_re = CM.interp(curves["reread_clean"], ws)
    for k, spec in mod.KERNELS.items():
        if spec.get("dynamic") or "launches" not in spec or not fl.get(k):
            continue
        n = call(f"{k} launches", spec["launches"], p)
        if not n:
            continue
        fr = call(f"{k} footprint", WC.footprint, mod, spec, "reads", p, n)
        if fr is None:
            continue
        per = fr / n
        pred = per * m_fresh + (n - 1) * per * m_re
        out[k] = (pred / n) / fl[k]
    return out, sorted(k for k in fl if k not in out)


def kernel_times(rec, ratios):
    """(per shape {kernel, launches, F3, measured_s, bound}, peaks, {kernel: launches of shapes without per-launch
    counters}): time_model.predict with the DRAM term of each shape = flushed bytes x r_k (no range pass)."""
    pk = TM.peaks_of(rec)
    work = rec["implementation"]["work"]
    out, dropped = [], defaultdict(int)
    for s in work["shapes"]:
        if not s.get("launches"):
            continue
        pl = s.get("per_launch")
        if not pl:
            dropped[s["kernel"]] += s["launches"]
            continue
        r = ratios.get(s["kernel"], 1.0)
        res = TM.resources(pl, pk, r)
        bound = max(res, key=res.get)
        u = TM.utilization(s["grid"], pl, pk["sms"])
        t0, per_block = TM.launch_costs(pk["t0_grid"])
        f3 = max(res[bound] / u, s["grid"] * per_block) + t0
        meas = s["nsys_time_s"] / s["launches"] if s.get("nsys_time_s") else None
        out.append({"kernel": s["kernel"], "launches": s["launches"], "F3": f3, "measured_s": meas,
                    "bound": bound if res[bound] / u >= s["grid"] * per_block else "block_dispatch"})
    return out, pk, dict(dropped)


# ---------------------------------------------------------------------------- host
def host_terms(mod, p):
    """(term values, None), (None, None) without HOST terms, or (None, error) when a HOST formula raises."""
    host = getattr(mod, "HOST", None) if mod else None
    if not host:
        return None, None
    vals, err = WC._safe(lambda pp: [f(pp) for f in host.values()], p)
    return (None, f"HOST: {err}") if err else (vals, None)


def fit_host(others):
    """Constants of the HOST terms from the other inputs [(terms, host_s)]; None when too few."""
    if not others or len(others) < len(others[0][0]):
        return None
    try:
        c = WC.lstsq([t for t, _ in others], [y for _, y in others])
    except ValueError:
        return None
    return [max(x, 0.0) for x in c]


# ---------------------------------------------------------------------------- copies, set-up
def per_size(c):
    """{bytes: count} of a copies entry; None when the record has no per-copy sizes."""
    return {int(b): n for b, n in c["sizes"].items()} if c.get("sizes") else None


def h2d_time(pf, c, log, flags):
    """The uploads, size by size in issue order: the first two at the fresh-process first / second-call cost, the
    rest at the long-lived cost of one copy of a buffer just written."""
    ch = pf["chains"]
    sizes = per_size(c)
    order = list(c.get("first_sizes") or [])
    if sizes is None:
        mean = c["bytes"] / c["count"]
        sizes, order = {mean: c["count"]}, [mean] * min(2, c["count"])
        flags.append("h2d: no per-copy sizes in the record: every upload at the mean size")
    elif not order:
        order = [b for b, n in sorted(sizes.items(), key=lambda x: -x[1]) for _ in range(n)][:2]
        flags.append("h2d: no issue order in the record (first_sizes): the first two uploads assumed of the most "
                     "frequent size")
    left = dict(sizes)
    t = 0.0
    for i, b in enumerate(order[:2]):
        if left.get(b, 0) <= 0:
            flags.append(f"h2d: issue order names {b} B, not among the copy sizes: ignored")
            continue
        t += price(ch["h2d_first" if i == 0 else "h2d_second"], b, log)
        left[b] -= 1
    return t + sum(price(ch["h2d_later"], b, log, n) for b, n in left.items() if n)


def d2h_time(pf, c, mod, p, log, flags):
    """(seconds, detail) of the copy-backs: those into never-touched host pages (the registry's ROI
    copy_d2h_first_touch, matched size by size against the trace) at the first-touch curves, the others at the
    touched curves; the first copy-back in issue order at the first-copy-back curve of its kind."""
    ch = pf["chains"]
    spec = (getattr(mod, "ROI", {}) or {}).get("copy_d2h_first_touch") if mod else None
    ft = [int(b) for b in call("ROI copy_d2h_first_touch", spec, p)] if spec else []
    sizes = per_size(c)
    if sizes is None:
        ft = ft[:c["count"]]
        n = c["count"] - len(ft)
        rest = {max(c["bytes"] - sum(ft), 0) / n: n} if n else {}
        if ft:
            flags.append("d2h: no per-copy sizes in the record: the registry's first-touch sizes trusted, the other "
                         "copy-backs at their mean size")
    else:
        rest, kept, dropped = dict(sizes), [], []
        for b in ft:
            if rest.get(b, 0) > 0:
                rest[b] -= 1
                kept.append(b)
            else:
                dropped.append(b)
        if dropped:
            flags.append(f"d2h: first-touch sizes not among the trace's copy-backs, ignored: {dropped}")
        ft = kept
    order = list(c.get("first_sizes") or [])
    if order:
        first, first_ft = order[0], order[0] in ft
    else:
        first_ft = bool(ft)
        first = ft[0] if ft else (max(rest, key=rest.get) if rest else None)
        flags.append("d2h: no issue order in the record (first_sizes): the first copy-back assumed to be "
                     + ("the first first-touch one" if first_ft else "of the most frequent size"))
    t, used = 0.0, False
    for b in ft:
        if first_ft and not used and b == first:
            t += price(ch["d2h_ft_first"], b, log)
            used = True
        else:
            t += price(ch["d2h_ft_later"], b, log)
    if not first_ft and first is not None:
        if rest.get(first, 0) > 0:
            t += price(ch["d2h_t_first"], first, log)
            rest[first] -= 1
        else:
            flags.append(f"d2h: issue order names {first} B, not among the copy sizes: no first-copy-back cost")
    t += sum(price(ch["d2h_t_later"], b, log, n) for b, n in rest.items() if n)
    return t, {"first_touch_sizes": ft, "first_copy_back": None if first is None else
               ("first_touch" if first_ft else "touched")}


def expand(spec, arrays, p):
    """[bytes of each allocation] of an ALLOCS / FREES spec (a list of arrays, or {array: count}), in its order."""
    out = []
    for a in spec:
        n = 1 if isinstance(spec, (list, tuple)) else spec[a](p)
        out += [arrays[a](p)] * int(n)
    return out


def setup_sizes(st, mod, p, flags):
    """(allocation sizes, free sizes) in issue order: ALLOCS / ARRAYS (FREES, else the last allocations)."""
    n_a, n_f = int(st.get("alloc_calls") or 0), int(st.get("free_calls") or 0)
    arrays = getattr(mod, "ARRAYS", {}) if mod else {}
    allocs = getattr(mod, "ALLOCS", None) if mod else None
    if allocs is not None:
        sa = call("ALLOCS / ARRAYS", expand, allocs, arrays, p)
        if len(sa) != n_a:
            flags.append(f"setup: ALLOCS gives {len(sa)} allocations, the trace {n_a}: their mean size for all")
            sa = [sum(sa) / len(sa) if sa else 1 << 20] * n_a
    else:
        sa = [1 << 20] * n_a
        if n_a or n_f:
            flags.append("setup: no ALLOCS in the registry: allocation sizes unknown, 1 MiB each")
    frees = getattr(mod, "FREES", None) if mod else None
    if frees is not None:
        sf = call("FREES / ARRAYS", expand, frees, arrays, p)
        if len(sf) != n_f:
            flags.append(f"setup: FREES gives {len(sf)} frees, the trace {n_f}: their mean size for all")
            sf = [sum(sf) / len(sf) if sf else 1 << 20] * n_f
    elif n_f and n_f <= len(sa):
        sf = sa[len(sa) - n_f:]
        flags.append(f"setup: no FREES in the registry: the {n_f} frees assumed of the last {n_f} allocations")
    else:
        sf = [sum(sa) / len(sa) if sa else 1 << 20] * n_f
        if n_f:
            flags.append(f"setup: {n_f} frees, more than the allocations: their mean size")
    return sa, sf


def fixed_parts(rec, mod, p, pf, pk, log, flags):
    """The terms that do not depend on eps or HOST constants: issue, syncs, copies, set-up, memsets, first launch."""
    st = rec["implementation"]["structure"]
    ch = pf["chains"]
    copies, by_dir, d2h_detail = 0.0, {}, None
    for d, c in (st.get("copies") or {}).items():
        if not c.get("count"):
            continue
        if d == "h2d":
            t = h2d_time(pf, c, log, flags)
        elif d == "d2h":
            t, d2h_detail = d2h_time(pf, c, mod, p, log, flags)
        else:                                   # device-to-device: at most a DRAM pass, rare in Level 1
            t = c["count"] * pk["t0_grid"][0][1]
        by_dir[d] = t
        copies += t
    sa, sf = setup_sizes(st, mod, p, flags)
    setup = (sum(price(ch["malloc_first" if i == 0 else "malloc_later"], b, log) for i, b in enumerate(sa))
             + sum(price(ch["free_first" if i == 0 else "free_later"], b, log) for i, b in enumerate(sf)))
    n_sync, n_mark = st.get("sync_calls") or 0, st.get("ctx_sync_calls")
    if n_mark is None:
        flags.append("sync: the record does not count the markers' cuCtxSynchronize apart (ctx_sync_calls): every "
                     "synchronize at the in-loop cost")
        n_mark = 0
    return {"issue": (st.get("launches") or 0) * (pk["launch_host_s"] + LOOP_S),
            "sync": n_mark * SYNC_MARKER_S + (n_sync - n_mark) * SYNC_LOOP_S,
            "copies": copies, "copies_by_direction": by_dir, "d2h": d2h_detail,
            "setup": setup, "alloc_sizes": len(sa), "free_sizes": len(sf),
            "memset": ((st.get("memset") or {}).get("count") or 0) * pk["t0_grid"][0][1],
            "first_launch": pf["first_launch_s"] if st.get("launches") else 0.0}


def compose(fixed, kern, eps, host_s):
    """R0 / R1 / R2 (None without host_s) and the parts; None when a kernel has no eps."""
    if any(k["kernel"] not in eps for k in kern):
        return None
    dev = sum(k["F3"] / eps[k["kernel"]] * k["launches"] for k in kern)
    r1 = (max(fixed["issue"], dev) + fixed["sync"] + fixed["copies"] + fixed["setup"] + fixed["memset"]
          + fixed["first_launch"])
    parts = {"kernels": dev, **{k: fixed[k] for k in ("issue", "sync", "copies", "setup", "memset", "first_launch")},
             "host": host_s}
    return {"R0": dev, "R1": r1, "R2": r1 + host_s if host_s is not None else None, "parts": parts}


# ---------------------------------------------------------------------------- per input
def prepare(recs, pf, log=sys.stderr):
    """The model's inputs per record ({"rec", "mod", "p", "variants", "fixed", "host", "host_s", "errors", "flags",
    "sources", ...}); records of removed benchmarks and records without counters or outcome are left out."""
    skipped, incomplete = Counter(), Counter()
    items = []
    for rec in recs:
        b = rec["key"]["benchmark"]
        if W.retired(b):
            skipped[b] += 1
            continue
        if rec.get("missing") or not rec["implementation"].get("work") or not rec.get("outcome"):
            incomplete[b] += 1
            continue
        mod, p = W.load(b), params(rec)
        it = {"rec": rec, "mod": mod, "p": p, "errors": [], "flags": [], "sources": Counter(), "variants": {}}
        for name, oracle in (("model", False), ("dram", True)):
            try:
                ratios, unscaled = dram_ratios(rec, mod, pf["curves"], oracle)
            except FormulaError as exc:
                it["errors"].append(str(exc))
                ratios, unscaled = {}, []
            kern, pk, dropped = kernel_times(rec, ratios)
            for k in kern:
                k["eps"] = k["F3"] / k["measured_s"] if k["measured_s"] else None
            it["variants"][name] = {"kern": kern, "ratios": ratios, "unscaled": unscaled}
            it["pk"], it["dropped"] = pk, dropped
        try:
            it["fixed"] = fixed_parts(rec, mod, p, pf, it["pk"], it["sources"], it["flags"])
        except (FormulaError, ValueError) as exc:
            it["errors"].append(str(exc))
            it["fixed"] = None
        it["host"], err = host_terms(mod, p)
        if err:
            it["errors"].append(err)
        it["host_s"], it["host_why"] = WC.host_time(rec)
        items.append(it)
    for b, n in sorted(skipped.items()):
        print(f"skipping {n} record(s) of {b}: no longer a Level 1 benchmark", file=log)
    for b, n in sorted(incomplete.items()):
        print(f"skipping {n} record(s) of {b}: missing counters or outcome", file=log)
    return items


def counts_from_run(mod):
    return bool(mod and (getattr(mod, "ROI_DYNAMIC", None) or any(k.get("dynamic") for k in mod.KERNELS.values())))


def predict(it, others, vname="model", host_s="model"):
    """{"R0", "R1", "R2", "parts", "host_constants"} or {"why": reason}. host_s = "model" fits the HOST constants
    on the other inputs; a number (or None) uses it as the host time (the oracle)."""
    if it["errors"]:
        return {"why": "registry formula failed: " + "; ".join(it["errors"])}
    kern = it["variants"][vname]["kern"]
    eps = TM.eps_by_kernel([(o["rec"], o["variants"][vname]["kern"]) for o in others])
    missing = sorted({k["kernel"] for k in kern if k["kernel"] not in eps})
    if missing:
        return {"why": f"no eps from another input for {', '.join(missing)} (single-input benchmark or a kernel only "
                       "this input runs)"}
    hc = None
    if host_s == "model":
        if it["host"] is None:
            host_s = 0.0
        else:
            hc = fit_host([(o["host"], o["host_s"]) for o in others if o["host"] and o["host_s"] is not None])
            if hc is None:
                return {"why": "HOST terms without constants from other inputs"}
            host_s = sum(c * t for c, t in zip(hc, it["host"]))
    o = compose(it["fixed"], kern, eps, host_s)
    o["eps"], o["host_constants"] = eps, hc
    return o


def summarize(rows, sources):
    summ = {"summary": "median |ROI error| (predicted / measured clean median - 1) and how many inputs are within "
                       "20 % / a factor of 2, over the complete predictions",
            "inputs": len(rows), "counts_from_run": sorted({r["benchmark"] for r in rows if r["counts_from_run"]}),
            "incomplete": sorted(f"{r['benchmark']}/{r['input_id']}" for r in rows if not r["complete"]),
            "no_prediction": dict(Counter(r["why_no_prediction"].split(" for ")[0].split(":")[0]
                                          for r in rows if r.get("why_no_prediction"))),
            "prediction_stage": "S+C of the evaluated input, never its outcome (R2_host excepted)",
            "measured_from_target": MEASURED_FROM_TARGET, "platform": sources}
    for lvl in ("R0", "R1", "R2", "R2_dram", "R2_host"):
        e = [abs(r[f"err_{lvl}"]) for r in rows if r["complete"] and r.get(f"err_{lvl}") is not None]
        lg = [abs(math.log2(1 + r[f"err_{lvl}"])) for r in rows
              if r["complete"] and r.get(f"err_{lvl}") is not None and r[f"err_{lvl}"] > -1]
        summ[lvl] = {"inputs": len(e), "median": round(statistics.median(e), 3) if e else None,
                     "within_20pct": sum(1 for x in e if x <= 0.2), "within_x2": sum(1 for x in lg if x <= 1)}
    return summ


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records")
    ap.add_argument("--detail", action="store_true")
    add_model_args(ap)
    a = ap.parse_args()
    pf = load_platform(a)
    with open(a.records) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    items = prepare(recs, pf)
    by = defaultdict(list)
    for it in items:
        by[it["rec"]["key"]["benchmark"]].append(it)
    rows = []
    for it in items:
        rec = it["rec"]
        others = [o for o in by[rec["key"]["benchmark"]] if o is not it]
        meas = rec["outcome"]["roi_s"]
        unscaled = it["variants"]["model"]["unscaled"]
        row = {"benchmark": rec["key"]["benchmark"], "input_id": rec["key"]["input_id"], "roi_s": meas,
               "counts_from_run": counts_from_run(it["mod"]), "prediction_stage": "S+C",
               "measured_from_target": ["structure", "kernel_counters", "flushed_dram_writes"]
               + (["flushed_dram_reads"] if unscaled else []),
               "dram_reads_from_target": unscaled, "complete": not it["dropped"],
               "kernel_shapes_without_counters": it["dropped"] or None,
               "host_s": it["host_s"], "host_why": it["host_why"]}
        o = predict(it, others)
        row["why_no_prediction"] = o.get("why")
        if "why" not in o:
            row.update({lvl: o[lvl] for lvl in ("R0", "R1", "R2")})
            row["parts"] = o["parts"]
            if it["fixed"].get("d2h"):
                row["d2h"] = it["fixed"]["d2h"]
            od = predict(it, others, "dram")
            row["R2_dram"] = od.get("R2")
            oh = predict(it, others, host_s=it["host_s"])
            row["R2_host"] = oh.get("R2")
        row["fallbacks"] = it["flags"]
        row["sources"] = dict(it["sources"])
        for lvl in ("R0", "R1", "R2", "R2_dram", "R2_host"):
            row[f"err_{lvl}"] = row[lvl] / meas - 1 if row.get(lvl) is not None else None
        rows.append(row)
        print(json.dumps(row if a.detail else {k: v for k, v in row.items() if k not in ("parts", "sources", "d2h")}))
    print(json.dumps(summarize(rows, pf["sources"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
