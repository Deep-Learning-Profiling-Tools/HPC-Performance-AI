#!/usr/bin/env python3
"""Time model of the Level 1 ROI under the Level 1 rule (2026-11-09: allocation, uploads, the computation and
the copy-back inside the ROI), built on time_model.py's per-kernel model.

    roi_model.py RECORDS.jsonl [--detail]        (records from record.py --list)

    T = max(launches x (host launch cost + loop overhead), sum_k kernel time_k)       kernels and their issue
        + sync_calls x c_sync                                                       synchronizations
        + sum_dir copies_dir x t_copy(bytes per copy)                               uploads, copy-back (pageable)
        + alloc_calls x t_malloc(bytes per allocation) + free_calls x t_free(...)   set-up inside the ROI
        + memset_calls x t0                                                         memsets
        + sum_j c_j x HOST term_j                                                   host code inside the ROI

kernel time_k = F3 (time_model.py: every resource, waves, dispatch, t0) / eps_k, eps_k carried from the OTHER
inputs of the same benchmark (F5); the DRAM bytes of F3 are the kernels pass's flushed-cache bytes scaled per
kernel by r_k = DRAM reads the cache model predicts (cache_model.py, no run) / flushed DRAM reads. HOST
constants c_j are solved over the OTHER inputs of the benchmark, so every term of an input's prediction comes
from the code, the platform or other inputs. Their target is each input's host time in the CLEAN runs,
estimated as clean ROI - (profiled ROI - profiled host time outside CUDA calls): the profiled run's own host
time can be perturbed (murmurhash3: 1270 ms of host packing profiled, ~500 ms clean).
Every count comes from the record's structure block (the nsys trace of the input), which the counter model
reproduces exactly (workload_check.py, ROI checks 0 FAIL) -- except for benchmarks whose counts are decided
at run time (a `dynamic` kernel or ROI_DYNAMIC in the registry: bfs's frontier passes): their rows carry "counts_from_run": true, a prediction that needs the count from a run; the sizes per copy / allocation are the totals
divided by the counts. No Level 1 source uses pinned host memory (no cudaMallocHost / cudaHostAlloc /
cudaHostRegister), so every copy takes the pageable curve.

Copies, allocations, frees and the first launch take the FRESH-PROCESS costs of microbench/first_call.cu
(first_call-*.jsonl; a Level 1 ROI runs right after the process created its context): per kind of call the
first one at its first-call cost and the rest at the second-call cost, interpolated by size; copies size by
size (the trace's sizes, a code property like the counts), the third and later at the long-lived process's
fresh-buffer cost (copy_alloc.cu), because the copy path keeps speeding up after its first calls. They differ from
copies made later in a long-lived process: D2H into a freshly written pageable buffer runs at ~1.4 GB/s at
1 MiB and ~3.5 GB/s at 16-256 MiB in a fresh process (hotspot's 1 MiB copy-back: 0.77 ms); the first
cudaMalloc costs ~145 us more than later small ones. Without that file:
Platform constants: build/modeling/platform/copy_alloc-*.json (microbench/copy_alloc.cu, the ROI-like cases:
one copy of a freshly written pageable buffer per size, cudaMalloc / cudaFree with other allocations alive;
the older warm-buffer / lone-allocation cases when a file lacks them), peaks-*.json (launch host cost, empty-kernel t0), loop_gap.cu (c_sync 8.7 us).
LOOP_US, the host time of a launch loop's own iteration outside the CUDA call (0.38-0.44 us per launch in the
traces of floyd_warshall, jacobi_2d, fdtd_2d, pressure), is the one constant read from traces.

Levels (each adds to the one before; error = predicted / measured clean ROI median - 1):
  R0  kernels only (F5): what the model of the old ROI predicts
  R1  + issue / max, synchronizations, copies, allocations, frees, memsets
  R2  + host code (HOST terms, constants from the other inputs)
Oracle variants (measured inputs in place of one model, to show what each model costs):
  R2_dram   R2 with the real pass's measured DRAM reads (r_k measured)
  R2_host   R2 with the input's own measured host time outside CUDA calls
"""
import argparse
import glob
import json
import math
import os
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cache_model as CM  # noqa: E402
import time_model as TM  # noqa: E402
import workload_check as WC  # noqa: E402
import workloads as W  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SYNC_S = TM.SYNC_US * 1e-6
LOOP_S = 0.4e-6


def newest(pattern):
    hits = sorted(glob.glob(os.path.join(REPO, "build", "modeling", "platform", pattern)))
    return hits[-1] if hits else None


def loglog(points, x):
    """Time of a call of size x by log-log interpolation of [{bytes, median_s}, ...] (flat below the first
    point, linear in bytes beyond the last)."""
    pts = [(p["bytes"], p["median_s"]) for p in points]
    if x <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            f = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
            return math.exp(math.log(y0) + f * (math.log(y1) - math.log(y0)))
    return pts[-1][1] * x / pts[-1][0]


def dram_ratios(rec, mod, curves, oracle=False):
    """{kernel: r_k} = predicted (or, oracle, measured real-pass) DRAM reads per launch / flushed DRAM reads per
    launch; kernels without a footprint keep r = 1 (the flushed bytes)."""
    fl = CM.flushed(rec)
    out = {}
    if oracle:
        for k, (n, b) in CM.profiled_real(rec).items():
            if n and fl.get(k):
                out[k] = (b / n) / fl[k]
        return out
    if mod is None:
        return out
    p = dict(rec["problem"]["params"], **(rec["problem"].get("data_stats") or {}))
    arrays = getattr(mod, "ARRAYS", {})
    ws = sum(f(p) for f in arrays.values())
    roi = getattr(mod, "ROI", {})
    up = roi["copy_h2d_B"](p) if "copy_h2d_B" in roi else 0
    m_fresh = CM.interp(curves["reread_clean"], min(up, ws) if ws else up)
    m_re = CM.interp(curves["reread_clean"], ws)
    for k, spec in mod.KERNELS.items():
        if spec.get("dynamic") or "launches" not in spec or not fl.get(k):
            continue
        n, err = WC._safe(spec["launches"], p)
        if err or not n:
            continue
        fr, err = WC._safe(lambda pp: WC.footprint(mod, spec, "reads", pp, n), p)
        if err or fr is None:
            continue
        per = fr / n
        pred = per * m_fresh + (n - 1) * per * m_re
        out[k] = (pred / n) / fl[k]
    return out


def kernel_times(rec, ratios):
    """time_model.predict with the DRAM term of each shape = flushed bytes x r_k (no range pass needed)."""
    pk = TM.peaks_of(rec)
    work = rec["implementation"]["work"]
    out = []
    for s in work["shapes"]:
        pl = s.get("per_launch")
        if not pl or not s.get("launches"):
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
    return out, pk


def host_terms(mod, rec):
    host = getattr(mod, "HOST", None) if mod else None
    if not host:
        return None
    p = dict(rec["problem"]["params"], **(rec["problem"].get("data_stats") or {}))
    vals, err = WC._safe(lambda pp: [f(pp) for f in host.values()], p)
    return None if err else vals


def fit_host(others):
    """Constants of the HOST terms from the other inputs [(terms, outside_s)]; None when too few."""
    if not others or len(others) < len(others[0][0]):
        return None
    try:
        c = WC.lstsq([t for t, _ in others], [y for _, y in others])
    except ValueError:
        return None
    return [max(x, 0.0) for x in c]


def first_call_curves():
    """{kind: (first-call points, second-call points)} of microbench/first_call.cu, medians per size."""
    path = newest("first_call-*.jsonl")
    if not path:
        return None
    by = defaultdict(list)
    with open(path) as f:
        for l in f:
            r = json.loads(l)
            by[r["bytes"]].append(r)
    out = {}
    for kind in ("malloc", "h2d", "launch_sync", "d2h", "free"):
        pts = [[], []]
        for b in sorted(by):
            for i in (0, 1):
                pts[i].append({"bytes": b, "median_s": statistics.median(r[kind][i] for r in by[b])})
        out[kind] = pts
    return out


def calls_time(fc, kind, n, size):
    """n calls of `kind` in a fresh process: the first at its first-call cost, the rest at the second's."""
    if not n:
        return 0.0
    first, second = fc[kind]
    return loglog(first, max(size, 1)) + (n - 1) * loglog(second, max(size, 1))


def copies_time(fc, cp, d, c):
    """A direction's copies, size by size (structure "sizes"; else the mean size): the first copy at the
    fresh-process first-call cost, the second at the second-call cost, every later one at the long-lived
    process's fresh-buffer cost (copy_alloc *_pageable_first): the driver's copy path keeps getting faster
    after the first calls (background_subtraction's 1000 frame uploads run at the long-lived rate)."""
    sizes = sorted(((int(b), n) for b, n in (c.get("sizes") or {}).items()), key=lambda x: -x[1])
    if not sizes:
        sizes = [(c["bytes"] / c["count"], c["count"])]
    later = cp.get(f"{d}_pageable_first") or cp[f"{d}_pageable"]
    first, second = fc[d]
    t, k = 0.0, 0
    for b, n in sizes:
        for _ in range(min(n, 2 - k) if k < 2 else 0):
            t += loglog(first if k == 0 else second, max(b, 1))
            k += 1
            n -= 1
        t += n * loglog(later, max(b, 1))
    return t


def d2h_touched_curve(cp):
    """(points, source) of a copy-back into host pages that are already mapped: the first copy into a written
    or uploaded-from buffer in a fresh process (microbench/d2h_dest.cu, d2h_dest-*.jsonl, modes written and
    uploaded); without that file copy_alloc's d2h_pageable, a buffer copied into repeatedly in a long-lived
    process -- PROVISIONAL, ~1.3x faster than the benchmarks' first copies into touched buffers."""
    path = newest("d2h_dest-*.jsonl")
    if path:
        by = defaultdict(list)
        with open(path) as f:
            for l in f:
                r = json.loads(l)
                if r.get("check") and r.get("mode") in ("written", "uploaded"):
                    by[r["bytes"]].append(r["d2h"][0])
        if by:
            return ([{"bytes": b, "median_s": statistics.median(v)} for b, v in sorted(by.items())],
                    os.path.basename(path))
    return cp["d2h_pageable"], "copy_alloc d2h_pageable (warm buffer; provisional)"


def d2h_split(rec, c):
    """(the copy-backs into already-mapped host pages as a copies entry, [sizes of the copy-backs that touch
    their destination pages first]). The second list is the module's ROI "copy_d2h_first_touch" (a code
    property: a result buffer malloc'd / calloc'd / new'd and never written before the copy), matched size by
    size against the trace's copy sizes; sizes the trace does not have are dropped (workload_check reports
    them)."""
    mod = W.load(rec["key"]["benchmark"])
    spec = (getattr(mod, "ROI", {}) or {}).get("copy_d2h_first_touch") if mod else None
    if not spec:
        return c, []
    p = dict(rec["problem"]["params"], **(rec["problem"].get("data_stats") or {}))
    ft, err = WC._safe(spec, p)
    if err or not ft:
        return c, []
    if not c.get("sizes"):                  # a record without per-size counts: trust the module, mean size for the rest
        first = [int(b) for b in ft][:c["count"]]
        n = c["count"] - len(first)
        return {"count": n, "bytes": max(c["bytes"] - sum(first), 0)}, first
    sizes = {int(b): n for b, n in c["sizes"].items()}
    first = []
    for b in ft:
        b = int(b)
        if sizes.get(b, 0) > 0:
            sizes[b] -= 1
            first.append(b)
    rest = {str(b): n for b, n in sizes.items() if n}
    return {"count": sum(rest.values()), "bytes": sum(int(b) * n for b, n in rest.items()), "sizes": rest}, first


def d2h_time(fc, cp, rec, c):
    """The copy-backs of one input: those that touch their destination pages first at first_call.cu's cost
    (its destinations are calloc'd -- malloc + memset(0) folded by GCC -- so it measures exactly this case:
    ~1.4 GB/s at 1 MiB, ~3.4 GB/s from 16 MiB), the first of them at the first-call cost; the others at the
    touched curve (d2h_touched_curve)."""
    rest, first = d2h_split(rec, c)
    f1, f2 = fc["d2h"]
    t = sum(loglog(f1 if i == 0 else f2, max(b, 1)) for i, b in enumerate(first))
    if rest["count"]:
        curve = cp["_d2h_touched"]
        sizes = [(int(b), n) for b, n in (rest.get("sizes") or {}).items()] or [(rest["bytes"] / rest["count"], rest["count"])]
        t += sum(n * loglog(curve, max(b, 1)) for b, n in sizes)
    return t


def compose(rec, kern, pk, eps, cp, host_s, fc=None):
    """R0 / R1 / R2 of one input, or None when a kernel has no eps from the other inputs."""
    if any(k["kernel"] not in eps for k in kern):
        return None
    st = rec["implementation"]["structure"]
    dev = sum(k["F3"] / eps[k["kernel"]] * k["launches"] for k in kern)
    issue = (st.get("launches") or 0) * (pk["launch_host_s"] + LOOP_S)
    copies = 0.0
    n_alloc, n_free = st.get("alloc_calls") or 0, st.get("free_calls") or 0
    a_size = rec.get("_alloc_B", 0) / n_alloc if n_alloc and rec.get("_alloc_B") else 1 << 20
    first_launch = 0.0
    if fc:
        for d, c in (st.get("copies") or {}).items():
            if c.get("count") and d == "d2h" and "_d2h_touched" in cp:
                copies += d2h_time(fc, cp, rec, c)
            elif c.get("count") and d in ("h2d", "d2h"):
                copies += copies_time(fc, cp, d, c)
            elif c.get("count"):                    # device-to-device: at most a DRAM pass, rare in Level 1
                copies += c["count"] * pk["t0_grid"][0][1]
        setup = calls_time(fc, "malloc", n_alloc, a_size) + calls_time(fc, "free", n_free, a_size)
        if st.get("launches"):
            ls = fc["launch_sync"]
            first_launch = max(0.0, ls[0][0]["median_s"] - ls[1][0]["median_s"])
    else:
        for d, c in (st.get("copies") or {}).items():
            if c.get("count"):
                curve = cp.get(f"{d}_pageable_first") or cp[f"{d}_pageable"] if d in ("h2d", "d2h") else cp["d2h_pageable"]
                copies += c["count"] * loglog(curve, max(c["bytes"] / c["count"], 1))
        setup = (n_alloc * loglog(cp.get("cudaMalloc_live") or cp["cudaMalloc"], a_size)
                 + n_free * loglog(cp.get("cudaFree_live") or cp["cudaFree"], a_size))
    memset = ((st.get("memset") or {}).get("count") or 0) * pk["t0_grid"][0][1]
    sync = (st.get("sync_calls") or 0) * SYNC_S
    r1 = max(issue, dev) + sync + copies + setup + memset + first_launch
    return {"R0": dev, "R1": r1, "R2": r1 + (host_s or 0.0),
            "parts": {"kernels": dev, "issue": issue, "sync": sync, "copies": copies, "setup": setup,
                      "memset": memset, "first_launch": first_launch, "host": host_s or 0.0}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records")
    ap.add_argument("--detail", action="store_true")
    ap.add_argument("--no-first-call", action="store_true", help="copies / allocations from copy_alloc-*.json")
    ap.add_argument("--d2h-untouched-only", action="store_true",
                    help="every copy-back at the first-touch cost (the model before 2026-11-13)")
    a = ap.parse_args()
    with open(newest("copy_alloc-*.json")) as f:
        cp = json.load(f)
    if not a.d2h_untouched_only:
        cp["_d2h_touched"], src = d2h_touched_curve(cp)
        print(f"copy-backs into touched pages: {src}", file=sys.stderr)
    with open(newest("l2_curves-*.json")) as f:
        curves = json.load(f)
    fc = None if a.no_first_call else first_call_curves()
    with open(a.records) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    recs = [r for r in recs if not r["missing"] and r["implementation"].get("work") and r["outcome"]]
    items = []
    for rec in recs:
        mod = W.load(rec["key"]["benchmark"])
        if mod is not None and getattr(mod, "ALLOCS", None) is not None:
            p = dict(rec["problem"]["params"], **(rec["problem"].get("data_stats") or {}))
            al = mod.ALLOCS
            n_of = (lambda x: 1) if isinstance(al, (list, tuple)) else (lambda x: al[x](p))
            v, err = WC._safe(lambda pp: sum(n_of(x) * mod.ARRAYS[x](pp) for x in al), p)
            rec["_alloc_B"] = v if not err else 0
        variants = {}
        for name, oracle in (("model", False), ("dram", True)):
            kern, pk = kernel_times(rec, dram_ratios(rec, mod, curves, oracle))
            for k in kern:
                k["eps"] = k["F3"] / k["measured_s"] if k["measured_s"] else None
            variants[name] = kern
        seg = (rec["implementation"]["structure"] or {}).get("segments") or {}
        out_s, oc = seg.get("outside_s"), rec["outcome"]
        if out_s is not None and oc.get("roi_s") and oc.get("profiled_roi_s"):
            out_s = max(0.0, oc["roi_s"] - (oc["profiled_roi_s"] - out_s))      # the clean runs' host time
        items.append({"rec": rec, "mod": mod, "pk": pk, "variants": variants, "host": host_terms(mod, rec),
                      "outside_s": out_s})
    by = defaultdict(list)
    for it in items:
        by[it["rec"]["key"]["benchmark"]].append(it)
    rows = []
    for it in items:
        rec = it["rec"]
        others = [o for o in by[rec["key"]["benchmark"]] if o is not it]
        meas = rec["outcome"]["roi_s"]
        mod = it["mod"]
        dyn = bool(mod and (getattr(mod, "ROI_DYNAMIC", None) or any(k.get("dynamic") for k in mod.KERNELS.values())))
        row = {"benchmark": rec["key"]["benchmark"], "input_id": rec["key"]["input_id"], "roi_s": meas,
               "counts_from_run": dyn}
        hc = fit_host([(o["host"], o["outside_s"]) for o in others if o["host"] and o["outside_s"] is not None]) \
            if it["host"] else None
        host_pred = sum(c * t for c, t in zip(hc, it["host"])) if hc else (None if it["host"] else 0.0)
        for vname in ("model", "dram"):
            eps = CM_eps(others, vname)
            o = compose(rec, it["variants"][vname], it["pk"], eps, cp, host_pred, fc)
            if vname == "model":
                if o:
                    row.update({lvl: o[lvl] for lvl in ("R0", "R1", "R2")})
                    row["parts"] = o["parts"]
                    if it["host"] and host_pred is None:
                        row["R2"] = None                   # HOST terms without constants from other inputs
                    oh = compose(rec, it["variants"][vname], it["pk"], eps, cp, it["outside_s"], fc)
                    row["R2_host"] = oh["R2"] if oh else None
            elif o:
                row["R2_dram"] = o["R2"] if row.get("R2") is not None else None
        for lvl in ("R0", "R1", "R2", "R2_dram", "R2_host"):
            row[f"err_{lvl}"] = row[lvl] / meas - 1 if row.get(lvl) is not None else None
        rows.append(row)
        print(json.dumps(row if a.detail else {k: v for k, v in row.items() if k != "parts"}))
    summ = {"summary": "median |ROI error| (predicted / measured clean median - 1) and how many inputs are within "
                       "20 % / a factor of 2", "counts_from_run": sorted({r["benchmark"] for r in rows
                                                                          if r["counts_from_run"]})}
    for lvl in ("R0", "R1", "R2", "R2_dram", "R2_host"):
        e = [abs(r[f"err_{lvl}"]) for r in rows if r.get(f"err_{lvl}") is not None]
        lg = [abs(math.log2(1 + r[f"err_{lvl}"])) for r in rows if r.get(f"err_{lvl}") is not None and r[f"err_{lvl}"] > -1]
        summ[lvl] = {"inputs": len(e), "median": round(statistics.median(e), 3) if e else None,
                     "within_20pct": sum(1 for x in e if x <= 0.2), "within_x2": sum(1 for x in lg if x <= 1)}
    print(json.dumps(summ))
    return 0


def CM_eps(others, vname):
    """eps per kernel name from the other inputs' kernels of the same variant (time_model.eps_by_kernel)."""
    return TM.eps_by_kernel([(o["rec"], o["variants"][vname]) for o in others])


if __name__ == "__main__":
    sys.exit(main())
