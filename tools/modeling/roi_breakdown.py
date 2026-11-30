#!/usr/bin/env python3
"""Per input: the ROI time model's prediction (roi_model.py, level R2) split into its parts, each against the
same part measured on the input's timeline, with the counter-model formula and unit cost behind each part.

    roi_breakdown.py RECORDS.jsonl --out FILE.jsonl [--csv FILE.csv] [--no-first-call] [--d2h-untouched-only]

Parts (predicted | measured):
  kernels  max(launches x (host launch cost + loop), sum_k F3_k / eps_k) + the first launch's extra
           | GPU time with a kernel running, plus GPU idle time inside launch calls
  copies   the copies, size by size in issue order (roi_model.h2d_time / d2h_time)
           | copy activity while no kernel runs, plus GPU idle time inside cudaMemcpy calls
  setup    cudaMalloc + cudaFree calls at their cost by size (roi_model.setup_sizes)
           | GPU idle time inside allocation / free calls
  sync     the markers' syncs x c_end + the others x c_loop | GPU idle time inside synchronize calls
  memset   memsets x t0 | memset activity while no kernel runs + idle time inside memset calls
  other    -- | GPU idle time inside any other CUDA call (stream / event creation, ...)
  host     sum_j c_j HOST_j (constants from the other inputs) | time with no device activity and no CUDA call
The measured parts come from the profiled run's timeline, every instant counted once (kernel > copy/memset >
the CUDA call the host was in > outside any call), so they partition the profiled window; each is then scaled by
clean ROI / profiled ROI ("meas_s"; unscaled: "meas_profiled_s"). The host part is thereby the same quantity
roi_model.py fits its HOST constants on and workload_check.py checks (workload_check.host_time: the profiled run's
segments.idle_outside_s x the same scale; the row's "host_record_s"). The scaled parts add up to the clean ROI
when the trace's window equals the profiled ROI the markers logged; a row where they differ by more than 2 %
carries "closure" and is listed in the summary line (never adjusted silently).
Formulas are the registry's own source text (workloads/<benchmark>.py) with their value at the input's params;
"trace" marks a count the registry leaves dynamic (taken from the input's nsys trace). The model options are
roi_model.py's (--no-first-call, --d2h-untouched-only); records of removed benchmarks are skipped.
"""
import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import roi_model as RM  # noqa: E402
import time_model as TM  # noqa: E402
import trace_lib as T  # noqa: E402
import workload_check as WC  # noqa: E402
import workloads as W  # noqa: E402

REPO = RM.REPO
CLASSES = [("setup", re.compile(r"^cu(da)?(Malloc|MemAlloc|Free|MemFree|HostAlloc|MallocHost|HostRegister|FreeHost)")),
           ("copies", re.compile(r"^cu(da)?Memcpy")),
           ("memset", re.compile(r"^cu(da)?Memset")),
           ("sync", re.compile(r"^cu(da)?(DeviceSynchronize|StreamSynchronize|EventSynchronize|CtxSynchronize|StreamQuery|EventQuery)")),
           ("kernels", re.compile(r"^cu(da)?(LaunchKernel|LaunchKernelEx|LaunchCooperativeKernel|GraphLaunch)")),
           ("other", re.compile(r"."))]
PARTS = ("kernels", "copies", "setup", "sync", "memset", "other", "host")


CLOSURE_TOL = 0.02


def measured_parts(run_dir):
    """({part: seconds}, window seconds) of the profiled run's ROI window, every instant counted once; ValueError
    on an empty window."""
    run = T.Run(os.path.join(REPO, run_dir))
    wins, _ = run.windows()
    if not wins or not any(T.length(w) for w in wins.values()):
        raise ValueError(f"{run_dir}: empty ROI window")
    acc = {k: 0.0 for k in PARTS}
    window = 0
    for p, win in wins.items():
        if not win:
            continue
        window += T.length(win)
        lo, hi = win[0][0], win[-1][1]

        def act(t):
            if t not in run.tables:
                return []
            return [list(r) for r in run.db.execute(
                f"select start, end from {t} where (globalPid >> 24) = ? and end > ? and start < ?", (p, lo, hi))]
        k = T.intersect(T.merge(act("CUPTI_ACTIVITY_KIND_KERNEL")), win)
        cp = T.subtract(T.intersect(T.merge(act("CUPTI_ACTIVITY_KIND_MEMCPY")), win), k)
        ms = T.subtract(T.subtract(T.intersect(T.merge(act("CUPTI_ACTIVITY_KIND_MEMSET")), win), k), cp)
        acc["kernels"] += T.length(k)
        acc["copies"] += T.length(cp)
        acc["memset"] += T.length(ms)
        rem = T.subtract(win, T.merge(k + cp + ms))
        calls = defaultdict(list)
        for s, e, n in run.db.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME "
                                      "where (globalTid >> 24) = ? and end > ? and start < ?", (p, lo, hi)):
            name = run.names.get(n, "") or ""
            for c, rx in CLASSES:
                if rx.match(name):
                    calls[c].append([s, e])
                    break
        for c, _ in CLASSES:
            m = T.merge(calls[c])
            acc[c] += T.length(T.intersect(rem, m))
            rem = T.subtract(rem, m)
        acc["host"] += T.length(rem)
    return {k: v / 1e9 for k, v in acc.items()}, window / 1e9


_SEG = {}


def _segments(mod):
    """{path: source text} of the registry's dict-valued formulas: ("ROI", key), ("HOST", term),
    ("KERNELS", kernel, field[, op]) -- read from the module's syntax tree, so several formulas on one line and
    constant lambdas come out exactly."""
    import ast
    name = mod.__name__
    if name in _SEG:
        return _SEG[name]
    with open(mod.__file__) as f:
        text = f.read()
    out = {}

    def walk(node, path):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant):
                    walk(v, path + (k.value,))
        else:
            seg = ast.get_source_segment(text, node) or ""
            if isinstance(node, ast.Lambda):
                seg = ast.get_source_segment(text, node.body) or seg
            out[path] = " ".join(seg.split())
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("ROI", "HOST", "KERNELS"):
                walk(node.value, (node.targets[0].id,))
    _SEG[name] = out
    return out


def src(mod, *path):
    """Source text of a registry formula (the lambda's body, or the call / name it refers to)."""
    if mod is None:
        return None
    return _segments(mod).get(tuple(path))


def val(f, p):
    v, err = WC._safe(f, p)
    return None if err else v


def formula(mod, key, p):
    """(text, value) of a ROI quantity: the registry formula, 'dynamic' or None."""
    if mod is None:
        return None, None
    roi = getattr(mod, "ROI", {})
    if key in roi:
        return src(mod, "ROI", key) or "(computed)", val(roi[key], p)
    if key in getattr(mod, "ROI_DYNAMIC", {}):
        return "dynamic (trace)", None
    return None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records")
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv")
    RM.add_model_args(ap)
    a = ap.parse_args()
    pf = RM.load_platform(a)
    with open(a.records) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    items = RM.prepare(recs, pf)
    by = defaultdict(list)
    for it in items:
        by[it["rec"]["key"]["benchmark"]].append(it)
    rows, open_rows = [], []
    for it in items:
        rec, mod, p, pk = it["rec"], it["mod"], it["p"], it["pk"]
        kern = it["variants"]["model"]["kern"]
        ratios = it["variants"]["model"]["ratios"]
        others = [o for o in by[rec["key"]["benchmark"]] if o is not it]
        o = RM.predict(it, others)
        eps = o.get("eps") or TM.eps_by_kernel([(x["rec"], x["variants"]["model"]["kern"]) for x in others])
        meas_roi = rec["outcome"]["roi_s"]
        row = {"benchmark": rec["key"]["benchmark"], "input_id": rec["key"]["input_id"], "roi_s": meas_roi,
               "pred_s": o.get("R2"), "why_no_prediction": o.get("why"), "complete": not it["dropped"],
               "kernel_shapes_without_counters": it["dropped"] or None, "fallbacks": it["flags"],
               "sources": dict(it["sources"]), "host_record_s": it["host_s"], "host_why": it["host_why"]}
        prof = rec["outcome"].get("profiled_roi_s")
        try:
            raw, window = measured_parts(rec["provenance"]["timing_run"])
        except (ValueError, OSError, KeyError) as exc:
            raw, window = None, None
            row["measured_error"] = f"{type(exc).__name__}: {exc}"
        scale = meas_roi / prof if prof and meas_roi else None
        mp = {k: v * scale for k, v in raw.items()} if raw and scale else None
        if raw and scale:
            row["scale"] = scale
            row["closure"] = sum(mp.values()) / meas_roi - 1
            if abs(row["closure"]) > CLOSURE_TOL:
                open_rows.append(f"{row['benchmark']}/{row['input_id']} {row['closure']:+.3f}")
        elif raw:
            row["measured_error"] = "no clean or profiled ROI time: the parts cannot be scaled"
        pp = o.get("parts")
        pred = None
        if pp:
            pred = {"kernels": max(pp["issue"], pp["kernels"]) + pp["first_launch"], "copies": pp["copies"],
                    "setup": pp["setup"], "sync": pp["sync"], "memset": pp["memset"], "other": 0.0,
                    "host": pp["host"]}
        row["parts"] = {k: {"pred_s": pred[k] if pred else None, "meas_s": mp[k] if mp else None,
                            "meas_profiled_s": raw[k] if raw else None,
                            "err": (pred[k] / mp[k] - 1) if pred and mp and mp[k] else None} for k in PARTS}
        # formulas and unit costs
        st = rec["implementation"]["structure"]
        det = {}
        kd = defaultdict(lambda: {"launches": 0, "pred_s": 0.0, "meas_s": 0.0, "bound": defaultdict(float)})
        for k in kern:
            d = kd[k["kernel"]]
            d["launches"] += k["launches"]
            d["meas_s"] += (k["measured_s"] or 0) * k["launches"]
            if k["kernel"] in eps:
                d["pred_s"] += k["F3"] / eps[k["kernel"]] * k["launches"]
            d["bound"][k["bound"]] += k["F3"] * k["launches"]
        klist = []
        for name, d in sorted(kd.items(), key=lambda kv: -kv[1]["meas_s"]):
            spec = (mod.KERNELS.get(name) if mod else None) or {}
            ent = {"kernel": name, "launches": d["launches"], "pred_s": d["pred_s"] if name in eps else None,
                   "meas_s": d["meas_s"], "eps": eps.get(name), "bound": max(d["bound"], key=d["bound"].get),
                   "dram_ratio": ratios.get(name),
                   "launches_formula": "dynamic (trace)" if spec.get("dynamic") else src(mod, "KERNELS", name, "launches")}
            if spec.get("ops") and spec.get("ops") != "compiled":
                ent["flops_formula"] = {op: src(mod, "KERNELS", name, "ops", op) for op in spec["ops"]}
            elif spec.get("ops") == "compiled":
                ent["flops_formula"] = "compiled (a per-unit constant of the build)"
            if spec.get("global_B"):
                ent["global_B_formula"] = src(mod, "KERNELS", name, "global_B")
            for fld in ("reads", "read_B"):
                if spec.get(fld) is not None:
                    ent["footprint_formula"] = src(mod, "KERNELS", name, fld)
            klist.append(ent)
        det["kernels"] = {"launches": st.get("launches"), "issue_s": pp["issue"] if pp else None,
                          "unit": f"issue {pk['launch_host_s'] * 1e6:.2f} + {RM.LOOP_S * 1e6:.1f} us per launch; "
                                  f"first launch +{pf['first_launch_s'] * 1e6:.1f} us",
                          "per_kernel": klist}
        fixed = it["fixed"] or {}
        cps = {}
        for d, c in (st.get("copies") or {}).items():
            ftc, vc = formula(mod, f"copy_{d}_count", p)
            ftb, vb = formula(mod, f"copy_{d}_B", p)
            cps[d] = {"count": c.get("count"), "bytes": c.get("bytes"), "count_formula": ftc, "count_value": vc,
                      "bytes_formula": ftb, "bytes_value": vb, "sizes": c.get("sizes"),
                      "first_sizes": c.get("first_sizes"),
                      "pred_s": (fixed.get("copies_by_direction") or {}).get(d)}
            if d == "d2h" and fixed.get("d2h"):
                cps[d].update(fixed["d2h"])
        ftm, vm = formula(mod, "memcpy_calls", p)
        det["copies"] = {"memcpy_calls": st.get("memcpy_calls"), "memcpy_calls_formula": ftm, "by_direction": cps,
                         "unit": "uploads: the first two at first_call.cu's fresh-process first / second-call cost, "
                                 "the rest at copy_alloc.cu's long-lived fresh-buffer cost, by size in issue order; "
                                 "copy-backs: into never-touched host pages (ROI copy_d2h_first_touch) or touched "
                                 "pages, each as the process's first copy-back or a later one (roi_model.py, copy-back "
                                 "curves; the curves used are in the row's sources)"}
        fa, va = formula(mod, "alloc_calls", p)
        if fa is None and mod is not None and getattr(mod, "ALLOCS", None) is not None:
            fa = f"ALLOCS: {', '.join(mod.ALLOCS)}"
            va = len(mod.ALLOCS) if isinstance(mod.ALLOCS, (list, tuple)) else val(
                lambda pp_: sum(f(pp_) for f in mod.ALLOCS.values()), p)
        ff, vf = formula(mod, "free_calls", p)
        det["setup"] = {"alloc_calls": st.get("alloc_calls"), "alloc_formula": fa, "alloc_value": va,
                        "free_calls": st.get("free_calls"), "free_formula": ff, "free_value": vf,
                        "unit": "the first cudaMalloc / cudaFree at first_call.cu's fresh-process first-call cost, "
                                "the others at copy_alloc.cu's cost with other allocations alive, by array size"}
        fs, vs = formula(mod, "sync_calls", p)
        det["sync"] = {"sync_calls": st.get("sync_calls"), "marker_sync_calls": st.get("ctx_sync_calls"),
                       "formula": fs, "value": vs,
                       "unit": f"the markers' cuCtxSynchronize {TM.SYNC_IDLE_US} us each, every other synchronize "
                               f"{TM.SYNC_US} us"}
        fm, vm2 = formula(mod, "memset_calls", p)
        det["memset"] = {"memsets": (st.get("memset") or {}).get("count"), "formula": fm, "value": vm2,
                         "unit": f"t0 = {pk['t0_grid'][0][1] * 1e6:.2f} us each"}
        hc = o.get("host_constants")
        if it["host"]:
            names = list(getattr(mod, "HOST"))
            det["host"] = {"terms": [{"term": n, "formula": src(mod, "HOST", n), "value": v,
                                      "constant_s": hc[i] if hc else None}
                                     for i, (n, v) in enumerate(zip(names, it["host"]))],
                           "unit": "constants solved over the other inputs' host time (workload_check.host_time)"}
        else:
            det["host"] = {"terms": [], "unit": "no HOST terms: host code predicted 0"}
        row["detail"] = det
        row["counts_from_run"] = RM.counts_from_run(mod)
        rows.append(row)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["benchmark", "input_id", "roi_ms", "pred_ms", "err", "closure"]
                       + [f"{k}_{x}" for k in PARTS for x in ("pred_ms", "meas_ms", "err")])
            fmt = lambda v, x="{:.4f}": x.format(v) if v is not None else ""
            for r in rows:
                pr = r["pred_s"]
                w.writerow([r["benchmark"], r["input_id"], f"{r['roi_s'] * 1e3:.4f}", fmt(pr * 1e3 if pr else None),
                            fmt(pr / r["roi_s"] - 1 if pr else None, "{:+.3f}"), fmt(r.get("closure"), "{:+.3f}")]
                           + [x for k in PARTS for x in (
                               fmt(r["parts"][k]["pred_s"] * 1e3 if r["parts"][k]["pred_s"] is not None else None),
                               fmt(r["parts"][k]["meas_s"] * 1e3 if r["parts"][k]["meas_s"] is not None else None),
                               fmt(r["parts"][k]["err"], "{:+.3f}"))])
    print(json.dumps({"inputs": len(rows), "out": a.out,
                      "measured_unavailable": sum(1 for r in rows if r.get("measured_error")),
                      "decomposition_open": open_rows,
                      "note": f"rows whose scaled measured parts differ from the clean ROI by more than "
                              f"{CLOSURE_TOL:.0%} (the trace's window vs the profiled ROI the markers logged)"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
