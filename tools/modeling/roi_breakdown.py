#!/usr/bin/env python3
"""Per input: the ROI time model's prediction (roi_model.py, level R2) split into its parts, each against the
same part measured on the input's timeline, with the counter-model formula and unit cost behind each part.

    roi_breakdown.py RECORDS.jsonl --out FILE.jsonl [--csv FILE.csv]

Parts (predicted | measured):
  kernels  max(launches x (host launch cost + loop), sum_k F3_k / eps_k) + the first launch's extra
           | GPU time with a kernel running, plus GPU idle time inside launch calls
  copies   the copies, size by size, at the fresh-process / long-lived costs (roi_model.copies_time)
           | copy activity while no kernel runs, plus GPU idle time inside cudaMemcpy calls
  setup    cudaMalloc + cudaFree calls x their cost by size
           | GPU idle time inside allocation / free calls
  sync     sync_calls x c_sync | GPU idle time inside synchronize calls
  memset   memsets x t0 | memset activity while no kernel runs + idle time inside memset calls
  other    -- | GPU idle time inside any other CUDA call (stream / event creation, ...)
  host     sum_j c_j HOST_j (constants from the other inputs) | host time outside CUDA calls, clean-run estimate
The measured parts come from the profiled run's timeline (every instant counted once: kernel > copy/memset >
the CUDA call the host was in > outside any call); the host part is replaced by the clean-run estimate
(clean ROI - (profiled ROI - profiled host time)), so the measured parts add up to the clean ROI median.
Formulas are the registry's own source text (workloads/<benchmark>.py) with their value at the input's params;
"trace" marks a count the registry leaves dynamic (taken from the input's nsys trace).
"""
import argparse
import csv
import json
import linecache
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cache_model as CM  # noqa: E402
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


def measured_parts(run_dir):
    """{part: seconds} of the profiled run's ROI window, every instant counted once."""
    run = T.Run(os.path.join(REPO, run_dir))
    wins, _ = run.windows()
    acc = defaultdict(float)
    for p, win in wins.items():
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
    return {k: v / 1e9 for k, v in acc.items()}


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


def formula(mod, key, p, kind="ROI"):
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
    a = ap.parse_args()
    with open(RM.newest("copy_alloc-*.json")) as f:
        cp = json.load(f)
    cp["_d2h_touched"], d2h_src = RM.d2h_touched_curve(cp)
    with open(RM.newest("l2_curves-*.json")) as f:
        curves = json.load(f)
    fc = RM.first_call_curves()
    with open(a.records) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    recs = [r for r in recs if not r["missing"] and r["implementation"].get("work") and r["outcome"]]
    items = []
    for rec in recs:
        mod = W.load(rec["key"]["benchmark"])
        p = dict(rec["problem"]["params"], **(rec["problem"].get("data_stats") or {}))
        if mod is not None and getattr(mod, "ALLOCS", None) is not None:
            al = mod.ALLOCS
            n_of = (lambda x: 1) if isinstance(al, (list, tuple)) else (lambda x: al[x](p))
            v, err = WC._safe(lambda pp: sum(n_of(x) * mod.ARRAYS[x](pp) for x in al), p)
            rec["_alloc_B"] = v if not err else 0
        ratios = RM.dram_ratios(rec, mod, curves)
        kern, pk = RM.kernel_times(rec, ratios)
        for k in kern:
            k["eps"] = k["F3"] / k["measured_s"] if k["measured_s"] else None
        seg = (rec["implementation"]["structure"] or {}).get("segments") or {}
        out_s, oc = seg.get("outside_s"), rec["outcome"]
        if out_s is not None and oc.get("roi_s") and oc.get("profiled_roi_s"):
            out_s = max(0.0, oc["roi_s"] - (oc["profiled_roi_s"] - out_s))
        items.append({"rec": rec, "mod": mod, "p": p, "pk": pk, "kern": kern, "ratios": ratios,
                      "host": RM.host_terms(mod, rec), "outside_s": out_s})
    by = defaultdict(list)
    for it in items:
        by[it["rec"]["key"]["benchmark"]].append(it)
    rows = []
    for it in items:
        rec, mod, p, pk, kern = it["rec"], it["mod"], it["p"], it["pk"], it["kern"]
        others = [o for o in by[rec["key"]["benchmark"]] if o is not it]
        eps = TM.eps_by_kernel([(o["rec"], o["kern"]) for o in others])
        hc = RM.fit_host([(o["host"], o["outside_s"]) for o in others if o["host"] and o["outside_s"] is not None]) \
            if it["host"] else None
        host_pred = sum(c * t for c, t in zip(hc, it["host"])) if hc else (None if it["host"] else 0.0)
        o = RM.compose(rec, kern, pk, eps, cp, host_pred or 0.0, fc)
        meas_roi = rec["outcome"]["roi_s"]
        row = {"benchmark": rec["key"]["benchmark"], "input_id": rec["key"]["input_id"], "roi_s": meas_roi,
               "pred_s": o["R2"] if o and host_pred is not None else None,
               "why_no_prediction": None if o else "a kernel has no eps from another input (single-input benchmark "
                                                   "or a kernel only this input runs)"}
        if o and host_pred is None:
            row["why_no_prediction"] = "HOST terms without constants from other inputs"
        mp = measured_parts(rec["provenance"]["timing_run"])
        mp["host"] = it["outside_s"] if it["outside_s"] is not None else mp.get("host", 0.0)
        mp["kernels"] += 0.0
        st = rec["implementation"]["structure"]
        pp = o["parts"] if o else None
        pred = None
        if pp:
            pred = {"kernels": max(pp["issue"], pp["kernels"]) + pp["first_launch"], "copies": pp["copies"],
                    "setup": pp["setup"], "sync": pp["sync"], "memset": pp["memset"], "other": 0.0,
                    "host": pp["host"]}
        row["parts"] = {k: {"pred_s": pred[k] if pred else None, "meas_s": mp.get(k, 0.0),
                            "err": (pred[k] / mp[k] - 1) if pred and mp.get(k) else None} for k in PARTS}
        # formulas and unit costs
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
                   "dram_ratio": it["ratios"].get(name),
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
                                  f"first launch +{(pp or {}).get('first_launch', 0) * 1e6:.1f} us",
                          "per_kernel": klist}
        cps = {}
        for d, c in (st.get("copies") or {}).items():
            ftc, vc = formula(mod, f"copy_{d}_count", p)
            ftb, vb = formula(mod, f"copy_{d}_B", p)
            if d == "d2h" and fc and c.get("count"):
                pred_d = RM.d2h_time(fc, cp, rec, c)
                first_touch = RM.d2h_split(rec, c)[1]
            else:
                pred_d = RM.copies_time(fc, cp, d, c) if d == "h2d" and fc and c.get("count") else None
                first_touch = None
            cps[d] = {"count": c.get("count"), "bytes": c.get("bytes"), "count_formula": ftc, "count_value": vc,
                      "bytes_formula": ftb, "bytes_value": vb, "sizes": c.get("sizes"), "pred_s": pred_d}
            if first_touch is not None:
                cps[d]["first_touch_sizes"] = first_touch
        ftm, vm = formula(mod, "memcpy_calls", p)
        det["copies"] = {"memcpy_calls": st.get("memcpy_calls"), "memcpy_calls_formula": ftm, "by_direction": cps,
                         "unit": "uploads: fresh-process first / second call (first_call.cu), later copies at the "
                                 "long-lived fresh-buffer cost (copy_alloc.cu), by size; copy-backs: those into "
                                 "never-touched host pages (module ROI copy_d2h_first_touch) at first_call.cu's "
                                 f"cost, the others at {d2h_src}"}
        fa, va = formula(mod, "alloc_calls", p)
        if fa is None and mod is not None and getattr(mod, "ALLOCS", None) is not None:
            fa, va = f"ALLOCS: {', '.join(mod.ALLOCS)}", len(mod.ALLOCS) if isinstance(mod.ALLOCS, (list, tuple)) else None
        ff, vf = formula(mod, "free_calls", p)
        det["setup"] = {"alloc_calls": st.get("alloc_calls"), "alloc_formula": fa, "alloc_value": va,
                        "alloc_B": rec.get("_alloc_B"), "free_calls": st.get("free_calls"), "free_formula": ff,
                        "free_value": vf,
                        "unit": "cudaMalloc / cudaFree in a fresh process: first call, then second-call cost, by size"}
        fs, vs = formula(mod, "sync_calls", p)
        det["sync"] = {"sync_calls": st.get("sync_calls"), "formula": fs, "value": vs, "unit": f"{TM.SYNC_US} us each"}
        fm, vm2 = formula(mod, "memset_calls", p)
        det["memset"] = {"memsets": (st.get("memset") or {}).get("count"), "formula": fm, "value": vm2,
                         "unit": f"t0 = {pk['t0_grid'][0][1] * 1e6:.2f} us each"}
        if it["host"]:
            names = list(getattr(mod, "HOST"))
            det["host"] = {"terms": [{"term": n, "formula": src(mod, "HOST", n), "value": v,
                                      "constant_s": hc[i] if hc else None}
                                     for i, (n, v) in enumerate(zip(names, it["host"]))],
                           "unit": "constants solved over the other inputs' clean-run host time"}
        else:
            det["host"] = {"terms": [], "unit": "no HOST terms: host code predicted 0"}
        row["detail"] = det
        row["counts_from_run"] = bool(mod and (getattr(mod, "ROI_DYNAMIC", None)
                                              or any(k.get("dynamic") for k in mod.KERNELS.values())))
        rows.append(row)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["benchmark", "input_id", "roi_ms", "pred_ms", "err"]
                       + [f"{k}_{x}" for k in PARTS for x in ("pred_ms", "meas_ms", "err")])
            for r in rows:
                pr = r["pred_s"]
                w.writerow([r["benchmark"], r["input_id"], f"{r['roi_s'] * 1e3:.4f}",
                            f"{pr * 1e3:.4f}" if pr else "", f"{pr / r['roi_s'] - 1:+.3f}" if pr else ""]
                           + [x for k in PARTS for x in (
                               f"{r['parts'][k]['pred_s'] * 1e3:.4f}" if r["parts"][k]["pred_s"] is not None else "",
                               f"{r['parts'][k]['meas_s'] * 1e3:.4f}",
                               f"{r['parts'][k]['err']:+.3f}" if r["parts"][k]["err"] is not None else "")])
    print(f"{len(rows)} inputs -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
