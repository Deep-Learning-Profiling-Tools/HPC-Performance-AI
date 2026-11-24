#!/usr/bin/env python3
"""Cache model, first version: DRAM bytes the kernels of a Level 1 ROI read, predicted from the workload
registry (no run) and checked against the real pass of counters.py (every launch in its real cache state).

    cache_model.py RECORDS.jsonl [--curves FILE] [--detail]      (records from record.py --list)

Inputs of the prediction, all known before a run:
  - per kernel, the bytes each launch reads at least once (workloads/<b>.py "reads" / "read_B" over ARRAYS),
    the launch count, and the working set W = the sum of the module's ARRAYS (the device buffers the ROI's
    kernels touch);
  - U, the bytes uploaded inside the ROI (ROI "copy_h2d_B");
  - the platform's measured L2 curves (microbench/l2_cache.cu state mode, build/modeling/platform/l2_curves-*.json):
    DRAM share of the first read after an upload into a fresh L2 (a Level 1 ROI starts in a fresh process),
    and of a re-read, as functions of the array size.
Model: the first launch of every kernel reads its footprint x m_fresh(min(U, W)) (repeated uploads into the
same buffers -- background_subtraction's frames -- occupy W, not U); every later launch reads it x m_reread(W).
The working set W (the re-use distance) is taken three ways, all reported (--ws picks the one printed per input):
  arrays     the sum of the module's ARRAYS (over-states ROIs with one set of buffers per entry: channel_shuffle)
  kernel     the kernel's own per-launch footprint, reads + writes (a loop of one kernel over the same data)
  iteration  the sum over the ROI's kernels of one launch's reads + writes (a loop of several kernels)
  min        the smaller of arrays and iteration
--fresh reread (default, also FRESH when the module is imported: roi_model.py) takes the re-read curve for the
first read after the upload too: the microbenchmark's first-read curve misses more than the benchmarks' first
launches do below ~64 MiB. (l2_cache.cu uploaded that curve's data from a calloc'd host buffer until 2026-11-24,
i.e. from lazily zero-filled pages; to be measured again with the written buffer of the fixed source.)
Result 2026-11-10 (145 inputs, the first 150 ROI launches each; inputs moving >= 1 MB): arrays + reread is
best -- C1 within 1.5x of the measured DRAM reads on 51 / 83 inputs, median 1.06x, p75 3.5x; no reuse (C0)
48 / 83, p75 10x; C2 57 / 83. kernel / iteration under-state the loop's working set (p75 13-27x).
Remaining misses: re-use inside one launch beyond the L2 (binary_search, mat_mat_shared:
noted in their modules), local memory (ep), working sets near the 80-96 MiB knee.
Comparison only over the launches the real pass profiled (the first --real-limit ROI launches): per kernel,
measured = the sum over its profiled launches, predicted = the model for that many launches.
Known gap: wavefront / streaming codes (needleman_wunsch's anti-diagonals) re-use data across consecutive
launches at a distance far below W; W over-states their misses. Three levels are reported against the measured real-pass DRAM reads (sum over shapes of nsys
launches x the mean of the profiled launches):
  C0  no reuse: footprint x launches (every launch from DRAM; what the flushed kernels pass measures)
  C1  the model above
  C2  C1, but kernels whose module states "footprint_note" (reuse inside one launch beyond the L2, gathers)
      take the flushed kernels-pass DRAM reads per launch as their footprint (measured, so C2 is not a
      no-run prediction: it shows how much of C1's error those kernels carry)
"""
import argparse
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_lib as T  # noqa: E402
import workloads as W  # noqa: E402
import workload_check as WC  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def interp(curve, x):
    """Linear interpolation of [[size, share], ...]; 0 below the first point's share at size 0, the last share
    above the last point (1 beyond 1.25 x it)."""
    if x <= curve[0][0]:
        return curve[0][1] * x / curve[0][0] if curve[0][0] else curve[0][1]
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return 1.0 if x > 1.25 * curve[-1][0] else curve[-1][1]


def measured_real(rec):
    """{kernel: DRAM read bytes over its ROI launches} from the real pass; None without one."""
    work = (rec["implementation"].get("work") or {})
    if not work.get("real"):
        return None
    out = {}
    for s in work.get("shapes") or []:
        r = s.get("real") or {}
        if s.get("launches") and r.get("mean"):
            out[s["kernel"]] = out.get(s["kernel"], 0.0) + s["launches"] * r["mean"]["dram_read_B"]
    return out


def flushed(rec):
    """{kernel: DRAM read bytes per launch, launch-weighted mean} of the kernels pass (caches flushed)."""
    n, b = {}, {}
    for s in (rec["implementation"].get("work") or {}).get("shapes") or []:
        pl = s.get("per_launch") or {}
        if s.get("launches") and pl.get("dram_read_B") is not None:
            n[s["kernel"]] = n.get(s["kernel"], 0) + s["launches"]
            b[s["kernel"]] = b.get(s["kernel"], 0.0) + s["launches"] * pl["dram_read_B"]
    return {k: b[k] / n[k] for k in n}


def profiled_real(rec):
    """{kernel: (profiled launches, DRAM read bytes over them)} of the real pass."""
    out = {}
    for s in (rec["implementation"].get("work") or {}).get("shapes") or []:
        r = s.get("real") or {}
        if r.get("profiled") and r.get("mean"):
            n, b = out.get(s["kernel"], (0, 0.0))
            out[s["kernel"]] = (n + r["profiled"], b + r["profiled"] * r["mean"]["dram_read_B"])
    return out


# the curve of the first read after the upload, by --fresh: one default for the CLI, the module and roi_model.py
FRESH_CURVES = {"upload": "first_read_after_upload_fresh_l2", "reread": "reread_clean"}
FRESH_DEFAULT = "reread"
FRESH = FRESH_CURVES[FRESH_DEFAULT]


def predict(rec, mod, curves, ws_mode):
    p = dict(rec["problem"]["params"], **(rec["problem"].get("data_stats") or {}))
    arrays = getattr(mod, "ARRAYS", {})
    roi = getattr(mod, "ROI", {})
    up = roi["copy_h2d_B"](p) if "copy_h2d_B" in roi else 0
    fl = flushed(rec)
    prof = profiled_real(rec)
    ks = {}
    for k, spec in mod.KERNELS.items():
        if spec.get("dynamic") or "launches" not in spec:
            continue
        n = spec["launches"](p)
        if not n:
            continue
        fr, err = WC._safe(lambda pp: WC.footprint(mod, spec, "reads", pp, n), p)
        fw, err2 = WC._safe(lambda pp: WC.footprint(mod, spec, "writes", pp, n), p)
        if err or fr is None:
            continue
        ks[k] = (spec, n, fr / n, (fw or 0) / n if not err2 else 0)
    iteration = sum(r + w for _, _, r, w in ks.values())
    total_arrays = sum(f(p) for f in arrays.values())
    out = {}
    for k, (spec, n, per, perw) in ks.items():
        ws = {"arrays": total_arrays, "kernel": per + perw, "iteration": iteration,
              "min": min(total_arrays, iteration) if total_arrays else iteration}[ws_mode]
        m_fresh = interp(curves[FRESH], min(up, ws) if ws else up)
        m_re = interp(curves["reread_clean"], ws)
        np_, meas = prof.get(k, (0, None))
        if not np_:
            continue
        per2 = fl.get(k, per) if spec.get("footprint_note") else per
        out[k] = {"launches": n, "profiled": np_, "footprint_per_launch": per, "working_set_B": ws,
                  "m_fresh": m_fresh, "m_reread": m_re, "measured": meas,
                  "C0": per * np_, "C1": per * m_fresh + (np_ - 1) * per * m_re,
                  "C2": per2 * m_fresh + (np_ - 1) * per2 * m_re, "noted": bool(spec.get("footprint_note"))}
    return {"uploaded_B": up, "kernels": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records")
    ap.add_argument("--curves", default=None, help="default: the newest build/modeling/platform/l2_curves-*.json")
    ap.add_argument("--detail", action="store_true")
    ap.add_argument("--ws", choices=("arrays", "kernel", "iteration", "min"), default="arrays")
    ap.add_argument("--fresh", choices=tuple(FRESH_CURVES), default=FRESH_DEFAULT,
                    help=f"curve of the first read after the upload (default: {FRESH_DEFAULT}, the re-read curve)")
    a = ap.parse_args()
    cpath = a.curves or T.newest_file(os.path.join(REPO, "build", "modeling", "platform", "l2_curves-*.json"))
    if not cpath:
        raise SystemExit("no valid build/modeling/platform/l2_curves-*.json (microbench/l2_cache.cu state mode)")
    with open(cpath) as f:
        curves = json.load(f)
    with open(a.records) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    global FRESH
    FRESH = FRESH_CURVES[a.fresh]
    results = {}
    for mode in ("arrays", "kernel", "iteration", "min"):
        rows = []
        for rec in recs:
            mod = W.load(rec["key"]["benchmark"])
            if mod is None or not (rec["implementation"].get("work") or {}).get("real"):
                continue
            pr = predict(rec, mod, curves, mode)
            ks = pr["kernels"]
            if not ks:
                continue
            m = sum(v["measured"] for v in ks.values())
            row = {"benchmark": rec["key"]["benchmark"], "input_id": rec["key"]["input_id"], "ws": mode,
                   "uploaded_MiB": pr["uploaded_B"] / 2**20, "measured_B": m,
                   "profiled_launches": sum(v["profiled"] for v in ks.values()),
                   "noted_kernels": sum(1 for v in ks.values() if v["noted"])}
            for lvl in ("C0", "C1", "C2"):
                v = sum(x[lvl] for x in ks.values())
                row[lvl] = v
                # error in log2 units, floored at 1 MB so near-zero traffic does not dominate
                row[f"log2err_{lvl}"] = math.log2(max(v, 1e6) / max(m, 1e6))
            if a.detail:
                row["kernels"] = ks
            rows.append(row)
            if mode == a.ws:
                print(json.dumps(row))
        results[mode] = rows
    for mode, rows in results.items():
        big = [r for r in rows if max(r["measured_B"], r["C1"]) >= 1e6]
        summ = {"summary": f"working set = {mode}: |log2(predicted / measured)| of the DRAM reads of the profiled "
                           "launches, inputs where either side moves >= 1 MB (1.0 = a factor of 2)",
                "inputs": len(rows), "inputs_1MB": len(big)}
        for lvl in ("C0", "C1", "C2"):
            e = sorted(abs(r[f"log2err_{lvl}"]) for r in big) or [0.0]
            summ[lvl] = {"median": round(statistics.median(e), 3), "p75": round(e[int(0.75 * (len(e) - 1))], 3),
                         "within_x1.5": sum(1 for x in e if x <= math.log2(1.5)),
                         "within_x2": sum(1 for x in e if x <= 1)}
        print(json.dumps(summ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
