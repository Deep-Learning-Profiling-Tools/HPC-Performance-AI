#!/usr/bin/env python3
"""The no-run test: predict the ROI time of a registered input without using any measurement of it,
each input of a benchmark held out in turn (leave-one-out over its registered inputs).

    predict.py RECORDS.jsonl [--benchmark B ...] [--json]      (records from record.py --list)

For the held-out input h of a benchmark with other inputs T:
  counters  from the registry (workloads/<benchmark>.py) at h's params: launches, thread blocks, FLOPs,
            global sector bytes (exact formulas); instructions and shared-memory wavefronts from the build
            constants solved on T ("inst_terms" / "smem_terms", else a constant per unit); L2 bytes, pipe
            instructions and atomics as a constant per unit measured on T; DRAM bytes per unit from the
            inputs of T in the same cache regime as h (one launch's global bytes above or below the L2
            capacity), else from the regime's limit; occupancy limits as on T (a property of the kernel)
  time      per kernel, the time model's bound on every resource (time_model.py, kernel totals, the
            average grid for the share of the SMs) divided by the kernel's efficiency eps measured on T;
            the ROI along its critical path: max(launches x host launch cost, sum of kernel times) +
            synchronizations x their latency + small copies + the host time outside CUDA calls per
            blocking call measured on T
The same time model fed with h's own measured counters (eps still from T) separates the error of the
counter model from that of the time model. Nothing of h is read except to compare at the end.
Benchmarks with one registered input, and kernels marked dynamic, cannot be held out.
"""
import argparse
import json
import math
import os
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import time_model as TM  # noqa: E402
import workload_check as WC  # noqa: E402
import workloads as W  # noqa: E402

Q = ("inst", "inst_pipe_fp64", "inst_pipe_fma", "inst_pipe_xu", "l1_B", "smem_wavefronts", "l2_B",
     "dram_read_B", "dram_write_B", "atomics")


def params(rec):
    return dict(rec["problem"]["params"], **(rec["problem"].get("data_stats") or {}))


def measured_kernels(rec):
    """{kernel: {launches, blocks, time_s, the Q totals, occ (per-launch occupancy fields)}} of one record,
    DRAM bytes scaled by the record's range-pass share (real cache state)."""
    work = rec["implementation"]["work"]
    shapes = [s for s in work["shapes"] if s.get("per_launch") and s.get("launches")]
    rng = work.get("range") or {}
    cold = sum(s["launches"] * ((s["per_launch"].get("dram_read_B") or 0) + (s["per_launch"].get("dram_write_B") or 0))
               for s in shapes)
    share = ((rng.get("dram_read_B") or 0) + (rng.get("dram_write_B") or 0)) / cold if cold else 0.0
    out = {}
    for s in shapes:
        pl, n = s["per_launch"], s["launches"]
        m = out.setdefault(s["kernel"], dict({q: 0.0 for q in Q}, launches=0, blocks=0, time_s=0.0, occ=None))
        m["launches"] += n
        m["blocks"] += n * s["grid"]
        m["time_s"] += s.get("nsys_time_s") or 0.0
        for q in Q:
            if q == "atomics":
                v = sum(pl.get(x) or 0 for x in ("atom_global", "red_global"))
            elif q.startswith("dram"):
                v = (pl.get(q) or 0) * share
            else:
                v = pl.get(q) or 0
            m[q] += n * v
        if m["occ"] is None:
            m["occ"] = {k: pl.get(k) for k in ("occ_limit_blocks", "occ_limit_registers", "occ_limit_shared_mem",
                                                "occ_limit_warps")}
    return out


def kernel_time(m, pk):
    """Time-model bound of one kernel from its totals (F3 at kernel level)."""
    res = {
        "fp64": m["inst_pipe_fp64"] / pk["fp64_inst"], "fma": m["inst_pipe_fma"] / pk["fma_inst"],
        "xu": m["inst_pipe_xu"] / pk["xu_inst"], "issue": m["inst"] / pk["issue"], "l1": m["l1_B"] / pk["l1"],
        "smem": m["smem_wavefronts"] / pk["smem_wavefronts"], "l2": m["l2_B"] / pk["l2"],
        "dram": m["dram_read_B"] / pk["dram_read"] + m["dram_write_B"] / pk["dram_write"],
        "atomic": 32 * m["atomics"] / pk["atomic"],
    }
    grid = m["blocks"] / m["launches"] if m["launches"] else 0
    u = TM.utilization(grid, m["occ"] or {}, pk["sms"]) if grid else 1.0
    t0, per_block = TM.launch_costs(pk["t0_grid"])
    bound = max(res.values()) / u
    return max(bound, m["blocks"] * per_block) + m["launches"] * t0


def roi_terms(rec):
    """Measured blocking calls and host time outside CUDA calls of a record's ROI."""
    st = rec["implementation"]["structure"]
    seg = st.get("segments") or {}
    return (st.get("sync_calls") or 0), (st.get("memcpy_calls") or 0), (seg.get("outside_s") or 0.0)


def compose(kernel_s, launches, syncs, memcpys, copy_B, outside_s, pk):
    issue = launches * pk["launch_host_s"]
    return (max(issue, sum(kernel_s.values())) + syncs * TM.SYNC_US * 1e-6 + memcpys * TM.SMALL_D2H_US * 1e-6
            + copy_B / pk["h2d"] + outside_s)


def per_unit(train, k, q, unit_of):
    """Mean over the training inputs of quantity q per unit of kernel k."""
    vals = []
    for rec, meas in train:
        m = meas.get(k)
        u = unit_of(rec)
        if m is not None and u:
            vals.append(m[q] / u)
    return statistics.mean(vals) if vals else None


def dram_regime(bytes_per_launch, l2_bytes):
    """'dram' when one launch touches more global bytes than the L2 holds, else 'l2' (data reused from L2
    by the following launches)."""
    return "dram" if bytes_per_launch > l2_bytes else "l2"


def predict_counters(spec, k, p, train, mod, l2_bytes):
    """The registry's counters of kernel k at params p, constants from the training inputs. DRAM bytes
    come only from training inputs in the same cache regime as p (dram_regime); with none, from the two
    limits: in the DRAM regime every global byte comes from DRAM (a stream), in the L2 regime the data
    of one launch comes from DRAM once per ROI."""
    launches, blocks = spec["launches"](p), spec["blocks"](p)
    units = (lambda pp: spec["units"](pp) if "units" in spec else spec["blocks"](pp))
    wunits = (lambda pp: spec["warp_units"](pp) if "warp_units" in spec else units(pp))
    tp = lambda rec: params(rec)
    m = {"launches": launches, "blocks": blocks}
    for q in Q:
        if q == "l1_B" and "global_B" in spec:
            m[q] = spec["global_B"](p)
            continue
        terms = spec.get("smem_terms" if q == "smem_wavefronts" else "inst_terms") if q in ("inst", "smem_wavefronts") else None
        if terms and len(train) >= len(terms):
            rows = [[f(tp(rec)) for f in terms.values()] for rec, _ in train if k in _]
            ys = [meas[k][q] for rec, meas in train if k in meas]
            try:
                c = WC.lstsq(rows, ys)
                if min(c) >= 0:                   # a negative cost means the terms do not hold: per unit instead
                    m[q] = sum(ci * f(p) for ci, f in zip(c, terms.values()))
                    continue
            except ValueError:
                pass
        unit_fn = wunits if q in ("inst", "smem_wavefronts") else units
        c = per_unit(train, k, q, lambda rec: unit_fn(tp(rec)))
        m[q] = (c or 0.0) * unit_fn(p)
    regime = dram_regime(m["l1_B"] / launches if launches else 0, l2_bytes)
    same = [(rec, meas) for rec, meas in train if k in meas and meas[k]["launches"]
            and dram_regime(meas[k]["l1_B"] / meas[k]["launches"], l2_bytes) == regime]
    for q in ("dram_read_B", "dram_write_B"):
        c = per_unit(same, k, q, lambda rec: units(tp(rec))) if same else None
        if c is not None:
            m[q] = c * units(p)
        else:
            frac = 0.5 if q == "dram_read_B" else 0.5        # no store / load split known: half each
            m[q] = frac * (m["l1_B"] if regime == "dram" else m["l1_B"] / max(1, launches))
    m["dram_regime"] = regime
    occ = next((meas[k]["occ"] for _, meas in train if k in meas and meas[k]["occ"]), None)
    m["occ"] = occ
    return m


def evaluate(bench, recs, mod):
    """Leave-one-out over the benchmark's inputs: one row per held-out input."""
    rows = []
    data = [(r, measured_kernels(r)) for r in recs]
    for i, (h, hmeas) in enumerate(data):
        train = [d for j, d in enumerate(data) if j != i]
        p = params(h)
        pk = TM.peaks_of(h)
        row = {"benchmark": bench, "input_id": h["key"]["input_id"], "roi_s": h["outcome"]["roi_s"]}
        try:
            if any(s.get("dynamic") for s in mod.KERNELS.values()):
                raise ValueError("a kernel's launches are decided at run time")
            pred_k, meas_k, cnt_err = {}, {}, defaultdict(list)
            for k, spec in mod.KERNELS.items():
                if not spec["launches"](p):
                    continue
                # eps of kernel k on the training inputs (their measured counters, their measured times)
                eps = [kernel_time(meas[k], TM.peaks_of(rec)) / meas[k]["time_s"]
                       for rec, meas in train if k in meas and meas[k]["time_s"] > 0]
                if not eps:
                    raise ValueError(f"{k}: no training input ran it")
                e = statistics.mean(eps)
                pc = predict_counters(spec, k, p, train, mod, h["platform"]["peaks_device"]["l2_bytes"])
                pred_k[k] = kernel_time(pc, pk) / e
                if k in hmeas:
                    meas_k[k] = kernel_time(hmeas[k], pk) / e
                    for q in ("inst", "l1_B", "l2_B", "dram_read_B"):
                        if hmeas[k][q]:
                            cnt_err[q].append((pc[q] / hmeas[k][q] - 1, hmeas[k]["time_s"]))
            launches = sum(spec["launches"](p) for spec in mod.KERNELS.values())
            roi = getattr(mod, "ROI", {})
            syncs = roi["sync_calls"](p) if "sync_calls" in roi else statistics.mean(roi_terms(r)[0] for r, _ in train)
            memcpys = roi["memcpy_calls"](p) if "memcpy_calls" in roi else statistics.mean(roi_terms(r)[1] for r, _ in train)
            copy_B = sum(roi[c](p) for c in ("copy_h2d_B", "copy_d2h_B") if c in roi)
            per_block_call = statistics.mean(roi_terms(r)[2] / max(1, roi_terms(r)[0] + roi_terms(r)[1]) for r, _ in train)
            outside = per_block_call * max(1, syncs + memcpys)
            row["pred_s"] = compose(pred_k, launches, syncs, memcpys, copy_B, outside, pk)
            row["err"] = row["pred_s"] / row["roi_s"] - 1
            row["pred_measured_counters_s"] = compose(meas_k, launches, syncs, memcpys, copy_B, outside, pk)
            row["err_measured_counters"] = row["pred_measured_counters_s"] / row["roi_s"] - 1
            # time-weighted counter errors (how well the registry predicted h's work)
            row["counter_err"] = {q: sum(abs(e) * w for e, w in v) / sum(w for _, w in v) if sum(w for _, w in v) else None
                                  for q, v in cnt_err.items()}
        except (ValueError, KeyError, AssertionError, ZeroDivisionError, TypeError) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records")
    ap.add_argument("--benchmark", action="append", default=[])
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    by = defaultdict(list)
    with open(a.records) as f:
        for line in f:
            r = json.loads(line)
            if r.get("missing") or not (r["implementation"].get("work") or {}).get("shapes"):
                continue
            if not WC.sampling_ok(r):
                continue
            if a.benchmark and r["key"]["benchmark"] not in a.benchmark:
                continue
            by[r["key"]["benchmark"]].append(r)
    allrows = []
    for bench, recs in sorted(by.items()):
        mod = W.load(bench)
        if mod is None or len(recs) < 2:
            continue
        for row in evaluate(bench, recs, mod):
            allrows.append(row)
            if a.json:
                print(json.dumps(row))
            elif "error" in row:
                print(f"{bench:26s} {row['input_id']:22s} not predicted: {row['error']}")
            else:
                ce = " ".join(f"{q}={v * 100:.0f}%" for q, v in (row.get("counter_err") or {}).items() if v is not None)
                print(f"{bench:26s} {row['input_id']:22s} ROI {row['roi_s'] * 1e3:10.3f} ms  no-run {row['err'] * 100:+7.1f}%"
                      f"  with its counters {row['err_measured_counters'] * 100:+7.1f}%  counters: {ce}")
    ok = [r for r in allrows if "err" in r]
    if ok:
        e = sorted(abs(r["err"]) for r in ok)
        em = sorted(abs(r["err_measured_counters"]) for r in ok)
        p90 = lambda v: v[min(len(v) - 1, math.ceil(0.9 * len(v)) - 1)]
        summary = {"summary": "leave-one-out, |ROI error|", "inputs": len(ok), "not_predicted": len(allrows) - len(ok),
                   "median_no_run": statistics.median(e), "p90_no_run": p90(e),
                   "median_with_measured_counters": statistics.median(em), "p90_with_measured_counters": p90(em),
                   "within_10pct_no_run": sum(1 for x in e if x <= 0.10) / len(e)}
        print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
