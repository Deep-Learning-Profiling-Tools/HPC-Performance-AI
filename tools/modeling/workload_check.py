#!/usr/bin/env python3
"""Check the workload registry (workloads/<benchmark>.py) against the measured counters of every
registered input. Nothing is fitted: a formula either matches or it is wrong.

    workload_check.py RECORDS.jsonl [--benchmark B ...] [--json]     (records from record.py --list)

Per input and kernel:
  exact        launches and thread blocks (nsys, every launch: checkable from the timing run alone), FLOPs
               per precision (needs counters.py) and the bytes global
               loads / stores request (ncu L1 traffic) against the formulas: ratio measured / formula,
               PASS within --tol (default 1e-3)
  per unit     instructions and shared-memory wavefronts per thread block (or per the registry's "units"
               when a block is not the unit of work): properties of the compiled code,
               not derivable from the source, but the same at every input when the block does the same
               work; PASS when their spread over the inputs (max/min - 1) is within --spread (default 0.02)
  terms        a kernel with "inst_terms" / "smem_terms" {name: f(p)}: instructions / shared-memory
               wavefronts = sum c_i term_i(p), a
               fixed cost per block plus work per unit (cg's one-row-per-block kernels, gaussian Fan1's idle
               warps): the constants c_i are solved by least squares over the inputs and PASS when every
               input is within --spread of the sum (needs more inputs than terms, else TOO-FEW)
  cache        L2 bytes per block: they depend on what L1 kept, so they are reported (INFO), never gated
  footprint    the bytes a launch reads / writes at least once (module ARRAYS + the kernel's "reads" /
               "writes", or "read_B" / "write_B" totals), summed over the launches, against the DRAM bytes
               of the kernels pass (caches flushed before every launch): reads PASS within --fp-tol
               (default 5 %) below and, above, within 5 % plus the launch's own code refetch -- after the
               flush every launch fetches its SASS and constant bank 0 again, up to twice (one per L2 half:
               adam 7.7 KB = 480 instructions x 16 B, black_scholes 17.4 KB = 2.2 x (7040 + 920) B), so the
               allowance is launches x 2 x (16 B x SASS instructions + constant bank 0) from static.py; a kernel whose flushed DRAM reads differ for a stated reason (reuse beyond the
               L2 inside one launch, data-dependent touch) carries "footprint_note" and is INFO; writes are
               INFO (dirty lines can stay in the L2 after the launch)
  allocs       ALLOCS {array: allocations of it inside the ROI} summed against the cudaMalloc-family calls
               of the nsys trace (ROI "alloc_calls" overrides); the bytes are reported. FREES (the arrays freed
               inside the ROI) the same against the cudaFree calls, and against ROI "free_calls" when both exist
  first touch  ROI "copy_d2h_first_touch" (copy-backs into never-touched host pages): each size must be one of the
               trace's copy-back sizes (INFO when the record has no per-copy sizes)
  host         HOST {term: f(p)}: host work inside the ROI that adds to it = sum c_i term_i, the constants
               solved over the inputs (one term: the per-unit time). The measured side is host_time(): the
               profiled run's time with no device activity and no CUDA call in flight (segments.idle_outside_s),
               scaled to the clean ROI by clean / profiled ROI -- the same estimate roi_model.py fits and
               roi_breakdown.py reports. Host time is a time, not a count: PASS when every input is within
               --host-spread (default 25 %) of the fit; an input without that estimate is an INFO row
An input whose counters failed counters.py's sampling check (weighted instructions off the range pass by
more than 1 %, or launches of unprofiled shapes) keeps its nsys checks; its counter checks are skipped
(SAMPLING).
FP16 FLOPs of a kernel without FP16 source operations are INFO, not FAIL: nvcc loads constants into
registers with HFMA2.MMA, which Nsight Compute counts as an fp16 fma (seen first in an integer kernel of
the Kokkos Kernels spadd port, removed 2026-11-24).
Kernels that ran but have no formula, and formulas whose kernel did not run, are listed as FAIL. A registry
formula that raises (an assertion outside its derivation, or a bug) is a FAIL row with the message; the other
checks go on. Records of benchmarks that no longer exist (no registry module and no level1/<benchmark>) are
skipped with a message on stderr.
Exit 1 when any check fails.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import workloads as W  # noqa: E402

PER_BLOCK = ("inst", "smem_wavefronts")
CACHE = ("l2_B",)
FLUSHED = ("dram_read_B", "dram_write_B")       # kernels pass: caches flushed before every launch


def measured(rec):
    """{kernel: {launches, blocks, flop_*, inst, l1_B, l2_B, smem_wavefronts}} of one record. Launches and
    blocks come from the nsys trace (structure.shapes), so they are checked as soon as the timing run
    exists; the per-launch counters from counters.py (work.shapes), None while not collected or when a
    shape was not profiled."""
    out = defaultdict(lambda: defaultdict(float))
    for s in (rec["implementation"].get("structure") or {}).get("shapes") or []:
        m = out[s["kernel"]]
        m["launches"] += s["launches"]
        m["blocks"] += s["launches"] * s["grid"]
    work = (rec["implementation"].get("work") or {}).get("shapes")
    if work is None:
        for m in out.values():
            for q in ("flop_fp32", "flop_fp64", "flop_fp16", "l1_B") + PER_BLOCK + CACHE + FLUSHED:
                m[q] = None
    for s in work or []:
        if s.get("launches") is None:   # a shape the ncu run launched but the nsys run did not (run-to-run
            continue                    # differences, e.g. data-dependent round counts): not part of the totals
        n = s.get("launches") or 0
        m = out[s["kernel"]]
        pl = s.get("per_launch")
        for q in ("flop_fp32", "flop_fp64", "flop_fp16", "l1_B") + PER_BLOCK + CACHE + FLUSHED:
            if pl is None or pl.get(q) is None:
                m[q] = None
            elif m.get(q, 0.0) is not None:
                m[q] += n * pl[q]
    return out


def uses_shared_memory(rec, kernel):
    """Whether a kernel declares static or launches with dynamic shared memory (static.py, nsys shapes)."""
    impl = rec["implementation"]
    shapes = [s for s in (impl.get("structure") or {}).get("shapes") or [] if s["kernel"] == kernel]
    if any(s.get("smem_dyn_B") for s in shapes):
        return True
    st = ((impl.get("static") or {}).get("kernels") or {})
    return any((st.get(s.get("mangled")) or {}).get("smem_static_B") for s in shapes)


def roi_measured(st, q):
    """A ROI quantity of the structure block: sync_calls, memcpy_calls, copy_<dir>_B, copy_<dir>_count,
    memset_calls (memset activities), alloc / free / pinned / stream_create / event_create calls."""
    if q == "memset_calls":
        return (st.get("memset") or {}).get("count") if st.get("memset") is not None else None
    if q.startswith("copy_"):
        d, what = q[5:].rsplit("_", 1)
        c = (st.get("copies") or {}).get(d)
        return (c or {}).get("bytes" if what == "B" else "count", 0) if st.get("copies") is not None else None
    return st.get(q)


def code_allowance(rec, kernel):
    """Bytes a kernel's launches may read beyond their data after a cache flush: 2 x (SASS + constant bank 0)
    per launch (static.py); None without static facts."""
    impl = rec["implementation"]
    st = (impl.get("static") or {}).get("kernels") or {}
    tot, known = 0, False
    for s in (impl.get("structure") or {}).get("shapes") or []:
        if s["kernel"] != kernel:
            continue
        k = st.get(s.get("mangled"))
        if k and k.get("sass_inst"):
            tot += s["launches"] * 2 * (16 * k["sass_inst"] + (k.get("const0_B") or 0))
            known = True
    return tot if known else None


def footprint(mod, spec, which, p, launches):
    """Bytes the launches of a kernel read ("reads" / "read_B") or write ("writes" / "write_B") at least once
    each, summed over the launches; None when the kernel declares neither."""
    total = spec.get(which[:-1] + "_B")              # "reads" -> "read_B": a total over all launches
    if total is not None:
        return total(p)
    acc = spec.get(which)
    if acc is None:
        return None
    arrays = getattr(mod, "ARRAYS", {})
    if isinstance(acc, (list, tuple)):
        per = sum(arrays[a](p) for a in acc)
    else:
        per = sum(arrays[a](p) if v == "all" else v(p) for a, v in acc.items())
    return per * launches


def sampling_ok(rec, limit=0.01):
    """Whether the counters of a record can be trusted shape by shape: counters.py's own checks of its
    one-launch-per-shape sampling (weighted instructions vs the range pass, launches of unprofiled shapes)."""
    ch = (rec["implementation"].get("work") or {}).get("checks") or {}
    ci, up = ch.get("inst"), ch.get("unprofiled_time_frac") or 0.0
    return not ((ci is not None and abs(ci) > limit) or up > limit)


def lstsq(rows, y):
    """Least squares by the normal equations (two or three unknowns)."""
    n = len(rows[0])
    A = [[sum(r[i] * r[j] for r in rows) for j in range(n)] for i in range(n)]
    b = [sum(r[i] * t for r, t in zip(rows, y)) for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(A[r][c]))
        if abs(A[piv][c]) < 1e-300:
            raise ValueError("singular")
        A[c], A[piv], b[c], b[piv] = A[piv], A[c], b[piv], b[c]
        for r in range(n):
            if r != c:
                f = A[r][c] / A[c][c]
                A[r] = [x - f * z for x, z in zip(A[r], A[c])]
                b[r] -= f * b[c]
    return [b[i] / A[i][i] for i in range(n)]


def _safe(f, p):
    """A formula's value, or the exception text when the formula does not apply to these params."""
    try:
        return f(p), None
    except Exception as exc:                  # an assertion of the registry: outside its derivation
        return None, f"{type(exc).__name__}: {exc}"


def host_time(rec):
    """(seconds, None) or (None, why): the host time of the clean runs that adds to the ROI -- wall time with no
    device activity (kernel, copy, memset) and no CUDA call in flight, from the profiled run
    (structure.segments.idle_outside_s), scaled by clean ROI / profiled ROI (the profiler's overhead is spread
    over the window, so the host's share scales with it). Host time that overlaps device work does not add to the
    ROI and is not part of it. Never clamped: a record without the quantities says why."""
    seg = ((rec["implementation"].get("structure") or {}).get("segments")) or {}
    oc = rec.get("outcome") or {}
    idle = seg.get("idle_outside_s")
    if idle is None:
        return None, "record has no segments.idle_outside_s (built before 2026-11-24: rebuild it with record.py)"
    if not oc.get("roi_s") or not oc.get("profiled_roi_s"):
        return None, "record has no clean or profiled ROI time"
    return idle * oc["roi_s"] / oc["profiled_roi_s"], None


def check(records, tol, spread_tol, fp_tol=0.05, host_spread=0.25):
    by = defaultdict(list)
    for r in records:
        by[r["key"]["benchmark"]].append(r)
    for bench in [b for b in by if W.retired(b)]:
        print(f"skipping {len(by[bench])} record(s) of {bench}: no longer a Level 1 benchmark", file=sys.stderr)
        del by[bench]
    report, ok = [], True
    for bench, recs in sorted(by.items()):
        mod = W.load(bench)
        if mod is None:
            report.append({"benchmark": bench, "status": "no registry"})
            continue
        per_block = defaultdict(dict)                       # (kernel, q) -> {input: value}
        terms_data = defaultdict(list)                      # (kernel, q) -> [(input, term values, measured)]
        host_data = []                                      # [(input, term values, outside_s)]
        for rec in recs:
            p = dict(rec["problem"]["params"], **(rec["problem"].get("data_stats") or {}))
            inp = rec["key"]["input_id"]
            meas = measured(rec)
            trusted = sampling_ok(rec)
            if not trusted:                                 # keep launches / blocks (nsys), drop the counters
                for m in meas.values():
                    for q in ("flop_fp32", "flop_fp64", "flop_fp16", "l1_B") + PER_BLOCK + CACHE + FLUSHED:
                        m[q] = None
                report.append({"benchmark": bench, "input_id": inp, "kernel": "(counters)", "status": "SAMPLING",
                               "why": "counters.py sampling check failed: counter checks skipped, collect with "
                                      "--sampling all"})
            names = set(meas) | set(mod.KERNELS)
            for k in sorted(names):
                spec, m = mod.KERNELS.get(k), meas.get(k)
                row = {"benchmark": bench, "input_id": inp, "kernel": k}
                if spec is None:
                    row.update(status="FAIL", why="kernel ran in the ROI but has no formula")
                elif spec.get("dynamic"):
                    row.update(status="INFO", why=f"dynamic, not a formula of the params: {spec['dynamic']}",
                               measured_launches=(m or {}).get("launches"))
                elif m is None or not m["launches"]:
                    want, err = _safe(spec["launches"], p)
                    if err:
                        row.update(status="FAIL", why=f"launches formula: {err}")
                    else:
                        row.update(status="FAIL" if want else "PASS",
                                   why="formula expects launches, none measured" if want else "not launched, as expected")
                else:
                    errors = {}
                    checks = {}
                    for q in ("launches", "blocks"):
                        v, err = _safe(spec[q], p)
                        if err:
                            errors[q] = err
                        else:
                            checks[q] = (m[q], v)
                    compiled = spec.get("ops") == "compiled"
                    fl, err = ({}, None) if compiled else _safe(lambda pp: W.flops(spec.get("ops", {}), pp), p)
                    if err:
                        errors["flops"] = err
                    for q, v in (fl or {}).items():
                        if m.get(q) is not None and (v or m[q]):
                            checks[q] = (m[q], v)
                    if "global_B" in spec and m.get("l1_B") is not None:
                        v, err = _safe(spec["global_B"], p)
                        if err:
                            errors["global_B"] = err
                        else:
                            checks["global_B"] = (m["l1_B"], v)
                    row["checks"] = {}
                    bad = False
                    for q, (got, want) in checks.items():
                        if q == "flop_fp16" and want == 0 and got:
                            # nvcc materializes constants with HFMA2.MMA; ncu counts those as fp16 fmas
                            row["checks"][q] = {"measured": got, "formula": 0, "status": "INFO",
                                                "why": "HFMA2.MMA constant moves counted as fp16 fma"}
                            continue
                        if want is None:
                            row["checks"][q] = {"measured": got, "formula": None, "status": "NO-CONSTANT"}
                            continue
                        r = got / want if want else (1.0 if not got else float("inf"))
                        st = "PASS" if abs(r - 1) <= tol else "FAIL"
                        if q == "global_B" and spec.get("global_B_bound") == "upper":
                            st = "PASS" if r <= 1 + tol else "FAIL"      # a bound: below it is right
                        bad |= st == "FAIL"
                        row["checks"][q] = {"measured": got, "formula": want, "ratio": r, "status": st}
                    for q, err in errors.items():
                        row["checks"][q] = {"measured": m.get(q if q != "global_B" else "l1_B"), "formula": None,
                                            "status": "FAIL", "why": err}
                        bad = True
                    for which, q in (("reads", "dram_read_B"), ("writes", "dram_write_B")):
                        v, err = _safe(lambda pp: footprint(mod, spec, which, pp, m["launches"]), p)
                        if err:
                            row["checks"]["footprint_" + which] = {"formula": None, "status": "FAIL", "why": err}
                            bad = True
                        elif v is not None and m.get(q) is not None:
                            r = m[q] / v if v else (1.0 if not m[q] else float("inf"))
                            code = code_allowance(rec, k) if which == "reads" else None
                            hi = v * (1 + fp_tol) + (code or 0)
                            st = "PASS" if v * (1 - fp_tol) <= m[q] <= hi else "FAIL"
                            if which == "writes" or (st == "FAIL" and spec.get("footprint_note")):
                                st = "INFO"
                            bad |= st == "FAIL"
                            row["checks"]["footprint_" + which] = {"measured": m[q], "formula": v, "ratio": r,
                                                                   "code_allowance": code, "status": st}
                    units, err = _safe(spec["units"], p) if "units" in spec else (m["blocks"], None)
                    wunits, err2 = _safe(spec["warp_units"], p) if "warp_units" in spec else (units, None)
                    for q, e in (("units", err), ("warp_units", err2)):
                        if e:
                            row["checks"][q] = {"formula": None, "status": "FAIL", "why": e}
                            bad = True
                    row["status"] = "FAIL" if bad else "PASS"
                    no_smem = not uses_shared_memory(rec, k)
                    for q in PER_BLOCK + CACHE + (("flop_fp32", "flop_fp64") if compiled else ()):
                        terms = spec.get("smem_terms" if q == "smem_wavefronts" else "inst_terms")
                        if terms and q in PER_BLOCK:
                            if m.get(q) is not None:
                                tv, e = _safe(lambda pp: [f(pp) for f in terms.values()], p)
                                if e:
                                    row["checks"][q + "_terms"] = {"formula": None, "status": "FAIL", "why": e}
                                    row["status"] = "FAIL"
                                else:
                                    terms_data[(k, q)].append((inp, tv, m[q]))
                            continue
                        u = wunits if q in PER_BLOCK else units
                        if q == "smem_wavefronts" and no_smem:
                            u = m["blocks"]     # a kernel without shared memory: a fixed few per block
                        if m.get(q) is not None and u:
                            per_block[(k, q)][inp] = m[q] / u
                ok &= row["status"] != "FAIL"
                report.append(row)
            roi_spec = dict(getattr(mod, "ROI", {}))
            st = rec["implementation"].get("structure") or {}
            allocs = getattr(mod, "ALLOCS", None)
            if allocs is not None:
                arrays = getattr(mod, "ARRAYS", {})
                n_of = (lambda a: 1) if isinstance(allocs, (list, tuple)) else (lambda a: allocs[a](p))
                names = list(allocs)
                if "alloc_calls" not in roi_spec:
                    roi_spec["alloc_calls"] = lambda pp, names=names, n_of=n_of: sum(n_of(a) for a in names)
                v, err = _safe(lambda pp: sum(n_of(a) * arrays[a](pp) for a in names), p)
                report.append({"benchmark": bench, "input_id": inp, "kernel": "(ROI)", "status": "INFO" if not err else "FAIL",
                               "why": f"alloc_B = {v:.6g} over {len(names)} arrays" if not err else err})
                ok &= not err
            frees = getattr(mod, "FREES", None)
            if frees is not None:
                arrays = getattr(mod, "ARRAYS", {})
                fn = (lambda a: 1) if isinstance(frees, (list, tuple)) else (lambda a: frees[a](p))
                v, err = _safe(lambda pp: (sum(fn(a) for a in frees), sum(fn(a) * arrays[a](pp) for a in frees)), p)
                if err:
                    report.append({"benchmark": bench, "input_id": inp, "kernel": "(ROI)", "status": "FAIL",
                                   "why": f"FREES: {err}"})
                    ok = False
                elif "free_calls" not in roi_spec:
                    roi_spec["free_calls"] = lambda pp, n=v[0]: n
                else:
                    want, e2 = _safe(roi_spec["free_calls"], p)
                    st_ok = not e2 and want == v[0]
                    report.append({"benchmark": bench, "input_id": inp, "kernel": "(ROI)",
                                   "status": "INFO" if st_ok else "FAIL",
                                   "why": f"FREES: {v[0]} frees, {v[1]:.6g} B" + ("" if st_ok else
                                          f"; ROI free_calls = {want if not e2 else e2}")})
                    ok &= st_ok
            host = getattr(mod, "HOST", None)
            if host:
                vals, err = _safe(lambda pp: [f(pp) for f in host.values()], p)
                h, why = host_time(rec)
                if err:
                    report.append({"benchmark": bench, "input_id": inp, "kernel": "(HOST)", "status": "FAIL", "why": err})
                    ok = False
                elif h is None:
                    report.append({"benchmark": bench, "input_id": inp, "kernel": "(HOST)", "status": "INFO",
                                   "why": f"HOST not checked: {why}"})
                else:
                    host_data.append((inp, vals, h))
            for q, why in getattr(mod, "ROI_DYNAMIC", {}).items():
                report.append({"benchmark": bench, "input_id": inp, "kernel": "(ROI)", "status": "INFO",
                               "why": f"{q} = {roi_measured(st, q)} (dynamic: {why})"})
            ft_spec = roi_spec.pop("copy_d2h_first_touch", None)
            d2h = (st.get("copies") or {}).get("d2h") or {}
            if ft_spec and d2h.get("sizes") is None:
                report.append({"benchmark": bench, "input_id": inp, "kernel": "(ROI)", "status": "INFO",
                               "why": "copy_d2h_first_touch not checked: the record has no per-copy sizes "
                                      "(structure.copies.d2h.sizes)"})
            elif ft_spec:
                # copy-backs into never-touched host pages (a code property): each size must be one of the trace's
                # copy-back sizes, as many times as the module lists it
                ft, err = _safe(ft_spec, p)
                left = {int(b): n for b, n in d2h["sizes"].items()}
                missing = []
                for b in (ft or []):
                    if left.get(int(b), 0) > 0:
                        left[int(b)] -= 1
                    else:
                        missing.append(int(b))
                status = "FAIL" if err or missing else "PASS"
                report.append({"benchmark": bench, "input_id": inp, "kernel": "(ROI)", "status": status,
                               "why": err or (f"copy_d2h_first_touch: {len(ft)} of {d2h.get('count')} copy-backs"
                                              + (f"; sizes not in the trace: {missing}" if missing else ""))})
                ok &= status == "PASS"
            for q, f in roi_spec.items():
                got = roi_measured(st, q)
                if got is None:
                    continue
                want, err = _safe(f, p)
                if err:
                    report.append({"benchmark": bench, "input_id": inp, "kernel": "(ROI)", "status": "FAIL",
                                   "checks": {q: {"measured": got, "formula": None, "status": "FAIL", "why": err}}})
                    ok = False
                    continue
                r = got / want if want else (1.0 if not got else float("inf"))
                row = {"benchmark": bench, "input_id": inp, "kernel": "(ROI)",
                       "checks": {q: {"measured": got, "formula": want, "ratio": r,
                                      "status": "PASS" if abs(r - 1) <= tol else "FAIL"}}}
                row["status"] = row["checks"][q]["status"]
                ok &= row["status"] == "PASS"
                report.append(row)
        for (k, q), data in sorted(terms_data.items()):
            names = list(mod.KERNELS[k]["smem_terms" if q == "smem_wavefronts" else "inst_terms"])
            row = {"benchmark": bench, "kernel": k, "per_block": q, "terms": names, "values": {}, "spread": None}
            if len(data) <= len(names):
                row["status"] = "TOO-FEW"                   # as many inputs as constants: solvable, not checkable
            else:
                try:
                    c = lstsq([t for _, t, _ in data], [v for _, _, v in data])
                    res = {i: sum(ci * ti for ci, ti in zip(c, t)) / v - 1 for i, t, v in data}
                    row.update(constants=dict(zip(names, c)), values=res,
                               spread=max(abs(x) for x in res.values()))
                    row["status"] = "PASS" if row["spread"] <= spread_tol else "FAIL"
                    if min(c) < -1e-9 * max(abs(x) for x in c):
                        # a cost cannot be negative: the terms do not describe the code, or they are nearly
                        # collinear over these inputs and a small residual means nothing
                        row["status"] = "FAIL"
                        row["why"] = "negative constant"
                except ValueError:
                    row["status"] = "TOO-FEW"
            ok &= row["status"] != "FAIL"
            report.append(row)
        if host_data:
            names = list(getattr(mod, "HOST"))
            row = {"benchmark": bench, "kernel": "(HOST)", "per_block": "host_s", "terms": names, "values": {},
                   "spread": None}
            if len(host_data) < len(names) or (len(names) > 1 and len(host_data) <= len(names)):
                row["status"] = "TOO-FEW"
            else:
                try:
                    c = lstsq([t for _, t, _ in host_data], [v for _, _, v in host_data])
                    res = {i: sum(ci * ti for ci, ti in zip(c, t)) / v - 1 for i, t, v in host_data}
                    row.update(constants=dict(zip(names, c)), values=res, spread=max(abs(x) for x in res.values()))
                    row["status"] = ("PASS" if row["spread"] <= host_spread else "FAIL") if len(host_data) > len(names) \
                        else "ONE-INPUT"
                    if min(c) < -1e-9 * max(abs(x) for x in c):
                        row["status"], row["why"] = "FAIL", "negative constant"
                except ValueError:
                    row["status"] = "TOO-FEW"
            ok &= row["status"] != "FAIL"
            report.append(row)
        for (k, q), vals in sorted(per_block.items()):
            v = list(vals.values())
            sp = max(v) / min(v) - 1 if len(v) > 1 and min(v) > 0 else None
            if q in CACHE:
                st = "INFO"
            elif q == "smem_wavefronts" and v and max(v) < 0.01:
                st = "INFO"                 # under one wavefront per hundred units: nothing to model
            elif sp is None:
                st = "ONE-INPUT"
            else:
                st = "PASS" if sp <= spread_tol else "FAIL"
            ok &= st != "FAIL"
            report.append({"benchmark": bench, "kernel": k, "per_block": q, "values": vals, "spread": sp, "status": st})
    return report, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records")
    ap.add_argument("--benchmark", action="append", default=[])
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--spread", type=float, default=0.02)
    ap.add_argument("--fp-tol", type=float, default=0.05, help="footprint reads vs flushed DRAM reads")
    ap.add_argument("--host-spread", type=float, default=0.25, help="host terms: max residual of the fit")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    with open(a.records) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    recs = [r for r in recs if not a.benchmark or r["key"]["benchmark"] in a.benchmark]
    report, ok = check(recs, a.tol, a.spread, a.fp_tol, a.host_spread)
    for row in report:
        if a.json:
            print(json.dumps(row))
        elif "per_block" in row and "terms" in row:
            cs = " ".join(f"{n}={c:.4g}" for n, c in (row.get("constants") or {}).items())
            sp = f"{row['spread'] * 100:.2f} %" if row["spread"] is not None else "-"
            print(f"{row['status']:9s} {row['benchmark']:15s} {row['kernel']:28s} terms {row['per_block']:16s} "
                  f"max residual {sp:>9s}  constants {cs}")
        elif "per_block" in row:
            vals = " ".join(f"{i}={v:.4g}" for i, v in row["values"].items())
            sp = f"{row['spread'] * 100:.2f} %" if row["spread"] is not None else "-"
            print(f"{row['status']:9s} {row['benchmark']:15s} {row['kernel']:28s} per unit {row['per_block']:16s} "
                  f"spread {sp:>9s}  {vals}")
        elif "checks" in row:
            cs = " ".join(f"{q}={c['ratio']:.6f}" if c.get("ratio") is not None else f"{q}=n/a"
                          for q, c in row["checks"].items())
            print(f"{row['status']:9s} {row['benchmark']:15s} {row['kernel']:28s} {row['input_id']:22s} {cs}")
        else:
            print(f"{row['status']:9s} {row['benchmark']:15s} {row.get('kernel', ''):28s} "
                  f"{row.get('input_id', ''):22s} {row.get('why', '')}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
