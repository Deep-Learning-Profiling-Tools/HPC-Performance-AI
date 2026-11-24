#!/usr/bin/env python3
"""Model records (hpcperf-model-record-1, tools/modeling/SCHEMA.md) of registered Level 1 inputs,
assembled from what tools/timing and tools/modeling already measured. Nothing is run here.

    record.py <benchmark> <input_id> [--impl-id baseline]    one JSON object on stdout
    record.py --list FILE [--out FILE]                        one JSON line per "<benchmark> <input_id>"

Sources, newest of each:
  problem         problem.py (registry, NPB headers)
  static          static.py on the executable the registry runs for the input
  structure       the profiled tools/timing run of the input (features.py, launch_shapes)
  work            counters.py (build/modeling/counters/level1/<benchmark>/<input>/*/counters.json)
  platform        the timing run record's device descriptor (no UUID, no PCI id) and
                  build/modeling/platform/peaks-*.json (microbench/peaks.cu)
  outcome         the timing run record (results/timing/level1/...): ROI time of the clean runs, and
                  breakdown.py on the profiled run
A block whose source is missing is null and named in `missing`; nothing is filled in by guessing.
"""
import argparse
import json
import os
import sys

import breakdown as BD
import counters as C
import features as FE
import problem as P
import segments as SG
import static as S
import trace_lib as T

REPO = T.REPO
SCHEMA = "hpcperf-model-record-1"


def newest(pattern):
    """The newest valid file matching `pattern` (relative to the repository): trace_lib.newest_file -- ordered
    by the date stamp in the path, not as text; empty or unreadable files skipped with a message."""
    return T.newest_file(os.path.join(REPO, pattern))


def rel(p):
    return os.path.relpath(p, REPO) if p else None


def build(bench, input_id, impl_id="baseline"):
    missing = []
    prob = P.problem(bench, input_id)
    row = C.registry_row(bench, input_id)
    exe = row["argv"][0]
    tdir = C.timing_run(bench, input_id)
    run = shapes = feats = bd = trec = seg = None
    if tdir:
        run = T.Run(tdir)
        wins, _ = run.windows()
        shapes = FE.launch_shapes(run, wins)
        feats = FE.features(run, T.CAP_S)
        bd = BD.breakdown(run, T.CAP_S)
        seg = SG.segments(run)
        p = os.path.join(REPO, "results", "timing", "level1", bench, input_id, f"{run.run_id}.json")
        if os.path.isfile(p):
            with open(p) as f:
                trec = json.load(f)
        else:
            missing.append("timing run record (results/timing)")
    else:
        missing.append("profiled tools/timing run")
    cfile = newest(f"build/modeling/counters/level1/{bench}/{input_id}/*/counters.json")
    work = None
    if cfile:
        with open(cfile) as f:
            work = json.load(f)
        work.pop("metrics", None)
        work["dir"] = rel(os.path.dirname(cfile))
    else:
        missing.append("counters (counters.py)")
    pfile = newest("build/modeling/platform/peaks-*.json")
    peaks = None
    if pfile:
        with open(pfile) as f:
            peaks = json.load(f)
    else:
        missing.append("platform peaks (microbench/peaks.cu)")

    # static: the kernels the ROI launches, SASS of the device's architecture
    device = (trec or {}).get("platform_info", {}).get("device") or {}
    cc = (device.get("vendor_extras") or {}).get("compute_capability")
    arch = "sm_" + cc.replace(".", "") if cc else None
    try:
        st = S.describe(exe, arch)
        kern = st["kernels"].get(arch) if arch else None
        if kern is not None and shapes:
            used = {k[0] for k in shapes}
            kern = {k: v for k, v in kern.items() if k in used}
        static = {"exe_sha256": st["sha256"], "arch": arch, "kernels": kern}
    except (OSError, ValueError) as exc:
        static = None
        missing.append(f"static ({exc})")

    structure = None
    if feats:
        pr = feats["per_rank"]
        structure = {
            "window_source": feats["window_source"], "ranks": feats["ranks"], "steps": feats["steps"],
            "launches": pr["launches"], "kernel_types": feats["kernel_types"], "launch_shapes": len(shapes),
            "streams": feats["streams"], "api_calls": pr["api_calls"], "launch_calls": pr["launch_calls"],
            "sync_calls": pr["sync_calls"], "memcpy_calls": pr["memcpy_calls"], "copies": feats["copies"],
            **{k: pr.get(k) for k in ("ctx_sync_calls", "alloc_calls", "free_calls", "pinned_alloc_calls",
                                      "pinned_free_calls", "stream_create_calls", "event_create_calls")},
            "memset": feats["memset"],
            "segments": {k: seg[k] for k in ("segments", "launches", "wall_s", "issue_s", "outside_s", "idle_outside_s",
                                             "blocking_s", "device_busy_s", "critical_s", "host_bound_segments",
                                             "patterns")},
            "shapes": [{"kernel": v["kernel"], "mangled": k[0], "grid": k[1], "block": k[2], "smem_dyn_B": k[3],
                        "launches": v["launches"]} for k, v in sorted(shapes.items(), key=lambda kv: -kv[1]["time_s"])],
        }

    outcome = None
    if trec:
        r = trec["roi"]
        runs = sorted(r.get("runs_s") or [])
        outcome = {
            "roi_s": r.get("wall_s"), "runs_s": r.get("runs_s"),
            "spread": (runs[-1] - runs[0]) / r["wall_s"] if runs and r.get("wall_s") else None,
            "profiled_roi_s": r.get("profiled_wall_s"),
            "breakdown": bd["fractions"] if bd else None, "breakdown_mode": bd.get("mode") if bd else None,
            "kernel_time_frac": feats["kernel_time_frac"] if feats else None,
            "kernel_time_s": [{"mangled": k[0], "grid": k[1], "block": k[2], "smem_dyn_B": k[3], "time_s": v["time_s"]}
                              for k, v in sorted(shapes.items(), key=lambda kv: -kv[1]["time_s"])] if shapes else None,
            "fom": trec.get("fom"),
            "correct": {"status": "not_checked",
                        "note": "timing runs never compare outputs (tools/timing); check an implementation with "
                                "tools/inputs/hpcperf_inputs.py check before its record counts as a result"},
        }
    platform = {
        "platform_id": (trec or {}).get("platform"),
        "device": {k: v for k, v in device.items() if k not in ("uuid",)} if device else None,
        "peaks": peaks["results"] if peaks else None, "peaks_device": peaks["device"] if peaks else None,
    }
    if platform["device"] and platform["device"].get("vendor_extras"):
        platform["device"]["vendor_extras"] = {k: v for k, v in platform["device"]["vendor_extras"].items()
                                              if k not in ("pci_bus_id", "selected_by", "visible_pci_bus_ids")}
    return {
        "schema": SCHEMA,
        "key": {"level": 1, "benchmark": bench, "input_id": input_id, "impl_id": impl_id,
                "platform_id": platform["platform_id"]},
        "problem": prob,
        "implementation": {"source": {"impl_id": impl_id, "exe": rel(exe), "exe_sha256": static["exe_sha256"] if static else None,
                                      "git_commit": (trec or {}).get("provenance", {}).get("git_commit"),
                                      "git_dirty": (trec or {}).get("provenance", {}).get("git_dirty")},
                           "static": static, "structure": structure, "work": work},
        "platform": platform,
        "outcome": outcome,
        "provenance": {"timing_run": rel(tdir), "counters": rel(os.path.dirname(cfile)) if cfile else None,
                       "peaks": rel(pfile), "record_tool": "tools/modeling/record.py"},
        "missing": missing,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("benchmark", nargs="?")
    p.add_argument("input_id", nargs="?")
    p.add_argument("--impl-id", default="baseline")
    p.add_argument("--list", metavar="FILE")
    p.add_argument("--out", metavar="FILE", help="with --list: write the JSON lines here instead of stdout")
    a = p.parse_args()
    if a.list:
        with open(a.list) as f:
            todo = [l.split() for l in f if l.strip() and not l.lstrip().startswith("#")]
        out = open(a.out, "w") if a.out else sys.stdout
        rc = 0
        for bench, inp in todo:
            try:
                out.write(json.dumps(build(bench, inp, a.impl_id)) + "\n")
            except (SystemExit, ValueError, OSError, KeyError) as exc:
                print(json.dumps({"benchmark": bench, "input_id": inp, "error": str(exc)}), file=sys.stderr)
                rc = 1
        return rc
    if not (a.benchmark and a.input_id):
        p.error("give <benchmark> <input_id> or --list FILE")
    print(json.dumps(build(a.benchmark, a.input_id, a.impl_id), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
