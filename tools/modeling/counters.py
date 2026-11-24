#!/usr/bin/env python3
"""Nsight Compute counters of one registered Level 1 input, restricted to its measured region (ROI).

    counters.py <benchmark> <input_id> [--timing-run DIR] [--passes range,kernels,real] [--timeout S]
    counters.py --list FILE                     one "<benchmark> <input_id>" per line, one after another
    counters.py --list FILE --passes range,real --reuse-kernels   keep the newest earlier kernels pass
    counters.py --summarize <counters run dir> [--timing-run DIR]   re-derive counters.json, no GPU

Three passes (tools/modeling/SCHEMA.md, "Counter collection"), all limited to the markers' NVTX range:
  range    --replay-mode app-range: one result per ROI entry, with the real kernel sequence and cache
           state. Hardware counters only: Nsight Compute refuses SASS-instrumented metrics (the FLOP
           counts) in range replay.
  kernels  --replay-mode kernel --filter-mode per-launch-config --launch-count 1: one profiled launch
           per (kernel, grid, block, shared memory), caches flushed before each replay pass. An input
           whose ROI launches at most FULL_LIMIT kernels (from its nsys trace) has every launch profiled
           instead: same-shape launches can do different work (pathfinder's last pyramid step, 2026-11-03:
           +4.1 % instructions from sampling).
  real     --replay-mode application --cache-control none: every launch of the ROI profiled in the real
           kernel sequence and cache state (no flush, the whole application replayed per pass), with the
           traffic counters only (DRAM, L2) and the launch shape: the per-kernel DRAM bytes the cache model
           must predict, separated from the copies (the range pass sums kernels and copies). An input
           whose ROI launches more than REAL_LIMIT kernels has its first REAL_LIMIT launches profiled
           ("sampled"; the per-shape means are then weighted with the nsys launch counts).
Each profiled shape is weighted with the number of launches of that shape inside the ROI of the newest
profiled tools/timing run of the same input (features.launch_shapes on its nsys trace); the weighted
sums are the ROI totals. checks.inst = weighted instructions / range instructions - 1 is the error of
the one-launch-per-shape sampling; launches of a shape ncu did not profile are reported, never guessed.
DRAM bytes: the kernels pass flushes the caches (per kernel an upper bound with inter-kernel reuse), the
range pass includes the copies' traffic, the real pass is per kernel in the real cache state.
Every pass runs with CUDA_MODULE_LOADING=EAGER, as tools/timing measures Level 1 (modules load with the
context before the ROI, not at a kernel's first launch inside it).

ncu stores the process environment in its report, so it runs under level3/tools/l3_clean_env.sh (run
this from a shell that sourced hpcperf_env.sh: the clean environment keeps PATH and LD_LIBRARY_PATH).
GPU jobs of tools/modeling serialize on build/modeling/.gpu.lock (atomic mkdir).
Output: build/modeling/counters/level1/<benchmark>/<input_id>/<utc>/ (git-ignored): range.ncu-rep,
kernels.ncu-rep, real.ncu-rep, their logs and CSV exports, meta.json, counters.json (hpcperf-model-counters-1).
"""
import argparse
import contextlib
import csv
import datetime
import glob
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

import features as FE
import trace_lib as T

REPO = T.REPO
CLEAN_ENV = os.path.join(REPO, "level3", "tools", "l3_clean_env.sh")
REGISTRY = os.path.join(REPO, "tools", "timing", "cases", "level1_registry.tsv")
LOCK = os.path.join(REPO, "build", "modeling", ".gpu.lock")
SCHEMA = "hpcperf-model-counters-1"
METRIC_SET = "2026-11-10"

# name in counters.json -> Nsight Compute metric. Hardware counters: valid in both passes.
HW = {
    "gpu_time_ns": "gpu__time_duration.sum",
    "sm_cycles": "sm__cycles_elapsed.avg",
    "inst": "smsp__inst_executed.sum",
    "inst_pipe_fma": "sm__inst_executed_pipe_fma.sum",
    "inst_pipe_fp64": "sm__inst_executed_pipe_fp64.sum",
    "inst_pipe_alu": "sm__inst_executed_pipe_alu.sum",
    "inst_pipe_lsu": "sm__inst_executed_pipe_lsu.sum",
    "inst_pipe_xu": "sm__inst_executed_pipe_xu.sum",
    "inst_pipe_tensor": "sm__inst_executed_pipe_tensor.sum",
    "inst_pipe_uniform": "sm__inst_executed_pipe_uniform.sum",
    "dram_read_B": "dram__bytes_read.sum",
    "dram_write_B": "dram__bytes_write.sum",
    "l2_B": "lts__t_bytes.sum",
    "l1_B": "l1tex__t_bytes.sum",
    "smem_wavefronts": "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum",
    "smem_bank_conflicts": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
    "l2_atom_requests": "lts__t_requests_op_atom.sum",
    "l2_red_requests": "lts__t_requests_op_red.sum",
}
# kernel pass only: SASS-instrumented counts and launch attributes
KERNEL_ONLY = {
    "thread_inst": "smsp__thread_inst_executed.sum",
    **{f"op_{p}{o}": f"smsp__sass_thread_inst_executed_op_{p}{o}_pred_on.sum"
       for p in "dfh" for o in ("add", "mul", "fma")},
    "ld_global": "smsp__sass_inst_executed_op_global_ld.sum",
    "st_global": "smsp__sass_inst_executed_op_global_st.sum",
    "atom_global": "smsp__sass_inst_executed_op_global_atom.sum",
    "red_global": "smsp__sass_inst_executed_op_global_red.sum",
    "ld_shared": "smsp__sass_inst_executed_op_shared_ld.sum",
    "st_shared": "smsp__sass_inst_executed_op_shared_st.sum",
    "atom_shared": "smsp__sass_inst_executed_op_shared_atom.sum",
    "ld_local": "smsp__sass_inst_executed_op_local_ld.sum",
    "st_local": "smsp__sass_inst_executed_op_local_st.sum",
    "achieved_occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "grid": "launch__grid_size",
    "block": "launch__block_size",
    "regs": "launch__registers_per_thread",
    "smem_static_B": "launch__shared_mem_per_block_static",
    "smem_dyn_B": "launch__shared_mem_per_block_dynamic",
    "waves_per_sm": "launch__waves_per_multiprocessor",
    "occ_limit_blocks": "launch__occupancy_limit_blocks",
    "occ_limit_registers": "launch__occupancy_limit_registers",
    "occ_limit_shared_mem": "launch__occupancy_limit_shared_mem",
    "occ_limit_warps": "launch__occupancy_limit_warps",
}
KERNEL = {**HW, **KERNEL_ONLY}
# real pass: the traffic the cache model predicts, plus the launch shape to join the nsys weights
REAL = {
    "gpu_time_ns": "gpu__time_duration.sum",
    "dram_read_B": "dram__bytes_read.sum",
    "dram_write_B": "dram__bytes_write.sum",
    "l2_B": "lts__t_bytes.sum",
    "grid": "launch__grid_size",
    "block": "launch__block_size",
    "smem_dyn_B": "launch__shared_mem_per_block_dynamic",
}
SHAPE_ATTRS = ("grid", "block", "regs", "smem_static_B", "smem_dyn_B", "waves_per_sm", "occ_limit_blocks",
               "occ_limit_registers", "occ_limit_shared_mem", "occ_limit_warps", "achieved_occupancy_pct")
PASSES = {
    "range": (["--replay-mode", "app-range"], HW),
    "kernels": (["--replay-mode", "kernel", "--kernel-name-base", "mangled", "--filter-mode", "per-launch-config",
                 "--launch-count", "1"], KERNEL),
    "real": (["--replay-mode", "application", "--cache-control", "none", "--kernel-name-base", "mangled"], REAL),
}
CACHE_CONTROL = {"range": "all (flushed once, before the range)", "kernels": "all (flushed before every replay)",
                 "real": "none (the real cache state)"}
REAL_LIMIT = 1000         # ROI launches the real pass profiles at most (the first ones)
EAGER = {"CUDA_MODULE_LOADING": "EAGER"}
FULL_LIMIT = 500          # ROI launches up to which the kernels pass profiles every launch
# Nsight Compute's per-launch-config filter keys on the kernel name of --kernel-name-base, by default the
# function name without template arguments: the instantiations of one template launched with the same
# shape then share one profiled launch (histogram, bilateral_filter, block_scan, channel_shuffle,
# 2026-11-03: check_inst -52 to -92 %). The kernels pass therefore names kernels by their mangled name
# (histogram w1920-h1080: 10 shapes profiled instead of 6, = the 10 of the nsys trace). Same-shape
# launches doing different work (gaussian_elimination) still need --sampling all.
ALL_LAUNCHES = ["--replay-mode", "kernel", "--kernel-name-base", "mangled"]


# ---------------------------------------------------------------------------- inputs
def registry_row(bench, input_id):
    """The input's row of the generated Level 1 case table: argv, cwd, env (as tools/timing runs it)."""
    cols = ("app", "case", "input_id", "materialized", "exe", "args", "cwd", "env", "timeout_s")
    with open(REGISTRY) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            r = {k: ("" if v == "-" else v) for k, v in zip(cols, line.rstrip("\n").split("\t"))}
            if r["app"] == bench and r["input_id"] == input_id:
                sub = lambda x: x.replace("{REPO}", REPO)
                env = dict(kv.split("=", 1) for kv in r["env"].split(";") if kv)
                return {"argv": [sub(r["exe"])] + [sub(a) for a in shlex.split(r["args"])], "cwd": sub(r["cwd"]),
                        "env": env, "materialized": r["materialized"] == "1"}
    raise SystemExit(f"{bench}/{input_id}: not in {os.path.relpath(REGISTRY, REPO)}")


def timing_run(bench, input_id, given=None):
    """The newest status=ok profiled tools/timing run of this input (its nsys trace gives the weights)."""
    if given:
        return os.path.abspath(given)
    runs = [d for d in T.latest_runs(1, [bench]) if d.split(os.sep)[-2] == input_id]
    return runs[0] if runs else None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    try:
        return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


@contextlib.contextmanager
def gpu_lock(wait_s):
    t0 = time.time()
    while True:
        try:
            os.makedirs(os.path.dirname(LOCK), exist_ok=True)
            os.mkdir(LOCK)
            break
        except FileExistsError:
            try:
                with open(os.path.join(LOCK, "pid")) as f:
                    pid = int(f.read().strip())
                os.kill(pid, 0)
            except (OSError, ValueError):          # holder gone (or no pid yet): stale after 60 s
                if time.time() - os.path.getmtime(LOCK) > 60:
                    with contextlib.suppress(OSError):
                        os.remove(os.path.join(LOCK, "pid"))
                    with contextlib.suppress(OSError):
                        os.rmdir(LOCK)
                    continue
            if time.time() - t0 > wait_s:
                raise SystemExit(f"GPU lock {LOCK} still held after {wait_s} s")
            time.sleep(5)
    with open(os.path.join(LOCK, "pid"), "w") as f:
        f.write(str(os.getpid()))
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            os.remove(os.path.join(LOCK, "pid"))
        with contextlib.suppress(OSError):
            os.rmdir(LOCK)


# ---------------------------------------------------------------------------- collection
def ncu_version():
    try:
        out = subprocess.run(["ncu", "--version"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    return next((l.split("Version", 1)[1].strip() for l in out.splitlines() if "Version" in l), None)


def collect(out, row, passes, timeout, sampling="per-launch-config", roi_launches=None, real_limit=None,
            extra=None):
    roi = T.ROI_RANGE + "/"
    meta = {"passes": {}}
    todo = [(n, None) for n in passes]
    if extra:      # kernels launched inside the ROI from another thread: NVTX ranges are per thread
        todo += [(n, extra) for n in passes if n in ("kernels", "real")]
    for name, kre in todo:
        mode, metrics = PASSES[name]
        if name == "kernels" and sampling == "all":
            mode = ALL_LAUNCHES
        lim = real_limit or REAL_LIMIT
        if name == "real" and (roi_launches is None or roi_launches > lim):
            mode = mode + ["--launch-count", str(lim)]
        env = dict(EAGER, **row["env"])
        cmd = [CLEAN_ENV, "--", "env"] + [f"{k}={v}" for k, v in env.items()]
        select = ["--nvtx", "--nvtx-include", roi] if kre is None else ["--kernel-name", f"regex:{kre}"]
        if kre is not None:
            mode = [m for m in mode if m not in ("--filter-mode", "per-launch-config")]
            mode = [m for i, m in enumerate(mode) if not (m == "--launch-count" or (i and mode[i - 1] == "--launch-count"))]
            name = name + "_extra"
        cmd += ["ncu", *mode, *select, "--metrics", ",".join(metrics.values()),
                "-f", "-o", os.path.join(out, name)] + row["argv"]
        t0 = time.time()
        with open(os.path.join(out, f"{name}.log"), "w") as log:
            try:
                rc = subprocess.run(cmd, cwd=row["cwd"], stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        rep = os.path.join(out, f"{name}.ncu-rep")
        exported = False
        if os.path.isfile(rep):
            with open(os.path.join(out, f"{name}.csv"), "w") as f:
                exported = subprocess.run(["ncu", "--import", rep, "--csv", "--page", "raw", "--print-units", "base",
                                           "--print-kernel-base", "mangled"], stdout=f,
                                          stderr=subprocess.DEVNULL).returncode == 0
        meta["passes"][name] = {"replay": mode, "cache_control": CACHE_CONTROL[name.replace("_extra", "")], "rc": rc,
                                "kernel_filter": kre,
                                "wall_s": round(time.time() - t0, 3),
                                "report": os.path.isfile(rep), "exported": exported,
                                "command": " ".join(shlex.quote(c) for c in cmd[2:])}
    return meta


# ---------------------------------------------------------------------------- analysis
def num(x):
    try:
        return float(x.replace(",", ""))
    except (AttributeError, ValueError):
        return None


def read_csv(path, metrics):
    """Rows of an ncu raw-page CSV export: {"kernel": mangled name, <our name>: value} (None: n/a)."""
    if not os.path.isfile(path):
        return None
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        return []
    head = rows[0]                         # rows[1] holds the units (--print-units base)
    missing = [m for m in metrics.values() if m not in head]
    if missing:
        raise ValueError(f"{path}: metrics missing from the export: {missing}")
    idx = {k: head.index(m) for k, m in metrics.items()}
    name = head.index("Kernel Name")
    return [dict({"kernel": r[name]}, **{k: num(r[i]) for k, i in idx.items()}) for r in rows[2:]]


def flops(m):
    """add + mul + 2 x fma per precision (thread-level SASS counts)."""
    g = lambda k: m.get(k) or 0.0
    return {f"flop_{n}": g(f"op_{p}add") + g(f"op_{p}mul") + 2 * g(f"op_{p}fma")
            for p, n in (("d", "fp64"), ("f", "fp32"), ("h", "fp16"))}


def summarize(out, timing):
    with open(os.path.join(out, "meta.json")) as f:
        meta = json.load(f)
    rng = read_csv(os.path.join(out, "range.csv"), HW)
    reused = meta.get("kernels_reused_from")
    ker = read_csv(os.path.join(out, "kernels.csv"), KERNEL)
    real = read_csv(os.path.join(out, "real.csv"), REAL)
    # kernels the NVTX filter misses (launched from another thread), collected by name: merged
    for nm, metrics in (("kernels", KERNEL), ("real", REAL)):
        ex = read_csv(os.path.join(out, f"{nm}_extra.csv"), metrics)
        if ex:
            if nm == "kernels":
                ker = (ker or []) + ex
            else:
                real = (real or []) + ex
    res = {"schema": SCHEMA, "metric_set": METRIC_SET, "benchmark": meta["benchmark"], "input_id": meta["input_id"],
           "sampling": meta.get("sampling", "per-launch-config"),
           "level": 1, "units": "bytes, counts; gpu_time_ns in ns; *_pct in percent; flop_* count an FMA as 2",
           "metrics": {"range": HW, "kernels": KERNEL, "real": REAL}, "timing_run": None, "range": None, "shapes": [],
           "roi_totals": None, "real": None, "checks": {}, "caveats": []}
    if reused:
        res["kernels_reused_from"] = reused
        res["caveats"].append(f"kernels pass reused from {reused['dir']} (an earlier build of the same kernels)")
    # range pass: sum over ROI entries
    if rng:
        tot = {k: sum(r[k] for r in rng if r[k] is not None) if any(r[k] is not None for r in rng) else None
               for k in HW}
        res["range"] = dict(tot, roi_entries=len(rng))
    elif rng is None:
        res["caveats"].append("no range pass")
    # weights from the nsys trace of the timing run
    shapes_nsys = {}
    if timing:
        run = T.Run(timing)
        wins, source = run.windows()
        shapes_nsys = FE.launch_shapes(run, wins)
        res["timing_run"] = {"dir": os.path.relpath(timing, REPO), "run_id": run.run_id, "window_source": source,
                             "roi_excludes": run.meta.get("roi_excludes", ""), "status": run.meta.get("status")}
        if run.meta.get("roi_excludes", "") not in ("", "-"):
            res["caveats"].append("the ROI has excluded sub-ranges: the nsys weights leave them out, the ncu "
                                  "passes (NVTX include of hpcperf:roi) keep them")
    else:
        res["caveats"].append("no profiled tools/timing run of this input: no launch counts, no ROI totals")
    # kernel pass: group the profiled launches by shape
    prof = {}
    for r in ker or []:
        key = (r["kernel"], int(r["grid"] or 0), int(r["block"] or 0), int(r["smem_dyn_B"] or 0))
        prof.setdefault(key, []).append(r)
    if ker is None:
        res["caveats"].append("no kernels pass")
    # real pass: the profiled launches in ROI order, grouped by shape
    rprof = {}
    for r in real or []:
        key = (r["kernel"], int(r["grid"] or 0), int(r["block"] or 0), int(r["smem_dyn_B"] or 0))
        rprof.setdefault(key, []).append(r)
    real_q = ("gpu_time_ns", "dram_read_B", "dram_write_B", "l2_B")
    totals = {k: 0.0 for k in list(KERNEL) + ["flop_fp64", "flop_fp32", "flop_fp16"] if k not in SHAPE_ATTRS}
    n_all = sum(v["launches"] for v in shapes_nsys.values())
    t_all = sum(v["time_s"] for v in shapes_nsys.values())
    n_unprof = t_unprof = 0
    for key in sorted(set(shapes_nsys) | set(prof), key=lambda k: -shapes_nsys.get(k, {}).get("time_s", 0)):
        ns = shapes_nsys.get(key)
        rows = prof.get(key, [])
        mean = {}
        for k in KERNEL:
            vals = [r[k] for r in rows if r[k] is not None]
            mean[k] = sum(vals) / len(vals) if vals else None
        if rows:
            mean.update(flops(mean))
        entry = {"kernel": ns["kernel"] if ns else T.short_name(key[0]), "mangled": key[0], "grid": key[1],
                 "block": key[2], "smem_dyn_B": key[3], "launches": ns["launches"] if ns else None,
                 "nsys_time_s": ns["time_s"] if ns else None, "profiled": len(rows),
                 "per_launch": {k: v for k, v in mean.items() if k not in ("grid", "block", "smem_dyn_B")} if rows else None}
        rr = rprof.get(key, [])
        if real is not None:
            entry["real"] = {"profiled": len(rr),
                             "mean": {q: sum(r[q] or 0 for r in rr) / len(rr) for q in real_q} if rr else None,
                             "first": {q: rr[0][q] for q in real_q} if rr else None}
        res["shapes"].append(entry)
        if ns and rows:
            for k in totals:
                if mean.get(k) is not None and k not in ("achieved_occupancy_pct",):
                    totals[k] += ns["launches"] * mean[k]
        elif ns:
            n_unprof += ns["launches"]
            t_unprof += ns["time_s"]
    if real is not None:
        n_real = len(real)
        lim = n_real < n_all if shapes_nsys else None
        est = {q: 0.0 for q in real_q}
        n_missing = 0
        for key, ns in shapes_nsys.items():
            rr = rprof.get(key)
            if not rr:
                n_missing += ns["launches"]
                continue
            for q in real_q:
                est[q] += ns["launches"] * sum(r[q] or 0 for r in rr) / len(rr)
        res["real"] = {"profiled_launches": n_real, "sampled": lim, "limit": REAL_LIMIT,
                       "profiled_sum": {q: sum(r[q] or 0 for r in real) for q in real_q},
                       "roi_kernels": dict(est, unprofiled_launches=n_missing) if shapes_nsys else None,
                       "shapes_not_in_trace": sum(1 for k in rprof if k not in shapes_nsys),
                       "note": "per kernel in the real cache state (no flush); roi_kernels = nsys launches x the "
                               "mean of the profiled launches of each shape (exact sum when not sampled)"}
        if lim:
            res["caveats"].append(f"real pass sampled: the first {n_real} of {n_all} ROI launches")
        res["real"]["limit"] = meta.get("real_limit") or REAL_LIMIT
    res["checks"]["shapes_nsys"] = len(shapes_nsys)
    res["checks"]["shapes_profiled"] = sum(1 for e in res["shapes"] if e["profiled"])
    res["checks"]["profiled_not_in_trace"] = sum(1 for e in res["shapes"] if e["profiled"] and e["launches"] is None)
    if shapes_nsys and ker is not None:
        res["checks"]["unprofiled_launch_frac"] = n_unprof / n_all if n_all else None
        res["checks"]["unprofiled_time_frac"] = t_unprof / t_all if t_all else None
        res["roi_totals"] = dict(totals, launches=n_all, nsys_kernel_time_s=t_all,
                                 note="sum over shapes of launches x the profiled launch; caches flushed per kernel "
                                      "(dram_* and l2_B are upper bounds; use range for DRAM)")
        if res["range"] and res["range"].get("inst"):
            res["checks"]["inst"] = totals["inst"] / res["range"]["inst"] - 1
            if res["range"].get("l2_B"):
                res["checks"]["l2_B_cold_over_range"] = totals["l2_B"] / res["range"]["l2_B"]
        if n_unprof:
            res["caveats"].append(f"{n_unprof} of {n_all} ROI launches have a shape ncu did not profile")
    with open(os.path.join(out, "counters.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("benchmark", nargs="?")
    p.add_argument("input_id", nargs="?")
    p.add_argument("--summarize", metavar="DIR", help="re-derive counters.json of an earlier collection")
    p.add_argument("--list", metavar="FILE", help='lines "<benchmark> <input_id>" (# comments), collected in order')
    p.add_argument("--timing-run", help="raw tools/timing run whose nsys trace gives the launch counts "
                                        "(default: the newest profiled one of this input)")
    p.add_argument("--passes", default="range,kernels,real")
    p.add_argument("--sampling", choices=("auto", "all", "per-launch-config"), default="auto",
                   help="kernels pass: auto = every launch when the ROI has at most FULL_LIMIT launches, else one "
                        "per launch shape; all = every launch (same-shape launches doing different work: "
                        "gaussian_elimination's shrinking steps); per-launch-config = one per shape")
    p.add_argument("--timeout", type=int, default=7200, help="per pass, seconds (default 7200)")
    p.add_argument("--extra-kernels", metavar="REGEX", default=None,
                   help="also profile kernels matching REGEX (matched against the MANGLED name: no ^ anchor) without the NVTX filter (kernels launched inside the "
                        "ROI from another host thread, which a per-thread NVTX range does not contain: ft's "
                        "OpenMP set-up); merged into the kernels / real results")
    p.add_argument("--real-limit", type=int, default=None,
                   help=f"real pass: profile at most the first N ROI launches (default REAL_LIMIT = {REAL_LIMIT})")
    p.add_argument("--reuse-kernels", action="store_true",
                   help="without a kernels pass: take kernels.csv from the newest earlier collection of the input "
                        "(the kernels pass flushes the caches and profiles single launches, so it does not depend on "
                        "the ROI's host code; valid while the kernels' code is unchanged -- recorded in meta.json)")
    p.add_argument("--lock-wait", type=int, default=6 * 3600)
    a = p.parse_args()
    if a.summarize:
        out = os.path.abspath(a.summarize)
        with open(os.path.join(out, "meta.json")) as f:
            meta = json.load(f)
        tr = a.timing_run or (os.path.join(REPO, meta["timing_run"]) if meta.get("timing_run") else None)
        print(json.dumps(brief(summarize(out, tr))))
        return 0
    passes = [x for x in a.passes.split(",") if x]
    bad = [x for x in passes if x not in PASSES]
    if bad:
        p.error(f"unknown pass {bad}; known: {list(PASSES)}")
    if a.list:
        with open(a.list) as f:
            todo = [l.split() for l in f if l.strip() and not l.lstrip().startswith("#")]
        rc = 0
        for bench, inp in todo:
            try:
                rc |= collect_one(bench, inp, passes, a, None)
            except (SystemExit, ValueError, OSError) as exc:
                print(json.dumps({"benchmark": bench, "input_id": inp, "error": str(exc)}), flush=True)
                rc = 1
        return rc
    if not (a.benchmark and a.input_id):
        p.error("give <benchmark> <input_id>, --list FILE or --summarize DIR")
    return collect_one(a.benchmark, a.input_id, passes, a, a.timing_run)


def collect_one(bench, input_id, passes, a, timing_given):
    row = registry_row(bench, input_id)
    if not row["materialized"]:
        raise SystemExit(f"{bench}/{input_id}: the registry marks it NOT materialized")
    if not os.access(row["argv"][0], os.X_OK):
        raise SystemExit(f"{row['argv'][0]}: not built")
    timing = timing_run(bench, input_id, timing_given)
    roi_launches = None
    if timing:
        roi_launches = sum(v["launches"] for v in FE.launch_shapes(T.Run(timing)).values())
    sampling = "all" if roi_launches is not None and roi_launches <= FULL_LIMIT else "per-launch-config"
    if getattr(a, "sampling", "auto") != "auto":
        sampling = a.sampling
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = os.path.join(REPO, "build", "modeling", "counters", "level1", bench, input_id, f"{stamp}-{os.getpid()}")
    os.makedirs(out)
    meta = {"benchmark": bench, "input_id": input_id, "utc": stamp,
            "argv": [os.path.relpath(x, REPO) if x.startswith(REPO + os.sep) else x for x in row["argv"]],
            "cwd": os.path.relpath(row["cwd"], REPO), "env": row["env"], "exe_sha256": sha256(row["argv"][0]),
            "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "ncu_version": ncu_version(), "metric_set": METRIC_SET, "nvtx_include": T.ROI_RANGE + "/",
            "cache_control": {k: CACHE_CONTROL[k] for k in passes}, "clock_control": "boost (ncu default)",
            "env_added": EAGER,
            "timing_run": os.path.relpath(timing, REPO) if timing else None,
            "roi_launches": roi_launches, "sampling": sampling, "real_limit": getattr(a, "real_limit", None),
            "extra_kernels": getattr(a, "extra_kernels", None)}
    if getattr(a, "reuse_kernels", False) and "kernels" not in passes:
        prev = sorted(d for d in glob.glob(os.path.join(os.path.dirname(out), "*", "kernels.csv"))
                      if os.path.dirname(d) != out)
        if prev:
            src = os.path.dirname(prev[-1])
            shutil.copy2(prev[-1], os.path.join(out, "kernels.csv"))
            with open(os.path.join(src, "meta.json")) as f:
                pm = json.load(f)
            meta["kernels_reused_from"] = {"dir": os.path.relpath(src, REPO), "exe_sha256": pm.get("exe_sha256"),
                                           "sampling": pm.get("sampling"), "git_commit": pm.get("git_commit")}
            meta["sampling"] = pm.get("sampling", meta["sampling"])
    with gpu_lock(a.lock_wait):
        meta.update(collect(out, row, passes, a.timeout, sampling, roi_launches, getattr(a, "real_limit", None),
                            getattr(a, "extra_kernels", None)))
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    res = summarize(out, timing)
    print(json.dumps(dict(brief(res), dir=os.path.relpath(out, REPO),
                          wall_s={k: v["wall_s"] for k, v in meta["passes"].items()},
                          rc={k: v["rc"] for k, v in meta["passes"].items()})), flush=True)
    return 0 if all(v["rc"] == 0 for v in meta["passes"].values()) else 1


def brief(res):
    t, r = res.get("roi_totals") or {}, res.get("range") or {}
    return {"benchmark": res["benchmark"], "input_id": res["input_id"], "shapes": res["checks"].get("shapes_nsys"),
            "profiled": res["checks"].get("shapes_profiled"), "check_inst": res["checks"].get("inst"),
            "unprofiled_time_frac": res["checks"].get("unprofiled_time_frac"),
            "flop_fp64": t.get("flop_fp64"), "flop_fp32": t.get("flop_fp32"), "range_inst": r.get("inst"),
            "range_dram_B": (r.get("dram_read_B") or 0) + (r.get("dram_write_B") or 0) if r else None,
            "range_l2_B": r.get("l2_B"),
            "real_dram_B": ((res.get("real") or {}).get("roi_kernels") or {}).get("dram_read_B", 0)
            + ((res.get("real") or {}).get("roi_kernels") or {}).get("dram_write_B", 0) if res.get("real") else None,
            "caveats": res["caveats"]}


if __name__ == "__main__":
    sys.exit(main())
