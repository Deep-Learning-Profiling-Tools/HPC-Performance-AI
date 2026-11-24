#!/usr/bin/env python3
"""Where each GPU's time goes in the measured region of profiled runs: disjoint slices of the GPU
timeline, averaged over the processes (one per GPU), as fractions of the window.

    breakdown.py <raw run dir> ...           one JSON line per run
    breakdown.py --latest 3 [--app lammps]   the newest profiled run of every Level 3 app/case

  kernel        a kernel executing (exact, CUPTI)
  copy          a copy or memset executing while no kernel does (exact)
  GPU idle, split by what the process's CPU threads were doing:
  sampled trace (the run was profiled with HPCPERF_NSYS_SAMPLE=process-tree):
    launch_sync   inside a CUDA runtime call (cuda*), or a CPU sample in a CUDA library
    mpi           a CPU sample with an MPI library frame (Open MPI's smcuda issues cu* driver calls itself)
    cpu           a CPU sample in neither: application host code
    profiler      a CPU sample in nsys / CUPTI
    unattributed  no CPU sample fell into that idle time (threads blocked)
  unsampled trace (no CPU samples):
    cuda_runtime_api  inside a CUDA runtime call
    cuda_driver_api   inside a driver call (cu*): CUDA work or MPI's own CUDA calls, not separable
    outside_cuda      in no CUDA call: host code or MPI, not separable
Also: copy_total_frac (every copy/memset, under kernels or not) and copy_under_kernels_share (the
part of copy time hidden under kernels). Analysed: the last --cap-s seconds of each window.
"""
import bisect
import re
import sys

import trace_lib as T

MPI = re.compile(r"libmpi|libopen-pal|libopen-rte|libprrte|libpmix|mca_|libucp|libucs|libuct|libfabric|libhwloc|libevent")
CUDA = re.compile(r"libcuda\.so|libcudart|libnvidia-|libcublas|libcusolver|libcufft|libomptarget|libnvrtc")
PROF = re.compile(r"libcupti|libToolsInjection|nsys|libnvtx|InjectionHelper")


def sample_classes(run, lo, hi):
    """sample id -> mpi | cuda | prof | cpu, from the modules of its call chain (MPI wins over CUDA over nsys)."""
    rank = {"cpu": 0, "prof": 1, "cuda": 2, "mpi": 3}
    cls = {}
    for sid, mod in run.db.execute("select c.id, c.module from SAMPLING_CALLCHAINS c join COMPOSITE_EVENTS e "
                                   "on e.id = c.id where e.start >= ? and e.start < ?", (lo, hi)):
        m = run.names.get(mod, "") or ""
        c = "mpi" if MPI.search(m) else "cuda" if CUDA.search(m) else "prof" if PROF.search(m) else "cpu"
        cls[sid] = max(cls.get(sid, "cpu"), c, key=rank.get)
    return cls


def activity(run, table, p, win):
    out = []
    if table in run.tables:
        for s, e in win:
            out += [[a, b] for a, b in run.db.execute(
                f"select start, end from {table} where (globalPid >> 24) = ? and end > ? and start < ?", (p, s, e))]
    return T.intersect(T.merge(out), win)


def breakdown(run, cap_s):
    wins, source = run.windows()
    tails = {p: T.tail(iv, int(cap_s * 1e9)) for p, iv in wins.items()}
    tails = {p: iv for p, iv in tails.items() if iv}
    sampled = {"COMPOSITE_EVENTS", "SAMPLING_CALLCHAINS"} <= run.tables
    lo = min(iv[0][0] for iv in tails.values())
    hi = max(iv[-1][1] for iv in tails.values())
    cls = sample_classes(run, lo, hi) if sampled else {}
    keys = (["kernel", "copy", "launch_sync", "mpi", "cpu", "profiler", "unattributed"] if sampled
            else ["kernel", "copy", "cuda_runtime_api", "cuda_driver_api", "outside_cuda"])
    acc = dict.fromkeys(keys, 0.0)
    W = copy_total = 0
    for p, win in sorted(tails.items()):
        k = activity(run, "CUPTI_ACTIVITY_KIND_KERNEL", p, win)
        c = T.merge(activity(run, "CUPTI_ACTIVITY_KIND_MEMCPY", p, win) + activity(run, "CUPTI_ACTIVITY_KIND_MEMSET", p, win))
        busy = T.merge(k + c)
        idle = T.subtract(win, busy)
        rt, drv = [], []
        if "CUPTI_ACTIVITY_KIND_RUNTIME" in run.tables:
            for s, e in win:
                for a, b, nid in run.db.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME "
                                                "where (globalTid >> 24) = ? and end > ? and start < ?", (p, s, e)):
                    (rt if (run.names.get(nid, "") or "").startswith("cuda") else drv).append([a, b])
        rt, drv = T.merge(rt), T.merge(drv)
        in_rt = T.intersect(idle, rt)
        rest = T.subtract(idle, rt)
        in_drv = T.intersect(rest, drv)
        outside = T.subtract(rest, drv)
        acc["kernel"] += T.length(k)
        acc["copy"] += T.length(busy) - T.length(k)
        copy_total += T.length(c)
        W += T.length(win)
        if not sampled:
            acc["cuda_runtime_api"] += T.length(in_rt)
            acc["cuda_driver_api"] += T.length(in_drv)
            acc["outside_cuda"] += T.length(outside)
            continue
        acc["launch_sync"] += T.length(in_rt)
        samples = []
        for s, e in win:
            samples += run.db.execute("select id, start from COMPOSITE_EVENTS where (globalTid >> 24) = ? "
                                      "and start >= ? and start < ?", (p, s, e)).fetchall()
        # driver-call time and time outside any CUDA call: shared out by the classes of the samples in it
        for region in (in_drv, outside):
            starts = [s for s, _ in region]
            counts = dict(mpi=0, cuda=0, prof=0, cpu=0)
            for sid, st in samples:
                i = bisect.bisect_right(starts, st) - 1
                if i >= 0 and st < region[i][1]:
                    counts[cls.get(sid, "cpu")] += 1
            L, n = T.length(region), sum(counts.values())
            if n == 0:
                acc["unattributed"] += L
                continue
            acc["mpi"] += L * counts["mpi"] / n
            acc["launch_sync"] += L * counts["cuda"] / n
            acc["profiler"] += L * counts["prof"] / n
            acc["cpu"] += L * counts["cpu"] / n
    return {"app": run.app, "case": run.case, "level": run.level, "run_id": run.run_id,
            "window_source": source, "mode": "sampled" if sampled else "unsampled", "ranks": len(tails),
            "analysed_s": W / len(tails) / 1e9, "samples_in_window": len(cls),
            "fractions": {k: v / W for k, v in acc.items()},
            "copy_total_frac": copy_total / W,
            "copy_under_kernels_share": 1 - acc["copy"] / copy_total if copy_total else None}


if __name__ == "__main__":
    a = T.parser(__doc__).parse_args()
    sys.exit(T.emit(breakdown, T.resolve(a), a.cap_s))
