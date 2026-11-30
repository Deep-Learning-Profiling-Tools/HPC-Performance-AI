#!/usr/bin/env python3
"""Kernel-level features of the measured region of profiled runs: how many kernels, how big, how
many synchronizations and copies, per step (when the run reports steps) and per rank.

    features.py <raw run dir> ...            one JSON line per run
    features.py --latest 3 [--app cp2k]      the newest profiled run of every Level 3 app/case

Counts and sums cover the whole window (trace_lib.Run.windows); the busy fraction is an interval
union over its last --cap-s seconds. Kernel durations for the median come from every kernel, or, above
1,000,000 kernels, a deterministic hashed 1-in-k sample of the rows (a plain every-k-th row would alias
with the fixed kernel order of a time step).
"""
import re
import statistics
import sys

import trace_lib as T

SYNC = re.compile(r"^cu(da)?(DeviceSynchronize|StreamSynchronize|EventSynchronize|CtxSynchronize)")
# the ROI markers' synchronize (tools/timing/roi/hpcperf_roi.h calls cuCtxSynchronize through dlsym; no Level 1
# source calls it itself): END_SYNC / EXCLUDE_BEGIN_SYNC inside the window, counted apart as ctx_sync_calls
CTX_SYNC = re.compile(r"^cuCtxSynchronize")
LAUNCH = re.compile(r"^cu(da)?(LaunchKernel|LaunchKernelEx|LaunchCooperativeKernel|GraphLaunch)")
COPY = re.compile(r"^cu(da)?Memcpy")
# device and pinned host allocations (the runtime call or a driver call the application made itself)
ALLOC = re.compile(r"^cu(da)?(Malloc(Async|Pitch|3D|Managed|Array)?|MemAlloc(Async|Pitch|Managed)?)(_v\d+)?$")
FREE = re.compile(r"^cu(da)?(Free(Async|Array)?|MemFree(Async)?)(_v\d+)?$")
PINNED_ALLOC = re.compile(r"^cu(da)?(MallocHost|HostAlloc|HostRegister|MemAllocHost|MemHostAlloc|MemHostRegister)(_v\d+)?$")
STREAM_CREATE = re.compile(r"^cu(da)?StreamCreate\w*$")
EVENT_CREATE = re.compile(r"^cu(da)?EventCreate\w*$")
PINNED_FREE = re.compile(r"^cu(da)?(FreeHost|HostUnregister|MemFreeHost|MemHostUnregister)(_v\d+)?$")
MEDIAN_ROWS = 1_000_000
TOP = 6
FIRST_COPIES = 8    # copies per direction whose sizes are kept in issue order ("first_sizes")


def launch_shapes(run, wins=None):
    """{(mangled name, grid size, block size, dynamic shared bytes): {"kernel", "launches", "time_s"}} of the
    kernels inside the measured window, summed over processes. The key is the one Nsight Compute's
    per-launch-config filter samples by (counters.py weights its profiled launches with these counts)."""
    if wins is None:
        wins, _ = run.windows()
    cols = {r[1] for r in run.db.execute("pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
    mangled = "mangledName" if "mangledName" in cols else "demangledName"   # older exports lack it
    out = {}
    for seg in run.segments(wins):
        for m, d, g, b, sm, c, t in run.db.execute(
                f"select {mangled}, demangledName, gridX*gridY*gridZ, blockX*blockY*blockZ, dynamicSharedMemory, "
                "count(*), sum(end-start) from CUPTI_ACTIVITY_KIND_KERNEL "
                "where (globalPid >> 24) = ? and start >= ? and end <= ? group by 1, 2, 3, 4, 5", seg):
            key = (run.names.get(m, str(m)), g, b, sm or 0)
            a = out.setdefault(key, {"kernel": T.short_name(run.names.get(d, str(d))), "launches": 0, "time_s": 0.0})
            a["launches"] += c
            a["time_s"] += (t or 0) / 1e9
    return out


def features(run, cap_s):
    wins, source = run.windows()
    segs = run.segments(wins)
    nproc = len(wins)
    steps = run.steps
    win_s = sum(T.length(v) for v in wins.values()) / nproc / 1e9
    inside = "(globalPid >> 24) = ? and start >= ? and end <= ?"
    # kernels, by name
    by = {}
    for seg in segs:
        for name, c, t, g, b, r, sm in run.db.execute(
                "select demangledName, count(*), sum(end-start), sum(gridX*gridY*gridZ), sum(blockX*blockY*blockZ), "
                f"sum(registersPerThread), sum(staticSharedMemory+dynamicSharedMemory) from CUPTI_ACTIVITY_KIND_KERNEL "
                f"where {inside} group by demangledName", seg):
            a = by.setdefault(name, [0, 0, 0, 0, 0, 0])
            for i, v in enumerate((c, t, g, b, r, sm)):
                a[i] += v or 0
    kn = sum(a[0] for a in by.values())
    kt = sum(a[1] for a in by.values())
    every = max(1, -(-kn // MEDIAN_ROWS))
    durs = []
    for seg in segs:
        durs += [r[0] for r in run.db.execute(
            f"select end-start from CUPTI_ACTIVITY_KIND_KERNEL where {inside} "
            "and ((rowid * 2654435761) % 4294967291) % ? = 0", seg + (every,))]
    top = []
    for name, (c, t, g, b, r, sm) in sorted(by.items(), key=lambda kv: -kv[1][1])[:TOP]:
        top.append({"kernel": T.short_name(run.names.get(name, str(name))), "share": t / kt if kt else None,
                    "count_per_rank": c / nproc, "count_per_step_per_rank": c / steps / nproc if steps else None,
                    "avg_us": t / c / 1e3, "blocks": round(g / c), "threads_per_block": round(b / c),
                    "regs": round(r / c), "smem_B": round(sm / c)})
    # copies and memsets
    copies = {}
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in run.tables:
        for seg in segs:
            for kind, c, nb, t in run.db.execute("select copyKind, count(*), sum(bytes), sum(end-start) "
                                                 f"from CUPTI_ACTIVITY_KIND_MEMCPY where {inside} group by copyKind", seg):
                a = copies.setdefault(T.copy_kind(kind), {"count": 0, "bytes": 0, "s": 0.0})
                a["count"] += c
                a["bytes"] += nb or 0
                a["s"] += (t or 0) / 1e9
            # the size of every copy (a code property like the count): {bytes: copies} per direction
            kinds = []
            for kind, nb, c in run.db.execute("select copyKind, bytes, count(*) from CUPTI_ACTIVITY_KIND_MEMCPY "
                                              f"where {inside} group by copyKind, bytes", seg):
                sz = copies[T.copy_kind(kind)].setdefault("sizes", {})
                sz[str(nb)] = sz.get(str(nb), 0) + c
                if kind not in kinds:
                    kinds.append(kind)
            # issue order: the sizes of the first FIRST_COPIES copies of each direction, by start time (a
            # synchronous copy starts in the order its call was issued; over several processes, the earliest of any)
            for kind in kinds:
                first = copies[T.copy_kind(kind)].setdefault("_first", [])
                first += run.db.execute("select start, bytes from CUPTI_ACTIVITY_KIND_MEMCPY "
                                        f"where {inside} and copyKind = ? order by start limit {FIRST_COPIES}",
                                        seg + (kind,)).fetchall()
        for c in copies.values():
            c["first_sizes"] = [nb for _, nb in sorted(c.pop("_first", []))[:FIRST_COPIES]]
    memset = {"count": 0, "s": 0.0}
    if "CUPTI_ACTIVITY_KIND_MEMSET" in run.tables:
        for seg in segs:
            c, t = run.db.execute(f"select count(*), sum(end-start) from CUPTI_ACTIVITY_KIND_MEMSET where {inside}",
                                  seg).fetchone()
            memset["count"] += c
            memset["s"] += (t or 0) / 1e9
    # host API calls (runtime and driver) issued by the processes inside their windows
    api = {"launch": 0, "sync": 0, "ctx_sync": 0, "copy": 0, "alloc": 0, "free": 0, "pinned_alloc": 0,
           "pinned_free": 0, "stream_create": 0, "event_create": 0, "total": 0}
    sync_s = 0.0
    if "CUPTI_ACTIVITY_KIND_RUNTIME" in run.tables:
        for seg in segs:
            for nid, c, t in run.db.execute(
                    "select nameId, count(*), sum(end-start) from CUPTI_ACTIVITY_KIND_RUNTIME "
                    "where (globalTid >> 24) = ? and start >= ? and end <= ? group by nameId", seg):
                n = run.names.get(nid, "") or ""
                api["total"] += c
                if LAUNCH.match(n):
                    api["launch"] += c
                if SYNC.match(n):
                    api["sync"] += c
                    sync_s += t / 1e9
                    if CTX_SYNC.match(n):
                        api["ctx_sync"] += c
                if COPY.match(n):
                    api["copy"] += c
                for key, rx in (("alloc", ALLOC), ("free", FREE), ("pinned_alloc", PINNED_ALLOC),
                                ("pinned_free", PINNED_FREE), ("stream_create", STREAM_CREATE),
                                ("event_create", EVENT_CREATE)):
                    if rx.match(n):
                        api[key] += c
    # device busy (kernels, copies, memsets) per process over the tail of its window
    busy = []
    for p, iv in sorted(wins.items()):
        tw = T.tail(iv, int(cap_s * 1e9))
        acts = []
        for t in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
            if t in run.tables:
                for s, e in tw:
                    acts += [[a, b] for a, b in run.db.execute(
                        f"select start, end from {t} where (globalPid >> 24) = ? and end > ? and start < ?", (p, s, e))]
        if T.length(tw):
            busy.append(T.length(T.intersect(T.merge(acts), tw)) / T.length(tw))
    streams = set()
    for seg in segs:
        streams |= {r[0] for r in run.db.execute(
            f"select distinct streamId from CUPTI_ACTIVITY_KIND_KERNEL where {inside}", seg)}
    copy_bytes = sum(v["bytes"] for v in copies.values())
    per_rank = {"launches": kn / nproc, "kernel_types": len(by), "api_calls": api["total"] / nproc,
                "launch_calls": api["launch"] / nproc, "sync_calls": api["sync"] / nproc,
                "ctx_sync_calls": api["ctx_sync"] / nproc,
                "memcpy_calls": api["copy"] / nproc, "copy_bytes": copy_bytes / nproc,
                "alloc_calls": api["alloc"] / nproc, "free_calls": api["free"] / nproc,
                "pinned_alloc_calls": api["pinned_alloc"] / nproc, "pinned_free_calls": api["pinned_free"] / nproc,
                "stream_create_calls": api["stream_create"] / nproc, "event_create_calls": api["event_create"] / nproc}
    per_step = {k: v / steps for k, v in per_rank.items() if k != "kernel_types"} if steps else None
    return {
        "app": run.app, "case": run.case, "level": run.level, "run_id": run.run_id,
        "window_source": source, "anchor_kernel": T.short_name(getattr(run, "anchor_kernel", "")) or None,
        "ranks": nproc, "steps": steps, "window_s": win_s, "timer_s": run.timer_s,
        "busy_frac_per_gpu": statistics.mean(busy) if busy else None,
        "kernel_time_frac": kt / 1e9 / win_s / nproc if win_s else None,
        "kernel_types": len(by), "launch_shapes": len(launch_shapes(run, wins)), "streams": len(streams),
        "kernel_avg_us": kt / kn / 1e3 if kn else None,
        "kernel_median_us": statistics.median(durs) / 1e3 if durs else None,
        "kernel_frac_under_10us": sum(1 for d in durs if d < 10_000) / len(durs) if durs else None,
        "kernel_duration_sample_every": every,
        "per_rank": per_rank, "per_step_per_rank": per_step,
        "copies": copies, "copy_time_frac": sum(v["s"] for v in copies.values()) / win_s / nproc if win_s else None,
        "memset": memset, "sync_time_frac": sync_s / win_s / nproc if win_s else None,
        "top_kernels": top,
    }


if __name__ == "__main__":
    a = T.parser(__doc__).parse_args()
    sys.exit(T.emit(features, T.resolve(a), a.cap_s))
