#!/usr/bin/env python3
"""The measured window cut at host-blocking CUDA calls: the unit of the time model's critical-path term
(README, "Target model"). Inside a segment the host issues work while the device runs it; a blocking
call (device / stream / event / context synchronize, a synchronous copy, cudaFree) ends the segment.

    segments.py <raw run dir> ...            one JSON line per run
    segments.py --latest 1 [--app daxpy]      the newest profiled run of every Level 1 app/case

Per run, summed over processes and segments:
  issue_s        host time inside non-blocking CUDA calls (launches, async copies, ...)
  outside_s      host time inside no CUDA call (host work between calls)
  idle_outside_s wall time with no CUDA call in flight (calls clipped to the segment, also those that cross its
                 bounds) and no device activity (kernel, copy, memset): host time that adds to the window, the
                 host time of the ROI model (workload_check.host_time) and roi_breakdown.py's host part
  blocking_s     host time inside the blocking call that ends the segment
  device_busy_s  union of kernels, copies and memsets inside the segment
  critical_s     sum over segments of max(issue + outside, device busy): what the segments would take
                 if the blocking call cost nothing beyond waiting for the device
  host_bound_segments   segments whose host time (issue + outside) exceeds their device busy time
`patterns` lists the most frequent segment shapes (launches, blocking call) with their counts and median
wall time. API call intervals are merged before summing (a runtime call can contain traced driver calls).
issue_s is the time the host spent inside the calls, not the cost of issuing: once the launch queue is
full a launch call waits for the device (lud s16384: 452 ms inside 3,070 launches on a busy GPU), so a
model takes the issue cost from launches x the host launch cost (microbench/peaks.cu), not from issue_s.
"""
import bisect
import collections
import re
import statistics
import sys

import trace_lib as T

BLOCKING = re.compile(r"^cu(da)?(DeviceSynchronize|StreamSynchronize|EventSynchronize|CtxSynchronize|Free\b|Free_|"
                      r"Memcpy(?!\w*Async)|MemcpyDtoH(?!\w*Async)|MemcpyHtoD(?!\w*Async))")
LAUNCH = re.compile(r"^cu(da)?(LaunchKernel|LaunchKernelEx|LaunchCooperativeKernel|GraphLaunch)")
ACTIVITY = ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET")


def clip(iv, s, e):
    return [[max(a, s), min(b, e)] for a, b in iv if min(b, e) > max(a, s)]


def segments(run, cap_s=None):
    wins, source = run.windows()
    if "CUPTI_ACTIVITY_KIND_RUNTIME" not in run.tables:
        raise ValueError(f"{run.dir}: the trace has no CUDA API calls")
    tot = collections.Counter()
    walls, pats = [], collections.defaultdict(list)
    for p, iv in sorted(wins.items()):
        lo, hi = iv[0][0], iv[-1][1]
        calls = sorted((s, e, run.names.get(n, "") or "") for s, e, n in run.db.execute(
            "select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME where (globalTid >> 24) = ? and end > ? and start < ?",
            (p, lo, hi)))
        acts = []
        for t in ACTIVITY:
            if t in run.tables:
                acts += run.db.execute(f"select start, end from {t} where (globalPid >> 24) = ? and end > ? and start < ?",
                                       (p, lo, hi)).fetchall()
        acts = T.merge([list(a) for a in acts])
        astart = [a[0] for a in acts]
        cstart = [c[0] for c in calls]
        # every call's time, merged: for idle_outside, which clips calls that cross a segment or window bound (a
        # call issued inside an excluded range that returns inside the window is not idle host time)
        mcalls = T.merge([[c[0], c[1]] for c in calls])
        mstart = [c[0] for c in mcalls]
        for ws, we in iv:
            ends = [c[1] for c in calls if ws <= c[1] <= we and c[0] >= ws and BLOCKING.match(c[2])]
            bounds = [ws] + ends + ([we] if not ends or ends[-1] < we else [])
            for s, e in zip(bounds, bounds[1:]):
                if e <= s:
                    continue
                i0, i1 = bisect.bisect_left(cstart, s), bisect.bisect_left(cstart, e)
                inside = [c for c in calls[i0:i1] if c[1] <= e]
                blk = [c for c in inside if BLOCKING.match(c[2])]
                api = T.length(T.merge([[c[0], c[1]] for c in inside]))
                blocking = T.length(T.merge([[c[0], c[1]] for c in blk]))
                j0 = max(0, bisect.bisect_left(astart, s) - 1)
                j1 = bisect.bisect_left(astart, e)
                busy = T.length(clip(acts[j0:j1], s, e))
                issue = api - blocking
                outside = (e - s) - api
                m0 = max(0, bisect.bisect_left(mstart, s) - 1)
                m1 = bisect.bisect_left(mstart, e)
                covered = T.length(T.merge(clip(mcalls[m0:m1], s, e) + clip(acts[j0:j1], s, e)))
                idle_outside = (e - s) - covered
                launches = sum(1 for c in inside if LAUNCH.match(c[2]))
                tot["segments"] += 1
                tot["wall"] += e - s
                tot["issue"] += issue
                tot["outside"] += outside
                tot["idle_outside"] += idle_outside
                tot["blocking"] += blocking
                tot["busy"] += busy
                tot["critical"] += max(issue + outside, busy)
                tot["launches"] += launches
                tot["host_bound"] += (issue + outside) > busy
                walls.append(e - s)
                end_call = re.sub(r"_v\d+$", "", blk[-1][2]) if blk else "end of window"
                pats[(launches, end_call)].append(e - s)
    if not tot["segments"]:
        raise ValueError(f"{run.dir}: empty window")
    s = lambda k: tot[k] / 1e9
    top = sorted(pats.items(), key=lambda kv: -len(kv[1]))[:5]
    return {"app": run.app, "case": run.case, "level": run.level, "run_id": run.run_id, "window_source": source,
            "processes": len(wins), "segments": tot["segments"], "launches": tot["launches"], "wall_s": s("wall"),
            "issue_s": s("issue"), "outside_s": s("outside"), "idle_outside_s": s("idle_outside"),
            "blocking_s": s("blocking"),
            "device_busy_s": s("busy"), "critical_s": s("critical"), "host_bound_segments": tot["host_bound"],
            "segment_wall_median_us": statistics.median(walls) / 1e3,
            "patterns": [{"launches": k[0], "ends_with": k[1], "count": len(v),
                          "wall_median_us": statistics.median(v) / 1e3} for k, v in top]}


if __name__ == "__main__":
    a = T.parser(__doc__).parse_args()
    sys.exit(T.emit(segments, T.resolve(a), a.cap_s))
