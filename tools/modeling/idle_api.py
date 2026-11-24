#!/usr/bin/env python3
"""Which CUDA API calls (runtime cuda* and driver cu*) the CPU threads were inside while their GPU sat
idle, as fractions of the window per GPU -- what breakdown.py's launch_sync / driver slices consist of.

    idle_api.py <raw run dir> ...            one JSON line per run, the --top calls
    idle_api.py --latest 3 --app nyx

A driver call during idle in an MPI code is usually Open MPI's smcuda transport (cuMemcpyAsync,
cuStreamSynchronize), not the application's own CUDA work. Analysed: the last --cap-s seconds.
"""
import bisect
import sys

import trace_lib as T
from breakdown import activity


def idle_api(run, cap_s, n):
    wins, source = run.windows()
    acc, W = {}, 0
    for p, iv in sorted(wins.items()):
        win = T.tail(iv, int(cap_s * 1e9))
        if not win:
            continue
        busy = T.merge(activity(run, "CUPTI_ACTIVITY_KIND_KERNEL", p, win)
                       + activity(run, "CUPTI_ACTIVITY_KIND_MEMCPY", p, win)
                       + activity(run, "CUPTI_ACTIVITY_KIND_MEMSET", p, win))
        idle = T.subtract(win, busy)
        starts = [s for s, _ in idle]
        W += T.length(win)
        if "CUPTI_ACTIVITY_KIND_RUNTIME" not in run.tables:
            continue
        for s, e in win:
            for a, b, nid in run.db.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME "
                                            "where (globalTid >> 24) = ? and end > ? and start < ?", (p, s, e)):
                i, ov = max(bisect.bisect_right(starts, a) - 1, 0), 0
                while i < len(idle) and idle[i][0] < b:
                    ov += max(0, min(b, idle[i][1]) - max(a, idle[i][0]))
                    i += 1
                if ov:
                    name = run.names.get(nid, str(nid))
                    acc[name] = acc.get(name, 0) + ov
    # overlapping calls of several threads are each counted, so the list can sum past the idle time
    top = sorted(acc.items(), key=lambda kv: -kv[1])[:n]
    return {"app": run.app, "case": run.case, "level": run.level, "run_id": run.run_id, "window_source": source,
            "top": [{"api": k, "frac_of_window": v / W} for k, v in top]}


if __name__ == "__main__":
    p = T.parser(__doc__)
    p.add_argument("--top", type=int, default=6)
    a = p.parse_args()
    sys.exit(T.emit(idle_api, T.resolve(a), a.cap_s, a.top))
