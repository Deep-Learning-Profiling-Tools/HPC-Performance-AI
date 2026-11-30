"""Shared part of tools/modeling: one profiled raw run of tools/timing -> its nsys trace, its metadata
and the time window to analyse, plus interval arithmetic on [start, end) nanosecond intervals.

A raw run is build/timing/level<L>/<app>/<case>/<run id>/ as tools/timing writes it: run_meta.txt,
clean.<i>/ (clean runs) and prof/ (the profiled run, with trace.sqlite exported by nsys). Everything
is opened read-only; nothing here writes next to raw evidence.
"""
import argparse
import glob
import json
import os
import re
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "tools", "timing"))
from collectors import EXCLUDE_RANGE, ROI_RANGE  # noqa: E402  the Level 1/2 marker names
from collectors.nvidia_nsys import _COPY_KIND, NVTX_PUSHPOP  # noqa: E402

CAP_S = 20.0   # interval unions over at most the last 20 s of each window (row counts of long traces)
# applications whose timer reports no step count: the last step number their log prints
STEPS_FROM_LOG = {"exaca": re.compile(r"Current time step (\d+)")}


# ---------------------------------------------------------------------------- intervals
def merge(iv):
    """Sorted union of [start, end) intervals; empty ones dropped."""
    out = []
    for s, e in sorted(iv):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return out


def length(iv):
    return sum(e - s for s, e in iv)


def intersect(a, b):
    """Intersection of two merged interval lists."""
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e > s:
            out.append([s, e])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def subtract(a, b):
    """a minus b, both merged."""
    out = []
    j = 0
    for s, e in a:
        cur = s
        while j < len(b) and b[j][1] <= cur:
            j += 1
        k = j
        while k < len(b) and b[k][0] < e:
            if b[k][0] > cur:
                out.append([cur, b[k][0]])
            cur = max(cur, b[k][1])
            k += 1
        if cur < e:
            out.append([cur, e])
    return out


def tail(iv, ns):
    """The last `ns` nanoseconds of a merged interval list (measured along the intervals)."""
    out, left = [], ns
    for s, e in reversed(iv):
        if left <= 0:
            break
        out.append([max(s, e - left), e])
        left -= e - s
    return out[::-1]


# ---------------------------------------------------------------------------- one raw run
class Run:
    def __init__(self, d):
        self.dir = os.path.abspath(d)
        with open(os.path.join(self.dir, "run_meta.txt")) as f:
            self.meta = dict(l.rstrip("\n").split("=", 1) for l in f if "=" in l)
        self.level = int(self.meta.get("level", "0"))
        self.app, self.case, self.run_id = self.meta["app"], self.meta["case"], self.meta["run_id"]
        path = os.path.join(self.dir, "prof", "trace.sqlite")
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            raise ValueError(f"{self.dir}: no prof/trace.sqlite (not a profiled run)")
        self.db = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
        self.db.text_factory = lambda b: b.decode("utf-8", "replace")   # QMCPACK's StringIds hold non-UTF-8 bytes
        self.tables = {r[0] for r in self.db.execute("select name from sqlite_master where type='table'")}
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in self.tables:
            raise ValueError(f"{self.dir}: the trace has no kernels")
        self.procs = sorted(r[0] for r in self.db.execute(
            "select distinct globalPid >> 24 from CUPTI_ACTIVITY_KIND_KERNEL"))
        self._names = None
        self.steps = self._steps()
        prof = self._timer("prof")
        self.timer_s = prof.get("wall_s") if prof else None

    @property
    def names(self):
        if self._names is None:
            self._names = dict(self.db.execute("select id, value from StringIds"))
        return self._names

    def _timer(self, sub):
        p = os.path.join(self.dir, sub, "app_timer.json")
        if not os.path.isfile(p):
            return None
        with open(p) as f:
            return json.load(f)

    def _steps(self):
        t = self._timer("clean.0")
        steps = t.get("steps") if t else None
        rx = STEPS_FROM_LOG.get(self.app)
        if steps is None and rx:
            log = os.path.join(self.dir, "clean.0", "run.log")
            if os.path.isfile(log):
                with open(log, errors="replace") as f:
                    m = rx.findall(f.read())
                steps = int(m[-1]) if m else None
        return steps

    def _nvtx(self, wanted):
        """{proc: merged ranges} of the push/pop NVTX ranges whose text is in `wanted`."""
        if "NVTX_EVENTS" not in self.tables:
            return {}
        q = ("select coalesce(n.text, s.value), n.start, n.end, n.globalTid >> 24 "
             "from NVTX_EVENTS n left join StringIds s on n.textId = s.id "
             "where n.eventType = ? and n.end is not null")
        out = {}
        for text, s, e, p in self.db.execute(q, (NVTX_PUSHPOP,)):
            if text in wanted:
                out.setdefault((p, text), []).append([s, e])
        return out

    def windows(self):
        """({proc: merged [[start, end], ...]}, source) -- the measured region in the profiled run:
          roi_markers  Level 1/2: the hpcperf:roi NVTX ranges minus the hpcperf:exclude ranges, per process;
          nvtx_range   an application's own NVTX range named by run_meta nvtx_roi (WarpX::Evolve());
          loop_anchor  otherwise (Level 3): [last end of the dominant loop kernel - the profiled run's
                       application timer, that end], the same for every process. Approximate: it assumes
                       the loop ends with that kernel's last instance."""
        rng = self._nvtx({ROI_RANGE, EXCLUDE_RANGE})
        roi = {p: merge(v) for (p, t), v in rng.items() if t == ROI_RANGE}
        if roi:
            exc = {p: merge(v) for (p, t), v in rng.items() if t == EXCLUDE_RANGE}
            return {p: subtract(v, exc.get(p, [])) for p, v in roi.items() if p in self.procs}, "roi_markers"
        named = self.meta.get("nvtx_roi", "-")
        if named not in ("", "-"):
            rng = self._nvtx({named})
            if rng:
                return {p: merge(v) for (p, _), v in rng.items() if p in self.procs}, "nvtx_range"
        if not self.timer_s:
            raise ValueError(f"{self.dir}: no NVTX region and no application timer in prof/app_timer.json")
        rows = self.db.execute("select demangledName, count(*), sum(end-start), max(end) "
                               "from CUPTI_ACTIVITY_KIND_KERNEL group by demangledName order by 3 desc").fetchall()
        need = (self.steps or 1000) * len(self.procs) * 0.9
        anchor = next((r for r in rows if r[1] >= need), rows[0])
        w1 = anchor[3]
        w0 = int(w1 - self.timer_s * 1e9)
        self.anchor_kernel = self.names.get(anchor[0], str(anchor[0]))
        return {p: [[w0, w1]] for p in self.procs}, "loop_anchor"

    def segments(self, wins):
        """(proc, start, end) for every segment of every process's window."""
        return [(p, s, e) for p, iv in sorted(wins.items()) for s, e in iv]


def copy_kind(k):
    return {"copy_h2d": "h2d", "copy_d2h": "d2h", "copy_d2d": "d2d"}.get(_COPY_KIND.get(k), "other")


def short_name(n):
    """Readable kernel identity: the functor inside Kokkos::Impl::Parallel{For,Reduce,Scan}<...>,
    the user function an AMReX lambda lives in, else the name without template arguments and parameters."""
    n = n or ""
    m = re.search(r"Parallel(?:For|Reduce|Scan)<\s*(?:void\s+)?([\w:]+(?:<[\w:]+)?)", n)
    if m and m.group(1) != "void":
        return m.group(1)[-70:]
    if "launch_global" in n or "amrex::" in n:
        for f in re.findall(r"((?:[A-Za-z_]\w*::)*~?[A-Za-z_]\w*)\(", n):
            if not f.startswith(("amrex::", "std::", "Kokkos::")) and f not in ("void", "launch_global", "ParallelFor"):
                return ("amrex:" + f)[-70:]
    n = re.sub(r"^void\s+", "", n)
    depth, out = 0, []
    for ch in n:
        if ch == "<":
            depth += 1
            continue
        if ch == ">":
            depth -= 1
            continue
        if depth == 0:
            out.append(ch)
    return re.sub(r"\(.*", "", "".join(out))[-70:]


# ---------------------------------------------------------------------------- run selection
def latest_runs(level, apps=()):
    """The newest profiled raw run (status=ok, with a trace) of every (app, case) under build/timing/level<L>."""
    best = {}
    for meta in glob.glob(os.path.join(REPO, "build", "timing", f"level{level}", "*", "*", "*", "run_meta.txt")):
        d = os.path.dirname(meta)
        app, case, rid = d.split(os.sep)[-3:]
        if apps and app not in apps:
            continue
        trace = os.path.join(d, "prof", "trace.sqlite")
        if not os.path.isfile(trace) or os.path.getsize(trace) == 0:
            continue
        with open(meta) as f:
            status = next((l.split("=", 1)[1].strip() for l in f if l.startswith("status=")), "")
        if status != "ok":
            continue
        if rid > best.get((app, case), ("", ""))[0]:
            best[(app, case)] = (rid, d)
    return [best[k][1] for k in sorted(best)]


# ---------------------------------------------------------------------------- measurement files
_STAMP = re.compile(r"(20\d{6})(T\d{6}Z)?([a-z]?)(?![a-z\d])")
_REPEAT = re.compile(r"\.r\d+\.[A-Za-z]+$")


def file_order(path):
    """Sort key of a measurement file: the LAST date stamp in its path (YYYYMMDD[THHMMSSZ][letter], so a run
    directory `<utc>/counters.json` and a file `copy_alloc-20261110b.json` both order by their own stamp, the
    letter after the plain date), then the modification time. A path without a stamp takes its modification
    time's UTC date. Never the plain string: `peaks-20261103.r2.json` sorts after `peaks-20261103.json` as text."""
    st = os.stat(path)
    hits = _STAMP.findall(path)
    if hits:
        day, hms, letter = hits[-1]
    else:
        import time
        day, hms, letter = time.strftime("%Y%m%d", time.gmtime(st.st_mtime)), "", ""
    return (day, hms or "T000000Z", letter, st.st_mtime)


def valid_json(path):
    """None when the file holds one JSON document, else the reason."""
    try:
        with open(path) as f:
            json.load(f)
    except (OSError, ValueError) as exc:
        return f"not one JSON document ({type(exc).__name__})"
    return None


def valid_jsonl(path):
    """None when every line is a JSON object and there is at least one, else the reason."""
    n = 0
    try:
        with open(path) as f:
            for i, line in enumerate(f, 1):
                if not line.strip():
                    continue
                if not isinstance(json.loads(line), dict):
                    return f"line {i} is not a JSON object"
                n += 1
    except (OSError, ValueError) as exc:
        return f"unreadable ({type(exc).__name__}: {exc})"
    return None if n else "no records"


def newest_file(pattern, valid=None, log=sys.stderr):
    """The newest file matching the glob `pattern` that holds a valid measurement, or None.

    Order: file_order (date stamp, then mtime). Skipped, each with a message on `log`: repetition files
    (`<name>.r<N>.<ext>`: the separate repetitions of one measurement; the file without `.r<N>` is the
    canonical one), empty files (the leftover of a failed run) and files `valid(path)` rejects (it returns the
    reason, None when the file is fine; default: valid_json / valid_jsonl by extension). An invalid newer
    file therefore never hides an older valid one."""
    if valid is None:
        valid = valid_jsonl if pattern.endswith(".jsonl") else valid_json if pattern.endswith(".json") else None
    for path in sorted(glob.glob(pattern), key=file_order, reverse=True):
        name = os.path.relpath(path, REPO)
        if _REPEAT.search(os.path.basename(path)):
            continue
        if os.path.getsize(path) == 0:
            print(f"skipping {name}: empty file (a failed or interrupted run)", file=log)
            continue
        why = valid(path) if valid else None
        if why:
            print(f"skipping {name}: {why}", file=log)
            continue
        return path
    return None


def parser(doc):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="raw run directories (build/timing/level<L>/<app>/<case>/<run id>)")
    p.add_argument("--latest", type=int, metavar="LEVEL",
                   help="the newest profiled run of every app/case of that level (narrow with --app)")
    p.add_argument("--app", action="append", default=[], help="with --latest: only this application (repeatable)")
    p.add_argument("--cap-s", type=float, default=CAP_S,
                   help=f"interval unions over at most the last CAP_S seconds of each window (default {CAP_S:g})")
    return p


def resolve(args):
    runs = list(args.runs)
    if args.latest is not None:
        runs += latest_runs(args.latest, args.app)
    if not runs:
        raise SystemExit("no runs: give raw run directories or --latest LEVEL")
    return runs


def emit(fn, runs, *a):
    """One JSON line per run; a run that cannot be analysed prints its error and sets the exit code."""
    rc = 0
    for d in runs:
        try:
            print(json.dumps(fn(Run(d), *a)), flush=True)
        except (ValueError, sqlite3.Error, KeyError, OSError) as exc:
            print(json.dumps({"dir": d, "error": f"{type(exc).__name__}: {exc}"}), flush=True)
            rc = 1
    return rc
