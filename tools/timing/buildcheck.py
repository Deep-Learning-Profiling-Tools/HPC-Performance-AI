#!/usr/bin/env python3
"""Is a Level 1 executable built from the current sources? -- and the build provenance of a record.

    buildcheck.py stale [--repo DIR] [--backend CUDA] <benchmark> <executable>
        one line on stdout: "fresh: ...", "stale: ..." or "missing: ..."
        exit 0 fresh, 1 stale (never measure it), 3 the executable does not exist
    buildcheck.py provenance [--repo DIR] --level N <app>
        build_flags_sha256=<sha256 of level1/hpcperf_level1_flags.cmake, Level 1; "-" otherwise>
        git_dirty_hash=<sha256 of the uncommitted changes of the app's paths, "clean" when none, "-" without git>

measure_level1.sh refuses a case whose executable is older than one of its build inputs (status
stale_binary): a record carries the commit and the marker lines of the CURRENT sources, so a binary built
before a source change would be filed under code it was not built from (the 2026-09-20 build/all binaries
predate the 2026-11-09 Level 1 ROI rule).

Build inputs of level1/<b> for one backend: every file under level1/<b>/ except what a build never reads --
the other backend's tree (hip/ for CUDA), reference/ (golden references), tests/, __pycache__/, hidden
files, the documentation and licence files (*.md, LICENSE*, COPYING*), inputs.yaml, inputs/ (the NPB class
headers: an input only of the class build that uses one) and the top-level Python harness (verify.py,
*_check.py, test_*.py: they run after the binary; the data generators under data/ do count) -- plus the
shared files every Level 1 build includes: tools/timing/roi/hpcperf_roi.h, tools/golden/hpcperf_golden.h and
level1/hpcperf_level1_flags.cmake. A file whose modification time is later than the executable's makes the
executable stale.

A materialized NPB class build (build/<b>/cuda-class<X>/<b>_cuda, tools/inputs/npb_materialize_class.sh) is
built from a COPY of the sources (build/<b>/cuda-class<X>/src) with cuda/npbparams.hpp replaced by
level1/<b>/inputs/npbparams.<X>.hpp. It is stale when, in addition to the rule above (the class header
counts as a build input), the copy differs from level1/<b> (a file missing, extra or different), a copied
file is newer than the executable, or the materialization manifest (materialize_manifest.json, written by
the materializer since 2026-11-24) disagrees with the copy or the class header. A class build without a
manifest (materialized before it existed) is judged by the direct comparison and says so.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent

SHARED = ("tools/timing/roi/hpcperf_roi.h", "tools/golden/hpcperf_golden.h", "level1/hpcperf_level1_flags.cmake")
FLAGS_FILE = "level1/hpcperf_level1_flags.cmake"
BACKEND_DIRS = {"CUDA": "cuda", "HIP": "hip"}
SKIP_TOP = re.compile(r"^(inputs\.yaml|LICENSE.*|COPYING.*|.*\.md|.*\.py)$")
SKIP_DIRS = {"reference", "tests", "test", "__pycache__", "inputs"}
CLASS_EXE = re.compile(r"^build/(?P<b>[^/]+)/cuda-class(?P<x>[A-Za-z0-9]+)/(?P=b)_cuda$")
MANIFEST = "materialize_manifest.json"
MANIFEST_SCHEMA = "hpcperf-npb-class-manifest-1"
# what npb_materialize_class.sh copies into <class dir>/src (cuda/npbparams.hpp then replaced by the class header)
COPIED = ("CMakeLists.txt", "common", "cuda")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _skip_hidden(rel):
    return any(x.startswith(".") or x == "__pycache__" for x in rel.parts)


def build_inputs(repo, bench, backend="CUDA", class_header=None):
    """The files whose change makes a Level 1 executable stale (see the module docstring)."""
    bdir = repo / "level1" / bench
    other = {v for k, v in BACKEND_DIRS.items() if k != backend.upper()}
    files = []
    for p in sorted(bdir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(bdir)
        if _skip_hidden(rel):
            continue
        if len(rel.parts) == 1:
            if SKIP_TOP.match(rel.parts[0]):
                continue
        elif rel.parts[0] in other or rel.parts[0] in SKIP_DIRS:
            continue
        files.append(p)
    if class_header is not None:
        files.append(class_header)
    files += [repo / s for s in SHARED if (repo / s).is_file()]
    return files


def expected_copy(repo, bench, header):
    """{copy-relative path: source path} of a class build's src/ tree, as npb_materialize_class.sh makes it."""
    bdir = repo / "level1" / bench
    out = {}
    for top in COPIED:
        p = bdir / top
        if p.is_file():
            out[top] = p
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                rel = f.relative_to(bdir)
                if f.is_file() and not _skip_hidden(rel):
                    out[str(rel)] = f
    out["cuda/npbparams.hpp"] = header
    return out


def copy_problems(repo, bench, klass, cdir, exe_mtime):
    """Why a class build's copy is not the current sources (empty list: it is), and a note on the manifest."""
    header = repo / "level1" / bench / "inputs" / f"npbparams.{klass}.hpp"
    if not header.is_file():
        return [f"class header level1/{bench}/inputs/npbparams.{klass}.hpp does not exist"], None
    src = cdir / "src"
    want = expected_copy(repo, bench, header)
    probs = []
    have = set()
    for top in ("common", "cuda"):
        d = src / top
        if d.is_dir():
            have |= {str(f.relative_to(src)) for f in d.rglob("*") if f.is_file() and not _skip_hidden(f.relative_to(src))}
    if (src / "CMakeLists.txt").is_file():
        have.add("CMakeLists.txt")
    for rel in sorted(set(want) - have):
        probs.append(f"copy src/{rel} missing")
    for rel in sorted(have - set(want)):
        probs.append(f"copy src/{rel} has no source in level1/{bench}")
    cur = {}
    for rel in sorted(set(want) & have):
        cur[rel] = sha256(src / rel)
        if cur[rel] != sha256(want[rel]):
            probs.append(f"copy src/{rel} differs from {os.path.relpath(want[rel], repo)}")
        if (src / rel).stat().st_mtime_ns > exe_mtime:
            probs.append(f"copy src/{rel} is newer than the executable")
    mpath = cdir / MANIFEST
    if not mpath.is_file():
        return probs, "no materialization manifest (materialized before the manifest existed): judged by the direct comparison"
    try:
        man = json.loads(mpath.read_text())
    except (OSError, ValueError) as exc:
        return probs + [f"{MANIFEST} unreadable ({exc})"], None
    if man.get("schema") != MANIFEST_SCHEMA or man.get("benchmark") != bench or str(man.get("class")) != klass:
        return probs + [f"{MANIFEST} is not the manifest of {bench} class {klass}"], None
    if (man.get("header") or {}).get("sha256") != sha256(header):
        probs.append(f"{MANIFEST}: the class header changed since the materialization")
    mfiles = {f.get("copy"): f.get("sha256") for f in man.get("files") or []}
    want_copy = {f"src/{rel}" for rel in want}
    for c in sorted(set(mfiles) ^ want_copy):
        probs.append(f"{MANIFEST} and the expected copy disagree on {c}")
    for rel, h in sorted(cur.items()):
        if f"src/{rel}" in mfiles and mfiles[f"src/{rel}"] != h:
            probs.append(f"copy src/{rel} differs from {MANIFEST}")
    return probs, f"manifest {MANIFEST} matches" if not probs else None


def stale_check(repo, bench, exe, backend="CUDA"):
    """{"verdict": fresh|stale|missing, "newer": [...], "copy": [...], "checked": n, "note": str|None}"""
    repo = Path(repo).resolve()
    exe = Path(exe)
    res = {"verdict": "fresh", "newer": [], "copy": [], "checked": 0, "note": None, "class": None}
    if not (repo / "level1" / bench).is_dir():
        res.update(verdict="stale", copy=[f"level1/{bench} does not exist"])
        return res
    if not exe.is_file():
        res["verdict"] = "missing"
        return res
    em = exe.stat().st_mtime_ns
    try:
        rel = str(exe.resolve().relative_to(repo))
    except ValueError:
        rel = ""
    m = CLASS_EXE.match(rel)
    header = None
    if m and m.group("b") == bench:
        res["class"] = m.group("x")
        header = repo / "level1" / bench / "inputs" / f"npbparams.{m.group('x')}.hpp"
        res["copy"], res["note"] = copy_problems(repo, bench, m.group("x"), exe.resolve().parent, em)
    files = build_inputs(repo, bench, backend, header if (header and header.is_file()) else None)
    res["checked"] = len(files)
    res["newer"] = [os.path.relpath(p, repo) for p in files if p.stat().st_mtime_ns > em]
    if res["newer"] or res["copy"]:
        res["verdict"] = "stale"
    return res


def describe(res, exe):
    if res["verdict"] == "missing":
        return f"missing: {exe} does not exist"
    if res["verdict"] == "stale":
        parts = []
        if res["newer"]:
            n = len(res["newer"])
            parts.append(f"{n} build input{'s' if n > 1 else ''} newer than the executable: {', '.join(res['newer'][:5])}"
                         + (" ..." if n > 5 else ""))
        if res["copy"]:
            parts.append(f"class {res['class']} copy: {'; '.join(res['copy'][:5])}" if res["class"] else "; ".join(res["copy"][:5]))
        return "stale: " + "; ".join(parts) + " -- rebuild first"
    extra = f"; class {res['class']} copy identical to level1 sources ({res['note']})" if res["class"] else ""
    return f"fresh: none of {res['checked']} build inputs is newer than the executable{extra}"


# ----------------------------------------------------------------- provenance

def dirty_paths(level, app):
    """The paths whose uncommitted changes the record's git_dirty_hash fingerprints."""
    if int(level) == 1:
        return [f"level1/{app}", "tools/timing/roi", "tools/golden/hpcperf_golden.h", FLAGS_FILE]
    return [f"level{level}/{app}", "tools/timing/roi"]


def git_dirty_hash(repo, paths):
    """sha256 over `git diff HEAD --binary -- paths` plus every untracked, not ignored file under them (name and
    content hash); "clean" when there is no such change, "-" when git cannot tell."""
    try:
        diff = subprocess.run(["git", "-C", str(repo), "diff", "HEAD", "--binary", "--", *paths],
                              capture_output=True, check=True).stdout
        untracked = subprocess.run(["git", "-C", str(repo), "ls-files", "--others", "--exclude-standard", "-z", "--", *paths],
                                   capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return "-"
    names = sorted(n for n in untracked.decode(errors="replace").split("\0") if n)
    if not diff and not names:
        return "clean"
    h = hashlib.sha256(diff)
    for n in names:
        p = Path(repo) / n
        h.update(b"\0untracked\0" + n.encode() + b"\0" + (sha256(p).encode() if p.is_file() else b"-"))
    return h.hexdigest()


def provenance(repo, level, app):
    repo = Path(repo)
    flags = repo / FLAGS_FILE
    return {"build_flags_sha256": sha256(flags) if (int(level) == 1 and flags.is_file()) else "-",
            "git_dirty_hash": git_dirty_hash(repo, dirty_paths(level, app))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stale")
    s.add_argument("--repo", default=str(REPO))
    s.add_argument("--backend", default="CUDA")
    s.add_argument("--json", action="store_true")
    s.add_argument("benchmark")
    s.add_argument("executable")
    p = sub.add_parser("provenance")
    p.add_argument("--repo", default=str(REPO))
    p.add_argument("--level", required=True, choices=("1", "2", "3"))
    p.add_argument("app")
    a = ap.parse_args(argv)
    if a.cmd == "stale":
        res = stale_check(a.repo, a.benchmark, a.executable, a.backend)
        print(json.dumps(res) if a.json else describe(res, a.executable))
        return {"fresh": 0, "stale": 1, "missing": 3}[res["verdict"]]
    for k, v in provenance(a.repo, a.level, a.app).items():
        print(f"{k}={v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
