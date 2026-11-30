#!/usr/bin/env python3
"""Generate the timing execution cases of the registered inputs from the inputs registry.

    gen_registry_cases.py            write cases/level1_registry.tsv, level2_registry.tsv and level3_registry.tsv
    gen_registry_cases.py --check    exit 1 if any of the files differs from what the registry gives (drift)

The inputs registry (`level<N>/<benchmark>/inputs.yaml`, read by tools/inputs/hpcperf_inputs.py)
is the only definition of a benchmark's inputs; these three files are execution artifacts derived
from it, never edited by hand. One row per registered input of a Level 1 benchmark, Level 2 or
Level 3 application. The case name IS the registry's input id, and every row
also carries the id in its own column, so a timing record can always be joined back to the
registry entry (the engine additionally stores the input's full workload identity, see
`hpcperf_inputs.py identity`, next to the raw runs).

Level 1 row: the registry's own executable (`binary` of a materialized compile-time input, else the
entry path), its arguments (repository-relative paths written as {REPO}/..., resolved when the case
is run), the executable's directory as the working directory, and the input's env. A benchmark with a
`versions:` block (several implementations of the same task, one executable per version) gets one row
per input AND version: case <input_id>@<version>, the executable from the entry path's {version}
placeholder, the version in its own column; input_id stays the registry's id (the workload is the same
for every version, the version is recorded next to it).
Level 2 row: the application's run.sh with the registry selector set to the input id -- run.sh
applies the input's knobs and arguments itself (tools/inputs/hpcperf_input_selector.sh) -- plus
the names of the knobs the selector sets, which cases.py refuses when they are set in the caller's
shell instead of through the case.
Level 3 row: the same as Level 2 (run.sh with the registry selector; HPCPERF_GPUS from the input's
`runtime_config.gpus`, one MPI rank per GPU); the application has no ROI markers -- its timed region is
its own timer (tools/timing/apptimers.py), and cases/level3_apps.tsv supplies the FOM pattern, the NVTX
range and the profile default of every application.
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tools", "inputs"))
sys.path.insert(0, HERE)

import cases as C            # noqa: E402
import hpcperf_inputs as hi  # noqa: E402

L1_FILE, L2_FILE, L3_FILE = "level1_registry.tsv", "level2_registry.tsv", "level3_registry.tsv"
L1_COLS = ("app", "case", "input_id", "materialized", "exe", "args", "cwd", "env", "timeout_s", "version")
L2_COLS = ("app", "case", "input_id", "materialized", "selector", "registry_knobs", "gpus", "timeout_s")
L1_MIN_TIMEOUT = 1800        # per run; the ctest default case's timeout when larger
L2_MIN_TIMEOUT = 1800
L3_COLS = L2_COLS + ("env",)       # env: variables the input needs beyond the selector (NAME=VALUE;...), from the registry
L3_MIN_TIMEOUT = 1800
# An input whose params.variant names a build variant runs only on that variant's profile; run.sh reads the variant from
# this variable and refuses any other profile (level3/lammps/run.sh: HPCPERF_LAMMPS_VARIANT). The case sets it from the registry.
L3_BUILD_VARIANT_VAR = {"lammps": "HPCPERF_LAMMPS_VARIANT"}

HEADER = """# tools/timing/cases/{name} -- GENERATED from the inputs registry by tools/timing/gen_registry_cases.py.
# Do not edit: change level{level}/<benchmark>/inputs.yaml and regenerate; `gen_registry_cases.py --check`
# (run by `cases.py check` and the tests) fails when this file and the registry disagree.
# {rows} {{REPO}} is the repository root. "-" = empty.
#{cols}
"""
ROWS_L23 = "One row per registered input; case == input_id."
ROWS_L1 = ("One row per registered input (and version: a benchmark with versions has one row per input and version,\n"
           "# case == <input_id>@<version>, version column); otherwise case == input_id.")


def repo_arg(a):
    a = str(a)
    return "{REPO}/" + a if a.startswith(hi.REPO_PATH_PREFIXES) else a


def cell(v):
    v = "" if v is None else str(v)
    if "\t" in v or "\n" in v:
        raise C.CaseError(f"value {v!r} contains a tab or newline")
    return v if v != "" else "-"


def quote_args(args):
    import shlex
    return " ".join(shlex.quote(repo_arg(a)) for a in args)


def registry_docs(level):
    base = os.path.join(REPO, f"level{level}")
    for d in sorted(os.listdir(base)):
        f = os.path.join(base, d, "inputs.yaml")
        if os.path.isfile(f):
            doc = hi.load(os.path.join(base, d))
            errs = hi.validate(doc)
            if errs:
                raise C.CaseError(f"level{level}/{d}/inputs.yaml is invalid: {errs[0]}")
            yield d, doc


def level1_rows():
    defaults = {}
    for r in C.read_table("level1.tsv", C.L1_CASE_COLS):
        defaults.setdefault(r["app"], r)
    rows = []
    for app, doc in registry_docs(1):
        if doc["entry"]["kind"] != "binary":
            raise C.CaseError(f"level1/{app}: Level 1 registry entries must be binaries")
        d_to = int(defaults[app]["timeout_s"] or 0) if app in defaults else 0
        for inp in doc["inputs"]:
            if inp.get("purpose", "performance") == "correctness-probe":
                continue   # checked, never timed
            env = ";".join(f"{k}={v}" for k, v in (inp.get("env") or {}).items())
            for ver in (hi.version_ids(doc) or [None]):
                exe = hi.entry_path(doc, inp, ver)
                rows.append({"app": app, "case": inp["id"] + (f"@{ver}" if ver else ""), "input_id": inp["id"],
                             "materialized": "1" if inp.get("materialized", True) is not False else "0",
                             "exe": "{REPO}/" + exe, "args": quote_args(inp.get("args") or []),
                             "cwd": "{REPO}/" + os.path.dirname(exe), "env": env,
                             "timeout_s": str(max(L1_MIN_TIMEOUT, d_to)), "version": ver or ""})
    return rows


def level2_rows():
    apps = {r["app"]: r for r in C.read_table("level2_apps.tsv", C.L2_APP_COLS)}
    rows = []
    for app, doc in registry_docs(2):
        if doc["entry"]["kind"] != "run.sh" or not doc.get("selector"):
            raise C.CaseError(f"level2/{app}: Level 2 registry entries must be run.sh with a selector")
        if app not in apps:
            raise C.CaseError(f"level2/{app} has a registry but no row in cases/level2_apps.tsv")
        a_to = int(apps[app]["timeout_s"] or 0)
        knobs = sorted({str(k) for i in doc["inputs"] for k in (i.get("env") or {})})
        for inp in doc["inputs"]:
            if inp.get("purpose", "performance") == "correctness-probe":
                continue   # checked, never timed
            gpus = (inp.get("runtime_config") or {}).get("gpus", 1)
            rows.append({"app": app, "case": inp["id"], "input_id": inp["id"],
                         "materialized": "1" if inp.get("materialized", True) is not False else "0",
                         "selector": doc["selector"], "registry_knobs": ",".join(knobs),
                         "gpus": str(gpus), "timeout_s": str(max(L2_MIN_TIMEOUT, a_to))})
    return rows


def level3_rows():
    """Level 3: run.sh with the registry selector = input id, HPCPERF_GPUS = the input's runtime_config.gpus
    (one MPI rank per GPU, as every Level 3 run.sh derives its rank count); the application's timer, FOM,
    NVTX range and profile default come from cases/level3_apps.tsv when the case is resolved."""
    apps = {r["app"]: r for r in C.read_table("level3_apps.tsv", C.L3_APP_COLS)}
    rows = []
    for app, doc in registry_docs(3):
        if doc["entry"]["kind"] != "run.sh" or not doc.get("selector"):
            raise C.CaseError(f"level3/{app}: Level 3 registry entries must be run.sh with a selector")
        if app not in apps:
            raise C.CaseError(f"level3/{app} has a registry but no row in cases/level3_apps.tsv")
        a_to = int(apps[app]["timeout_s"] or 0)
        knobs = sorted({str(k) for i in doc["inputs"] for k in (i.get("env") or {})})
        for inp in doc["inputs"]:
            if inp.get("purpose", "performance") == "correctness-probe":
                continue   # checked, never timed
            rc = inp.get("runtime_config") or {}
            gpus = rc.get("gpus", 1)
            if rc.get("ranks") not in (None, gpus):
                raise C.CaseError(f"level3/{app}/{inp['id']}: runtime_config.ranks {rc.get('ranks')} != gpus {gpus} "
                                  f"(every Level 3 run.sh runs one MPI rank per GPU)")
            env = []
            variant = (inp.get("params") or {}).get("variant")
            if variant and variant != "default":
                var = L3_BUILD_VARIANT_VAR.get(app)
                if not var:
                    raise C.CaseError(f"level3/{app}/{inp['id']}: params.variant={variant!r} but no build-variant variable is known "
                                      f"for {app} (gen_registry_cases.L3_BUILD_VARIANT_VAR)")
                env.append(f"{var}={variant}")
            rows.append({"app": app, "case": inp["id"], "input_id": inp["id"],
                         "materialized": "1" if inp.get("materialized", True) is not False else "0",
                         "selector": doc["selector"], "registry_knobs": ",".join(knobs),
                         "gpus": str(gpus), "timeout_s": str(max(L3_MIN_TIMEOUT, a_to)), "env": ";".join(env)})
    return rows


def render(name, level, cols, rows):
    out = HEADER.format(name=name, level=level, cols="\t".join(cols), rows=ROWS_L1 if level == 1 else ROWS_L23)
    for r in rows:
        out += "\t".join(cell(r[c]) for c in cols) + "\n"
    return out


def expected():
    return {L1_FILE: render(L1_FILE, 1, L1_COLS, level1_rows()),
            L2_FILE: render(L2_FILE, 2, L2_COLS, level2_rows()),
            L3_FILE: render(L3_FILE, 3, L3_COLS, level3_rows())}


def check():
    """Problems (empty when the three generated files match the registry)."""
    problems = []
    for name, text in expected().items():
        path = os.path.join(C.CASES, name)
        if not os.path.isfile(path):
            problems.append(f"cases/{name} is missing -- run tools/timing/gen_registry_cases.py")
        elif open(path).read() != text:
            problems.append(f"cases/{name} differs from the inputs registry -- run tools/timing/gen_registry_cases.py")
    return problems


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="report drift, write nothing")
    a = ap.parse_args(argv)
    try:
        if a.check:
            p = check()
            for m in p:
                print(f"gen_registry_cases: {m}", file=sys.stderr)
            if not p:
                print("gen_registry_cases: level1_registry.tsv, level2_registry.tsv and level3_registry.tsv match the registry")
            return 1 if p else 0
        for name, text in expected().items():
            with open(os.path.join(C.CASES, name), "w") as f:
                f.write(text)
            print(f"gen_registry_cases: wrote cases/{name} ({sum(1 for l in text.splitlines() if not l.startswith('#'))} rows)")
        return 0
    except (C.CaseError, hi.InputError) as exc:
        print(f"gen_registry_cases: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
