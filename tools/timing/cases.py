#!/usr/bin/env python3
"""Resolve the measurement case tables into the normalized rows the shell engine runs.

    cases.py resolve --level 1 --build-root <tree> [SELECT ...]   # CUDA only; --build-root never with --registry
    cases.py resolve --level 2 [SELECT ...]
    cases.py resolve --level 1|2|3 --registry [SELECT ...] # the registered inputs (inputs.yaml)
    cases.py resolve --level 3 [SELECT ...]
    cases.py check                    # validate every table; CPU only, used by the tests
    cases.py allowed-env <app>        # the input variables a Level 2 case may set
    cases.py allowed-env --level 3 <app>

SELECT is `all` (default), `<app>`, or `<app>/<case>`.

A case is identified by (level, app, case); a measurement adds the platform. Tables live
in tools/timing/cases/, tab-separated, "-" for an empty field:

  level1.tsv        generated from ctest by gen_cases.py (one row per ctest test)
  level1_extra.tsv  extra Level 1 inputs ctest does not know: app case args env timeout_s notes
  level1_apps.tsv   per-benchmark facts: suite backends roi_excludes verify_vs_roi extra_env notes
  level2_apps.tsv   per-application facts, including the application's own FOM pattern
  level2_cases.tsv  Level 2 cases: app case gpus env args timeout_s fom_regex notes
  level1_registry.tsv, level2_registry.tsv, level3_registry.tsv
                    GENERATED from the inputs registry (level<N>/<app>/inputs.yaml) by
                    gen_registry_cases.py: one case per registered input, case == input_id.
                    Resolved only with --registry; `check` fails when they drift from the
                    registry. The registry, not these files, defines the inputs.
  level3_apps.tsv   per-application facts for Level 3 (no markers: the region is the
                    application's own timer, defined in apptimers.py)
  level3_cases.tsv  Level 3 cases: the level2_cases.tsv columns plus `acceptance` (validate.sh
                    or "-": whether anything checks that input numerically)

Sweeps: in level2_cases.tsv one variable may take several values, `NAME=a|b|c`; the
case name must contain `{}`, which becomes each value (`n{}` -> n128, n192, n256).

Inputs are explicit or refused. Every variable a case sets must be one the
application's run.sh actually reads (or its `extra_env`), and a variable the
application reads that is set in YOUR shell but not declared by the case is an error:
the engine starts every run from `env -i`, so it would be dropped silently and the
default case measured under the wrong name.
"""

import argparse
import glob
import itertools
import os
import re
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
CASES = os.path.join(HERE, "cases")

NAME_OK = re.compile(r"^[A-Za-z0-9._-]+$")
VAR_REF = re.compile(r"\$\{?(HPCPERF_[A-Z0-9_]+)")
DENY = re.compile(r"TOKEN|SECRET|PASSWD|PASSWORD|CREDENTIAL|PRIVATE_KEY|API_KEY|SESSION")
# set by the engine or by the launcher interface -- never an input of a case
RESERVED = {"HPCPERF_ROI_LOG", "HPCPERF_SKIP_VERIFY", "HPCPERF_GPUS", "HPCPERF_NP", "HPCPERF_DRY_RUN",
            # the CPU-reference switch and the golden-output capture (tools/golden): a measurement never runs
            # a CPU reference nor captures outputs
            "HPCPERF_CPU_REFERENCE", "HPCPERF_GOLDEN_DUMP", "HPCPERF_GOLDEN_MODE",
            # Level 1: the engine skips the bulk output after the ROI in every run (hpcperf_roi.h)
            "HPCPERF_SKIP_OUTPUT",
            # a non-registered random input (fir / color_histogram)
            "HPCPERF_RANDOM_SEED",
            # set by the registry selector helper inside run.sh (tools/inputs/hpcperf_input_selector.sh)
            "HPCPERF_INPUT_ARGS", "HPCPERF_INPUT_ID",
            "HPCPERF_L3_RUN_SUBDIR"}
PLATFORM = {"HPCPERF_SITE_PROFILE", "HPCPERF_LAUNCHER", "HPCPERF_LAUNCHER_BIN", "HPCPERF_NODES",
            "HPCPERF_GPUS_PER_NODE", "HPCPERF_GPU_BACKEND", "HPCPERF_RUN_TMPDIR", "HPCPERF_CPUS_PER_RANK"}
CASE_SETTABLE_PLATFORM = {"HPCPERF_CPUS_PER_RANK"}
# read for every Level 3 application by level3/tools/l3_common.sh, not by the run.sh text
L3_COMMON_INPUTS = {"HPCPERF_SCALE_MODE"}

ROW_FIELDS = ("level", "app", "case", "backend", "gpus", "cwd", "timeout_s", "env", "argv",
              "fom_name", "fom_unit", "fom_better", "fom_source", "fom_regex",
              "roi_excludes", "verify_vs_roi", "notes", "input_id", "nvtx_roi", "profile", "version")
# input_id: the registry input a --registry case measures ("" for the hand-written cases); the
# engine stores that input's workload identity next to the raw runs and refuses the case when the
# identity cannot be established. nvtx_roi / profile: Level 3 (see level3_rows).
# version: Level 1 benchmarks with a `versions:` block in inputs.yaml (several implementations of the same task, one
# executable per version): the version a case measures ("" otherwise). Such a case is named <case>@<version>
# (registry: <input_id>@<version>); two versions are two cases, never one measurement.
CASE_OK = re.compile(r"^[A-Za-z0-9._-]+(@[a-z0-9_]+)?$")     # Level 1 case names: NAME_OK plus an optional @<version>
VERSIONS_KEY = re.compile(r"^versions\s*:", re.M)


class CaseError(Exception):
    pass


# ----------------------------------------------------------------- tables

def read_table(name, columns):
    path = os.path.join(CASES, name)
    if not os.path.isfile(path):
        return []
    rows = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            cells = line.split("\t")
            if len(cells) != len(columns):
                raise CaseError(f"{name}:{lineno}: {len(cells)} fields, expected {len(columns)} ({', '.join(columns)})")
            if any(c == "" for c in cells):
                raise CaseError(f"{name}:{lineno}: empty field -- write '-' (tabs collapse in bash `read`)")
            row = {k: ("" if v == "-" else v) for k, v in zip(columns, cells)}
            row["_where"] = f"{name}:{lineno}"
            rows.append(row)
    return rows


L1_CASE_COLS = ("app", "case", "exe", "args", "cwd", "timeout_s", "wrapper", "pass_regex")
L1_EXTRA_COLS = ("app", "case", "args", "env", "timeout_s", "notes")
L1_APP_COLS = ("app", "suite", "backends", "roi_excludes", "verify_vs_roi", "extra_env", "notes")
L2_APP_COLS = ("app", "backends", "timeout_s", "fom_name", "fom_unit", "fom_better", "fom_source",
               "fom_regex", "extra_env", "roi_excludes", "app_timer_regex", "app_timer_unit", "notes")
APP_TIMER_UNITS = {"s": 1.0, "ms": 1e-3, "us": 1e-6}
L2_CASE_COLS = ("app", "case", "gpus", "env", "args", "timeout_s", "fom_regex", "notes")
L2_BIND_COLS = ("app", "launcher", "host_threads", "cpus_per_rank", "omp_pin", "basis")
OMP_PIN_ENV = ("OMP_PLACES=cores", "OMP_PROC_BIND=close")


def binding_table():
    """cases/level2_binding.tsv: the CPU-binding policy of every Level 2 application, checked."""
    rows = {r["app"]: r for r in read_table("level2_binding.tsv", L2_BIND_COLS)}
    for r in rows.values():
        if r["launcher"] not in ("mpirun", "direct"):
            raise CaseError(f"{r['_where']}: launcher must be mpirun|direct")
        if r["omp_pin"] not in ("yes", "no"):
            raise CaseError(f"{r['_where']}: omp_pin must be yes|no")
        if r["launcher"] == "direct":
            if r["host_threads"] or r["cpus_per_rank"] or r["omp_pin"] == "yes":
                raise CaseError(f"{r['_where']}: a direct-exec application has no binding (host_threads / cpus_per_rank '-', omp_pin no)")
            continue
        if not (r["host_threads"].isdigit() and r["cpus_per_rank"].isdigit()) or int(r["host_threads"]) < 1:
            raise CaseError(f"{r['_where']}: host_threads and cpus_per_rank must be positive integers")
        if int(r["cpus_per_rank"]) != int(r["host_threads"]):
            raise CaseError(f"{r['_where']}: cpus_per_rank must equal host_threads (one core per host thread, no idle bound cores)")
        if r["omp_pin"] == "yes" and int(r["host_threads"]) < 2:
            raise CaseError(f"{r['_where']}: omp_pin yes needs more than one host thread")
    return rows


def binding_policy(app):
    """The explicit CPU-binding policy of one Level 2 application."""
    rows = binding_table()
    if app not in rows:
        raise CaseError(f"level2/{app} has no row in cases/level2_binding.tsv (its CPU-binding policy)")
    return rows[app]


def binding_env(app):
    """NAME=VALUE pairs that put the explicit policy into effect through the launcher's interface
    (HPCPERF_CPUS_PER_RANK -> mpirun --map-by ppr:N:node:PE=<cpus_per_rank> --bind-to core) and, for an
    application with several host threads, pin its OpenMP threads one per core inside that set.
    Empty for a direct-exec application (nothing to bind through)."""
    r = binding_policy(app)
    if r["launcher"] == "direct":
        return []
    out = [f"HPCPERF_CPUS_PER_RANK={r['cpus_per_rank']}"]
    if r["omp_pin"] == "yes":
        out += [f"OMP_NUM_THREADS={r['host_threads']}", *OMP_PIN_ENV]
    return out


def binding_meta(app, policy):
    """run_meta.txt lines (bind_*) that record the policy applied to a run."""
    if policy == "runtime":
        r = binding_policy(app)
        return [f"bind_policy=runtime", f"bind_launcher={r['launcher']}"]
    r = binding_policy(app)
    return ["bind_policy=explicit", f"bind_launcher={r['launcher']}", f"bind_host_threads={r['host_threads'] or '-'}",
            f"bind_cpus_per_rank={r['cpus_per_rank'] or '-'}", f"bind_omp_pin={r['omp_pin']}",
            "bind_env=" + ";".join(binding_env(app))]
L1_REG_COLS = ("app", "case", "input_id", "materialized", "exe", "args", "cwd", "env", "timeout_s", "version")


def _inputs_module():
    """tools/inputs/hpcperf_inputs.py (needs PyYAML) -- read only for benchmarks that declare versions."""
    sys.path.insert(0, os.path.join(HERE, "..", "inputs"))      # this checkout's tool, whatever repository is read
    try:
        import hpcperf_inputs
    except (ImportError, SystemExit) as exc:
        raise CaseError(f"reading a versions block needs tools/inputs/hpcperf_inputs.py and PyYAML ({exc}); source hpcperf_env.sh")
    return hpcperf_inputs


_versions_cache = {}


def level1_versions(app, repo=None):
    """{version id: repository-relative executable} of a Level 1 benchmark whose inputs.yaml has a `versions:` block
    (the entry path's {version} placeholder resolved per version, in registry order); {} for a benchmark without one
    (no YAML parser needed then). An invalid registry is a CaseError."""
    repo = repo or REPO
    f = os.path.join(repo, "level1", app, "inputs.yaml")
    key = (os.path.abspath(f), os.path.getmtime(f) if os.path.isfile(f) else None)
    if key in _versions_cache:
        return _versions_cache[key]
    out = {}
    if os.path.isfile(f):
        with open(f) as fh:
            text = fh.read()
        if VERSIONS_KEY.search(text):
            hi = _inputs_module()
            try:
                doc = hi.load(hi.Path(os.path.dirname(f)))
            except hi.InputError as exc:
                raise CaseError(str(exc))
            errs = hi.validate(doc)
            if errs:
                raise CaseError(f"level1/{app}/inputs.yaml is invalid: {errs[0]}")
            out = {v: hi.entry_path(doc, None, v) for v in hi.version_ids(doc)}
    _versions_cache[key] = out
    return out
L2_REG_COLS = ("app", "case", "input_id", "materialized", "selector", "registry_knobs", "gpus", "timeout_s")


def registry_l2():
    """{app: (selector, {knob names})} from the generated Level 2 registry table: the selector
    variable run.sh reads indirectly (hpcperf_apply_input) and the knobs it sets from the registry."""
    out = {}
    for r in read_table("level2_registry.tsv", L2_REG_COLS):
        out[r["app"]] = (r["selector"], set(x for x in r["registry_knobs"].split(",") if x))
    return out
L3_APP_COLS = ("app", "backends", "timeout_s", "fom_name", "fom_unit", "fom_better", "fom_source",
               "fom_regex", "extra_env", "nvtx_roi", "profile", "notes")
L3_CASE_COLS = ("app", "case", "gpus", "env", "args", "timeout_s", "fom_regex", "acceptance", "notes")

L3_REG_COLS = L2_REG_COLS + ("env",)      # env: what the input needs beyond the selector (a build-variant variable), from the registry


def registry_l3():
    """{app: (selector, {knob names})} from the generated Level 3 registry table (cases/level3_registry.tsv):
    the same shape as registry_l2; every Level 3 run.sh applies its registered input through
    hpcperf_apply_input (or its own equivalent, LAMMPS / SPARTA) when the selector is set."""
    out = {}
    for r in read_table("level3_registry.tsv", L3_REG_COLS):
        out[r["app"]] = (r["selector"], set(x for x in r["registry_knobs"].split(",") if x))
    return out


def parse_env(text, where):
    """'A=1;B=x' -> [(A, '1'), (B, 'x')], names validated."""
    out = []
    if not text:
        return out
    for part in text.split(";"):
        if "=" not in part:
            raise CaseError(f"{where}: env entry {part!r} is not NAME=VALUE")
        k, v = part.split("=", 1)
        if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", k):
            raise CaseError(f"{where}: bad variable name {k!r}")
        if DENY.search(k):
            raise CaseError(f"{where}: {k} matches the credential deny rule and can never be passed")
        if k in RESERVED:
            raise CaseError(f"{where}: {k} is set by the engine; use the gpus column / protocol, not env")
        out.append((k, v))
    names = [k for k, _ in out]
    if len(names) != len(set(names)):
        raise CaseError(f"{where}: a variable is set twice")
    return out


def run_sh_vars(app, level=2):
    path = os.path.join(REPO, f"level{level}", app, "run.sh")
    if not os.path.isfile(path):
        raise CaseError(f"level{level}/{app}/run.sh does not exist")
    with open(path) as f:
        return set(VAR_REF.findall(f.read()))


def input_vars(app, registry=None, level=2):
    """Variables that change what a Level 2/3 application computes: read by its run.sh (directly,
    or -- for the Level 2 registry selector -- through tools/inputs/hpcperf_input_selector.sh, which
    the text scan cannot see; Level 3: or by the common helpers for every application), not part of
    the launcher / platform interface."""
    if level == 3:
        common = L3_COMMON_INPUTS
        reg = registry_l3() if registry is None else registry
    else:
        common = set()
        reg = registry_l2() if registry is None else registry
    sel = {reg[app][0]} if app in reg and reg[app][0] else set()
    return {v for v in run_sh_vars(app, level) | common | sel if v not in RESERVED and v not in PLATFORM
            and not v.startswith("HPCPERF_BIND_")}


def registry_knobs(app, registry=None, level=2):
    """Knobs the registry selector sets inside run.sh; a case never sets them directly."""
    reg = (registry_l3() if level == 3 else registry_l2()) if registry is None else registry
    return reg.get(app, ("", set()))[1]


def allowed_env(app, extra, registry=None, level=2):
    return input_vars(app, registry, level) | CASE_SETTABLE_PLATFORM | set(x for x in extra.split(",") if x)


def expand_sweep(case, env, where):
    """At most one variable may carry 'a|b|c'; returns [(case_name, env), ...]."""
    swept = [(k, v.split("|")) for k, v in env if "|" in v]
    if len(swept) > 1:
        raise CaseError(f"{where}: only one variable may sweep, got {[k for k, _ in swept]}")
    if not swept:
        if "{}" in case:
            raise CaseError(f"{where}: case name {case!r} has {{}} but no variable sweeps")
        return [(case, env)]
    if "{}" not in case:
        raise CaseError(f"{where}: {swept[0][0]} sweeps; the case name needs {{}} for the value")
    name, values = swept[0]
    out = []
    for val in values:
        if not NAME_OK.match(val):
            raise CaseError(f"{where}: sweep value {val!r} is not usable in a case name")
        out.append((case.replace("{}", val), [(k, val if k == name else v) for k, v in env]))
    return out


def env_text(env):
    for k, v in env:
        if any(c in v for c in ";\t\n"):
            raise CaseError(f"{k}: value may not contain ';', tab or newline")
    return ";".join(f"{k}={v}" for k, v in env)


# ----------------------------------------------------------------- level 1

def level1_backend(backend):
    """Level 1 measures CUDA executables only: every registered and ctest-derived case names a *_cuda binary,
    and no HIP executable is registered (HIP is UNTESTED: no ROCm). Filtering the rows by the hip column of
    level1_apps.tsv would still run the CUDA binary under a record that says HIP -- refused instead."""
    if backend.upper() != "CUDA":
        raise CaseError(f"--backend {backend}: Level 1 measures CUDA executables only -- no HIP executable is "
                        f"registered (cases/level1.tsv and level1_registry.tsv name *_cuda binaries; HIP is UNTESTED)")
    return "CUDA"


def level1_rows(build_root, backend):
    """Level 1 cases of the case tables (level1.tsv from ctest, level1_extra.tsv). A benchmark with versions has one
    case per version: level1.tsv names them <case>@<version> (gen_cases.py, from the executable each ctest test runs),
    each running that version's executable; an extra input becomes one case per version, <extra case>@<version>, on
    the version's default command. A case that names no version of a versioned benchmark, a version of an unversioned
    one, an unknown version, another version's executable, or a version without a case is refused."""
    level1_backend(backend)
    apps = {r["app"]: r for r in read_table("level1_apps.tsv", L1_APP_COLS)}
    base = read_table("level1.tsv", L1_CASE_COLS)
    extra = read_table("level1_extra.tsv", L1_EXTRA_COLS)
    if not base:
        raise CaseError("cases/level1.tsv is empty or missing -- run gen_cases.py")

    def sub(s):
        s = s.replace("{REPO}", REPO)
        return s.replace("{BUILD}", os.path.abspath(build_root)) if build_root else s

    defaults = {}
    rows = []
    for r in base:
        app = apps.get(r["app"])
        if app is None:
            raise CaseError(f"{r['_where']}: {r['app']} has no row in cases/level1_apps.tsv")
        vers = level1_versions(r["app"])
        _name, at, ver = r["case"].partition("@")
        if vers and not at:
            raise CaseError(f"{r['_where']}: level1/{r['app']} has versions ({', '.join(vers)}): its case must name one "
                            f"(<case>@<version>) -- regenerate cases/level1.tsv (gen_cases.py)")
        if at and not vers:
            raise CaseError(f"{r['_where']}: case {r['case']!r} names a version, but level1/{r['app']} has no versions block")
        if at and ver not in vers:
            raise CaseError(f"{r['_where']}: unknown version {ver!r} of {r['app']} (versions: {', '.join(vers)})")
        if at and os.path.basename(r["exe"]) != os.path.basename(vers[ver]):
            raise CaseError(f"{r['_where']}: case {r['case']} runs {os.path.basename(r['exe'])}, not the executable of version "
                            f"{ver} ({os.path.basename(vers[ver])})")
        defaults.setdefault((r["app"], ver), r)
        rows.append((r, app, r["args"], [], r["timeout_s"], "", ver))
    for app_name in sorted({r["app"] for r in base}):
        missing = [v for v in level1_versions(app_name) if (app_name, v) not in defaults]
        if missing:
            raise CaseError(f"cases/level1.tsv: version(s) {', '.join(missing)} of {app_name} have no case (they would not be "
                            f"measured) -- regenerate cases/level1.tsv (gen_cases.py)")
    for r in extra:
        app = apps.get(r["app"])
        vers = level1_versions(r["app"]) if app is not None else {}
        if app is None or not any(k[0] == r["app"] for k in defaults):
            raise CaseError(f"{r['_where']}: {r['app']} is not a Level 1 benchmark with a default case")
        if "@" in r["case"]:
            raise CaseError(f"{r['_where']}: an extra case names no version ({r['case']!r}); a benchmark with versions gets "
                            f"one case per version, <case>@<version>")
        env = parse_env(r["env"], r["_where"])
        bad = [k for k, _ in env if k not in set(x for x in app["extra_env"].split(",") if x)]
        if bad:
            raise CaseError(f"{r['_where']}: {bad} not in the benchmark's extra_env (Level 1 binaries read none by default)")
        for ver in (list(vers) or [""]):
            d = defaults[(r["app"], ver)]
            rows.append((dict(d, case=r["case"] + (f"@{ver}" if ver else ""), _where=r["_where"]), app, r["args"], env,
                         r["timeout_s"] or d["timeout_s"], r["notes"], ver))

    out, seen = [], set()
    for r, app, args, env, timeout, notes, ver in rows:
        key = (r["app"], r["case"])
        if not CASE_OK.match(r["case"]):
            raise CaseError(f"{r['_where']}: case name {r['case']!r} must match [A-Za-z0-9._-]+ (+ @<version>)")
        if key in seen:
            raise CaseError(f"{r['_where']}: duplicate case {r['app']}/{r['case']}")
        seen.add(key)
        if backend.lower() not in app["backends"].split(","):
            continue
        argv = [sub(r["exe"])] + [sub(a) for a in shlex.split(args)]
        out.append({
            "level": "1", "app": r["app"], "case": r["case"], "backend": backend.upper(), "gpus": "",
            "cwd": sub(r["cwd"]), "timeout_s": timeout or "600", "env": env_text(env),
            "argv": " ".join(shlex.quote(a) for a in argv),
            "fom_name": "", "fom_unit": "", "fom_better": "", "fom_source": "", "fom_regex": "",
            "roi_excludes": app["roi_excludes"], "verify_vs_roi": app["verify_vs_roi"],
            "notes": "; ".join(x for x in (app["notes"], notes) if x), "input_id": "", "nvtx_roi": "", "profile": "yes",
            "version": ver,
        })
    return out, apps


def level1_registry_rows(backend):
    """Level 1 cases of the registered inputs: the registry's own executable (a materialized
    compile-time input's binary, e.g. another NPB class, is never replaced by the default one),
    arguments and env; repository-relative paths resolved here, recorded relative in the identity.
    A benchmark with versions has one case per input and version, <input_id>@<version>, running that
    version's executable (the registry's {version} placeholder, resolved by gen_registry_cases.py)."""
    level1_backend(backend)
    apps = {r["app"]: r for r in read_table("level1_apps.tsv", L1_APP_COLS)}
    out, seen = [], set()
    for r in read_table("level1_registry.tsv", L1_REG_COLS):
        app = apps.get(r["app"])
        if app is None:
            raise CaseError(f"{r['_where']}: {r['app']} has no row in cases/level1_apps.tsv")
        want = f"{r['input_id']}@{r['version']}" if r["version"] else r["input_id"]
        if r["case"] != want or not NAME_OK.match(r["input_id"]) or not CASE_OK.match(r["case"]):
            raise CaseError(f"{r['_where']}: case must equal the input id (<input_id>@<version> with a version) and match "
                            f"[A-Za-z0-9._-]+")
        if (r["app"], r["case"]) in seen:
            raise CaseError(f"{r['_where']}: duplicate registry case {r['app']}/{r['case']}")
        seen.add((r["app"], r["case"]))
        env = parse_env(r["env"], r["_where"])
        if backend.lower() not in app["backends"].split(","):
            continue
        sub = lambda x: x.replace("{REPO}", REPO)
        argv = [sub(r["exe"])] + [sub(a) for a in shlex.split(r["args"])]
        out.append({
            "level": "1", "app": r["app"], "case": r["case"], "backend": backend.upper(), "gpus": "",
            "cwd": sub(r["cwd"]), "timeout_s": r["timeout_s"] or "1800", "env": env_text(env),
            "argv": " ".join(shlex.quote(a) for a in argv),
            "fom_name": "", "fom_unit": "", "fom_better": "", "fom_source": "", "fom_regex": "",
            "roi_excludes": app["roi_excludes"], "verify_vs_roi": app["verify_vs_roi"],
            "notes": "; ".join(x for x in (app["notes"], "registry input" + ("" if r["materialized"] == "1" else ", NOT materialized")) if x),
            "input_id": r["input_id"], "nvtx_roi": "", "profile": "yes", "version": r["version"],
        })
    return out, apps


# ----------------------------------------------------------------- level 1 sources vs the table (check only)
# Static checks of the Level 1 ROI rule (tools/timing/roi/README.md) against the sources: what
# level1_apps.tsv says about excludes must match the EXCLUDE markers, and the device context must be
# created (cudaFree(0) / hipFree(0)) before the ROI opens. Comments, strings, preprocessor lines and the
# alternative branches of preprocessor conditionals are blanked first, so a marker named in a comment
# never counts.

L1_VERIFY_VS_ROI = ("outside", "excluded", "inside", "none")
L1_SRC_EXT = (".c", ".cc", ".cpp", ".cu", ".hip", ".h", ".hpp", ".cuh")
ROI_BEGIN_RX = re.compile(r"\bHPCPERF_ROI_BEGIN(_SYNC)?\s*\(")
ROI_EXCLUDE_RX = re.compile(r"\bHPCPERF_ROI_EXCLUDE_BEGIN(_SYNC)?\s*\(")
CTX_CALL_RX = re.compile(r"\b(cuda|hip)Free\s*\(\s*(0|NULL|nullptr)\s*\)")
_NOT_FUNC = {"if", "for", "while", "switch", "catch", "return", "sizeof", "do", "else"}


def _first_branch(text):
    """Every preprocessor conditional reduced to its first branch (#else / #elif branches blanked, positions
    kept): alternative branches that each open a brace would unbalance the function scan. `#if 0` keeps its
    #else branch instead."""
    out, skip = [], []
    for ln in text.split("\n"):
        m = re.match(r"\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)", ln)
        if m:
            d = m.group(1)
            if d in ("if", "ifdef", "ifndef"):
                skip.append(d == "if" and m.group(2).strip() == "0")
            elif d == "else" and skip:
                skip[-1] = not skip[-1]
            elif d == "elif" and skip:
                skip[-1] = True
            elif d == "endif" and skip:
                skip.pop()
            out.append(ln)
            continue
        out.append(" " * len(ln) if any(skip) else ln)
    return "\n".join(out)


def strip_code(text):
    """C/C++ source with comments, string / char literals, preprocessor lines and the alternative branches of
    preprocessor conditionals blanked (same length, newlines kept)."""
    text = _first_branch(text)
    out = list(text)
    i, n = 0, len(text)

    def blank(a, b):
        for k in range(a, min(b, n)):
            if out[k] != "\n":
                out[k] = " "
    line_start = True
    while i < n:
        c = text[i]
        if line_start and c in " \t":
            i += 1
            continue
        if line_start and c == "#":
            j = i
            while j < n and not (text[j] == "\n" and text[j - 1] != "\\"):
                j += 1
            blank(i, j)
            i = j
            continue
        line_start = c == "\n"
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            blank(i, j)
            i = j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            blank(i, j)
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            blank(i + 1, j)
            i = j + 1
        else:
            i += 1
    return "".join(out)


def _func_name(header):
    """The name of the function whose definition header (the text before its '{') this is, or None."""
    h = re.sub(r"(\s|const|noexcept|override|final|->\s*[\w:<>,\s*&]+)*$", "", header)
    if not h.endswith(")"):
        return None
    depth, k = 0, len(h) - 1
    while k >= 0:
        depth += {")": 1, "(": -1}.get(h[k], 0)
        if depth == 0:
            break
        k -= 1
    m = re.search(r"((?:\w+::)*~?\w+)\s*(<[^<>]*>)?\s*$", h[:k])
    if not m or m.group(1).split("::")[-1] in _NOT_FUNC:
        return None
    return m.group(1)


def c_functions(code):
    """Function bodies of stripped source at file scope (namespaces, classes and extern blocks are looked
    into; everything inside a body belongs to it): [(qualified name, start, end)]."""
    out, stack, last = [], [], 0
    for i, c in enumerate(code):
        if c == "{":
            if any(kind == "func" for kind, _, _ in stack):
                stack.append(("block", None, i))
            else:
                name = _func_name(code[last:i])
                stack.append(("func", name, i) if name else ("scope", None, i))
            last = i + 1
        elif c == "}":
            if stack:
                kind, name, start = stack.pop()
                if kind == "func":
                    out.append((name, start, i))
            last = i + 1
        elif c == ";":
            last = i + 1
    return out


def _call_rx(name):
    """A plain (non-member) call of the function `name`, qualified or not, with template arguments."""
    short = name.split("::")[-1]
    return re.compile(r"(?<![\w.>~])(?:\w+::)*" + re.escape(short) + r"\s*(<[^;{}()]*>)?\s*\(")


def level1_backend_sources(bench_dir, backend_dir):
    """{path: text} of one backend of a Level 1 benchmark: its tree (cuda/ or hip/) plus common/."""
    out = {}
    for d in (os.path.join(bench_dir, backend_dir), os.path.join(bench_dir, "common")):
        for p in sorted(glob.glob(os.path.join(d, "**", "*"), recursive=True)):
            if p.endswith(L1_SRC_EXT) and os.path.isfile(p):
                with open(p, errors="replace") as f:
                    out[p] = f.read()
    return out


def context_problems(sources):
    """The device context is created before the ROI opens (Level 1 rule: cudaFree(0) / hipFree(0) right before
    HPCPERF_ROI_BEGIN_SYNC). sources: {path: text} of ONE backend. A function "creates the context" when it
    calls cudaFree(0) / hipFree(0) or -- transitively, by name -- a function that does. Then (1) the backend
    has such a call; (2) in a function that creates the context and opens the ROI, the first context call
    comes before the first BEGIN; (3) a BEGIN in a function that does not create the context is reached only
    through calls made after the context call of a function that creates it, never before it there. A static,
    by-name approximation of the call order (member calls `a.f()` / `p->f()` are not followed)."""
    code = {p: strip_code(t) for p, t in sources.items()}
    funcs = []
    for p, c in code.items():
        for name, s, e in c_functions(c):
            funcs.append({"path": p, "name": name, "short": name.split("::")[-1], "s": s, "e": e,
                          "direct": [m.start() for m in CTX_CALL_RX.finditer(c, s, e)],
                          "begin": [m.start() for m in ROI_BEGIN_RX.finditer(c, s, e)]})
    if not any(f["direct"] for f in funcs):
        return ["no cudaFree(0) / hipFree(0) call: the device context is not created before the ROI"]
    makers = {f["short"] for f in funcs if f["direct"]}
    for _ in range(6):                       # functions calling a context-creating function, transitively
        grown = {f["short"] for f in funcs
                 if any(_call_rx(m).search(code[f["path"]], f["s"] + 1, f["e"]) for m in makers if m != f["short"])}
        if grown <= makers:
            break
        makers |= grown
    for f in funcs:
        f["ctx"] = sorted(f["direct"] + [x.start() for m in makers if m != f["short"]
                                         for x in _call_rx(m).finditer(code[f["path"]], f["s"] + 1, f["e"])])
    probs = []
    for f in funcs:
        if not f["begin"]:
            continue
        where = f"{os.path.basename(f['path'])}: {f['name']}"
        if f["ctx"]:
            if f["begin"][0] < f["ctx"][0]:
                probs.append(f"{where}: HPCPERF_ROI_BEGIN before the device context is created (cudaFree(0) / hipFree(0))")
            continue
        call = _call_rx(f["name"])
        after = before = False
        for g in funcs:
            if g is f or not g["ctx"]:
                continue
            for m in call.finditer(code[g["path"]], g["s"] + 1, g["e"]):
                if m.start() > g["ctx"][0]:
                    after = True
                else:
                    before = True
        if before or not after:
            probs.append(f"{where}: its HPCPERF_ROI_BEGIN is not reached only through calls made after the device "
                         f"context is created (cudaFree(0) / hipFree(0))")
    return probs


def level1_source_problems(apps, repo=None):
    """Level 1 table vs sources: verify_vs_roi takes its allowed values (`excluded` needs roi_excludes);
    roi_excludes is non-empty exactly when the backend's sources carry EXCLUDE markers; the device context
    is created before the ROI in every backend listed (context_problems)."""
    repo = repo or REPO
    probs = []
    for a, app in sorted(apps.items()):
        where = app.get("_where", a)
        if app["verify_vs_roi"] not in L1_VERIFY_VS_ROI:
            probs.append(f"{where}: verify_vs_roi {app['verify_vs_roi']!r} is not one of {', '.join(L1_VERIFY_VS_ROI)}")
        if app["verify_vs_roi"] == "excluded" and not app["roi_excludes"]:
            probs.append(f"{where}: verify_vs_roi excluded needs roi_excludes to say what is carved out")
        bdir = os.path.join(repo, "level1", a)
        for be in [b for b in app["backends"].split(",") if b]:
            if not os.path.isdir(os.path.join(bdir, be)):
                probs.append(f"{where}: backend {be} listed, level1/{a}/{be}/ does not exist")
                continue
            src = level1_backend_sources(bdir, be)
            marked = sorted(os.path.relpath(p, bdir) for p, t in src.items() if ROI_EXCLUDE_RX.search(strip_code(t)))
            if marked and not app["roi_excludes"]:
                probs.append(f"{where}: roi_excludes is '-' but level1/{a} ({be}) has EXCLUDE markers in {', '.join(marked)}")
            if app["roi_excludes"] and not marked:
                probs.append(f"{where}: roi_excludes names an exclude but level1/{a} ({be}) has no EXCLUDE marker")
            probs += [f"level1/{a} ({be}): {p}" for p in context_problems(src)]
    return probs


def level2_registry_rows(backend):
    """Level 2 cases of the registered inputs: run.sh with the registry selector = input id."""
    apps = {r["app"]: r for r in read_table("level2_apps.tsv", L2_APP_COLS)}
    reg = registry_l2()
    out, seen = [], set()
    for r in read_table("level2_registry.tsv", L2_REG_COLS):
        app = apps.get(r["app"])
        if app is None:
            raise CaseError(f"{r['_where']}: {r['app']} has no row in cases/level2_apps.tsv")
        if r["case"] != r["input_id"] or not NAME_OK.match(r["case"]):
            raise CaseError(f"{r['_where']}: case must equal the input id and match [A-Za-z0-9._-]+")
        if (r["app"], r["case"]) in seen:
            raise CaseError(f"{r['_where']}: duplicate registry case {r['app']}/{r['case']}")
        seen.add((r["app"], r["case"]))
        env = parse_env(f"{r['selector']}={r['input_id']}", r["_where"])
        allowed = allowed_env(r["app"], app["extra_env"], reg)
        if r["selector"] not in allowed:
            raise CaseError(f"{r['_where']}: selector {r['selector']} is not an input variable of {r['app']}")
        gpus = r["gpus"] or "1"
        if backend.lower() not in app["backends"].split(","):
            continue
        argv = ["bash", f"level2/{r['app']}/run.sh", backend.upper()]
        out.append({
            "level": "2", "app": r["app"], "case": r["case"], "backend": backend.upper(), "gpus": gpus,
            "cwd": REPO, "timeout_s": r["timeout_s"] or app["timeout_s"] or "1800",
            "env": env_text(env), "argv": " ".join(shlex.quote(a) for a in argv),
            "fom_name": app["fom_name"], "fom_unit": app["fom_unit"], "fom_better": app["fom_better"],
            "fom_source": app["fom_source"], "fom_regex": app["fom_regex"],
            "roi_excludes": app["roi_excludes"], "verify_vs_roi": "outside",
            "notes": "; ".join(x for x in (app["notes"], "registry input" + ("" if r["materialized"] == "1" else ", NOT materialized")) if x),
            "input_id": r["input_id"], "nvtx_roi": "", "profile": "yes",
        })
    return out, apps


# ----------------------------------------------------------------- level 2

def check_app_timer(app):
    """The application's own timer for the region its ROI marks: one capture group, a known unit."""
    rx, unit = app["app_timer_regex"], app["app_timer_unit"]
    if not rx and not unit:
        return
    if not rx or unit not in APP_TIMER_UNITS:
        raise CaseError(f"{app['_where']}: app_timer_regex and app_timer_unit ({'|'.join(APP_TIMER_UNITS)}) "
                        f"go together")
    try:
        groups = re.compile(rx, re.M).groups
    except re.error as exc:
        raise CaseError(f"{app['_where']}: app_timer_regex does not compile: {exc}")
    if groups != 1:
        raise CaseError(f"{app['_where']}: app_timer_regex needs exactly one capture group")


def app_timers():
    """{app: (regex, seconds per unit)} for the Level 2 applications that print a timer for their ROI."""
    out = {}
    for r in read_table("level2_apps.tsv", L2_APP_COLS):
        check_app_timer(r)
        if r["app_timer_regex"]:
            out[r["app"]] = (r["app_timer_regex"], APP_TIMER_UNITS[r["app_timer_unit"]])
    return out


def level2_rows(backend):
    apps = {r["app"]: r for r in read_table("level2_apps.tsv", L2_APP_COLS)}
    for app in apps.values():
        check_app_timer(app)
    cases = read_table("level2_cases.tsv", L2_CASE_COLS)
    out, seen = [], set()
    for r in cases:
        app = apps.get(r["app"])
        if app is None:
            raise CaseError(f"{r['_where']}: {r['app']} has no row in cases/level2_apps.tsv")
        env = parse_env(r["env"], r["_where"])
        allowed = allowed_env(r["app"], app["extra_env"])
        sel = registry_l2().get(r["app"], ("", set()))[0]
        if sel and any(k == sel for k, _ in env):
            raise CaseError(f"{r['_where']}: {sel} selects a registered input -- measure it with --registry "
                            f"(cases/level2_registry.tsv), not as a hand-written case")
        bad = sorted(k for k, _ in env if k not in allowed)
        if bad:
            raise CaseError(f"{r['_where']}: {bad} are not read by level2/{r['app']}/run.sh "
                            f"(allowed: {', '.join(sorted(allowed)) or 'none'})")
        gpus = r["gpus"] or "1"
        if not gpus.isdigit() or int(gpus) < 1:
            raise CaseError(f"{r['_where']}: gpus must be a positive integer")
        for case, cenv in expand_sweep(r["case"], env, r["_where"]):
            if not NAME_OK.match(case):
                raise CaseError(f"{r['_where']}: case name {case!r} must match [A-Za-z0-9._-]+")
            if (r["app"], case) in seen:
                raise CaseError(f"{r['_where']}: duplicate case {r['app']}/{case}")
            seen.add((r["app"], case))
            if backend.lower() not in app["backends"].split(","):
                continue
            argv = ["bash", f"level2/{r['app']}/run.sh", backend.upper()] + shlex.split(r["args"])
            out.append({
                "level": "2", "app": r["app"], "case": case, "backend": backend.upper(), "gpus": gpus,
                "cwd": REPO, "timeout_s": r["timeout_s"] or app["timeout_s"] or "900",
                "env": env_text(cenv), "argv": " ".join(shlex.quote(a) for a in argv),
                "fom_name": app["fom_name"], "fom_unit": app["fom_unit"], "fom_better": app["fom_better"],
                "fom_source": app["fom_source"], "fom_regex": r["fom_regex"] or app["fom_regex"],
                "roi_excludes": app["roi_excludes"], "verify_vs_roi": "outside",
                "notes": "; ".join(x for x in (app["notes"], r["notes"]) if x), "input_id": "", "nvtx_roi": "", "profile": "yes",
            })
    return out, apps


# ----------------------------------------------------------------- level 3

def level3_apps_in_suite():
    """level3/<app> directories with a run.sh, except those benchmark.yaml marks
    `suite_status: retired` (GEOS: kept for provenance, never built or measured)."""
    out = []
    for d in sorted(os.listdir(os.path.join(REPO, "level3"))):
        if not os.path.isfile(os.path.join(REPO, "level3", d, "run.sh")):
            continue
        y = os.path.join(REPO, "level3", d, "benchmark.yaml")
        if os.path.isfile(y) and re.search(r"^suite_status:\s*retired\b", open(y).read(), re.M):
            continue
        out.append(d)
    return out


def level3_rows(backend):
    """Level 3: full applications without markers. The timed region of every application is
    its own timer (apptimers.py); the table only says how to run it and what it prints."""
    import apptimers
    apps = {r["app"]: r for r in read_table("level3_apps.tsv", L3_APP_COLS)}
    for a, app in apps.items():
        if a not in apptimers.TIMERS:
            raise CaseError(f"{app['_where']}: {a} has no timer definition in tools/timing/apptimers.py")
        if not (app["profile"] == "yes" or re.fullmatch(r"no \(.{10,}\)", app["profile"])):
            raise CaseError(f"{app['_where']}: profile must be 'yes' or 'no (<the reason>)'")
    cases = read_table("level3_cases.tsv", L3_CASE_COLS)
    out, seen = [], set()
    for r in cases:
        app = apps.get(r["app"])
        if app is None:
            raise CaseError(f"{r['_where']}: {r['app']} has no row in cases/level3_apps.tsv")
        env = parse_env(r["env"], r["_where"])
        allowed = allowed_env(r["app"], app["extra_env"], level=3)
        sel = registry_l3().get(r["app"], ("", set()))[0]
        if sel and any(k == sel for k, _ in env):
            raise CaseError(f"{r['_where']}: {sel} selects a registered input -- measure it with --registry "
                            f"(cases/level3_registry.tsv), not as a hand-written case")
        bad = sorted(k for k, _ in env if k not in allowed)
        if bad:
            raise CaseError(f"{r['_where']}: {bad} are not read by level3/{r['app']}/run.sh "
                            f"(allowed: {', '.join(sorted(allowed)) or 'none'})")
        gpus = r["gpus"] or "1"
        if not gpus.isdigit() or int(gpus) < 1:
            raise CaseError(f"{r['_where']}: gpus must be a positive integer")
        if r["acceptance"] not in ("", "validate.sh"):
            raise CaseError(f"{r['_where']}: acceptance must be validate.sh or -")
        for case, cenv in expand_sweep(r["case"], env, r["_where"]):
            if not NAME_OK.match(case):
                raise CaseError(f"{r['_where']}: case name {case!r} must match [A-Za-z0-9._-]+")
            if (r["app"], case) in seen:
                raise CaseError(f"{r['_where']}: duplicate case {r['app']}/{case}")
            seen.add((r["app"], case))
            if backend.lower() not in app["backends"].split(","):
                continue
            argv = ["bash", f"level3/{r['app']}/run.sh", backend.upper()] + shlex.split(r["args"])
            out.append({
                "level": "3", "app": r["app"], "case": case, "backend": backend.upper(), "gpus": gpus,
                "cwd": REPO, "timeout_s": r["timeout_s"] or app["timeout_s"] or "1800",
                "env": env_text(cenv), "argv": " ".join(shlex.quote(a) for a in argv),
                "fom_name": app["fom_name"], "fom_unit": app["fom_unit"], "fom_better": app["fom_better"],
                "fom_source": app["fom_source"], "fom_regex": r["fom_regex"] or app["fom_regex"],
                "roi_excludes": "", "verify_vs_roi": "outside" if r["acceptance"] else "none",
                "notes": "; ".join(x for x in (app["notes"], r["notes"]) if x), "input_id": "", "nvtx_roi": app["nvtx_roi"],
                "profile": app["profile"],
            })
    return out, apps


def level3_registry_rows(backend):
    """Level 3 cases of the registered inputs: run.sh with the registry selector = input id and
    HPCPERF_GPUS = the input's runtime_config.gpus; the region is the application's own timer
    (apptimers.py), the FOM / NVTX range / profile default come from cases/level3_apps.tsv."""
    import apptimers
    apps = {r["app"]: r for r in read_table("level3_apps.tsv", L3_APP_COLS)}
    reg = registry_l3()
    out, seen = [], set()
    for r in read_table("level3_registry.tsv", L3_REG_COLS):
        app = apps.get(r["app"])
        if app is None:
            raise CaseError(f"{r['_where']}: {r['app']} has no row in cases/level3_apps.tsv")
        if r["app"] not in apptimers.TIMERS:
            raise CaseError(f"{r['_where']}: {r['app']} has no timer definition in tools/timing/apptimers.py")
        if r["case"] != r["input_id"] or not NAME_OK.match(r["case"]):
            raise CaseError(f"{r['_where']}: case must equal the input id and match [A-Za-z0-9._-]+")
        if (r["app"], r["case"]) in seen:
            raise CaseError(f"{r['_where']}: duplicate registry case {r['app']}/{r['case']}")
        seen.add((r["app"], r["case"]))
        env = parse_env(f"{r['selector']}={r['input_id']}" + (";" + r["env"] if r.get("env") else ""), r["_where"])
        allowed = allowed_env(r["app"], app["extra_env"], reg, level=3)
        if r["selector"] not in allowed:
            raise CaseError(f"{r['_where']}: selector {r['selector']} is not an input variable of {r['app']}")
        for k, _v in env:
            if k not in allowed:
                raise CaseError(f"{r['_where']}: {k} is not a variable {r['app']}'s run.sh reads")
        gpus = r["gpus"] or "1"
        if not gpus.isdigit() or int(gpus) < 1:
            raise CaseError(f"{r['_where']}: gpus must be a positive integer")
        if backend.lower() not in app["backends"].split(","):
            continue
        argv = ["bash", f"level3/{r['app']}/run.sh", backend.upper()]
        out.append({
            "level": "3", "app": r["app"], "case": r["case"], "backend": backend.upper(), "gpus": gpus,
            "cwd": REPO, "timeout_s": r["timeout_s"] or app["timeout_s"] or "1800",
            "env": env_text(env), "argv": " ".join(shlex.quote(a) for a in argv),
            "fom_name": app["fom_name"], "fom_unit": app["fom_unit"], "fom_better": app["fom_better"],
            "fom_source": app["fom_source"], "fom_regex": app["fom_regex"],
            "roi_excludes": "", "verify_vs_roi": "outside",
            "notes": "; ".join(x for x in (app["notes"], "registry input" + ("" if r["materialized"] == "1" else ", NOT materialized")) if x),
            "input_id": r["input_id"], "nvtx_roi": app["nvtx_roi"], "profile": app["profile"],
        })
    return out, apps


# ----------------------------------------------------------------- selection

def select(rows, specs):
    """`all`, `<app>`, `<app>/<case>`; for a benchmark with versions `<app>/<case>` without the @<version> selects
    every version of that case (`<app>/<case>@<version>` one)."""
    if not specs or specs == ["all"]:
        return rows
    out, hit = [], set()
    for r in rows:
        for s in specs:
            if s == r["app"] or s == f"{r['app']}/{r['case']}" or \
                    (r.get("version") and s == f"{r['app']}/{r['case'].rsplit('@', 1)[0]}"):
                out.append(r)
                hit.add(s)
                break
    missing = [s for s in specs if s not in hit and s != "all"]
    if missing:
        raise CaseError(f"no case matches: {', '.join(missing)}")
    return out


def refuse_undeclared(rows, environ):
    """A variable an application reads, set in the caller's shell but not declared by the
    case, would be dropped by `env -i` -- the run would silently measure another input."""
    problems = []
    reg2, reg3 = registry_l2(), registry_l3()
    for r in rows:
        if r["level"] not in ("2", "3"):
            continue
        level = int(r["level"])
        reg = reg3 if level == 3 else reg2
        declared = {kv.split("=", 1)[0] for kv in r["env"].split(";") if kv}
        watched = input_vars(r["app"], reg, level) | registry_knobs(r["app"], reg, level)
        stray = sorted(v for v in watched if v in environ and v not in declared)
        # the registry selector set in the shell to ANOTHER input than the case's: the case would win
        # silently and the caller would believe the other input was measured (declared case variables
        # otherwise keep the case's value, as before)
        sel = reg.get(r["app"], ("", set()))[0]
        dvals = dict(kv.split("=", 1) for kv in r["env"].split(";") if kv)
        if sel and sel in dvals and sel in environ and environ[sel] != dvals[sel]:
            stray.append(f"{sel} (shell {environ[sel]!r}, case {dvals[sel]!r})")
        if stray:
            problems.append(f"{r['app']}/{r['case']}: {', '.join(stray)}")
    if problems:
        raise CaseError("set in your shell but not declared by the case (the run would ignore them):\n  "
                        + "\n  ".join(problems)
                        + "\nput them in tools/timing/cases/level<L>_cases.tsv as a case, or unset them")


def render(rows):
    lines = []
    for r in rows:
        cells = []
        for k in ROW_FIELDS:
            v = str(r.get(k, "") if k == "version" else r[k])      # version: Level 1 only
            if "\t" in v or "\n" in v:
                raise CaseError(f"{r['app']}/{r['case']}: field {k} contains a tab or newline")
            cells.append(v if v != "" else "-")
        lines.append("\t".join(cells))
    return "\n".join(lines) + ("\n" if lines else "")


# ----------------------------------------------------------------- check

def check_all(build_root=None):
    msgs = []
    l1, l1apps = level1_rows(build_root, "CUDA")
    msgs.append(f"level1: {len(l1)} CUDA cases, {len(l1apps)} benchmarks described")
    dirs = sorted(d for d in os.listdir(os.path.join(REPO, "level1"))
                  if os.path.isfile(os.path.join(REPO, "level1", d, "CMakeLists.txt")))
    for d in dirs:
        if d not in l1apps:
            raise CaseError(f"level1/{d} has no row in cases/level1_apps.tsv")
    for a in l1apps:
        if a not in dirs:
            raise CaseError(f"cases/level1_apps.tsv lists {a}, which is not a level1 benchmark")
    l2, l2apps = level2_rows("CUDA")
    msgs.append(f"level2: {len(l2)} CUDA cases, {len(l2apps)} applications described")
    apps_with_run = sorted(d for d in os.listdir(os.path.join(REPO, "level2"))
                           if os.path.isfile(os.path.join(REPO, "level2", d, "run.sh")))
    covered = {r["app"] for r in l2}
    for a in apps_with_run:
        if a not in l2apps:
            raise CaseError(f"level2/{a}/run.sh has no row in cases/level2_apps.tsv")
        if a not in covered:
            raise CaseError(f"level2/{a} has no case in cases/level2_cases.tsv")
    for a, app in l2apps.items():
        if app["fom_name"]:
            if app["fom_better"] not in ("higher", "lower"):
                raise CaseError(f"{app['_where']}: fom_better must be higher|lower")
            if app["fom_source"] != "stdout":
                raise CaseError(f"{app['_where']}: fom_source {app['fom_source']!r} is not implemented")
            if re.compile(app["fom_regex"], re.M).groups != 1:
                raise CaseError(f"{app['_where']}: fom_regex needs exactly one capture group")
        elif any(app[k] for k in ("fom_unit", "fom_better", "fom_source", "fom_regex")):
            raise CaseError(f"{app['_where']}: no fom_name but other FOM columns are filled")
    for r in l2:
        if r["fom_regex"] and re.compile(r["fom_regex"], re.M).groups != 1:
            raise CaseError(f"{r['app']}/{r['case']}: fom_regex needs exactly one capture group")
    bind = binding_table()
    for a in l2apps:
        if a not in bind:
            raise CaseError(f"level2/{a} has no row in cases/level2_binding.tsv (its CPU-binding policy)")
    for a in bind:
        if a not in l2apps:
            raise CaseError(f"cases/level2_binding.tsv lists {a}, which is not a level2 application")
    msgs.append(f"level2 binding policy: {sum(1 for r in bind.values() if r['launcher'] == 'mpirun')} mpirun-launched applications "
                f"bound through HPCPERF_CPUS_PER_RANK, {sum(1 for r in bind.values() if r['launcher'] == 'direct')} direct-exec unbound")
    r1, _ = level1_registry_rows("CUDA")
    r2, _ = level2_registry_rows("CUDA")
    r3, _ = level3_registry_rows("CUDA")
    nv = sum(1 for r in r1 if r["version"])
    msgs.append(f"registry: {len(r1)} Level 1 ({nv} of them input x version), {len(r2)} Level 2 and {len(r3)} Level 3 "
                f"registered inputs (cases/level<N>_registry.tsv)")
    try:
        import gen_registry_cases
    except ImportError as exc:
        raise CaseError(f"cannot check the registry tables against inputs.yaml ({exc}); source hpcperf_env.sh")
    drift = gen_registry_cases.check()
    if drift:
        raise CaseError("; ".join(drift))
    msgs.append("registry: generated tables match the inputs registry (no drift)")
    l3, l3apps = level3_rows("CUDA")
    msgs.append(f"level3: {len(l3)} CUDA cases, {len(l3apps)} applications described")
    l3_dirs = level3_apps_in_suite()
    covered3 = {r["app"] for r in l3}
    for a in l3_dirs:
        if a not in l3apps:
            raise CaseError(f"level3/{a}/run.sh has no row in cases/level3_apps.tsv")
        if a not in covered3:
            raise CaseError(f"level3/{a} has no case in cases/level3_cases.tsv")
    for a, app in l3apps.items():
        if app["fom_name"]:
            if app["fom_better"] not in ("higher", "lower") or app["fom_source"] != "stdout":
                raise CaseError(f"{app['_where']}: fom_better must be higher|lower and fom_source stdout")
            if re.compile(app["fom_regex"], re.M).groups != 1:
                raise CaseError(f"{app['_where']}: fom_regex needs exactly one capture group")
        elif any(app[k] for k in ("fom_unit", "fom_better", "fom_source", "fom_regex")):
            raise CaseError(f"{app['_where']}: no fom_name but other FOM columns are filled")
    # last: the Level 1 sources against level1_apps.tsv (verify_vs_roi values, roi_excludes vs EXCLUDE markers,
    # the device context before the ROI) -- every problem listed at once
    probs = level1_source_problems(l1apps)
    if probs:
        raise CaseError("Level 1 sources vs cases/level1_apps.tsv:\n  " + "\n  ".join(probs))
    msgs.append(f"level1 sources: verify_vs_roi values, roi_excludes vs EXCLUDE markers and the device context "
                f"before the ROI consistent for {len(l1apps)} benchmarks")
    return msgs


def main(argv):
    # run as a script this module is __main__; gen_registry_cases / buildcheck import it as `cases` -- one module
    # object, so a CaseError raised through them is the one caught below (not a traceback)
    sys.modules.setdefault("cases", sys.modules[__name__])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("resolve")
    r.add_argument("--level", choices=("1", "2", "3"), required=True)
    r.add_argument("--build-root", default=None)
    r.add_argument("--backend", default="CUDA")
    r.add_argument("--no-env-check", action="store_true", help="skip the undeclared-variable refusal (tests)")
    r.add_argument("--registry", action="store_true", help="the registered inputs (cases/level<N>_registry.tsv)")
    r.add_argument("select", nargs="*")
    c = sub.add_parser("check")
    c.add_argument("--build-root", default=None)
    e = sub.add_parser("allowed-env")
    e.add_argument("--level", choices=("2", "3"), default="2")
    e.add_argument("app")
    b = sub.add_parser("binding-env", help="NAME=VALUE pairs of the explicit CPU-binding policy of a Level 2 application")
    b.add_argument("app")
    bm = sub.add_parser("binding-meta", help="run_meta.txt lines recording the binding policy applied")
    bm.add_argument("--policy", choices=("explicit", "runtime"), default="explicit")
    bm.add_argument("app")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "resolve":
            if a.registry and a.build_root:
                raise CaseError("--build-root is not used with --registry: registry cases name their own executables "
                                "(cases/level<N>_registry.tsv); drop it")
            if a.registry:
                rows, _ = {"1": level1_registry_rows, "2": level2_registry_rows, "3": level3_registry_rows}[a.level](a.backend)
            elif a.level == "1":
                if not a.build_root:
                    raise CaseError("--build-root is required for Level 1")
                rows, _ = level1_rows(a.build_root, a.backend)
            elif a.level == "2":
                rows, _ = level2_rows(a.backend)
            else:
                rows, _ = level3_rows(a.backend)
            rows = select(rows, a.select)
            if not a.no_env_check:
                refuse_undeclared(rows, os.environ)
            sys.stdout.write(render(rows))
        elif a.cmd == "check":
            for m in check_all(a.build_root):
                print(f"cases: {m}")
        elif a.cmd == "binding-env":
            sys.stdout.write("".join(f"{kv}\n" for kv in binding_env(a.app)))
        elif a.cmd == "binding-meta":
            sys.stdout.write("".join(f"{line}\n" for line in binding_meta(a.app, a.policy)))
        else:
            lvl = int(a.level)
            table, cols = ("level2_apps.tsv", L2_APP_COLS) if lvl == 2 else ("level3_apps.tsv", L3_APP_COLS)
            apps = {r["app"]: r for r in read_table(table, cols)}
            extra = apps.get(a.app, {}).get("extra_env", "")
            print("\n".join(sorted(allowed_env(a.app, extra, level=lvl))))
    except CaseError as exc:
        print(f"cases: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
