# Registered benchmark inputs (`inputs.yaml`, schema `hpcperf-inputs-1`)

A benchmark that offers more than its historical default problem carries an
`inputs.yaml` next to its `run.sh` (Level 2/3) or `CMakeLists.txt` (Level 1).
`tools/inputs/hpcperf_inputs.py` reads it; nothing else in the repository
interprets the file. The default command of every benchmark is unchanged: an
input is selected only through the benchmark's documented selector variable
(`HPCPERF_HIPBONE_INPUT`, `HPCPERF_QUICKSILVER_INPUT_ID`, `HPCPERF_LAMMPS_INPUT`, ...),
and `run.sh` refuses an input id together with the knobs or extra arguments it
would override (nothing is silently replaced).

Registered so far (branch `inputs/upstream-pilot`; every other benchmark has not
been wired into this registry yet -- that says nothing about how many inputs it
could have):

| Level | Benchmark | Selector | Inputs | Covers | batch |
|---|---|---|---|---|---|
| 1 | `background_subtraction` | none (the tool runs the binary) | 4 | implementation path, frame size, frame count | 1 |
| 2 | `hipbone` | `HPCPERF_HIPBONE_INPUT` | 5 | 3 of the 15 upstream polynomial-degree sweep points, README size, larger derived size | 1 |
| 2 | `quicksilver` | `HPCPERF_QUICKSILVER_INPUT_ID` | 4 | official CORAL-2 P1/P2 and CTS-2 decks + the derived default | 1 |
| 3 | `lammps` | `HPCPERF_LAMMPS_INPUT` | 5 | same case at 3 sizes (32k/2M/16M atoms) + two other bench cases (EAM, rhodopsin) | 1 |
| 2 | `tealeaf` | `HPCPERF_TEALEAF_INPUT` | 5 | upstream `Benchmarks/` decks: 1000^2 / 2000^2 / 4000^2 / 8000^2 cells at 10 steps, 4000^2 at 2 steps (each with its own `tea.problems` reference) | 2 |
| 3 | `sparta` | `HPCPERF_SPARTA_INPUT` | 6 | the three upstream bench decks (collide / free / sphere) at the sizes upstream ships reference logs for (10K, 100K, 1M, 10M particles) | 2 |
| 2 | `cloverleaf` | `HPCPERF_CLOVERLEAF_INPUT` | 5 | upstream `InputDecks/` at 960^2 / 1920^2 / 3840^2 cells for 87 steps (built-in references), the 3840^2 x 2955-step default and the 15360x7680 87-step deck | 3 |
| 2 | `laghos` | `HPCPERF_LAGHOS_INPUT` | 6 | upstream README verification rows (Taylor-Green 3D, Sedov 2D/3D, triple point 3D, Rayleigh-Taylor 2D) + the single-GPU FOM deck | 3 |
| 3 | `lammps` (+1) | `HPCPERF_LAMMPS_INPUT` with `HPCPERF_LAMMPS_VARIANT=reaxff` | 1 | CORAL-2 ReaxFF HNS crystal (examples/reaxff/HNS) on the separate `reaxff.cuda` build profile | 3 |

## What an entry records

```yaml
schema: hpcperf-inputs-1
benchmark: hipbone            # level: 1|2|3
selector: HPCPERF_HIPBONE_INPUT
default_input: coral2-nx24-p14           # the input the default command corresponds to
entry: {kind: run.sh, path: level2/hipbone/run.sh, backend_arg: CUDA}   # or {kind: binary, path: build/...}
versions:                      # optional (Level 1, binary entry): several implementations of the same task
  - {id: bs1, impl: cuda/impl/bs1.cu, outputs: [r.bs1], summary: one line}   # entry.path then carries {version}
timing:                        # how the benchmark's OWN timer is read
  scope: <where the timer starts/ends, what it includes and excludes>
  kind: total | per_iteration | per_step | roi   # roi: the Level 1 ROI log (no regex/unit/select)
  unit: s | ms | us | ns
  regex: '^hipBone: \d+, \d+, (?P<value>[0-9.eE+-]+), \d+,'
  select: only | first | last  # which matching line when a log has several
  section_start: '^Timer\s+Cumulative'   # optional: ignore lines before this one
  work: {key: repeat, offset: -2}        # per_iteration only: main_compute_s = value * (params[key] + offset)
  secondary:                   # optional sub-interval timers, reported NEXT TO main, never added or substituted
    - {name: cycleTracking, scope: <text>, kind: total, unit: us, section_start: ..., regex: ..., select: only}
baseline:                      # scientific quantities kept per input and the comparison rule
  method: <text>; reference: <text>
  quantities:
    - {name: r_norm_final, regex: '^CG: it 100, r norm (?P<value>[0-9.eE+-]+)', select: only, compare: {rule: abs_lt, value: 1.0e-8}}
    # rules: exact | rel (tol) | abs (tol) | abs_lt/ge/le (value) | present | absent | record (kept, tolerance TBD)
inputs:
  - id: sweep-nx16-p8          # stable id defined by workload content, never by a measured time
    case: upstream-sweep-2m-dofs
    variant: size | case | parameter | implementation-path | steps | build-config | default
    source:
      kind: upstream-file | upstream-parameterized | derived | custom
      upstream: {repo, version, path, sha256}     # for the two upstream kinds
      derivation: <how it differs from upstream>   # for derived/custom
    params: {...}              # the actual problem parameters (run.sh reads them with `param`)
    args: [...]                # binary entries / hipBone: the argument list (`args`)
    files: [...]               # repository files the input needs (checked at validate time)
    runtime_config: {gpus: 1, ranks: 1}
    build_config: null         # or the build configuration a compile-time input needs
    backends_validated: [cuda]
    baseline: {quantities: [...]}   # optional per-input override (another output format)
```

Source kinds: `upstream-file` = a file upstream ships, used verbatim (the sha256 is
recorded); `upstream-parameterized` = upstream's own generator / parameter set /
documented run line; `derived` = built from upstream parameters at a point upstream
does not publish (the `derivation` says what changed); `custom` = new data or workload
(last resort, needs a stated reason).

## Coverage status, compile-time inputs, timing support (round 5, all 84 benchmarks)

Every active benchmark directory (`level1/*`, `level2/*`, `level3/*` except the retired
GEOS) carries an `inputs.yaml`. Two optional top-level/per-input additions, all
backward compatible:

```yaml
coverage:                      # the benchmark's multiple-input status (validated)
  status: MULTI_INPUT | SINGLE_INPUT | BLOCKED
  reason: <why SINGLE/BLOCKED, or what the MULTI set is>
  blocker: <what is missing to add the remaining upstream inputs>   # required for BLOCKED
  upstream_inputs_not_added: [<upstream input/case that exists but is not registered>, ...]
timing: {kind: none, status: NEEDS_TIMING_SUPPORT, reason: <what the benchmark prints instead>}
inputs:
  - id: class-a
    input_form: runtime | file | compile-time   # default runtime
    build_config: {CLASS: A, ...}               # required for compile-time inputs; part of the workload identity
    materialized: false                          # compile-time only: registered, NOT runnable (build_command refuses it)
    binary: build/cg/cuda-classA/cg_cuda         # a materialized compile-time input's own binary
```

`coverage.status` is checked against the number of *runnable* (materialized)
performance inputs -- correctness probes (`purpose: correctness-probe`, below) never
count: `MULTI_INPUT` needs at least two, `SINGLE_INPUT` means exactly one,
`BLOCKED` at most one (upstream offers more, the `blocker` says what is missing).
A benchmark with two or more runnable inputs and further upstream inputs that were
not added is `MULTI_INPUT` with `upstream_inputs_not_added`.

An input may carry its own `timing:` block (same fields, validated the same way) when its output
differs from the benchmark's usual one: a sweep input that prints one timer block per configuration
(miniBUDE's all-PPWI default: its `best:` summary line is timed), or an upstream deck too short for the
benchmark's timed window (HACCabanaPM's 5-step demo indat: `kind: none`). `measure` records
`timing_override: true` for such inputs.

`timing.kind: none` (with `status: NEEDS_TIMING_SUPPORT` and a `reason`) records a
benchmark whose stdout carries no usable native timer; `parse-timing` fails with
`NEEDS_TIMING_SUPPORT: ...`, `measure` still records the runs (exit 0 when they
complete) with `timing_status: NEEDS_TIMING_SUPPORT` and no `main_compute_s`. Two Level 3
variants (2026-10-02): `status: NO_TIMED_REGION` (per input) states that the application's
timed region does not exist in this input (a CP2K regtest without the MD loop, DFT-FE's
ground-state LLZO case) -- `tools/timing` reports `app_timer_missing` for it; and
`timing.kind: app_timer` + `app_timer: {source: tools/timing/apptimers.py:<app>, region, relation}`
states that the headline timer is read by `tools/timing/apptimers.py` from the run directory
(CP2K's `.ener` file, DFT-FE's per-step lines), not from a stdout line -- `parse-timing` reports
`APP_TIMER`, `measure` records E2E only, `measure_level3.sh --registry` is the measurement. Any
`timing` block may carry `app_timer:` to document the headline region when it differs from the
stdout line the registry reads (nekRS, Nyx, QMCPACK, SPECFEM3D, WarpX); the
E2E wall is auxiliary only.

Compile-time inputs: the NPB ports (`cg ep ft mg`) are built for CLASS=B in the
default build directory; classes A and C are materialized by
`tools/inputs/npb_materialize_class.sh <bench> <class>` (the vendored sources with
`level1/<bench>/inputs/npbparams.<class>.hpp` -- the class-B header with upstream's
setparams table values for the class -- built into `build/<bench>/cuda-class<X>`).
Next to each class build the materializer writes `materialize_manifest.json` (schema
`hpcperf-npb-class-manifest-1`, since 2026-11-24): the sha256 of every copied file
(`src/CMakeLists.txt`, `src/common/**`, `src/cuda/**`, hidden files left out) with its `level1/<bench>`
source, and of the class header that replaced `cuda/npbparams.hpp`. `measure_level1.sh` refuses a class
binary as `stale_binary` when a build input is newer than it, when the copy differs from `level1/<bench>`
(a file missing, extra or changed -- even if the binary is newer) or when the manifest disagrees with the
copy or the class header (`tools/timing/buildcheck.py`); a class build materialized before the manifest
existed is judged by the direct comparison alone. Re-materialize a class after changing its sources.
miniWeather's grid / initial condition / simulated time are build variables:
`HPCPERF_MINIWEATHER_BUILD_TAG=<tag> level2/miniweather/build.sh CUDA` builds a
tagged directory and the registered input sets the same tag for run.sh.

Selecting a registered input in a `run.sh`: every Level 2/3 script applies
`HPCPERF_<APP>_INPUT=<id>` (`HPCPERF_SHAW_INPUT_ID`, `HPCPERF_SW4LITE_INPUT_ID`,
`HPCPERF_QUICKSILVER_INPUT_ID` where the plain name is an existing knob) through
`tools/inputs/hpcperf_input_selector.sh`: the input's `env` knobs are exported and
its `args` appended (`shell-env` prints them as `E<TAB>key<TAB>value` /
`A<TAB>arg` lines); a knob already set to another value is refused (exit 2, nothing
is overridden silently), an unknown id is refused (exit 2), and without the variable
the script behaves exactly as before. Arguments of a *binary* entry that name an
existing repository-relative path (`level1/...`, `build/...`) are passed as absolute
paths because `measure` runs every repetition in its own run directory; the registry
keeps the relative spelling (workload identity).

`tools/inputs/hpcperf_inputs_audit.py [--measurements DIR] [--blockers FILE]
[--md FILE] [--json FILE]` generates the coverage audit from the registries: one row
per benchmark (level, status, inputs, runnable, cases, size variants,
upstream/derived/custom, input forms, selector, native timing status, measured
inputs, correctness status, blocker) plus the SINGLE_INPUT / BLOCKED /
derived-custom / not-measured lists and the totals.

## Correctness-probe inputs (`purpose: correctness-probe`, 2026-10-27)

An input is a performance input unless it says `purpose: correctness-probe`. A correctness probe exists only to
detect wrong implementations the performance inputs cannot expose (e.g. upstream set-up data on which a constant fill
or a skipped kernel produces the right output). It runs through exactly the same kernels; only its set-up data differs
(selected by its `args`), and the performance inputs stay byte-identical. Rules (enforced by `validate` / the tools):

* `probe_basis` (required): which wrong implementations it detects and why the performance inputs cannot;
* never the `default_input`; never counted for `coverage` (MULTI_INPUT / SINGLE_INPUT count performance inputs only);
* `measure` refuses it (exit 1, nothing is run); tools/timing generates no case for it (`gen_registry_cases.py`,
  `registry_view.py` skip it), so it is never timed and never appears among the registered performance inputs;
* `check` runs it like any input, and tools/golden `make` freezes its reference like any input (one CPU validation).

## Versions (`versions:`, 2026-11-24)

A Level 1 benchmark may hold several implementations of the same task (a frozen driver `cuda/main.cu` -- input,
`cudaFree(0)`, ROI, `impl_run`, checks, capture -- and one implementation per file `cuda/impl/<version>.cu`). Each
version is built into its own executable `<b>_<version>_cuda`; a benchmark with one implementation keeps `<b>_cuda`
and has no block.

```yaml
entry:
  kind: binary
  path: build/binary_search/cuda/binary_search_{version}_cuda   # the literal {version} exactly when a versions block exists
versions:
  - id: bs1                  # [a-z0-9_]+, unique
    impl: cuda/impl/bs1.cu   # the implementation file, relative to level1/<b>/ (must exist)
    outputs: [r.bs1]         # optional, informational: the output names this version produces (not validated against references)
    summary: one line
```

`validate` refuses: an id outside `[a-z0-9_]+` or given twice, a missing / absolute / escaping `impl`, `outputs` that is
not a list of names, a missing or multi-line `summary`, any other key, an empty block, a non-binary entry, an entry path
(or an input's own `binary`) without the placeholder -- or with it twice -- when the block exists, and the placeholder
without a block. Write `entry` in block style, or quote the path inside a flow mapping (an unquoted `{` there is YAML syntax).

**The workload identity of an input does not include the version**: every version computes the same task on the same
input (`workload_identity`, `compare`, baselines are version-free); records carry the version next to it.

* `versions <bench_dir>` lists `id <TAB> executable <TAB> impl <TAB> summary` (nothing for an unversioned benchmark).
* `measure ... --version V` runs version V's executable (the placeholder resolved). For a benchmark with versions a
  missing `--version` is refused with the list of ids, an unknown one is refused, and `--version` for a benchmark without
  versions is refused -- all exit 2, before anything runs or is written. `measurement.json` and `baseline.json` record
  `version` (null without versions); the workload identity inside them does not.
* `identity <bench_dir> <id> --version V` (what tools/timing stores with each measurement) adds `version`,
  `executable` and `version_impl` (path and sha256 of the implementation file) next to the unchanged `workload`; the same
  refusals apply (exit 2).
* `check` has no version selection and is refused (exit 2) for a benchmark with versions: it would run no definite
  executable (correctness of the versions is not this tool's job). The benchmark's `check:` block still validates (its
  `{exe}` keeps the placeholder).
* tools/timing measures one case per input and version, `<input_id>@<version>` (`tools/timing/README.md`, "Registered
  inputs"); two versions are never pooled.

## Size tiers (`tiers:`, Level 1, 2026-11-24)

Every Level 1 benchmark registers three size tiers s, m, l of its task -- they replaced the earlier hand-picked
performance inputs on 2026-11-24 (owner decision: a regular set of small inputs for the performance-modelling data set;
more inputs can be registered next to them at any time). Correctness-probe inputs are kept and are never tiers.

**The tiers are a platform-independent definition**: the same inputs run on every platform, are never re-chosen or
rescaled for one, and `inputs.yaml` carries no platform measurement (those live in tools/timing's records). The byte
targets below were chosen around the B200's 126.5 MiB L2 (s well inside it, m about half of it, l just beyond it); on a
platform with another cache size the same inputs stay, and inputs anchored to that platform can be registered next to
them.

**The rule.**
* **Basis** (`tiers.basis`). `footprint` (the default): F = the device bytes the implementation allocates for the task
  (every cudaMalloc'd input, output and work array; a formula of the params).

  | tier | target | accepted F |
  |---|--:|--:|
  | s | 8 MiB | 4 - 16 MiB |
  | m | 64 MiB | 48 - 80 MiB |
  | l | 192 MiB | 160 - 256 MiB |

  Sizes are rounded to the benchmark's constraints (powers of two, tile multiples, upstream aspect ratio). `work`: when
  F does not grow with the problem (one tile scanned by every block, blocks streamed through one buffer, n^2 work on a
  few bytes per element): the work parameter x8 per tier, m = the upstream default. `class`: NPB, the three official
  classes closest to the targets.
* **Tier groups.** Problem parameters that select a different computation rather than a size (histogram's data type,
  bilateral_filter's radius, channel_shuffle's layout) are separate inputs: each combination is a group with its own s,
  m, l. Implementation variants are versions, never groups: every version runs every tier.
* **Caps** (checked once when the tiers were chosen, on the B200): ROI <= 10 s, whole run <= 300 s, element counts
  within the implementation's index type. A tier a cap bounded says so in `tiers.note`.
* **Fixed parameters** (`tiers.fixed`, one value in every tier of a group, with the reason and the code line): a pure
  repetition (each pass recomputes the same result from the same input; it existed because the program timed itself)
  is 1; an accumulating repetition (daxpy, ltimes, adam: each pass changes the state the next reads) and the task's own
  time steps or iterations keep the upstream default; everything else is the upstream default.
* **Earlier inputs.** An input registered before whose params and args fall inside a tier's range is kept unchanged as
  that tier (its id, and its golden reference, stay); an earlier id is never reused for other params. `default_input` =
  the tier (first group) whose footprint is closest to the upstream default problem's; with basis work, m.

**The schema.**

```yaml
tiers:                       # benchmark level, right before inputs:
  basis: footprint           # footprint | work | class
  scaled: [size]             # the params that change with the tier (each in every tier's params)
  fixed: 'reps 1 (pure repetition: ... cuda/impl/default.cu:101)'   # what is held constant and why
  groups: [u8, u16, f32]     # only with problem parameters: the tier_group values
  note: 'footprint = ...'    # optional: the footprint formula, rounding, a cap that bounded a tier
inputs:
  - id: size1400000-r1
    tier: m                  # s | m | l
    tier_group: u8           # with groups only
    footprint_bytes: 67502080
    params: {size: 1400000, reps: 1}   # every parameter of the run
    ...
```

`validate` refuses: a basis outside the three, an empty or repeated `scaled`, a missing `fixed`, an unknown key, groups
that are empty / repeated / not ids, a tier input whose `tier` is not s / m / l or whose `footprint_bytes` is not a
positive integer, a group without exactly one input per tier, a `tier_group` that is not one of the groups (or present
without groups), a scaled parameter missing from a tier's params, a parameter outside `scaled` whose value differs
between the tiers of a group, with basis footprint a footprint that does not grow s < m < l, a tiered correctness probe,
tier fields without a `tiers:` block and a default input that is not a tier. Performance inputs without tier fields may
be registered next to the tiers. Every committed Level 1 benchmark has a `tiers:` block (tests group 23b). `identity`
adds `tier: {tier, tier_group, footprint_bytes}` next to -- never inside -- the workload identity, so every tools/timing
measurement of a tier names it.

New tiers have no golden references (`backends_validated: []`): references for them are the correctness side's work;
a kept earlier input keeps its reference.

## `timing.kind: roi` (Level 1, 2026-11-24)

`timing: {kind: roi, scope: <text>}` makes the benchmark's ROI log the timer: the markers of
`tools/timing/roi/hpcperf_roi.h` write `<HPCPERF_ROI_LOG>.<pid>` (format `hpcperf-roi-log 2`, `tools/timing/SCHEMA.md`)
and the value of a run is, per process, the sum over its ROI entries of `E - B` minus the excluded time (`x` lines), the
slowest process's for the run -- the same reading as `tools/timing/analysis.py`. It is for Level 1 binary entries whose
upstream timers the driver/implementation split removed. `measure` sets `HPCPERF_ROI_LOG=<run dir>/roi` for every run
(the caller's value never reaches a run, for any timer kind) and records `timing_status: ROI`; `parse-timing` reads the
`roi.<pid>` files next to the given log (or an ROI log / run directory given directly). Refused (no value, never wall
time): no log (`ROI_MISSING`), no entry, an ROI that began and never ended (`ROI_UNTERMINATED`), another log version,
dropped events (`overflow`), an END without BEGIN. `validate` refuses `regex` / `select` / `section_start` / `work`, a
unit other than `s`, `roi` as a secondary timer, and `roi` outside a Level 1 binary entry. The audit counts `ROI` as a
usable timer.

## Runtime measurement (tools/timing)

Runtime is measured by `tools/timing` over each benchmark's marked region of interest; the registered
inputs are measured with `tools/timing/measure_level<N>.sh --registry` (see `tools/timing/README.md`,
"Registered inputs"). `hpcperf_inputs.py identity <bench_dir> <input_id>` prints the identity that
links such a measurement to its registry entry (exit 3 when it cannot be established: a named file is
missing or a compile-time input is not materialized). The `measure` command below is the earlier
native-timer protocol (benchmark's own timer) and stays available for correctness baselines.

## Invalidated measurements (`INVALIDATED.json`)

A measurement found to have run another workload than the input it is filed under (for example the
registry arguments never reached the program) is not deleted or relabelled: its directory gets an
`INVALIDATED.json` (schema `hpcperf-invalidation-1`: reason, actual vs expected workload, fix commit,
replacement record, manifest). The marker covers everything below the directory -- measurement.json,
the baseline.json written from it, the run logs. `compare` refuses an invalidated baseline or candidate
log (exit 2), `migrate-baseline` refuses invalidated baseline or evidence (an invalidated record never
becomes a baseline, and no identity migration can relabel it), `status` prints `INVALIDATED` (exit 3),
and `hpcperf_inputs_audit.py` loads it as `INVALIDATED` -- not completed, no timing, no verdict -- and
lists it under `invalidated_inputs`. A corrected input needs a new measurement and its own correctness
evidence.

## Commands

```bash
python3 tools/inputs/hpcperf_inputs.py validate level2/hipbone
python3 tools/inputs/hpcperf_inputs.py list     level2/hipbone
python3 tools/inputs/hpcperf_inputs.py show     level2/hipbone sweep-nx16-p8
python3 tools/inputs/hpcperf_inputs.py args     level2/hipbone sweep-nx16-p8     # what run.sh uses
python3 tools/inputs/hpcperf_inputs.py param    level3/lammps  lj-2m x
python3 tools/inputs/hpcperf_inputs.py parse-timing level2/quicksilver <stdout.log> [--rc N] [--input ID]
python3 tools/inputs/hpcperf_inputs.py extract  level3/lammps  <log> --input rhodo-32k
python3 tools/inputs/hpcperf_inputs.py compare  level3/lammps  <baseline.json> <log> [--input ID] [--rc N]
python3 tools/inputs/hpcperf_inputs.py status   level2/hipbone <measurement.json>
python3 tools/inputs/hpcperf_inputs.py migrate-baseline level2/hipbone <old baseline.json> --input coral2-nx24-p14 --evidence <its measurement.json> --note "..."
python3 tools/inputs/hpcperf_inputs.py measure  level2/hipbone sweep-nx16-p8 --out <dir> [--warmup 1] [--reps 3] [--timeout 900] [--gpus 1]
python3 tools/inputs/hpcperf_inputs.py measure  level1/binary_search n8388608 --version bs2 --out <dir>   # a benchmark with versions
python3 tools/inputs/hpcperf_inputs.py versions level1/binary_search
python3 tools/inputs/hpcperf_inputs.py identity level1/binary_search n8388608 [--version bs2]
python3 tools/inputs/hpcperf_inputs.py check    level1/bfs graph4096 --out <dir> [--timeout S] [--gpus 1] [--dry-run]   # refused with versions
python3 tools/inputs/hpcperf_inputs.py verdict  level1/bfs graph4096 [--measurement <measurement.json>] [--check <check.json>]
```

`measure` is the pilot calibration run: one complete warm-up run (kept, not
counted) followed by N measured runs, one directory per run (`stdout.log`,
`result.json`; a run directory that already exists is removed first, so a stale
log is never read); `measurement.json` holds the command, host/GPU, git identity,
the timing scope, every raw value and the summary (median, min, max, MAD,
spread = (max - min) / median, whether the spread is at or below the timer's
print resolution). `baseline.json` stores the quantities of the first measured
run that exited 0 and passed the benchmark's own baseline-free checks, plus the
rules to compare a later run against them. Level 3 runs get
`HPCPERF_L3_RUN_SUBDIR=run.inputs.<id>.<label>` so application-written results
never overlap. Level 1 runs get `CUDA_MODULE_LOADING=EAGER` whatever the caller's shell says, and
`HPCPERF_SKIP_OUTPUT=1` (the benchmark skips its bulk output files after the ROI, `tools/timing/roi/hpcperf_roi.h`;
`check` never sets it) (since 2026-11-24; recorded in `measurement.json` as `engine_env`), as `tools/timing` runs them: under the Level 1
ROI rule (`tools/timing/roi/README.md`) the benchmarks have no in-process warm-up any more, so with lazy
module loading the first launch of each kernel would load its module inside the benchmark's own timer (NPB
`ft` times its kernels from the first launch). Level 2 / 3 `run.sh` entries keep the caller's
value.

The summary keeps these statuses apart on purpose (a benchmark can complete
without anything having been verified):

| status | meaning |
|---|---|
| `run_completed` | every measured run exited 0 |
| `timing_ok` | every measured run yielded `main_compute_s` from the benchmark's own timer |
| `native_check` | PASS / FAIL / NONE -- the rules that need no baseline (`present`, `absent`, `abs_lt`, `ge`, `le`, i.e. the benchmark's own pass criteria) on every measured run; NONE when the input has none |
| `baseline_saved` | a working baseline was stored (never from a run whose native check failed) |
| `comparison_rules` | READY (every REQUIRED quantity has a verifying rule; diagnostic records allowed) / PARTIAL (a required quantity is still record) / NONE |
| `needs_validation` | the REQUIRED quantities whose rule is `record`: kept, not verified, tolerance still to be fixed; `diagnostic_recorded` lists the diagnostic ones |
| `baseline_verdict` | PASS / INCOMPLETE / FAIL of the measured runs against the working baseline (PASS only when every required quantity was verified) |
| `compute_ge_1s`, `stable` | median main compute >= 1 s (a reference value, not a gate); n >= 3 and spread <= 10 % |
| `baseline_self_consistent` | every measured run compares OK against the working baseline (`ok` = nothing failed; it is not a verdict -- see `baseline_verdict`) |

Quantity roles (`role: required | diagnostic`, default required): only required
quantities decide acceptance; a diagnostic quantity is reported and may stay
`record` without a tolerance (its absence is noted, never a failure).

`compare` acceptance (round 3): the JSON carries `ok` (no rule failed),
`complete` (every required quantity has a verifying rule), `verified`
(`ok` and `complete` and at least one required quantity actually compared),
`verdict` PASS / INCOMPLETE / FAIL, `required_pending`, `diagnostic_recorded`,
`failed`. Exit codes: **0 only for verdict PASS**; 1 = a rule or the candidate
run failed (never downgraded to "incomplete"); 2 = refused -- the baseline belongs
to another input or benchmark, was recorded for a different workload (registry
params / args / env / input-file sha256 differ under the same id; the binary, git
revision and build fingerprint are deliberately NOT part of this identity, so an
optimized build compares normally), or baseline and candidate are the same output
file; 3 = INCOMPLETE -- nothing failed, but the comparison is not complete: a
required quantity is still `record` (hipBone's final residual, Quicksilver's scalar
flux, SPARTA sphere's particle count) **or the workload identity of the two sides
is not established**. Passing configuration checks (iterations, DOFs, step counts,
markers) never stand in for a pending required result. `measure` mirrors this as
`comparison_rules` READY / PARTIAL / NONE and `baseline_verdict` PASS / INCOMPLETE /
FAIL, computed over the independent runs only (`baseline_from_run`,
`independent_runs_compared`: the baseline run is never compared with itself);
`status` re-derives the vocabulary from a `measurement.json` (also for files written
by earlier rounds).

Workload identity (round 4). A comparison is formal only when baseline and
candidate are known to be the same workload: the baseline carries a complete
`workload` (input_id, params, args, env, input-file sha256 -- written by `measure`)
equal to the candidate input's registry identity, or an upstream reference carries
a `reference_binding` (`bound_input`, `source`, `evidence`, `adapted_by`) to this
input. A record without identity, with an incomplete identity, or with a binding
that lacks evidence is read and shown but returns 3 / INCOMPLETE with
`workload_status: not-established`; a contradicting identity (other params/args/
files under the same id, or a binding to another input) returns 2; a failing rule
returns 1 regardless. The candidate's identity is never copied into an old
record: `migrate-baseline <bench_dir> <baseline.json> --input ID --evidence
<measurement.json> [--note ..] [--out F]` attaches the identity only when the
evidence measurement names the same benchmark, input id, inputs.yaml sha256 and
command/selector, writes a NEW file and records `workload_migration` (source,
evidence, basis, note, time). The binary, git revision and build fingerprint are
recorded (`code_identity`) but never compared -- an optimized build is compared
against the baseline of the same workload by design.

What the tool never does: it never reports wall time as `main_compute_s` (a
failed run, a missing, ambiguous or non-finite timer line is an error), never
adds secondary timers to the main one, never treats a `record` quantity as
verified, never takes a baseline from a run that printed its own FAIL marker
even when it exited 0 (background_subtraction does exactly that), never renames
an input because a measurement changed, and never touches `level3/<app>/src`.

Tests: `tools/inputs/tests/run_all.sh` (no GPU; fixtures under `tests/fixtures/`,
run.sh guards through `HPCPERF_DRY_RUN=1`, and a fake benchmark under a temporary
repository root for the `measure` negative cases: nonzero exit, exit 0 with a FAIL
marker, NaN, missing timer line, stale log, record-only rules; the Level 1 `CUDA_MODULE_LOADING=EAGER`
of `measure` and the NPB class manifest, with a cmake shim, in group 21; versions and the ROI-log timer in group 22: the
schema refusals, `measure --version` required / refused / run, the ROI reader against `tools/timing/analysis.py` and its
refusals, `identity --version`, `check` refused).

## Correctness checks (`check:`)

Every registered Level 1 / Level 2 input must have an executable correctness check that is
separate from its timing runs. The registry describes it in a `check:` block -- benchmark-level,
or per input (an input's own block replaces the benchmark's; `kind: none` with a `reason` states
explicitly that an input has no check yet):

```yaml
check:
  kind: standalone | post_run | none
  command: [python3, '{bench_dir}/verify.py', '{exe}', '{arg:0}']   # tokens, templated
  env: {HPCPERF_HACCABANAPM_INDAT: '{param:indat}'}                 # checker environment (templated; null = unset)
  run_env: {HPCPERF_SKIP_VERIFY: null}      # post_run only: the benchmark run's environment overrides
  outputs: ['{repo}/build/level2/p3_vlp4d/cuda/run/nrj.out', {glob: '{repo}/build/level2/comb/cuda/Comb_*', new: true}]
  cwd: '{run_dir}'                          # default
  pass_regex: '^PASS: '
  fail_regex: '^FAIL'                       # optional; any matching line is a failure
  basis: <what is compared, the tolerance and where it comes from>
  covers: all | [<quantity names>]          # the required quantities this check verifies
  timeout: 3600                             # seconds, optional
  reason: <why there is no check>           # kind none only
```

* `standalone`: the checker runs the benchmark itself (a checker script, a `validate.sh`); cwd = `<out>/run`.
* `post_run`: the tool runs the benchmark once in `<out>/run` (stdout -> `stdout.log`; the
  timing switch `HPCPERF_SKIP_VERIFY` is never set, the CPU-reference / capture switches
  `HPCPERF_CPU_REFERENCE`, `HPCPERF_GOLDEN_DUMP`, `HPCPERF_GOLDEN_MODE` of the caller are dropped
  -- only `run_env` may set the capture -- and `run_env` applied), copies the declared
  `outputs` (paths or globs of files the application writes into shared directories; `new: true`
  = only files modified by this run) into `<out>/outputs`, then runs the checker -- or, without
  a `command`, reads the program's own pass/fail lines from `stdout.log`.
* Templates: `{exe}` (the binary, or the run.sh entry), `{args}` (the input's whole argument
  list, repository paths made absolute), `{arg:N}`, `{param:NAME}`, `{run_dir}`, `{log}` (the
  post_run stdout), `{outputs}`, `{bench_dir}`, `{repo}`, `{input_id}`. `validate` renders every input's block
  and refuses unknown parameters, arguments or placeholders.
* Verdict (`check.json`, schema `hpcperf-inputs-check-1`, with the workload identity, command,
  environment overrides, exit codes, log sha256, outputs with sha256, git head, host / GPU and
  timestamps): FAIL when a fail line is seen, when the benchmark or the checker exits non-zero or
  when no pass line is printed -- **exit 0 without the pass line is FAIL, never PASS**; PASS only
  with a pass line, no fail line and exit 0; ERROR when the check could not be started.

The verdict of an input combines the baseline comparison with the check
(`correctness_verdict`, `verdict` sub-command, `hpcperf_inputs_audit.py --checks DIR`):
FAIL when either failed; PASS when the comparison verified every required quantity, or when
nothing failed and a check PASSED whose `covers` holds every still-pending required quantity
(`all` covers everything) and whose recorded workload identity is the input's current one;
INCOMPLETE otherwise (an ERRORed, stale or non-covering check counts as no check). A required
`record` quantity is never downgraded by a check that does not cover it.

A stored measurement's comparison verdict is re-judged under the **current** registry before it is
used (`rejudge_measurement`, 2026-10-02): the measurement recorded which quantities its comparison
checked and under which rule (`baseline_checks[*].checks`); a quantity that is `diagnostic` now, or
whose rule changed, verifies nothing today even if it was `required` when the measurement was made,
and a quantity required now but not verified then is pending. The result carries the note in
`compare_rejudged` (and in `reason`); a stored verdict whose substance is unchanged is kept as it was.
The case that motivated it: nekRS's `ci_failed` rule (`absent`) could never fire in a plain run and was
made diagnostic with that basis -- the two PASS verdicts that rested on it are INCOMPLETE now.

Two smaller extensions serve the checks: a quantity may be read from a file instead of stdout
(`source: {file: <path or glob relative to the run directory>, select_file: only|newest}`; a
missing file is an error that satisfies nothing, not even `absent`), and the rule `near`
compares a quantity with a reference constant (`value`) at a relative tolerance (`tol`) -- for
analytic or upstream-published results (p3_heat3d's closed-form `L2_norm`).

**No CPU reference at run time (2026-10-26, decision of the project owner).** No measurement, no
check and no optimization candidate runs a benchmark's CPU reference implementation. Where the
correctness criterion used to be "recompute on the CPU and compare" (Level 1 -- 38 benchmarks carry
golden references now --, Level 2 Kripke and ExaCMech), the oracle is the frozen B200 golden reference
of the input (`tools/golden`): the outputs of the unmodified build, frozen once after that CPU
reference validated them, compared with the benchmark's metric and tolerance minus the golden's own
measured deviation from the CPU reference (so the criterion is not loosened by the golden). The metric
and tolerance are upstream's where upstream defines one; where upstream's check was missing or did not
observe the output, they are project criteria fixed from measured legitimate vs wrong envelopes and
documented per benchmark (nbody positions/velocities and KE relative 1e-4, pagerank 3e-5 / 1e-5,
hotspot_3d's max_abs gate, srad_v1's probe, the correctness-probe inputs). The
validate.sh default paths of Level 2 Branson, Remhos, hipBone and Nekbone and of Level 3 Nyx (check [3])
changed the same way: frozen references instead of a CPU/Serial rerun (per-application README,
"Modes"). The CPU references stay in the sources for that one-time validation and run only with an
explicit `HPCPERF_CPU_REFERENCE=1`; nothing falls back to them. Independent checks (analytic solutions,
conservation, official reference values, property checks, frozen references made earlier) are
unchanged.

**Correctness coverage of the inputs without a registered check (reviewed 2026-10-29).** `check` exits 2
("has no correctness check") for 54 of the 99 Level 2 inputs: 8 say `check: {kind: none}` with a reason,
46 have no `check:` block at all. Exit 2 means only that no single-run checker is registered: their
evidence is `compare` of a candidate's log against a working baseline of the unmodified build, through the
`baseline.quantities` rules (every one of the 54 has at least one required quantity that is not `record`,
so none rests on execution success or a FOM alone). What those rules verify, by application:

| class | inputs | what `compare` verifies |
|---|---|---|
| upstream or analytic criterion | cloverleaf 5, tealeaf 5 (upstream PASS against the expected energy), minibude 3 (upstream reference-energy validation), gamess_ri_mp2 3 (upstream `passed`), p3_heat3d 3 (closed-form L2 norm, `near` 1e-3), sw4lite 2 (error norms against the exact point-source solution), quicksilver 4 (below) | an independent reference, plus exact / relative rules against the baseline |
| self-baseline regression only | amg2023 5 (iteration count exact), laghos 6 (final step / dt exact, energy rel 1e-8), remhos 5 (final mass / max rel 1e-8), miniem 4 (EM energy rel 1e-4, solution norm rel 1e-8), xsbench 2 (checksum exact), cabanapic 3 (final step exact, field energies rel 0.1), shaw 3 (below) | agreement with the unmodified build; the independent evidence is each application's validate.sh, on its own (usually smaller) deck |
| conservation / bounds | exampm `dambreak-0.005` (below) | particle count, bounds, volume |

The eight with an explicit `check: none`:
* exampm `dambreak-0.005`: conservation and bounds of the final state only (particle count equal to the
  baseline's, positions inside [-0.02, 1.02], sum(J)/N0 within 1 %). A frozen (never evolved) or
  y-asymmetric final state satisfies these rules, and how far the column collapses has no reference.
  validate.sh's analytic check uses the FreeFall deck (periodic box, no walls); its dam-break dump check
  needs evolved dumps, which this input does not write (1990 CFL-limited steps < write_freq 2000; the
  `check.reason` text says 250 steps, the conclusion holds).
* quicksilver (all four): upstream's statistical coralBenchmark checks (the four `PASS::` lines, no
  `FAIL::`) and the last-cycle scalar flux compared exactly with the reference build. The exact rule rests
  on determinism (the deck seed is not used; each particle's random stream derives from its source index;
  the flux is printed with 7 digits), so a correct candidate that consumes random numbers differently
  fails it; no statistical envelope exists. validate.sh runs only the default deck.
* shaw (all three): the 2-norms of the final velocity and stress states compared exactly with the
  reference build -- a regression check of the same floating-point arithmetic, not an independent result;
  a correct candidate that reorders floating-point work fails it. The independent evidence, validate.sh's
  upstream `fomInnerDomain` regression (CPU gold data, atol 1e-13 / 1e-10), runs the same kernels on a
  21x51 single-layer mesh with a sinusoidal source, not on the registered PREM / Ricker workloads.

No registered workload of these three applications has an analytic or upstream reference value; none of
the eight relies on execution success or FOM alone, but only Quicksilver's statistical markers are
independent of the baseline. A follow-up with exact, implementation-independent checks for five of them (Quicksilver per-cycle event
accounting identities; ExaMPM deck particle count, y-mirror symmetry, centre of mass below its initial
height) is prepared outside this branch; SHAW needs an owners' decision (a mirrored-source probe with a
tolerance, or energy instrumentation). Related finding: exampm `dambreak-0.01` ends with 1,919,998 of
1,920,000 particles in both 2026-09-28 runs of the unmodified build -- validate.sh's own "count constant"
criterion would reject that, but the exact count rule compares with a baseline that carries the same loss
(cause not established; suspected particles leaving the non-periodic box).

Principles (fixed for this project): upstream / native check > upstream reference > exact
deterministic comparison > same-input unoptimized baseline (for the CPU-referenced benchmarks the
frozen B200 golden above, CPU-validated at freeze time, takes the place of the run-time CPU reference); a tolerance needs an upstream or
numerical basis and is never fitted to a candidate; runtime, FOM, iteration counts, sizes, exit
0 and "no NaN" are diagnostics, never correctness; a required `record` is never downgraded to
a diagnostic; correctness instrumentation stays outside the ROI.

**Reference generation vs candidate validation.** Where a check compares with a CPU / independent-implementation
reference (hipBone `reference/<id>.json`, miniWeather `reference/<key>.json`, Branson `reference/<id>.json`), the
reference is generated ONCE at construction time by an explicit command (`check_reference.py --make-reference`,
`generate_reference.sh`) and frozen with its provenance (the input's identity and hashes, the binary, rank count,
log sha256, date, the rule and its basis); every check -- and every optimized candidate's evaluation -- only reads
the frozen file and errors out when it is missing, corrupted or belongs to another input. A check never
regenerates a reference. The reference is the correctness oracle, not the performance baseline: speedups are
taken against the original (unoptimized) GPU implementation's timing records, correctness against the frozen
reference.
