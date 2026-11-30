# tools/timing -- data formats

Every format carries a version. A reader refuses a version it does not know rather
than guessing; a change of meaning is a new version.

| format | version | written by | read by |
|---|---|---|---|
| ROI log | `hpcperf-roi-log 2` | the markers (`roi/`) | `analysis.py` |
| raw run directory | `hpcperf-timing-raw-2` | `lib/engine.sh` | `summarize.py` |
| canonical activity model | (code: `collectors/__init__.py`) | collector adapters | `analysis.py` |
| device descriptor | `hpcperf-device-1` | `probes/device.py` | the engine, `summarize.py` |
| platform record | (`platforms/<platform>.json`) | `probes/conformance/check.py` | `summarize.py` |
| run record | `hpcperf-timing-2` | `summarize.py` | you, `report.py` |
| web page | (`index.html` + `README.md`) | `report.py` | a browser / the repository browser |

## ROI log, version 2

One file per process, `<HPCPERF_ROI_LOG>.<pid>`, appended to in blocks:

```
# hpcperf-roi-log 2
pid 1572585
rank 0                                   OMPI_COMM_WORLD_RANK / PMIX_RANK / PMI_RANK / SLURM_PROCID, or -
clock CLOCK_MONOTONIC CLOCK_REALTIME
host dgx003
exe /abs/path/of/the/executable
cwd /abs/run/directory
argv ["./daxpy_cuda", "..."]             JSON array
B <monotonic ns> <realtime ns>           outermost ROI entry begins
E <monotonic ns> <realtime ns>           ... ends
x <excluded ns> <count>                  after the E of an entry that had excludes: their sum
U <monotonic ns> <realtime ns>           at exit: an ROI that was begun and never ended
overflow <n>                             events dropped (buffer full; the markers sit too deep)
unmatched_end <n>                        END without BEGIN
```

The ROI wall time of a process is `sum(E - B) - sum(x.excluded)` over its entries,
on the monotonic clock. The realtime stamps place the ROI inside the process
(`pre_roi_s`, `post_roi_s`). An entry that began and never ended (a `U` line, or a `B` without its
`E`) means the program left the ROI without its END: that clean run is no sample (its unended entry
would read 0 s) -- the engine stops the case with status `roi_unterminated`, `summarize.py` leaves the run
out of `runs_s` and the headline and sets the same status for older raw data; a warm-up run with one
records `null`.
A job's ROI is the slowest process's; the spread is `imbalance_s`.

## Raw run directory (`hpcperf-timing-raw-2`)

`build/timing/level<L>/<app>/<case>/<run_id>/` (git-ignored):

```
run_meta.txt        key=value: schema, run_id, utc, level, app, case, backend, gpus, cwd,
                    timeout_s, case_env, argv, fom_*, roi_excludes, verify_vs_roi, notes,
                    roi_where, warmup_runs, clean_runs, profiled_runs, skip_verify, collector,
                    collector_version, env_script, env_allow, env_deny_regex, platform_id,
                    device_json, git_commit, git_dirty, exe_sha256 (Level 1), status
                    since 2026-11-24 also:
                    collector_options   the collector's effective settings (nvidia_nsys: trace=<list>
                                        sample=<mode>), "-" without a collector
                    collector_overrides NAME=VALUE of HPCPERF_NSYS_TRACE / HPCPERF_NSYS_SAMPLE when the
                                        caller set them, "-" otherwise
                    engine_env          NAME=VALUE;... the engine's own additions to every run of the case
                                        (HPCPERF_SKIP_VERIFY, CUDA_MODULE_LOADING=EAGER for Level 1 CUDA,
                                        HPCPERF_GPUS, the Level 2 binding variables) -- not the case's inputs
                                        (case_env), not per-run paths (HPCPERF_ROI_LOG, LD_PRELOAD)
                    roi_rule            the ROI rule of the region: level1-2026-11-09 (the Level 1 rule of
                                        roi/README.md), placement-rule (Level 2), app-timer (Level 3)
                    isolation           Level 1: device-lock+foreign-process-check; none otherwise
                    lock_dir            Level 1: the lock directory (build/timing/.locks)
                    build_check         Level 1: tools/timing/buildcheck.py's verdict line for the executable
                    build_flags_sha256  Level 1: sha256 of level1/hpcperf_level1_flags.cmake; "-" otherwise
                    version             Level 1, a benchmark with versions (inputs.yaml `versions:`): the version
                                        the case ran (its own executable); "-" otherwise (since 2026-11-24)
                    git_dirty_hash      sha256 of `git diff HEAD --binary` plus every untracked, not ignored
                                        file (name + content hash) under the case's paths -- Level 1:
                                        level1/<b>, tools/timing/roi, tools/golden/hpcperf_golden.h, the flag
                                        file; Level 2/3: level<N>/<app>, tools/timing/roi -- "clean" when there
                                        is no such change, "-" when git cannot tell
warmup.<i>/{run.log,run.txt,roi.<pid>}  discarded (ROI time kept as roi.warmup_runs_s only)
clean.<i>/run.log   stdout+stderr (the FOM and the launcher audit are read from clean.0)
clean.<i>/run.txt   start_ns= end_ns= rc=
clean.<i>/roi.<pid> ROI logs, one per process
prof/               the same for the profiled run, plus the collector's files
                    (nvidia_nsys: trace.nsys-rep, trace.sqlite, export.log)
<run>/isolation.txt Level 1, in every warmup.<i>/, clean.<i>/ and prof/ the engine started (or refused):
                    devices= the visible GPUs (UUIDs when nvidia-smi resolved them), devices_note=,
                    lock=held|refused, lock_wait_s=, lock_note= (who held it), foreign_check=ok|busy|
                    unavailable|not_run, foreign=<pid>@<gpu uuid> ..., foreign_note= (why unavailable)
```

Level 3 (no markers) replaces the ROI logs with the application's own timer:

```
clean.<i>/run.log         stdout+stderr of level3/<app>/run.sh (the timer is usually printed here)
clean.<i>/app/<run>/...   files copied from the run directory run.sh wrote under
                          build/level3/<app>/<profile>/run.timing-<run_id>-c<i>/ (HPCPERF_L3_RUN_SUBDIR):
                          run_manifest.txt plus the files apptimers.py reads (output_solver.txt, *.ener)
clean.<i>/run_tree.txt    that run directory tree, relative to the repository
clean.<i>/app_timer.json  apptimers.py's extraction at measurement time (summarize re-extracts)
prof/                     the same for the profiled run (tree ...-prof)
```

run_meta.txt adds `region` (`markers` or `app_timer`), `nvtx_roi` (the NVTX range the
application emits for its loop, `-` = none), `profile_default` (`yes` or `no (<reason>)` from the
case table) and `profile_skipped` (that reason when the profiled run was skipped because of it,
`-` otherwise; `profiled_runs` is then 0 and `collector` none).

`status`: `ok`, `clean_failed`, `clean_timeout`, `roi_missing` (a clean run wrote no
ROI record), `roi_unterminated` (a clean run's ROI began and never ended), `app_timer_missing`
(Level 3: the clean run does not contain the application's timer), `prof_failed`, `export_failed`;
refused before any run: `identity_failed` / `identity_incomplete` (a registry input's workload identity),
`build_not_materialized` (Level 1: the executable does not exist), `stale_binary` (Level 1: a build input
is newer than the executable, or an NPB class build's copy differs from its sources, or -- `mismatch:` -- the
executable is not the case's version's, or no / an unknown version is named for a benchmark with versions, or one
for a benchmark without -- `build_check` says which); refused before a run (Level 1, the case stops there): `gpu_busy` (a foreign compute process on a
visible GPU, or another measurement held the device lock longer than `--lock-wait`), `lock_failed` (no
lock directory); `summarize.py` adds `roi_missing_in_trace` (the profiler did not see the markers). Only
`ok` is a result.

## Canonical activity model

What a collector adapter delivers, whatever the vendor (`collectors/__init__.py`):

* `Marker(proc, kind, start, end)` -- `kind` is `roi` or `exclude`.
* `Interval(start, end, category, key, proc, nbytes)` -- one device operation.
* Categories, exhaustive: `compute`, `copy_h2d`, `copy_d2h`, `copy_d2d`,
  `copy_other`, `fill`, `collective`, `other`.
* `CAPABILITIES`: the categories the collector can observe. A category outside it
  is **null** in every output (not observable), never 0; 0 means observed and
  absent.
* All timestamps of one trace are nanoseconds on one timeline, and `proc` is the
  same key in markers and intervals of one process (the conformance probe checks
  both).
* `runtime_calls(windows)` -> `{calls, time_ns, sync_calls, sync_ns}` of the host
  runtime API (`cuda`, `hip`, `xla`), or None when the platform has no such notion.

| collector | platform | capabilities | status |
|---|---|---|---|
| `nvidia_nsys` | NVIDIA, Nsight Systems | compute, copy_h2d/d2h/d2d/other, fill | verified (conformance 16/16) |
| `none` | any | -- | verified: ROI time and FOM only |
| `amd_rocprofv3` | AMD, rocprofv3 | (contract in its docstring) | interface only, refuses |
| `tpu_xprof` | TPU, XLA profiler | (contract in its docstring) | interface only, refuses |

## Device descriptor (`hpcperf-device-1`)

Neutral names; what a vendor calls differently goes into `vendor_extras`.

```json
{"schema": "hpcperf-device-1",
 "device": {"vendor": "nvidia", "product": "B200", "arch": "sm_100", "uuid": "...",
            "count_visible": 1, "memory_total_mib": 183359,
            "core_clock_mhz": 120, "core_clock_max_mhz": 1965,
            "mem_clock_mhz": 3996, "mem_clock_max_mhz": 3996,
            "power_limit_w": 1000, "temperature_c": 24, "driver_version": "595.58.03",
            "runtime": {"name": "cuda", "version": "13.2"},
            "vendor_extras": {"compute_capability": "10.0", ...},
            "platform_id": "nvidia-b200.cuda13.2"},
 "host": {"hostname": "...", "cpu_model": "...", "cpus_allowed": 16, "kernel": "...",
          "arch": "x86_64", "loadavg_1m": 2.03, "mem_available_kb": ...}}
```

`platform_id` = `<vendor>-<product>.<runtime><version>` and is part of a
measurement's identity `(level, app, case, platform)`. The AMD and TPU probes are
interface-only: on such hardware they raise instead of describing it wrongly; on a
host where no probe applies the vendor is `unknown`.

## Platform record

`platforms/<platform_id>.json`, written by `probes/conformance/run_conformance.sh`:
the collector, its version, the probe's raw directory and every check with its
detail. A run on a platform without a passing record is caveated. The probe
(`probe.cu`) has a known split -- 10 warm-up launches, an ROI of 20 launches and one
device-to-device copy with 5 excluded check launches, then one more launch -- and
the collector must reproduce it exactly (`expected.json`).

## Run record (`hpcperf-timing-2`)

`results/timing/level<L>/<app>/<case>/<run_id>.json` (git-ignored):

| block | content |
|---|---|
| identity | `level`, `app`, `case`, `platform`, `run_id`, `utc`, `status`; `version` (2026-11-24: the version of a Level 1 benchmark with versions -- the case is then `<case>@<version>`; null otherwise and for older records) |
| `measurement` | tool, protocol (warm-up / clean / profiled runs), collector (name, version, verified, capabilities, `options`, `overrides`), `roi_rule` (null before 2026-11-24), `engine_env` (list of NAME=VALUE, null before 2026-11-24), `isolation` (Level 1, below; null otherwise), `build_check` (Level 1), `skip_verify`, `verify_vs_roi` (`outside` / `inside` / `excluded`, or `none` when nothing checks this input numerically -- Level 3 inputs without acceptance), `roi_where` (marker source lines), `roi_excludes`, backend, gpus, timeout, env script, env allow-list and deny rule, notes, `region` (`markers` / `app_timer`), `nvtx_roi`, `profile_skipped` (the case table's reason for not profiling, or null) |
| `registry` | registry cases only: `input_id` (the registry's id, never with `@version`), `version` (null without versions), `identity` (the stored `workload_identity.json`; with a version also `version`, `executable`, `version_impl` next to the version-free `workload`), `identity_sha256`, `identity_complete` (also requires the identity's version to be the record's) |
| `inputs` | `declared_env`, `declared_argv`, and per process the argv / exe / cwd / host / rank the ROI log recorded, `exe_sha256` and `exe_sha256_when` (`measurement`: hashed by the engine right after the clean runs -- Level 1 up front, Level 2 from the ROI processes' own `exe` line; `summarize`: hashed later from the path, older runs only); Level 3: the executable and its sha256 from run.sh's `run_manifest.txt`, and `run_manifest` (case, mode, ranks, profile, input / binary / fingerprint hashes) |
| `roi` | `wall_s` (median of the clean runs), `runs_s`, min / max / stddev, `entries`, `excluded_s`, `processes`, `imbalance_s`, `profiled_wall_s` (the same region in the trace), `profiled_marker_wall_s` (the profiled run's own ROI log), `profiler_inflation`, `source` (`markers`, or `app_timer` for Level 3); `warmup_runs_s`: the ROI time of each discarded warm-up run (null when it left no ROI log or failed) -- never part of any statistic, kept so the cost of the first contact with the input is visible |
| `roi`, Level 3 only | `definition`, `where` (source lines, relative to `level3/<app>/src/`), `reduction` (how ranks are combined), `device_sync` (whether the timer waits for the device), `steps`, `setup_s` (set-up the application reports), `parts` (its own sub-timers of the region, seconds), `evidence` (files read). `wall_s` is the application's timer; `excluded_s` what it reports inside the loop and the region leaves out (checkpoints, plotfiles); `profiled_wall_s` the same timer in the profiled run |
| `device` | inside the ROI: `busy_s` (union of all device activity per process, summed over processes), `processes`, `busy_frac_of_roi` and `host_gap_s` = `roi.wall_s - busy_s / processes` (per process = per GPU on average; identical to the plain values at one process), `op_time_sum_s`, `overlap_s`, per category `<cat>_s` and `<cat>_ops`, copy/fill `<cat>_bytes` (pro rata when clipped). Null without a collector |
| `runtime_api` | `name`, `roi` and `whole` call counts and time, synchronizing calls separately |
| `ops` | per device operation inside the ROI: name, category, count, total / avg / min / max, share |
| `ops_scope` | `roi`, or `whole_process` (Level 3 without an NVTX range: the ops of the whole profiled process) |
| `context` | `process_wall_s`, `pre_roi_s`, `post_roi_s`, `whole_process` (device activity of the whole run; `busy_frac_of_process` against the profiled process), Level 3: `outside_region_s` (process - region), `profiled_process_wall_s` -- context only, never the headline |
| `fom` | the application's own metric from the clean run: name, value, unit, better, source, regex, status (`ok`, `none`, `not_matched`, `log_missing`) |
| `app_timer` | Level 2 only, null when the application prints no timer for its ROI region: `regex` (from `cases/level2_apps.tsv` at summarize time), `value_s` (clean run, last match), `roi_diff_frac` = (ROI - timer) / timer, `status`; a difference above 2% is caveated. Null for Level 3, where the timer IS the region |
| `launcher` | the common launcher's GPU-binding audit line and whether it is clean |
| `placement` | where the measured processes actually ran, from `probes/bindprobe.c` (injected through `LD_PRELOAD`, read at process start and exit -- nothing inside the ROI): per clean run and for the profiled run, one entry per process that held a GPU open or wrote an ROI log: `cpus_allowed` / `mems_allowed` (the sets at exit, `cpus_allowed_at_start` too), `threads`, `thread_cpusets` (distinct per-thread CPU sets with counts), `last_cpus` (the CPU each thread last ran on), `cpu_start` / `cpu_end`, context-switch counts, `gpus` (PCI bus ids of the `/dev/nvidia<N>` devices held open), the placement environment (`CUDA_VISIBLE_DEVICES`, `OMP_*`, MPI/Slurm rank variables). `summary`: the distinct sets over all clean-run processes and `consistent` (one CPU set, one memory set, one GPU set throughout). `probe` names the probe source hash, `none` when it was off or did not build. `policy`: the CPU-binding policy the engine applied -- `kind` `explicit` (Level 2 default since 2026-09-30: `cases/level2_binding.tsv` through the launcher's `HPCPERF_CPUS_PER_RANK` interface; with `launcher`, `host_threads`, `cpus_per_rank`, `omp_pin` and `env`, the NAME=VALUE pairs added to the run), `runtime` (the MPI runtime's default binding: the campaigns before 2026-09-30), `application` (Level 3 since 2026-10-02: no engine policy -- each `run.sh` binds as its application prescribes, e.g. CP2K / QMCPACK `--cpus-per-rank 8`, DFT-FE 4 cores, LAMMPS one Kokkos host thread; what the process was actually allowed is in the placement entries), `none` (Level 1; Level 3 before 2026-10-02) or `not recorded` (older records). Diagnostic context only, never a metric |
| `platform_info` | device descriptor (`vendor_extras.selected_by` says how the described GPU was chosen when `CUDA_VISIBLE_DEVICES` is set; `visible_pci_bus_ids` lists all enumerated GPUs), host, conformance record |
| `profiler` | collector metadata; `recorded_env_name_count` (names only -- values are never read); `gpus_visible` / `gpus_used` (PCI bus ids from the trace: the GPUs the profiled run's kernels ran on) |
| `provenance` | git commit, dirty flag, `git_dirty_hash` (fingerprint of the uncommitted changes of the case's paths, `clean` when none), `build_flags_sha256` (Level 1), raw directory |
| `measurement.isolation` | Level 1 (null otherwise and before 2026-11-24): `kind`, `lock_dir`, `devices`, `foreign_process_check` -- `ok` (every run's check passed), `busy` (one found a foreign process; the run was refused), **null** when nvidia-smi could not be asked before at least one run (never `ok` then; caveated) -- `unavailable_runs`, `unavailable_reason`, and `runs` (each run's isolation.txt) |
| `caveats` | every condition that limits how a number may be read, in words |

`summary_level<L>.csv` flattens one record per row with a fixed column list
(`summarize.py: COLUMNS`, new columns are only ever appended: `app_timer_s`,
`roi_vs_app_timer`, then `roi_source`, `roi_steps`, `roi_setup_s`, `ops_scope`,
`whole_compute_s`, `whole_copy_{h2d,d2h,d2d}_s`, `whole_fill_s`,
`whole_runtime_api_calls`, then `roi_rule`, `build_flags_sha256`, `git_dirty_hash`,
`foreign_process_check`, then `version`); `ops_level<L>.csv` has one row per (run, operation).
`registry_current.csv` (one row per registered input -- and version) appends `version` as its last column.

**Comparison key.** "vs previous" (report.py, both views) and the pooling of a measurement group
(registry_view.py, `CONFIG_FIELDS`) never join records of another version (a Level 1 benchmark with versions: each
version is its own case and its own row), another ROI rule or another build-flag file:
`roi_rule` and `build_flags_sha256` are part of the key (with the warm-up count, the binding policy and the
GPU; records before 2026-11-24 carry neither and read "not recorded", so they start their own chain).
Levels are separate files so runs under different protocols are never averaged
together. Both are regenerated from the JSONs, never appended.
