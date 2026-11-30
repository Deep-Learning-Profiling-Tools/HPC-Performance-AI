# CLAUDE.md -- working notes for Claude Code in this repository

HPC-Performance-AI: a three-level GPU benchmark/application suite used to build
an AI framework for HPC performance prediction. Everything here was brought up
on one node (dgx003: 4x NVIDIA B200 / sm_100, CUDA 13.2.78, RHEL 10, 64 CPUs,
2 TB RAM) and nothing is claimed beyond what actually ran there.

| Level | Content | Where the truth lives |
|---|---|---|
| `level1/` | 45 standalone GPU kernels (CMake, `-DBACKEND=CUDA\|HIP`, one uniform flag set `level1/hpcperf_level1_flags.cmake`, ctest validation) | `level1/README.md`, per-benchmark README |
| `level2/` | 26 mini-apps with upstream build systems + `build.sh/run.sh/validate.sh` | `level2/README.md`, `level2/SCALEOUT_AUDIT.md`, `level2/tools/README.md` |
| `level3/` | full production applications, multi-GPU by design | `level3/README.md`, `level3/APPLICATION_AUDIT.md`, `level3/BUILD_STRATEGY.md`, `level3/CORRECTNESS_FIXES.md`, `level3/SECOND_BATCH_STATUS.md`, per-app README |

Read the per-level status document before touching a level; they record what
was built, how, what failed and what is still open. Do not re-derive.

## Environment (every shell)

```bash
source hpcperf_env.sh      # activates .conda_env, .tools/bin, .deps/install prefixes, MPI transport profile
./check_env.sh             # verifies the validated configuration (--mpi-cuda checks device-buffer MPI)
```

Facts that differ from any "reference" you may read elsewhere:

- `/usr/local/cuda` is CUDA **13.2.78**. Never change the symlink or the driver.
  CUDA 13.2 is the preferred Toolkit for everything; a private older Toolkit is
  an exception that must be justified in the app README.
- Compilers: conda GCC 13.3.0 (Level 1/2, Nyx) and **system GCC 14.2.1**
  (`/usr/bin/gcc`, used for CP2K/DFT-FE/GEOS: one compiler for C/C++/Fortran; the
  conda GCC has no gfortran). EL10's GCC 14 defaults to `-march=x86-64-v3`, so
  `__AVX2__` is defined in every nvcc host pass.
- MPI: conda Open MPI 5.0.10. The site UCX transport **hangs on CUDA device
  buffers**; the launcher's `gmu-hopper` site profile passes `--mca pml ob1
  --mca btl self,sm,smcuda` (single node only; for a bare `mpirun` set
  `HPCPERF_MPI_SINGLE_NODE=1` before sourcing `hpcperf_env.sh`).
  `OMPI_MCA_opal_cuda_support=true` is required (conda ships it off); one-sided
  apps may need `OMPI_MCA_osc=^ucx`. Multi-node MPI is BLOCKED/UNVERIFIED on
  this site -- say so, never claim it.
- No ROCm/hipcc anywhere: every HIP backend is extracted but **untested**.
- lmod is broken (`lua ... posix not found` on every shell): harmless noise,
  filter it (`grep -v 'lua\|posix\|traceback'`), never "fix" it.
- Slurm allocation is `-n 1` (1 task slot); the launcher relaxes PRRTE slots
  per launch only after its rank<=GPU and CPU checks. Test suites that call
  `mpiexec -n 4` themselves need `PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe`.
- 64 CPUs: use `-j32` or more for a single build; ~16 per build when three run
  concurrently. Never run two `build.sh` of the same app **and profile** at once
  (they share that profile's build/install tree); different profiles are isolated.
- NFS project storage is slow for 100k-file trees (LLVM, CP2K toolchain):
  those build on node-local scratch taken from `l3_local_scratch_dir <component>
  <source sha> <profile>` (`${TMPDIR:-/tmp}/hpcperf-l3-scratch/<component>/<workspace-
  root hash>/<source>/<profile>`; never a path shared across worktrees) while
  installs/logs stay under `.deps/`. Expect stale NFS file handles on `rm -rf`;
  rename then delete.

## Git rules (user-mandated, non-negotiable)

- **Commit messages never carry `Co-Authored-By`, `Claude-Session` or
  "Generated with Claude Code" trailers**, whatever the harness suggests.
- Commit locally only; **never push, never open a PR, never merge** unless the
  user asks in that turn. Never push `main`, never force-push, no `gh` on the
  node, never print tokens.
- Never `git add .`/`-A`. Add files by name. Never commit `.conda_env`, `.tools`,
  `_upstream/`, `.deps/`, `build/`, `level3/*/src`, `level3/*/deps`, `workspaces/`,
  binaries, tarballs or large data (`.gitignore` covers them, but symlinked
  `.conda_env`/`.tools` in worktrees are untracked -- leave them). Level 3 source
  artifacts (`*.tar.zst`) never enter git (no Git LFS either): they live in the
  maintainer's local staging (`$HPCPERF_ARTIFACT_STAGING`, outside the worktree)
  until the user publishes them; never upload/publish an artifact yourself.
- Source freezing (scheme 3, `level3/EXTERNAL_ARTIFACT_DESIGN.md`):
  `tools/freeze_benchmark_source.py level3/<app>` from the spec in
  `provenance/freeze_spec*.yaml` writes the artifact into the local staging and
  `provenance/source.lock*.yaml` (schema hpcperf-source-lock-2, `primary:
  {url: null, status: unpublished}` until published -- never invent a URL);
  inputs are committed blobs of pinned checkouts and sha256-pinned tarballs only
  -- never tar `.deps/` or a worktree; the scan fails on any credential-looking
  file/content; an UNEXPECTED difference against the validated tree stops the
  migration (declare artifacts in the spec, never edit source to make hashes
  match). Any source change = new `source_version` + new artifact.
- Materialize with `tools/prepare_benchmark.sh level3 <app> [--artifact FILE]`
  (cache `.artifacts/`); never let a build call it; a DIRTY tree is never
  overwritten without `--force-rematerialize`. Agents work in
  `workspaces/<run-id>/` (`tools/create_agent_workspace.sh`); validate agent
  iterations only through `tools/validate_workspace.sh`: exit 6 REFUSED
  (integrity: tampering / untrusted baseline; never a scientific result), 7
  BUILD_FAIL, 0/1/3/4 numerical as validate.sh; rc 3 is PENDING only for Nyx.
- Publication: provider = GitHub Release assets of this repo, first tag
  `level3-source-hpcperf-l3-v1-rc1` (prerelease). Never upload: the adapter
  `tools/artifacts/github_release_upload.sh` needs `HPCPERF_CONFIRM_UPLOAD=yes`,
  which only the user grants per run; locks stay `unpublished` until
  `tools/artifacts/remote_fetch_check.sh` (anonymous, clean clone, empty cache)
  passed. GEOS/ParMETIS never enter a release.
- One commit per application or infrastructure change, message = what/why with
  the measured facts. Branch names follow `CONTRIBUTING.md` (`level3/<app>`,
  `env/...`, `docs/...`).
- Worktrees: feature branches are developed in sibling worktrees
  (`../HPC-Performance-AI-b*`) of one repository; run `git worktree list` before
  assuming which branch a path is on, and start new work from `main`. `.deps/`,
  `build/`, `_upstream/` are per-worktree.

## Conventions per application (Level 2/3)

```
level3/<app>/
  src/, deps/   the ONLY application/benchmark-specific source input of build.sh (never committed; materialized from
                the external source artifact by tools/prepare_benchmark.sh; identity = source_tree_sha256 in
                benchmark.yaml / provenance/source.lock*.yaml)
  provenance/   freeze_spec, source.lock (schema 2), upstream.lock, patch_series, original_vs_baseline.diff,
                SOURCE_MANIFEST.json, LICENSES.md, equivalence.*, LOC.*, check_workspace.json
  benchmark.yaml   machine-readable contract (entries, inputs, references, identity). No optimization-scope file:
                the benchmark does not prescribe what an agent may modify; that is evaluation-protocol business
  fetch.sh      FREEZE-TIME ONLY: pinned upstream checkout into _upstream/ -- never called by build.sh
  build.sh      idempotent, stage-marked (.hpcperf-stage-done), per-profile, writes BUILD_INFO.txt + .hpcperf-l3-fingerprint;
                reads $HERE/src, $HERE/deps only; applies NO patch (the bundle is the patched baseline); builds that
                write into their source tree (SPECFEM3D, nekRS, DFT-FE, GEOS, CP2K toolchain) use a build-side copy
  run.sh        [CUDA] [args]; cases via HPCPERF_<APP>_CASE; modes smoke|strong|weak; writes run_manifest.txt
  validate.sh   [CUDA]; HPCPERF_GPUS=N; prints the criteria and the verdict; exit 0 PASS, 1 FAIL,
                3 PENDING (Nyx heat/cool I_R_CHECK_PENDING), 4 UNSUPPORTED_LAYOUT (Nyx) -- only 0 is a pass
  <app>_check.py  the numeric checker (uses level3/tools/l3_check.py: require_finite, ValidationError)
  patches/      *.patch with header: source, rationale, conditions, impact, verification, class
  README.md     provenance, versions, node adaptations, cases, criteria, RESULTS with dates
```

- Profiles (every application since 2026-09-15): ONE frozen source tree
  `level3/<app>/{src,deps}` (never copied per backend) and ALL generated state per
  backend/profile, `.deps/level3/<app>/<profile>/{src,build,install,logs,cache}` +
  `build/level3/<app>/<profile>/`, via `l3_paths_profile <app> <profile> <backend>`
  (`level3/tools/l3_common.sh`; the legacy shared `l3_paths` no longer exists). A
  profile must name its backend (`cuda`, `hip`, `hypregpu.cuda`,
  `cuda132-gcc142-ompi5010`, ...); derive it with `l3_backend_profile <APP> <backend>
  [variant]` identically in build/run/validate; `HPCPERF_<APP>_PROFILE` overrides; a
  profile/BACKEND conflict is refused before any directory is created; run.sh gates on
  the profile's own fingerprint (`l3_fingerprint_expect_backend`); never read
  `.deps/level3/<app>/install` (pre-migration state). Scratch that must live outside
  the worktree (CP2K toolchain, QMCPACK LLVM) comes from `l3_local_scratch_dir
  <component> <source sha> <profile>` (workspace-root hash / source / profile under
  `${TMPDIR:-/tmp}/hpcperf-l3-scratch/`), never from a name shared across worktrees. Runs under
  `.../run/<case>.<mode>.np<N>[.t<T>]/`, dry-runs under `.../run/.dryrun/` (never
  touch real results). See `level3/PROFILE_ISOLATION.md`.
- `l3_common.sh` helpers you should reuse rather than reinvent:
  `l3_isolate_build_env` (strip Level 2 prefixes), `l3_clean_conda_build_env`
  (clear conda CFLAGS/LDFLAGS/AR/CMAKE_GENERATOR and `C_INCLUDE_PATH`/`LIBRARY_PATH`
  for system-GCC builds), `l3_binary_backend_check` (cuobjdump archs, works for
  static cudart), `l3_rundir`, `l3_run_id`, `l3_manifest`, `l3_fingerprint_*`,
  `l3_scale_mode`, `hpcperf_ranks`, `hpcperf_topology`, `hpcperf_forbid_args`.
- Registered inputs (since 2026-09-21; every active benchmark since 2026-09-22 -- 45 Level 1 (50 until the Kokkos Kernels ports and NPB is were removed 2026-11-24),
  26 Level 2 (PENNANT since 2026-10-20, Nekbone since 2026-10-21), 13 Level 3 (VPIC, PIConGPU and Cholla since 2026-10-21); the LAMMPS ReaxFF inputs run on the separate `reaxff.cuda` profile
  via `HPCPERF_LAMMPS_VARIANT=reaxff`; Level 1 performance inputs since 2026-11-24 = three size tiers s / m / l per
  benchmark -- device footprint ~8 / 64 / 192 MiB, `tiers:` block, 150 inputs x versions = 195 cases, platform-independent,
  tools/inputs/README.md "Size tiers"): each benchmark carries `inputs.yaml` (schema
  `hpcperf-inputs-1`, read by `tools/inputs/hpcperf_inputs.py`; ids defined by workload
  content, source kind upstream-file / upstream-parameterized / derived / custom, the
  benchmark's OWN timer scope -- or `timing.kind: none` + NEEDS_TIMING_SUPPORT when stdout has
  no usable timer, optionally overridden per input -- baseline quantities + comparison rule,
  and a `coverage` block: MULTI_INPUT (>= 2 runnable inputs) / SINGLE_INPUT (exactly 1, with the
  reason) / BLOCKED (<= 1, with the concrete blocker); compile-time inputs carry
  `input_form: compile-time` + `build_config` and are materialized as separate build
  directories (NPB classes via `tools/inputs/npb_materialize_class.sh`, miniWeather via
  `HPCPERF_MINIWEATHER_BUILD_TAG`). Selection only through the benchmark's selector variable
  (`HPCPERF_<APP>_INPUT`; Quicksilver / SHAW / SW4lite: `HPCPERF_<APP>_INPUT_ID`) applied by
  `tools/inputs/hpcperf_input_selector.sh` in every Level 2/3 run.sh; run.sh refuses an id
  together with the knobs/args it would override and the default command stays unchanged.
  `tools/inputs/hpcperf_inputs_audit.py` generates the per-benchmark coverage audit. `measure` = 1 warm-up + N runs
  with the native timer (never wall time as main compute). `compare` exit 0 only for verdict
  PASS (every REQUIRED quantity verified AND the workload identity of baseline and candidate
  established -- measured `workload`, evidence-migrated, or an upstream reference bound to the
  input); 3 = INCOMPLETE (a required quantity still `record`, or identity not established),
  1 = FAIL, 2 = refused (other input/benchmark/workload or same file); diagnostic quantities
  may stay `record`; tests in
  `tools/inputs/tests/run_all.sh`. See `tools/inputs/README.md`.
- Launch only through `level2/tools/hpcperf_mpi_launch.sh --gpus N
  [--cpus-per-rank C] --bind wrapper -- <exe> ...`: one MPI rank per GPU, per-rank
  `CUDA_VISIBLE_DEVICES`, nvidia-smi audit ("N verified, 0 mismatch, 0
  unverified" is required evidence). Interface: `HPCPERF_GPUS=N|all`,
  `HPCPERF_NODES`, `HPCPERF_GPUS_PER_NODE`, `HPCPERF_CPUS_PER_RANK`,
  `HPCPERF_SCALE_MODE=smoke|strong|weak`, `HPCPERF_SITE_PROFILE`,
  `HPCPERF_DRY_RUN=1`, `HPCPERF_GPU_BACKEND=CUDA|HIP` (default CUDA; HIP counts
  devices with rocminfo and drops the CUDA-only MCA hook -- untested here).
  Requested GPUs == used GPUs; a rank count that cannot
  partition the problem is **refused**, never silently changed; 8/40/80 GPUs
  exist only as HYPOTHETICAL dry-runs (`HPCPERF_NODES=N/4`).
- Do not move the common runtime, do not refactor the launcher for an app;
  extend it only with tests in `level2/tools/tests/run_all.sh`.
- Regression campaigns never overwrite historical results: set
  `HPCPERF_L3_RUN_SUBDIR=run.regress-<sha>` (every run.sh/validate.sh builds its
  run directories under `build/level3/<app>/<profile>/$L3_RUN_SUBDIR`).
- Agent runs: `tools/create_agent_workspace.sh level3 <app> <run-id>
  [--link-prebuilt-deps]` -> `workspaces/<run-id>/level3/<app>/` (real copy of
  src/deps writable, everything else protected by the trusted baseline hash (chmod is best effort), harness copied to the workspace root,
  environment symlinked); `tools/check_workspace.py` must PASS before iteration 0;
  never point an agent at the canonical `level3/<app>`; never symlink src/deps
  back to it. Build outputs of a workspace stay under `workspaces/<run-id>/`.
- Any tool that records its process environment (CP2K's toolchain installer,
  nsys/ncu, env-logging build systems) runs through `l3_clean_env_exec` /
  `level3/tools/l3_clean_env.sh` (allow-listed `env -i` plus a credential
  deny-rule that beats the allow-list): the login shell carries credentials that
  must never land in a `declare -x` dump or a profiler report. Never print a full
  `env` into a log; report variable names only. For **Level 3** the common
  launcher/run.sh path itself is still NOT wrapped: profile a Level 3 run only
  through `tools/timing/measure_level3.sh` (its engine starts every run from its own
  self-contained allow-list plus deny rule; it does not use the Level 3 helpers),
  never with a bare nsys/ncu around run.sh.
- Queues: run every step through `l3_run_recorded <rc-file> <label> -- cmd`
  (records the exit code, never aborts), classify with `level3/tools/l3_verdict.py`
  (PASS / PENDING / UNSUPPORTED_LAYOUT / FAIL / MISSING). Exit 3 and 4 are never
  PASS and never enter a performance summary; report their counts separately.

Level 2 specifics (mini-apps; the tree above is Level 3's):
- Upstream source is vendored byte-identically in git (`src/UPSTREAM_SHA256SUMS`
  where a stand-alone driver was extracted, e.g. MiniEM); `build.sh [CUDA|HIP]`
  passes the backend to the upstream build system, products go to
  `build/level2/<app>/<cuda|hip>`. The root `.gitignore` rule `build/` also
  matches upstream directories named `build/`: re-include them explicitly
  (`!level2/<app>/.../build/`) -- `level2/tools/tests/test_vendored_completeness.sh`
  fails when a needed vendored file is missing from a clean clone.
- Framework dependencies come from `setup_level2_deps.sh` into
  `.deps/install/<dep>` (pins = tags or 40-hex commits, `.hpcperf-built` /
  `.hpcperf-fingerprint` markers, `HPCPERF_DEPS_SEED_DIR` for local seeds);
  MiniEM needs `setup_level2_deps.sh trilinos` (~30 min, Kokkos 5.2.1 develop pin,
  Zoltan2 for MueLu at >1 rank, netCDF + gtest TPLs from conda). GAMESS RI-MP2
  needs an environment-provided NVIDIA HPC SDK `nvfortran` (not conda).
- validate.sh runs at `HPCPERF_GPUS=1` by default; upstream ctests that call
  `mpirun -np 2` themselves need the PRRTE slot relaxation as a command-local
  `env` (Branson pattern), never an export.

Runtime measurement (Level 1, 2 and 3) lives in `tools/timing/`, self-contained
(bash + python stdlib + an optional profiler; it reads nothing from `level2/tools` or `level3/`).
Design, changed files and extension interfaces: `tools/timing/DESIGN.md`.
- The measured time is the **ROI** (region of interest) the sources mark with
  `tools/timing/roi/hpcperf_roi.h` (C/C++; Fortran module + C shim; Python twin):
  after set-up and warm-up, before verification and final output; bulk output and
  in-loop checks are carved out with `HPCPERF_ROI_EXCLUDE_*`. **Level 1 since
  2026-11-09** ("Level 1 rule" in `tools/timing/roi/README.md`): from the input in host
  memory to the checked result in host memory (device set-up, uploads and the result
  copy-back inside; `cudaFree(0)` before BEGIN + `CUDA_MODULE_LOADING=EAGER`; no in-process
  warm-up -- upstream warm-ups removed; since 2026-11-24 every Level 1 benchmark is a frozen driver plus
  `cuda/impl/<version>.cu` implementations, one ROI entry around `impl_run`, no excludes, no upstream timers;
  several implementations of one task = one executable per version, inputs.yaml `versions`). All 45 Level 1
  benchmarks (CUDA + HIP sources) and all 26 Level 2 apps carry markers (Level 2 as PURE
  INSERTIONS; Level 1 CMake include path; Level 2 `build.sh` exports `CPATH`). A
  no-op unless `HPCPERF_ROI_LOG` is set or a profiler is injected, so ctest and
  validate.sh are unchanged. Placement rule: `tools/timing/roi/README.md`. A new
  app without markers fails `tools/timing/tests/run_all.sh` and measures `roi_missing` (FAIL).
- **Level 3 has no markers**: its measured region is each application's OWN loop
  timer, defined with source citations in `tools/timing/apptimers.py` (same record
  schema, `roi.source = "app_timer"`; a missing timer is `app_timer_missing`, never
  the process wall clock). QMCPACK runs with `--enable-timers=medium`, DFT-FE with
  `VERBOSITY = 1` (both output-only, `validate.sh` PASS at 1/2 GPUs; DFT-FE's
  `REPRODUCIBLE OUTPUT = true` must stay -- it also fixes numerics). Timing inputs
  (`cases/level3_cases.tsv`, 2 GPUs) are larger than smoke; only QMCPACK's and
  DFT-FE's have numerical acceptance (`verify_vs_roi = none` + caveat for the rest).
  Without markers the profiled run is whole-process context, except WarpX (its
  TinyProfiler's NVTX range `WarpX::Evolve()`). QMCPACK is NOT profiled by default
  (`cases/level3_apps.tsv` profile = no: 24 GB trace, ~55 of the sweep's 100 min for a
  5-min run; `--profile-all` overrides). Runs write under
  `build/level3/<app>/<profile>/run.timing-<run id>-*`.
- Protocol: Level 1 1 warm-up + 5 clean + 1 profiled; Level 2 1 warm-up (discarded) + 3 clean + 1 profiled;
  Level 3 0 warm-up + 3 clean + 1 profiled (QMCPACK unprofiled), headline = median, no adaptive extension.
  The headline `roi_wall_s` comes from the CLEAN runs (the markers' own log, no
  profiler); the profiled run only gives device activity clipped to the same
  markers. FOMs (16 of 26 Level 2 apps; the other 10 BLANK) are read from the clean run.
- Level 1 refusals (since 2026-11-24, tools/timing/README.md "Level 1: what is refused before a run"):
  a binary older than any of its build inputs (sources, `level1/hpcperf_level1_flags.cmake`, the ROI /
  golden headers; NPB class copies also against their `materialize_manifest.json`) is `stale_binary`,
  never measured (`tools/timing/buildcheck.py`); the case-table mode needs `--build-root` (the old
  default `build/all` held pre-rule binaries); `--registry` + `--build-root` and `--backend HIP` are
  refused; every run takes a per-GPU lock (`build/timing/.locks`) and refuses a foreign compute process
  (`gpu_busy`); an ROI that never ends is `roi_unterminated`, not a 0 s sample. Records carry `roi_rule`,
  `build_flags_sha256` and `git_dirty_hash`, and "vs previous" never chains runs of different rules or flags.
- Cases: `tools/timing/cases/*.tsv` via `cases.py`; identity (level, app, case,
  platform); sweeps `NAME=a|b`; an input variable set in your shell but not declared
  by the case is REFUSED. Hardware neutrality: collector adapters
  (`collectors/`: `nvidia_nsys` verified, `none` everywhere, `amd_rocprofv3` and
  `tpu_xprof` INTERFACE ONLY), neutral categories, null (not observable) is never 0,
  conformance probe per platform (`probes/conformance/`, record in `platforms/`).
- nsys wraps `run.sh` from the OUTSIDE: 20 of 24 end in `exec`, and a profiler
  inside the launcher's wrapper breaks the nvidia-smi pid join and makes every rank
  `unverified`. nsys cost (measured, whole-process protocol): a fixed 2.9-6.9 s plus
  ~6.5-13 us per CUDA API call, mostly OUTSIDE the application (quicksilver's `main`
  grew 8.9% while the command grew 1.7x) -- which is why the headline is clean.
  No `--cuda-memory-usage` (MiniEM SIGSEGV in cudaFreeAsync).
- Results go to `results/timing/`, raw evidence to `build/timing/` (both git-ignored):
  **never commit raw evidence, JSON or CSV**. Every measurement (and `summarize.py`)
  regenerates the web page `results/timing/report/`; the ONE measurement output that
  may be committed is the rendered snapshot `docs/timing/` (`tools/timing/report.py
  --publish`), and only when the user wants it shown. `bash tools/timing/tests/run_all.sh`
  is CPU-only. Formats: `tools/timing/SCHEMA.md`.

## Correctness oracle: frozen golden references (since 2026-10-26)

Details: `tools/golden/README.md` (workflow, tolerance budget, Known limitations), `tools/golden/DISTRIBUTION.md`.
- **What it is.** Each registered input of 38 Level 1 benchmarks, Kripke and ExaCMech has a frozen B200 reference
  `level<N>/<b>/reference/<input>.json` (schema `hpcperf-golden-1`, committed: workload identity, frozen rule, sha256,
  `d0`, `tol_effective`, provenance); tolerance-compared bytes live in the content-addressed store
  `$HPCPERF_GOLDEN_STORE` (default `.golden-store/`, git-ignored). Nyx [3] uses `level3/nyx/nyx_reference.py` the same
  way; Branson / Remhos / hipBone / Nekbone validate against committed frozen values.
- **Retrieve.** A fresh clone has no store, and every tolerance-rule check FAILs with "golden blob ... missing" (never a
  fallback): `python3 tools/golden/golden_artifacts.py fetch [level1/<b> ...]` (until the bundles are published:
  `fetch --from $HPCPERF_ARTIFACT_STAGING/golden`), then `golden_artifacts.py verify`.
- **Normal runs.** ctest (`hpcperf_golden.py run`), `tools/inputs/hpcperf_inputs.py check` and default `validate.sh`
  capture the outputs (`HPCPERF_GOLDEN_DUMP`) and compare them with the committed, unmodified reference
  (`hpcperf_golden.py check`); no CPU reference runs, and measurements never capture or compare.
- **CPU references** run only offline with `HPCPERF_CPU_REFERENCE=1`: inside `hpcperf_golden.py make` (the one-time
  validation of a new reference) or a deliberate offline `validate.sh`. Never in ctest, registry checks, `tools/timing`
  (a reserved case variable) or an agent loop.
- **Regenerate** only after a justified baseline correction (a class D fix with independent evidence, or an owner-approved
  criterion change): commit the source fix alone, rebuild, then `hpcperf_golden.py make <bench_dir> <input> --replace
  --reason "<what changed, the evidence>"` (refuses a dirty benchmark dir or golden tool; records `replaces`), commit the
  references separately, re-pack (`golden_artifacts.py pack --staging $HPCPERF_ARTIFACT_STAGING/golden`), check
  `lock-check` CURRENT and commit the lock. Nyx: `nyx_reference.py freeze --replace --reason` (validate.sh freeze mode).
  Metadata or documentation changes never justify regenerating numbers.
- **Never silently replace a reference.** It is the oracle: re-making it from the current build would accept whatever
  that build computes and hide the regression it should catch. `check` refuses a modified or uncommitted reference and a
  rule changed after freezing; references record their `git_head`, so never squash or rebase the history they name.
- **Integrity and provenance.** `golden_artifacts.py verify` / `lock-check` (blob and bundle sha256 and sizes),
  `hpcperf_golden.py status`, `tools/golden/hpcperf_golden_audit.py` (exit 1 on a HARD finding). Provenance records GPU
  model, driver, compute capability, CUDA, `git_head`, binary and tool sha256 and the CPU validation's pass line and log
  sha256 -- no host name, GPU UUID or absolute path (`tools/golden/scrub_provenance.py verify` proves a scrub
  changed only those fields). Uploading bundles needs the user's explicit `HPCPERF_CONFIRM_UPLOAD=yes`.

## Validation principles

- Official small scientific workflows (upstream decks, verbatim or with a
  documented derivation), never library unit tests as "the benchmark"; unit
  tests are dependency probes and are reported as such.
- Criteria are fixed **before** the runs, taken from upstream's own test
  definitions where they exist (regtest tolerances, `check_scalars.py`,
  geos-ats metrics, `fcompare` tolerances ...) and cross-checked against
  upstream's published baselines/references first. If a criterion turns out to
  be misread, fix it before the run and record the correction in the README.
- FAIL on: non-zero exit, timeout, NaN/Inf, incomplete output, missing GPU
  evidence, launcher audit mismatch, stale results. Correctness at N GPUs =
  official reference **and** consistency with the 1-GPU run. GPU evidence must
  be more than "links libcudart" (device timers, offload banners, audit).
- Every new checker gets negative tests (`level3/tools/tests/test_l3_validators.sh`,
  `level3/tools/tests/run_all.sh`).
- Record failed attempts (archive under `.deps/.../ATTEMPT-*`, README section),
  the real cause, and what remains open. Timing numbers from problems too small
  to scale are "completeness records", not scaling results -- say so.

## Change policy

- No kernel, algorithm, precision, solver-placement or tolerance changes in
  upstream code. Patch classes: A none, B build-system, C node adaptation
  (no patch, in build.sh), D minimal source back-port/fix with upstream
  provenance, E anything else (forbidden without the user).
- Prefer stable releases with the upstream-documented dependency combination;
  a `develop` snapshot needs a fixed SHA and a written reason (see GEOS).
- Native builds; Spack is rejected per app for recorded reasons (recipes cap
  `cuda_arch` at 90, inert GPU variants, 2025-05 local Spack).

## Pitfalls that cost hours (keep them in mind)

Shell / process
- The login shell **exports a `grep` shell function** into child processes
  (`l3_common.sh` does `unset -f grep`; use `/usr/bin/grep` in ad-hoc commands).
- `pkill -f`/`pgrep -f` self-kill the calling shell (exit 144) whenever the
  pattern text also appears later in the same command line -- kills go in their
  own command. Never edit a script and launch it in the same response.
- Under `set -e -o pipefail` an empty `grep` inside `$( ... )` aborts the script
  silently (`cuobjdump`, `ls -d missing`, log parsing): wrap with
  `{ cmd || true; }`.
- Background task output is buffered by `grep`; read progress from run dirs,
  manifests and logs, not from the task file. Serialize GPU jobs through a lock
  (atomic `mkdir`), never let two GPU workloads share devices unknowingly.

Conda environment leaks
- Conda exports `CFLAGS/CXXFLAGS/LDFLAGS` (`-march=nocona`, `-isystem`,
  `-Wl,--disable-new-dtags -rpath <conda lib>`), `AR`, `CMAKE_GENERATOR=Ninja`,
  `C_INCLUDE_PATH`/`LIBRARY_PATH` with foreign envs; MPI wrappers add the conda
  rpath first. Consequences seen: CP2K linked to the conda pthreads OpenBLAS
  (needed `CP2K_BLAS_VENDOR=CUSTOM` + rpath order + ldd guard), GEOS picked a
  32-bit `metis.h` from the conda include dir (put TPL `-I` first), nekRS took
  `$AR` as the archive command. Clear them for system-GCC builds.
- Conda `mpif90` needs `OMPI_FC=/usr/bin/gfortran`; mixed GCC13/gfortran14 LTO
  needs `-fno-lto`; conda GCC links PIE (Fortran objects need `-fPIC`); conda's
  cmake activation replaces a user `CMAKE_PREFIX_PATH`.
- OpenBLAS 0.3.30 misdetects the Xeon 8570 (`TARGET=SAPPHIRERAPIDS`); the
  node's zlib-ng CMake package references a missing `libz.a`
  (`-DCMAKE_IGNORE_PATH=/usr/lib64/cmake/ZLIB;/lib64/cmake/ZLIB`).

CUDA 13.2 / Blackwell
- cicc unrolls thread-strided FEM loops into huge PTX on sm_100 (MFEM
  `-Xcicc=-O1` patch, Laghos `MFEM_UNROLL(1)`; GEOS' heaviest TU takes ~26 min).
- Removed APIs: `cudaDeviceProp::memoryClockRate` (BLT smoke test back-port),
  Thrust 3.2 header changes in older hypre (nekRS patches). RAJA 2026.07's AVX2
  tensor layer does not compile under nvcc 13.2 + GCC 14 (`RAJA_ENABLE_VECTORIZATION=OFF`).
- Pinned submodules may not know sm_100 (Nyx's AMReX pin drops SM>=10):
  check `cuobjdump` archs of every built library, don't trust the flag.
- LLVM >= 21 builds the NVPTX device runtime only via
  `LLVM_RUNTIME_TARGETS=...;nvptx64-nvidia-cuda`; official LLVM binaries ship no
  offload runtime. QMCPACK on this stack uses ~320 MB device memory per walker
  (open issue): keep <= 300 walkers/GPU.

Level 3 build scripts
- `l3_fingerprint_text` hashes patch FILES: pass `$HERE/patches/<name>`, never the
  bare basenames from the lock (SPECFEM3D/nekRS aborted on their first rebuild).
- A `build.sh` must work on an empty profile tree: never read install-layout facts
  (RPATH dirs, a library path) before the stage that creates them (CP2K did, and
  could only re-run on top of an existing toolchain).
- Tpetra/Kokkos apps hang at >1 rank when Open MPI reports CUDA-aware device
  buffers through smcuda on this site: MiniEM runs with
  `TPETRA_ASSUME_GPU_AWARE_MPI=0`.
- The site NVIDIA HPC SDK's shipped `localrc` targets a GCC 8 that RHEL 10 no
  longer has: generate a per-user one (`makelocalrc -gcc /usr/bin/gcc ... -x -d
  <dir>`, `NVLOCALRC=<dir>/localrc`) before using `nvfortran`.

Build systems
- GEOS `scripts/config-build.py` **deletes an existing build tree**; configure
  once, reconfigure with plain `cmake -D... -C hostconfig` (`-D` before `-C`);
  forced cache entries need `cmake -U`. DBCSR's cmake breaks inside a git
  worktree (`.git` file) -- build on scratch. dftfe's `p4est-setup.sh` hardcodes
  Cray wrappers. ELPA's configure needs `-march=native` and ScaLAPACK paths in
  `LDFLAGS`; its analytic test programs print "Maximum error in
  eigenvalues/eigenvectors" (limits 5e-14 / 6e-10), not residual/orthogonality.
- Restart/HDF5 comparisons: a GPU build stores LvArrays with another
  `__permutation__` than a CPU baseline; compare logical arrays (geos-ats
  `permute_array`). Compile-time GPU defaults (GEOS `LinearSolverParameters`)
  legitimately differ from CPU baselines -- report, don't gate.
- AMReX `particle_compare` cannot compare across rank counts and exits 0 on
  FAIL; WarpX 26.09 uses CODATA 2022; single-node smcuda GPU-aware MPI is 3x
  slower for WarpX but 2.5x faster for LAMMPS -- record, don't generalise.

## Current state (2026-09-15)

- Level 1: 45 benchmarks (the 4 Kokkos Kernels ports and NPB is removed 2026-11-24); 45/45 CUDA validated
  before the 2026-11-24 switch to the uniform Level 1 build flags (`level1/hpcperf_level1_flags.cmake`:
  one flag set for every benchmark incl. CUDA `-use_fast_math`, no OpenMP, no per-benchmark flags --
  a speed-up must come from the application, never from flags); re-validation under those flags
  pending (ctest per benchmark directory; the aggregate `cmake -S level1` configure has no top-level
  `enable_testing()`).
- Level 2: 25/25 CUDA single-GPU working/validated on dgx003 (PENNANT added 2026-10-20; clean-clone
  protocol, 2026-09-15). 11 applications (amg2023, branson, cloverleaf,
  examinimd, exampm, haccabanapm, kripke, laghos, remhos, tealeaf, miniem) are
  the subset with verified 4-rank x 4-B200 single-node multi-GPU correctness.
  Comb, Quicksilver, SW4lite and GAMESS RI-MP2 have MPI execution paths but
  1-GPU validation only so far; hipBone and miniWeather have MPI paths without
  a verified multi-GPU result yet. MiniEM is validated (Trilinos built by
  `setup_level2_deps.sh trilinos`). GAMESS RI-MP2 needs an environment-provided
  NVIDIA HPC SDK `nvfortran` (not in the conda env; on dgx003 the site 25.7
  install with a per-user `makelocalrc` for GCC 14; CUDA arch auto-detected).
  HIP: untested everywhere (no ROCm). Status: `level2/README.md`,
  `level2/SCALEOUT_AUDIT.md`.
- Level 3: 11 applications -- VPIC added 2026-10-21 on branch level3/vpic, 10 in `main` (PR #5 source freeze, PR #8 backend/
  profile isolation of generated state); source artifacts published as
  `level3-source-hpcperf-l3-v1-rc1` and anonymously verified;
  `tools/prepare_benchmark.sh level3 <app>` materializes `src/` + `deps/`.
  CUDA validated at 1/2/4 GPUs as documented per application in
  `level3/README.md` / `benchmark.yaml`; Nyx heat/cool I_R remains PENDING
  (rc 3, never a pass); GEOS retired; HIP UNTESTED; multi-node
  BLOCKED/UNVERIFIED; 8/40/80 GPUs are dry-run plans only. Never write
  "Level 3 fully accepted" or "all tests PASS".
- Remote (`origin`): `main` is the canonical entry point and contains the
  completed Level 1/2/3 bring-up infrastructure. Historical bring-up branches
  (`level2/miniapps`, `level3/apps`, `level3/full-apps-bringup`,
  `level3/second-batch-bringup`, `level3/source-freeze`, ...) are development
  provenance, not entry points: start new work from `main`.
- Open items (follow-ups, none resolved): Nyx I_R (CPU-vs-CPU and GPU-vs-GPU
  repeats at the original configuration, independent tolerance comparison);
  GEOS compositional-flow/well unit tests (retired application; modules
  UNVERIFIED); QMCPACK per-walker device memory / cuSOLVER (<= 300
  walkers/GPU); numerical acceptance of strong/weak runs; multi-node and HIP;
  2+/4-GPU validation of Comb/Quicksilver/SW4lite/GAMESS RI-MP2 and multi-GPU
  decks for hipBone/miniWeather; wrapping the common Level 3 run.sh/launcher path
  itself in the clean environment (Level 1/2/3 timing and profiling go through
  `tools/timing/`, which is wrapped); Level 2 multi-rank
  timing (this allocation exposes one GPU, so it is UNVERIFIED); the site's device-buffer (smcuda) MPI path that hangs Tpetra
  (MiniEM runs with `TPETRA_ASSUME_GPU_AWARE_MPI=0`).

## Reporting

The user writes Chinese; answer in Chinese, keep file contents/commit messages
in English. A final report per round lists: what was completed per app; exact
versions/environment/build strategy; measured 1/2/4-GPU results with the
criteria; GPU compute/communication paths; private Toolkit/compiler
exceptions; strong/weak/size-sweep definitions and status; 40/80 dry-run and
multi-node boundary; patches, real failure causes, unfinished items; where the
raw logs/manifests/fingerprints are; local commits and the decisions needed
from the user. State failures plainly with their cause; never soften a FAIL.
