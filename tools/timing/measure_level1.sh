#!/usr/bin/env bash
# measure_level1.sh -- measure the region of interest (ROI) of Level 1 benchmarks.
#
#   tools/timing/measure_level1.sh --registry all                       # every registered input (its own executable)
#   tools/timing/measure_level1.sh --registry --dry-run all             # the plan, with each executable's build check
#   tools/timing/measure_level1.sh --build-root <tree> daxpy all_pairs_distance/n20000   # the case tables
#
# Selection: all | <benchmark> | <benchmark>/<case>; a benchmark with versions (inputs.yaml `versions:`) has one case per
# version, <case>@<version> (registry: <input_id>@<version>): <benchmark>/<case> selects every version of the case,
# <benchmark>/<case>@<version> one -- each runs its own executable, versions are never pooled. Cases: tools/timing/cases/level1*.tsv (case-table mode,
# needs --build-root: an aggregate Level 1 build tree `cmake -S level1 -B <tree>` built from the current
# sources -- there is no default) or, with --registry, cases/level1_registry.tsv (the registry names each
# input's executable; --build-root is refused there).
#
# Stale binaries are refused: a case whose executable is older than one of its build inputs (level1/<b>
# sources, CMakeLists.txt, headers, data; tools/timing/roi/hpcperf_roi.h, tools/golden/hpcperf_golden.h,
# level1/hpcperf_level1_flags.cmake) -- or, for an NPB class build, whose source copy differs from level1/<b>
# -- is not run (status stale_binary; tools/timing/buildcheck.py). The dry run prints each case's verdict.
#
# Isolation: every run (warm-up, clean, profiled) holds an atomic per-GPU lock (build/timing/.locks) and
# starts only when nvidia-smi shows no other compute process on the visible GPUs (else status gpu_busy);
# without nvidia-smi that check is recorded as unavailable and caveated, never as a pass.
#
# Protocol per case (tools/timing/lib/engine.sh has the details):
#   1 warm-up run (discarded) + N clean runs (ROI timed by the markers, no profiler)
#   + 1 profiled run (device activity clipped to the same markers).
# The measured time is the ROI (Level 1 rule, tools/timing/roi/README.md): from the input in host
# memory to the checked result in host memory -- device allocation, uploads, the computation and the
# result copy-back inside; process start-up, the device context (cudaFree(0) before BEGIN, modules
# loaded with it under CUDA_MODULE_LOADING=EAGER) and verification outside; no in-process warm-up.
# No CPU reference runs in a measurement: the benchmarks skip it
# unless HPCPERF_CPU_REFERENCE=1 (tools/golden; never passed through the clean environment,
# a reserved name for cases), and correctness is the separate golden check (tools/golden).
# HPCPERF_SKIP_VERIFY=1 is still set: it switches off the checks that are not CPU references
# (binary_search's verify()) outside the ROI, and also lud's upstream
# host recomposition, which runs only with HPCPERF_CPU_REFERENCE=1 anyway (lud's default check, the
# residual of the captured factors, is a separate post-run step a measurement never runs).
#
# Options
#   --build-root DIR    Level 1 build tree of the case-table mode (required there, no default; refused with --registry)
#   --clean-runs N      clean runs per case (default 5)
#   --warmup N          discarded warm-up runs (default 1)
#   --no-profile        no profiled run (ROI time only)
#   --collector NAME    auto (default) | nvidia_nsys | none
#   --backend B         CUDA (the only one: no HIP executable is registered for Level 1, HIP is refused)
#   --lock-wait S       seconds to wait for a GPU lock another measurement holds before gpu_busy (default 3600)
#   --keep-verify       do not set HPCPERF_SKIP_VERIFY (only the non-CPU-reference checks then run)
#   --raw-root DIR      raw evidence root (default build/timing)
#   --results-root DIR  records, CSVs and the web page (default results/timing)
#   --no-summary        skip the summarize + report step after the runs
#   --no-bind-probe     do not inject probes/bindprobe.c (the placement record of each run)
#   --dry-run           print what would run
#   --registry          measure the registered inputs (level*/<app>/inputs.yaml via the generated
#                       cases/level1_registry.tsv; SELECT = all | <app> | <app>/<input_id>)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# every protocol variable the engine reads is set here, never taken from the caller's environment
LEVEL=1 CLEAN_RUNS=5 WARMUP_RUNS=1 PROFILED_RUNS=1 SKIP_VERIFY=1 DRY_RUN=0 REGISTRY=0 BIND_PROBE=1
COLLECTOR=auto BACKEND=CUDA BUILD_ROOT="" ENV_SCRIPT="" RAW_ROOT="$REPO/build/timing"
RESULTS_ROOT="$REPO/results/timing" SUMMARIZE=1 FORCE_PROFILE=0 PROFILE_TIMEOUT_FACTOR=3 BIND_POLICY=explicit
LOCK_DIR="$REPO/build/timing/.locks" LOCK_WAIT_S=3600 NVIDIA_SMI=nvidia-smi
SELECT=()
die() { echo "measure_level1: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
    case "$1" in
        --build-root)  BUILD_ROOT="${2:?}"; shift 2 ;;
        --clean-runs)  CLEAN_RUNS="${2:?}"; shift 2 ;;
        --warmup)      WARMUP_RUNS="${2:?}"; shift 2 ;;
        --no-profile)  PROFILED_RUNS=0; shift ;;
        --collector)   COLLECTOR="${2:?}"; shift 2 ;;
        --backend)     BACKEND="${2:?}"; shift 2 ;;
        --keep-verify) SKIP_VERIFY=0; shift ;;
        --raw-root)    RAW_ROOT="${2:?}"; shift 2 ;;
        --results-root) RESULTS_ROOT="${2:?}"; shift 2 ;;
        --no-summary)  SUMMARIZE=0; shift ;;
        --no-bind-probe) BIND_PROBE=0; shift ;;
        --dry-run)     DRY_RUN=1; shift ;;
        --registry)    REGISTRY=1; shift ;;
        --lock-wait)   LOCK_WAIT_S="${2:?}"; shift 2 ;;
        -h|--help)     awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "${BASH_SOURCE[0]}"; exit 0 ;;
        -*)            die "unknown option '$1' (try --help)" ;;
        *)             SELECT+=("$1"); shift ;;
    esac
done
[ "${#SELECT[@]}" -gt 0 ] || die "give a selection: all, <benchmark> or <benchmark>/<case> (try --help)"
case "$CLEAN_RUNS" in ''|*[!0-9]*|0) die "--clean-runs must be a positive number" ;; esac
case "$WARMUP_RUNS" in ''|*[!0-9]*) die "--warmup must be a number" ;; esac
case "$LOCK_WAIT_S" in ''|*[!0-9]*) die "--lock-wait must be a number of seconds" ;; esac
[ "$BACKEND" = CUDA ] || die "--backend $BACKEND: Level 1 measures CUDA executables only -- no HIP executable is registered (HIP is UNTESTED)"
if [ "$REGISTRY" = 1 ]; then            # registry cases name their own executables
    [ -z "$BUILD_ROOT" ] || die "--build-root is not used with --registry (the registry names each input's executable); drop it"
else
    # no implicit default: the build trees found lying around (build/all, build/gcc13: 2026-09) predate the
    # Level 1 ROI rule of 2026-11-09; a measurement names the tree it measures
    [ -n "$BUILD_ROOT" ] || die "pass --build-root <Level 1 build tree> (no default), or measure the registered inputs with --registry"
    [ -d "$BUILD_ROOT" ] || die "no Level 1 build tree at $BUILD_ROOT"
    BUILD_ROOT="$(cd "$BUILD_ROOT" && pwd)"
fi
# shellcheck source=lib/engine.sh
. "$HERE/lib/engine.sh"
engine_main "${SELECT[@]}"
