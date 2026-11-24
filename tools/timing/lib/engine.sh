# tools/timing/lib/engine.sh -- the measurement engine shared by measure_level1.sh,
# measure_level2.sh and measure_level3.sh. Sourced, not executed. The front-end sets the
# protocol variables below, then calls engine_main with the case selection.
#
# What one case costs, and why (the ROI is the unit of measurement):
#   WARMUP_RUNS    whole-process runs, discarded (first-touch file and JIT caches)
#   CLEAN_RUNS     no profiler; the ROI markers log their own timestamps
#                  (HPCPERF_ROI_LOG) -> the headline ROI wall time, the FOM, the audit
#   PROFILED_RUNS  0 or 1; the collector wraps the run -> the device picture, clipped
#                  to the same markers by the analysis
# Every run starts from `env -i` with an allow-list: profilers record the whole process
# environment into their reports (measured with nsys: 349 variables incl. session
# tokens from a login shell, 101 with the allow-list).
#
# Level 3 has no markers: the region is the application's own timer (apptimers.py). Each
# run gets its own HPCPERF_L3_RUN_SUBDIR (run.timing-<run_id>-<tag>), so it never touches
# another run's directory; afterwards the files the timer is read from are copied into the
# raw evidence (app/) and the timer is extracted once -- a clean run without it is
# app_timer_missing (FAIL), never a fallback to the process wall clock.
#
# Raw evidence: <RAW_ROOT>/level<L>/<app>/<case>/<run_id>/
#   run_meta.txt              case, protocol, platform, provenance (key=value)
#   warmup.<i>/{run.log,run.txt,roi.<pid>,bind.<pid>}   discarded from every statistic; the ROI
#                             time is kept as `roi.warmup_runs_s` (what the first contact cost)
#   clean.<i>/{run.log,run.txt,roi.<pid>,bind.<pid>}           Level 1/2
#   clean.<i>/{run.log,run.txt,app/,app_timer.json,bind.<pid>}  Level 3
#   prof/{run.log,run.txt,roi.<pid>|app/,bind.<pid>,trace.*}
# bind.<pid> is the placement record of the measured process (probes/bindprobe.c, injected
# through LD_PRELOAD and written at process exit): the CPU set, NUMA memory set and GPU
# device it actually ran with. Diagnostic context, outside the ROI, never a metric.
# Level 1 only: <run>/isolation.txt -- the device lock and the foreign compute-process check
# taken before that run (see "Level 1: one measured run per GPU" below).
# After the cases, the engine runs tools/timing/summarize.py on this run (JSON per case,
# the per-level CSVs and the web page results/timing/report/) unless SUMMARIZE=0.
#
# Every front-end (measure_level1/2/3.sh) initialises every protocol variable below itself; the
# `:=` defaults here only serve callers that source the engine directly (the conformance runner,
# the tests), so nothing is taken from the caller's environment by accident.

ENGINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS="$(cd "$ENGINE_DIR/.." && pwd)"
REPO="$(cd "$TOOLS/../.." && pwd)"
# shellcheck source=collectors.sh
. "$ENGINE_DIR/collectors.sh"

: "${LEVEL:?}" "${CLEAN_RUNS:=1}" "${WARMUP_RUNS:=0}" "${PROFILED_RUNS:=1}"
: "${RAW_ROOT:=$REPO/build/timing}" "${COLLECTOR:=auto}" "${ENV_SCRIPT:=}" "${BUILD_ROOT:=}"
: "${BACKEND:=CUDA}" "${SKIP_VERIFY:=0}" "${DRY_RUN:=0}" "${PROFILE_TIMEOUT_FACTOR:=3}"
: "${SUMMARIZE:=1}" "${RESULTS_ROOT:=$REPO/results/timing}" "${REGISTRY:=0}" "${BIND_PROBE:=1}" "${FORCE_PROFILE:=0}"
: "${BIND_POLICY:=explicit}"     # Level 2 CPU binding: explicit (cases/level2_binding.tsv) | runtime (the MPI runtime's default)
# Level 1 device isolation: lock directory (per host, one lock per GPU), how long to wait for a lock another
# measurement holds, and the nvidia-smi command (tests point it at a shim)
: "${LOCK_DIR:=$REPO/build/timing/.locks}" "${LOCK_WAIT_S:=3600}" "${NVIDIA_SMI:=nvidia-smi}"
# The ROI rule a record was measured under (tools/timing/roi/README.md): part of the "vs previous" comparison
# key, so records under different rules are never chained. Level 1: the Level 1 rule of 2026-11-09 (input in
# host memory -> checked result in host memory); Level 2: the placement rule; Level 3: the application's timer.
ROI_RULE_L1="level1-2026-11-09" ROI_RULE_L2="placement-rule" ROI_RULE_L3="app-timer"
# HPCPERF_ROI_LOG is derived from RAW_ROOT and read by processes that run in another cwd
# (run.sh changes into its run directory): a relative root would silently lose every log.
case "$RAW_ROOT" in /*) ;; *) RAW_ROOT="$PWD/$RAW_ROOT" ;; esac
case "$RESULTS_ROOT" in /*) ;; *) RESULTS_ROOT="$PWD/$RESULTS_ROOT" ;; esac

BASE_ALLOW="PATH HOME USER LOGNAME SHELL TERM LANG LC_ALL TMPDIR TZ LD_LIBRARY_PATH
            SLURM_JOB_ID SLURM_JOB_NODELIST SLURM_JOB_NUM_NODES SLURM_JOB_GPUS SLURM_GPUS_ON_NODE
            SLURM_GPUS_PER_TASK SLURM_CPUS_ON_NODE SLURM_JOB_CPUS_PER_NODE SLURM_TASKS_PER_NODE
            SLURM_LOCALID SLURM_PROCID"
# Beats the allow-list: a name matching it never leaves the parent, whatever lists it.
ENV_DENY='(TOKEN|SECRET|PASSWD|PASSWORD|CREDENTIAL|PRIVATE_KEY|API_KEY|SESSION)'

engine_die() { echo "measure_level${LEVEL}: $*" >&2; exit 2; }

# ---------------------------------------------------------------- clean environment
_env_allow() { echo $BASE_ALLOW $(backend_env_allow "$BACKEND"); }

_allowed_pairs() {      # NAME=VALUE for every allowed name that is set; denied names reported
    local n v
    DENIED_NAMES=""
    for n in $(_env_allow); do
        if printf '%s' "$n" | /usr/bin/grep -qE "$ENV_DENY"; then
            DENIED_NAMES="$DENIED_NAMES $n"
            continue
        fi
        eval "v=\${$n+set}"
        [ "${v:-}" = set ] && eval "printf '%s=%s\n' \"$n\" \"\$$n\""
    done
}

# run_clean <log> <cwd> <extra NAME=VALUE...> -- <cmd...>
# Starts from `env -i`, sources ENV_SCRIPT (if any) inside the clean environment, runs
# the command in <cwd>. Returns the command's exit code.
run_clean() {
    local log="$1" cwd="$2"; shift 2
    local -a pairs=() extra=()
    local line
    while IFS= read -r line; do pairs+=("$line"); done < <(_allowed_pairs)
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do extra+=("$1"); shift; done
    [ $# -gt 0 ] || engine_die "run_clean: missing -- before the command"
    shift
    env -i "${pairs[@]}" "${extra[@]}" \
        bash -c 'cd "$1" || exit 97; shift; if [ -n "$1" ]; then . "$1" >/dev/null 2>&1 || exit 98; fi; shift; exec "$@"' \
        _ "$cwd" "$ENV_SCRIPT_ABS" "$@" > "$log" 2>&1
}

now_ns() { date +%s%N; }

# bind_env <run dir> -- the two variables that inject the placement probe into a run
# (nothing when the probe is off or did not build). Word-split on purpose: the raw root
# is refused when it contains whitespace (engine_setup).
bind_env() { [ -n "${BINDPROBE_SO:-}" ] && echo "LD_PRELOAD=$BINDPROBE_SO HPCPERF_PLACEMENT_LOG=$1/bind"; return 0; }

# bindprobe_setup: compile tools/timing/probes/bindprobe.c once per raw root (keyed by the
# source hash) into <RAW_ROOT>/.bindprobe/. A build failure disables the probe for this
# run and is reported; the measurement itself is unaffected.
bindprobe_setup() {
    BINDPROBE_SO=""; BINDPROBE_ID="none"
    [ "$BIND_PROBE" = 1 ] || return 0
    [ "$DRY_RUN" != 1 ] || { BINDPROBE_ID="not-built-in-dry-run"; return 0; }
    local src="$TOOLS/probes/bindprobe.c" sha cc
    sha=$(sha256sum "$src" | cut -c1-16)
    cc="${HPCPERF_CC:-cc}"
    command -v "$cc" >/dev/null 2>&1 || { echo "measure_level${LEVEL}: no C compiler ($cc): placement probe off" >&2; return 0; }
    BINDPROBE_SO="$RAW_ROOT/.bindprobe/bindprobe-$sha.so"
    if [ ! -f "$BINDPROBE_SO" ]; then
        mkdir -p "$RAW_ROOT/.bindprobe"
        if ! "$cc" -O2 -shared -fPIC -o "$BINDPROBE_SO" "$src" > "$BINDPROBE_SO.log" 2>&1; then
            echo "measure_level${LEVEL}: placement probe did not build (see $BINDPROBE_SO.log): placement off" >&2
            rm -f "$BINDPROBE_SO"; BINDPROBE_SO=""
            return 0
        fi
    fi
    BINDPROBE_ID="bindprobe.c@$sha"
}

# roi_unterminated <run dir>: true when one of its ROI logs has an ROI that began and never ended (a `U` line
# written at exit, or a B without its E): the program exited inside the ROI, so the run is no sample.
roi_unterminated() {
    local f
    for f in "$1"/roi.*; do
        [ -f "$f" ] || continue
        awk '/^B /{open=1} /^E /{open=0} /^U /{u=1} END{exit !(u || open)}' "$f" && return 0
    done
    return 1
}

# ROI seconds of one run directory: slowest process, sum(E-B) - excluded (x lines). "-" if none,
# "unterminated" when an ROI began and never ended.
roi_seconds() {
    local f best=""
    roi_unterminated "$1" && { echo unterminated; return; }
    for f in "$1"/roi.*; do
        [ -f "$f" ] || continue
        local s
        s=$(awk '/^B /{b=$2} /^E /{w+=$2-b} /^x /{ex+=$2} END{printf "%.6f", (w-ex)/1e9}' "$f")
        if [ -z "$best" ] || awk -v a="$s" -v b="$best" 'BEGIN{exit !(a>b)}'; then best="$s"; fi
    done
    echo "${best:--}"
}

roi_where() {           # source locations of the ROI markers for this app (relative paths)
    local dir
    if [ "$LEVEL" = 3 ]; then echo "tools/timing/apptimers.py:$1"; return; fi
    if [ "$LEVEL" = 1 ]; then dir="level1/$1"; else dir="level2/$1"; fi
    ( cd "$REPO" && /usr/bin/grep -rnE 'HPCPERF_ROI_(BEGIN|END)(_SYNC)?\(|hpcperf_roi_(begin|end)(_sync)?\(' \
        --include='*.c' --include='*.cc' --include='*.cpp' --include='*.cu' --include='*.hip' \
        --include='*.h' --include='*.hpp' --include='*.cuh' --include='*.f90' --include='*.F90' \
        --include='*.f' --include='*.F' "$dir" 2>/dev/null | cut -d: -f1,2 | tr '\n' ' ' )
}

# ---------------------------------------------------------------- Level 1: one measured run per GPU
# A Level 1 binary runs directly (no launcher, no audit), so the engine itself makes sure nothing else runs on
# its GPU. Before every Level 1 run (warm-up, clean, profiled):
#   1. an atomic mkdir lock per visible device, $LOCK_DIR/<host>/gpu-<id> (<id>: the GPU's UUID when
#      nvidia-smi resolves CUDA_VISIBLE_DEVICES, else the raw entry; all GPUs when it is unset), taken in sorted
#      order, all or none -- another measurement's live lock is waited for up to LOCK_WAIT_S, then the run is
#      refused (gpu_busy); the lock of a dead owner (no such pid, or the pid reused: other start time) is
#      reclaimed under a short guard; released after the run and on exit (trap);
#   2. `nvidia-smi --query-compute-apps=pid,gpu_uuid`: any compute process on a visible device is foreign (none
#      of ours runs between two runs) and refuses the run (gpu_busy).
# Without nvidia-smi neither the devices nor their processes are known: the check is recorded as unavailable
# (null in the record, with a caveat), never as a pass. <run>/isolation.txt records what was found. The locks
# live under the repository's build/timing/.locks, whatever --raw-root says; another checkout's runs are not
# locked against, but they are foreign processes for the check.
GPU_IDS=() GPU_ALL=0 GPU_NOTE="" GPU_RESOLVED=0 HELD_LOCKS=() GPU_TRAP=0 ISO_RC=0
LOCK_NOTE="" LOCK_WAITED=0 GPU_CHECK=not_run GPU_FOREIGN="" GPU_CHECK_NOTE=""
BUILD_FRESH=0 BUILD_STALE="" BUILD_MISSING=""      # Level 1 build check counts of this invocation (engine_main prints them)

gpu_resolve() {          # the visible devices -> GPU_IDS; GPU_ALL=1 when a process on ANY GPU counts
    local list tok idx uuid hit
    GPU_IDS=(); GPU_ALL=0; GPU_NOTE=""; GPU_RESOLVED=1
    if ! command -v "$NVIDIA_SMI" >/dev/null 2>&1 \
       || ! list="$("$NVIDIA_SMI" --query-gpu=index,uuid --format=csv,noheader 2>/dev/null)" || [ -z "$list" ]; then
        GPU_NOTE="nvidia-smi unavailable: the visible devices are not resolved"
        if [ -n "${CUDA_VISIBLE_DEVICES+x}" ]; then
            for tok in ${CUDA_VISIBLE_DEVICES//,/ }; do GPU_IDS+=("$tok"); done
        else
            GPU_IDS=(all); GPU_ALL=1
        fi
        return 0
    fi
    if [ -z "${CUDA_VISIBLE_DEVICES+x}" ]; then
        while IFS=', ' read -r idx uuid; do [ -n "$uuid" ] && GPU_IDS+=("$uuid"); done <<< "$list"
        GPU_ALL=1
        return 0
    fi
    for tok in ${CUDA_VISIBLE_DEVICES//,/ }; do
        hit=""
        while IFS=', ' read -r idx uuid; do
            if [ "$tok" = "$idx" ]; then hit="$uuid"; break; fi
            case "$tok" in GPU-*) [ "${uuid#"$tok"}" != "$uuid" ] && { hit="$uuid"; break; } ;; esac
        done <<< "$list"
        if [ -n "$hit" ]; then
            GPU_IDS+=("$hit")
        else
            GPU_IDS+=("$tok"); GPU_ALL=1
            GPU_NOTE="CUDA_VISIBLE_DEVICES entry '$tok' not resolved by nvidia-smi: a process on any GPU counts"
        fi
    done
}

_proc_start() { [ -r "/proc/$1/stat" ] && sed 's/.*) //' "/proc/$1/stat" 2>/dev/null | awk '{print $20}'; }

_lock_owner() {          # <lock dir> <label>: write the owner record (pid + its start time identify the owner)
    printf 'pid=%s\nstart=%s\nrun_id=%s\ncase=%s\nutc=%s\n' "$BASHPID" "$(_proc_start "$BASHPID")" \
        "${RUN_ID:--}" "$2" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$1/owner"
}

_lock_stale() {          # <lock dir>: true when its owner is gone (dead pid, or a reused pid) or it has had no owner for 30 s
    local l="$1" pid start age
    if [ ! -f "$l/owner" ]; then
        age=$(( $(date +%s) - $(stat -c %Y "$l" 2>/dev/null || date +%s) ))
        [ "$age" -gt 30 ]
        return
    fi
    pid="$(sed -n 's/^pid=//p' "$l/owner")"; start="$(sed -n 's/^start=//p' "$l/owner")"
    [ -n "$pid" ] && [ -d "/proc/$pid" ] || return 0
    [ -n "$start" ] && [ "$(_proc_start "$pid")" != "$start" ]
}

_lock_reclaim() {        # <lock dir>: remove a stale lock under a guard (two reclaimers must not remove a fresh lock)
    local l="$1" g
    g="$(dirname "$l")/.reclaim"
    if ! mkdir "$g" 2>/dev/null; then
        [ $(( $(date +%s) - $(stat -c %Y "$g" 2>/dev/null || date +%s) )) -gt 30 ] && rm -rf "$g"   # a dead reclaimer's guard
        return 1
    fi
    if [ -d "$l" ] && _lock_stale "$l"; then rm -rf "$l"; fi
    rmdir "$g" 2>/dev/null
    return 0
}

gpu_lock_release() {
    local l
    for l in "${HELD_LOCKS[@]}"; do
        [ "$(sed -n 's/^pid=//p' "$l/owner" 2>/dev/null)" = "$BASHPID" ] && rm -rf "$l"
    done
    HELD_LOCKS=()
}

gpu_lock_acquire() {     # <label>: every visible device or none; 0 locked, 1 held by another owner too long, 2 no lock dir
    local label="$1" dir id l t0 blocked holder
    dir="$LOCK_DIR/$(hostname -s 2>/dev/null || echo localhost)"
    mkdir -p "$dir" 2>/dev/null || { LOCK_NOTE="cannot create the lock directory $dir"; return 2; }
    if [ "$GPU_TRAP" = 0 ]; then
        trap 'gpu_lock_release' EXIT
        trap 'gpu_lock_release; exit 130' INT
        trap 'gpu_lock_release; exit 143' TERM
        GPU_TRAP=1
    fi
    t0=$(date +%s)
    while :; do
        HELD_LOCKS=(); blocked=0; holder=""
        for id in $(printf '%s\n' "${GPU_IDS[@]}" | sort -u); do
            l="$dir/gpu-${id//[^A-Za-z0-9._-]/_}"
            if mkdir "$l" 2>/dev/null || { _lock_stale "$l" && _lock_reclaim "$l" && mkdir "$l" 2>/dev/null; }; then
                _lock_owner "$l" "$label"
                HELD_LOCKS+=("$l")
                continue
            fi
            blocked=1; holder="$(basename "$l") held by $(tr '\n' ' ' 2>/dev/null < "$l/owner" || echo 'an owner being written')"
            break
        done
        if [ "$blocked" = 0 ]; then LOCK_WAITED=$(( $(date +%s) - t0 )); return 0; fi
        gpu_lock_release                       # never hold some devices while waiting for the others
        if [ $(( $(date +%s) - t0 )) -ge "$LOCK_WAIT_S" ]; then
            LOCK_WAITED=$(( $(date +%s) - t0 ))
            LOCK_NOTE="device lock $holder for more than ${LOCK_WAIT_S}s"
            return 1
        fi
        sleep 2
    done
}

gpu_foreign_check() {    # GPU_CHECK = ok | busy | unavailable; GPU_FOREIGN = "<pid>@<gpu uuid> ..."
    local out
    GPU_FOREIGN=""; GPU_CHECK_NOTE=""
    if ! command -v "$NVIDIA_SMI" >/dev/null 2>&1; then
        GPU_CHECK=unavailable; GPU_CHECK_NOTE="nvidia-smi ($NVIDIA_SMI) not found"; return 0
    fi
    if ! out="$("$NVIDIA_SMI" --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>&1)"; then
        GPU_CHECK=unavailable; GPU_CHECK_NOTE="nvidia-smi failed: $(printf '%s' "$out" | head -1 | cut -c1-160)"; return 0
    fi
    GPU_FOREIGN="$(printf '%s\n' "$out" | awk -F', *' -v ids=" ${GPU_IDS[*]} " -v all="$GPU_ALL" \
        'NF >= 2 && $1 != "" { if (all == 1 || index(ids, " " $2 " ")) printf "%s@%s ", $1, $2 }')"
    GPU_FOREIGN="${GPU_FOREIGN% }"
    if [ -n "$GPU_FOREIGN" ]; then GPU_CHECK=busy; else GPU_CHECK=ok; fi
}

# isolate_begin <run dir> <label>: device locks + foreign-process check before one Level 1 run, recorded in
# <run dir>/isolation.txt. 0: run it (locks held until gpu_lock_release); 1: refused, gpu_busy; 2: refused, no lock.
isolate_begin() {
    local d="$1" label="$2" rc
    [ "$GPU_RESOLVED" = 1 ] || gpu_resolve
    LOCK_NOTE=""; LOCK_WAITED=0; GPU_CHECK=not_run; GPU_FOREIGN=""; GPU_CHECK_NOTE=""
    gpu_lock_acquire "$label"; rc=$?
    if [ "$rc" = 0 ]; then
        gpu_foreign_check
        [ "$GPU_CHECK" = busy ] && { gpu_lock_release; rc=1; }
    fi
    ISO_RC="$rc"
    {
        echo "devices=${GPU_IDS[*]:--}"
        echo "devices_note=${GPU_NOTE:--}"
        echo "lock=$([ "$rc" = 0 ] && echo held || echo refused)"
        echo "lock_wait_s=$LOCK_WAITED"
        echo "lock_note=${LOCK_NOTE:--}"
        echo "foreign_check=$GPU_CHECK"
        echo "foreign=${GPU_FOREIGN:--}"
        echo "foreign_note=${GPU_CHECK_NOTE:--}"
    } > "$d/isolation.txt"
    return "$rc"
}
isolation_status() { [ "${ISO_RC:-1}" = 2 ] && echo lock_failed || echo gpu_busy; }
isolation_why() {
    if [ "$GPU_CHECK" = busy ]; then echo "foreign compute process(es) on the GPU: $GPU_FOREIGN"; else echo "$LOCK_NOTE"; fi
}

# ---------------------------------------------------------------- Level 3: the app's own timer
# l3_subdir <tag>: the run-directory tree name of one run (plain name, see level3/tools/l3_common.sh)
l3_subdir() { echo "run.timing-$RUN_ID-$1"; }

# l3_collect <app> <tag> <dir>: copy the timer's files out of the run tree(s) of this run into
# <dir>/app/, then extract the timer into <dir>/app_timer.json. Prints the seconds; fails
# when the run left no tree or no timer.
l3_collect() {
    local app="$1" sub; sub="$(l3_subdir "$2")"
    local d="$3" tree n=0
    for tree in "$REPO"/build/level3/"$app"/*/"$sub"; do
        [ -d "$tree" ] || continue
        python3 "$TOOLS/apptimers.py" harvest "$app" "$tree" "$d/app" > /dev/null || return 1
        echo "${tree#$REPO/}" >> "$d/run_tree.txt"
        n=$((n + 1))
    done
    [ "$n" -gt 0 ] || { echo "no run directory build/level3/$app/*/$sub" > "$d/app_timer.err"; return 1; }
    python3 "$TOOLS/apptimers.py" extract "$app" "$d" > "$d/app_timer.json" 2> "$d/app_timer.err" || return 1
    python3 -c 'import json,sys; print("%.6f" % json.load(open(sys.argv[1]))["wall_s"])' "$d/app_timer.json"
}

# ---------------------------------------------------------------- one case
# fields: level app case backend gpus cwd timeout_s env argv fom_name fom_unit fom_better
#         fom_source fom_regex roi_excludes verify_vs_roi notes input_id [nvtx_roi] [profile] [version]
# input_id: the registry input a --registry case measures ("-" for hand-written cases).
# version: Level 1, a benchmark with versions (inputs.yaml `versions:`): the implementation whose executable the
# case runs ("-" otherwise); its own stale check, identity and run_meta line -- never pooled with another version.
# profile: "yes", or "no (<reason>)" -- the case table's default says not to profile this
# application (Level 3: QMCPACK); FORCE_PROFILE=1 (--profile-all) profiles it anyway.
measure_case() {
    local level="$1" app="$2" case="$3" backend="$4" gpus="$5" cwd="$6" tmo="$7" env="$8" argv="$9"
    local fom_name="${10}" fom_unit="${11}" fom_better="${12}" fom_source="${13}" fom_regex="${14}"
    local roi_excl="${15}" verify="${16}" notes="${17}" input_id="${18:--}" nvtx_roi="${19:--}" profile="${20:-yes}"
    local version="${21:--}"
    local -a ver_opt=()
    [ "$version" != "-" ] && ver_opt=(--version "$version")
    local prof_runs="$PROFILED_RUNS" coll="$COLLECTOR" coll_ver="$COLLECTOR_VERSION" prof_skip=""
    case "$profile" in
        no*) if [ "$FORCE_PROFILE" != 1 ] && [ "$prof_runs" -gt 0 ]; then
                 prof_runs=0; coll=none; coll_ver="-"; prof_skip="$profile"
             fi ;;
    esac
    local -a cmd case_env=() run_env=() eng_env=()
    local kv
    eval "cmd=( $argv )"                       # argv was shlex-quoted by cases.py
    if [ "$env" != "-" ]; then
        IFS=';' read -r -a case_env <<< "$env"
    fi
    for kv in "${case_env[@]}"; do
        printf '%s' "${kv%%=*}" | /usr/bin/grep -qE "$ENV_DENY" && { echo "  $app/$case: refusing variable ${kv%%=*}" >&2; return 1; }
    done
    # eng_env: what the engine itself adds to every run of the case (recorded as engine_env; the case's own
    # input variables are case_env, the per-run paths HPCPERF_ROI_LOG / LD_PRELOAD are not settings)
    case "$level" in 2|3) eng_env+=("HPCPERF_GPUS=$gpus") ;; esac
    [ "$SKIP_VERIFY" = 1 ] && eng_env+=("HPCPERF_SKIP_VERIFY=1")
    # Level 1 ROI rule (tools/timing/roi/README.md): every module is loaded with the context, which each benchmark
    # creates before its ROI (cudaFree(0)), so no lazy module load falls inside the ROI on a kernel's first launch
    [ "$level" = 1 ] && [ "$BACKEND" = CUDA ] && eng_env+=("CUDA_MODULE_LOADING=EAGER")
    # Level 1 (2026-11-24): every run of a measurement skips the benchmark's bulk output after its ROI (result dumps,
    # field files, images; hpcperf_roi.h hpcperf_skip_output) -- outside the ROI, it only lengthened the runs
    [ "$level" = 1 ] && eng_env+=("HPCPERF_SKIP_OUTPUT=1")
    # Level 2 CPU binding: the per-application policy of cases/level2_binding.tsv reaches the launcher
    # through its HPCPERF_CPUS_PER_RANK interface (mpirun --map-by ppr:N:node:PE=<c> --bind-to core),
    # with the OpenMP threads pinned one per core where the application has several; --bind-policy
    # runtime leaves the MPI runtime's default (one core for a <= 2-rank job with Open MPI 5, as in the
    # campaigns before 2026-09-30). What was applied is written to run_meta.txt (record: placement.policy).
    local bind_meta="bind_policy=none"
    # Level 3: no engine policy -- each run.sh applies its own application-specific CPU/thread policy (CP2K and
    # QMCPACK --cpus-per-rank 8 with OpenMP threads, DFT-FE 4 bound cores, LAMMPS `t 1`, the others one host
    # thread); the record says so and its placement block shows the actual placement (decision 2026-10-02)
    [ "$level" = 3 ] && bind_meta="bind_policy=application"
    if [ "$level" = 2 ]; then
        local bind_out
        bind_out="$(python3 "$TOOLS/cases.py" binding-meta --policy "$BIND_POLICY" "$app")" \
            || { echo "  $app/$case: no CPU-binding policy in cases/level2_binding.tsv" >&2; return 1; }
        bind_meta="$bind_out"
        if [ "$BIND_POLICY" = explicit ]; then
            local bkv
            while IFS= read -r bkv; do [ -n "$bkv" ] && eng_env+=("$bkv"); done < <(python3 "$TOOLS/cases.py" binding-env "$app")
        fi
    fi
    run_env=("${case_env[@]}" "${eng_env[@]}")

    local out="$RAW_ROOT/level$level/$app/$case/$RUN_ID"
    local label; label=$(printf 'level%s %-34s' "$level" "$app/$case")

    # Level 1: is the executable built from the current sources? (tools/timing/buildcheck.py: every build input
    # of level1/<b>, the marker / golden headers and the build-flag file must be older than it; an NPB class
    # build's copy must equal the sources). A stale or missing executable is never measured.
    local build_line="" build_rc=0
    if [ "$level" = 1 ]; then
        build_line="$(python3 "$TOOLS/buildcheck.py" stale --repo "$REPO" --backend "$BACKEND" "${ver_opt[@]}" "$app" "${cmd[0]}" 2>&1)"
        build_rc=$?
        case "$build_rc" in
            0) BUILD_FRESH=$((BUILD_FRESH + 1)) ;;
            1|4) BUILD_STALE="$BUILD_STALE $app/$case" ;;     # 4: not the named version's executable (mismatch)
            3) BUILD_MISSING="$BUILD_MISSING $app/$case" ;;
            *) BUILD_STALE="$BUILD_STALE $app/$case"; build_line="check failed: ${build_line:0:300}" ;;
        esac
    fi

    # A registry case measures one registered input: its workload identity (tools/inputs) is stored
    # with the raw runs, and a case whose identity cannot be established -- or whose executable
    # (a compile-time input's own build) does not exist -- is not run at all.
    local ident_tmp="" ident_status="-"
    if [ "$input_id" != "-" ]; then
        ident_tmp="$(mktemp)"
        python3 "$REPO/tools/inputs/hpcperf_inputs.py" identity "$REPO/level$level/$app" "$input_id" "${ver_opt[@]}" > "$ident_tmp" 2> "$ident_tmp.err"
        case $? in
            0) ident_status=ok ;;
            3) ident_status=incomplete ;;
            *) ident_status=failed ;;
        esac
    fi

    if [ "$DRY_RUN" = 1 ]; then
        echo "  $label"
        [ "$input_id" != "-" ] && echo "    input    $input_id (registry level$level/$app/inputs.yaml; workload identity: $ident_status)"
        [ "$version" != "-" ] && echo "    version  $version (one executable per version; never pooled with another version)"
        echo "    cwd      $cwd"
        if [ "$level" = 3 ]; then
            echo "    env      env -i $(_allowed_pairs | cut -d= -f1 | tr '\n' ' ')${run_env[*]:+${run_env[*]} }HPCPERF_L3_RUN_SUBDIR=$(l3_subdir c0)"
            local nv="${nvtx_roi#-}"
            echo "    region   the application's own timer (tools/timing/apptimers.py: $app)${nv:+; profiled run clipped to NVTX range '$nv'}"
        else
            echo "    env      env -i $(_allowed_pairs | cut -d= -f1 | tr '\n' ' ')${run_env[*]:+${run_env[*]} }HPCPERF_ROI_LOG=<run dir>/roi"
        fi
        [ -n "$ENV_SCRIPT_ABS" ] && echo "    source   ${ENV_SCRIPT_ABS#$REPO/} (inside the clean environment)"
        echo "    runs     warmup=$WARMUP_RUNS clean=$CLEAN_RUNS profiled=$prof_runs collector=$(collector_shown "$coll")"
        [ -n "$prof_skip" ] && echo "    profile  skipped by default (cases table): ${prof_skip:0:120}... (--profile-all overrides)"
        if [ "$level" = 1 ]; then
            case "$build_rc" in
                0) echo "    build    $build_line" ;;
                3) echo "    build    BUILD_NOT_MATERIALIZED (would be refused): $build_line" ;;
                4) echo "    build    WRONG_EXECUTABLE (would be refused as stale_binary): ${build_line#mismatch: }" ;;
                *) echo "    build    STALE_BINARY (would be refused): ${build_line#stale: }" ;;
            esac
            echo "    isolate  device lock per visible GPU (${LOCK_DIR#$REPO/}) + nvidia-smi foreign compute-process check" \
                 "before every run (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset})"
        fi
        echo "    command  timeout $tmo ${cmd[*]}"
        [ -n "$ident_tmp" ] && rm -f "$ident_tmp" "$ident_tmp.err"
        return 0
    fi

    mkdir -p "$out" || return 1
    local pre_status=""
    if [ -n "$ident_tmp" ]; then
        mv "$ident_tmp" "$out/workload_identity.json"
        [ -s "$ident_tmp.err" ] && mv "$ident_tmp.err" "$out/workload_identity.err" || rm -f "$ident_tmp.err"
        case "$ident_status" in
            incomplete) pre_status="identity_incomplete" ;;
            failed)     pre_status="identity_failed" ;;
        esac
    fi
    if [ -z "$pre_status" ] && [ "$level" = 1 ]; then
        case "$build_rc" in
            0) [ -x "${cmd[0]}" ] || pre_status="build_not_materialized" ;;
            3) pre_status="build_not_materialized" ;;
            *) pre_status="stale_binary" ;;
        esac
    fi
    # provenance of the build and of the uncommitted changes (tools/timing/buildcheck.py provenance)
    local prov=""
    case "$level" in 1|2|3) prov="$(python3 "$TOOLS/buildcheck.py" provenance --repo "$REPO" --level "$level" "$app" 2>/dev/null)" ;; esac
    {
        echo "schema=hpcperf-timing-raw-2"
        echo "run_id=$RUN_ID"
        echo "utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "level=$level"
        echo "app=$app"
        echo "case=$case"
        echo "backend=$backend"
        echo "gpus=$gpus"
        echo "cwd=$cwd"
        echo "timeout_s=$tmo"
        echo "case_env=$env"
        echo "argv=$argv"
        echo "fom_name=$fom_name"
        echo "fom_unit=$fom_unit"
        echo "fom_better=$fom_better"
        echo "fom_source=$fom_source"
        echo "fom_regex=$fom_regex"
        echo "roi_excludes=$roi_excl"
        echo "verify_vs_roi=$verify"
        echo "notes=$notes"
        echo "input_id=$input_id"
        echo "version=$version"
        [ -f "$out/workload_identity.json" ] && echo "workload_identity_sha256=$(sha256sum "$out/workload_identity.json" | cut -d' ' -f1)"
        echo "nvtx_roi=$nvtx_roi"
        echo "region=$([ "$level" = 3 ] && echo app_timer || echo markers)"
        echo "roi_where=$(roi_where "$app")"
        echo "warmup_runs=$WARMUP_RUNS"
        echo "clean_runs=$CLEAN_RUNS"
        echo "profiled_runs=$prof_runs"
        echo "skip_verify=$SKIP_VERIFY"
        echo "collector=$coll"
        echo "collector_version=$coll_ver"
        echo "collector_options=$(collector_options "$coll")"
        echo "collector_overrides=$(collector_overrides "$coll")"
        echo "engine_env=$(IFS=';'; echo "${eng_env[*]:--}")"
        echo "roi_rule=$(case "$level" in 1) echo "$ROI_RULE_L1" ;; 2) echo "$ROI_RULE_L2" ;; 3) echo "$ROI_RULE_L3" ;; *) echo "-" ;; esac)"
        echo "isolation=$([ "$level" = 1 ] && echo "device-lock+foreign-process-check" || echo none)"
        [ "$level" = 1 ] && echo "lock_dir=${LOCK_DIR#$REPO/}"
        [ "$level" = 1 ] && echo "build_check=$build_line"
        [ -n "$prov" ] && printf '%s\n' "$prov"
        echo "profile_default=$profile"
        echo "profile_skipped=${prof_skip:--}"
        echo "env_script=${ENV_SCRIPT:--}"
        echo "env_allow=$(_env_allow | tr -s ' \n' '  ')"
        echo "env_deny_regex=$ENV_DENY"
        echo "bind_probe=${BINDPROBE_ID:-none}"
        echo "$bind_meta"
        echo "platform_id=$PLATFORM_ID"
        echo "device_json=$DEVICE_JSON"
        echo "git_commit=$(git -C "$REPO" rev-parse HEAD 2>/dev/null)"
        echo "git_dirty=$(test -n "$(git -C "$REPO" status --porcelain 2>/dev/null)" && echo 1 || echo 0)"
        [ "$level" = 1 ] && [ -f "${cmd[0]}" ] && echo "exe_sha256=$(sha256sum "${cmd[0]}" | cut -d' ' -f1)"
    } > "$out/run_meta.txt"

    local i t0 t1 rc d status=ok roi_s="-"
    if [ -n "$pre_status" ]; then
        echo "status=$pre_status" >> "$out/run_meta.txt"
        case "$pre_status" in
            stale_binary)           echo "  $label FAIL (stale_binary, not run: $(case "$build_line" in mismatch:*) echo "$build_line" ;; *) echo "${build_line#stale: }" ;; esac))" ;;
            build_not_materialized) echo "  $label FAIL (build_not_materialized, not run: ${cmd[0]} does not exist or is not executable)" ;;
            *)                      echo "  $label FAIL ($pre_status: input $input_id not run; see ${out#$REPO/}/workload_identity.*)" ;;
        esac
        return 1
    fi
    # Warm-up runs are discarded from every statistic, but their ROI time is recorded: it shows
    # what the first contact with the input cost (file and JIT caches, device state) next to the
    # clean runs that follow it. Level 1: every run (warm-up, clean, profiled) holds the device lock
    # and starts only when no foreign compute process is on its GPU (isolate_begin); otherwise the
    # case stops as gpu_busy (lock_failed when no lock directory could be made).
    i=0
    local -a sub_env=()
    while [ "$i" -lt "$WARMUP_RUNS" ] && [ "$status" = ok ]; do
        d="$out/warmup.$i"; mkdir -p "$d"
        if [ "$level" = 3 ]; then sub_env=("HPCPERF_L3_RUN_SUBDIR=$(l3_subdir "w$i")"); else sub_env=("HPCPERF_ROI_LOG=$d/roi"); fi
        if [ "$level" = 1 ] && ! isolate_begin "$d" "$app/$case warmup.$i"; then
            status="$(isolation_status)"; echo "  $label FAIL ($status before warm-up run $i: $(isolation_why))"; break
        fi
        t0=$(now_ns)
        run_clean "$d/run.log" "$cwd" "${run_env[@]}" "${sub_env[@]}" $(bind_env "$d") -- timeout "$tmo" "${cmd[@]}"
        rc=$?; t1=$(now_ns)
        [ "$level" = 1 ] && gpu_lock_release
        echo "start_ns=$t0 end_ns=$t1 rc=$rc" > "$d/run.txt"
        i=$((i + 1))
    done

    i=0
    while [ "$i" -lt "$CLEAN_RUNS" ] && [ "$status" = ok ]; do
        d="$out/clean.$i"; mkdir -p "$d"
        if [ "$level" = 3 ]; then sub_env=("HPCPERF_L3_RUN_SUBDIR=$(l3_subdir "c$i")"); else sub_env=("HPCPERF_ROI_LOG=$d/roi"); fi
        if [ "$level" = 1 ] && ! isolate_begin "$d" "$app/$case clean.$i"; then
            status="$(isolation_status)"; echo "  $label FAIL ($status before clean run $i: $(isolation_why))"; break
        fi
        t0=$(now_ns)
        run_clean "$d/run.log" "$cwd" "${run_env[@]}" "${sub_env[@]}" $(bind_env "$d") -- timeout "$tmo" "${cmd[@]}"
        rc=$?; t1=$(now_ns)
        [ "$level" = 1 ] && gpu_lock_release
        echo "start_ns=$t0 end_ns=$t1 rc=$rc" > "$d/run.txt"
        if [ "$rc" -ne 0 ]; then
            status="clean_failed"
            [ "$rc" -eq 124 ] && status="clean_timeout"
            echo "  $label FAIL (clean run $i: exit $rc, see ${d#$REPO/}/run.log)"
            [ "$level" = 3 ] && l3_collect "$app" "c$i" "$d" > /dev/null 2>&1   # keep what there is, for diagnosis
            break
        fi
        if [ "$level" = 3 ]; then
            local t_s
            if ! t_s="$(l3_collect "$app" "c$i" "$d")"; then
                status="app_timer_missing"
                echo "  $label FAIL (clean run $i: the application's timer was not found: $(head -c 300 "$d/app_timer.err" 2>/dev/null))"
                break
            fi
            [ "$i" -eq 0 ] && roi_s="$t_s"
            i=$((i + 1))
            continue
        fi
        if ! ls "$d"/roi.* >/dev/null 2>&1; then
            status="roi_missing"
            echo "  $label FAIL (clean run $i wrote no ROI record: markers missing or not reached)"
            break
        fi
        if roi_unterminated "$d"; then
            status="roi_unterminated"
            echo "  $label FAIL (clean run $i: an ROI began and never ended -- the program left it without END; not a sample)"
            break
        fi
        [ "$i" -eq 0 ] && roi_s=$(roi_seconds "$d")
        i=$((i + 1))
    done
    # The executable the ROI processes ran (from their own logs), hashed now, at measurement
    # time: a Level 2 run.sh chooses its binary itself, so the front-end could not hash it
    # up front the way Level 1 does. Written when every ROI process ran the same file.
    if [ "$status" = ok ] && [ "$level" != 1 ]; then
        local exes; exes=$(awk '/^exe /{print $2}' "$out"/clean.0/roi.* 2>/dev/null | sort -u)
        if [ "$(printf '%s\n' "$exes" | /usr/bin/grep -c .)" = 1 ] && [ -f "$exes" ]; then
            echo "exe_path=$exes" >> "$out/run_meta.txt"
            echo "exe_sha256=$(sha256sum "$exes" | cut -d' ' -f1)" >> "$out/run_meta.txt"
        fi
    fi

    local prof_note=""
    if [ "$status" = ok ] && [ "$prof_runs" -gt 0 ] && [ "$coll" != none ]; then
        d="$out/prof"; mkdir -p "$d"
        collector_wrap "$coll" "$d/trace" || return 2
        if [ "$level" = 3 ]; then sub_env=("HPCPERF_L3_RUN_SUBDIR=$(l3_subdir prof)"); else sub_env=("HPCPERF_ROI_LOG=$d/roi"); fi
        rc=0
        if [ "$level" = 1 ] && ! isolate_begin "$d" "$app/$case prof"; then
            status="$(isolation_status)"; echo "  $label FAIL ($status before the profiled run: $(isolation_why))"; rc=-1
        fi
        if [ "$rc" = 0 ]; then
            t0=$(now_ns)
            run_clean "$d/run.log" "$cwd" "${run_env[@]}" "${sub_env[@]}" $(bind_env "$d") -- \
                timeout "$((tmo * PROFILE_TIMEOUT_FACTOR))" "${COLLECTOR_ARGV[@]}" "${cmd[@]}"
            rc=$?; t1=$(now_ns)
            [ "$level" = 1 ] && gpu_lock_release
            echo "start_ns=$t0 end_ns=$t1 rc=$rc" > "$d/run.txt"
        fi
        if [ "$rc" = -1 ]; then
            :
        elif [ "$rc" -ne 0 ]; then
            status="prof_failed"
            echo "  $label FAIL (profiled run: exit $rc, see ${d#$REPO/}/run.log)"
        elif ! collector_export "$coll" "$d/trace" "$d"; then
            status="export_failed"
            echo "  $label FAIL (collector export, see ${d#$REPO/}/export.log)"
        elif [ "$level" = 3 ]; then
            prof_note=" prof_timer=$(l3_collect "$app" prof "$d" 2>/dev/null || echo -)s"
        else
            prof_note=" prof_roi=$(roi_seconds "$d")s"
        fi
    fi
    echo "status=$status" >> "$out/run_meta.txt"
    [ -n "$prof_skip" ] && prof_note=" (not profiled by default, see cases table)"
    [ "$status" = ok ] && echo "  $label ok   $([ "$level" = 3 ] && echo timer || echo roi)=${roi_s}s${prof_note}  raw=${out#$REPO/}"
    [ "$status" = ok ]
}

# ---------------------------------------------------------------- main
# engine_setup: environment script, platform probe (inside the clean environment the runs
# use), collector choice, run id. Separate from engine_main so the conformance runner can
# reuse it without the case tables.
engine_setup() {
    command -v python3 >/dev/null 2>&1 || engine_die "python3 not on PATH"
    ENV_SCRIPT_ABS=""
    if [ -n "$ENV_SCRIPT" ]; then
        case "$ENV_SCRIPT" in /*) ENV_SCRIPT_ABS="$ENV_SCRIPT" ;; *) ENV_SCRIPT_ABS="$REPO/$ENV_SCRIPT" ;; esac
        [ -f "$ENV_SCRIPT_ABS" ] || engine_die "environment script not found: $ENV_SCRIPT (pass --env-script)"
    fi
    # A dry run starts nothing in the clean environment, not even the device probe: it is a
    # static plan (tests/run_all.sh 14 checks this with shims for env/timeout/mpirun).
    if [ "$DRY_RUN" = 1 ]; then
        DEVICE_JSON="{}"; PLATFORM_ID="not-probed-in-dry-run"
    else
        local probe_log; probe_log="$(mktemp)"
        run_clean "$probe_log" "$REPO" -- python3 "$TOOLS/probes/device.py"
        DEVICE_JSON="$(tail -1 "$probe_log")"; rm -f "$probe_log"
        PLATFORM_ID="$(printf '%s' "$DEVICE_JSON" | python3 -c 'import json,sys; print(json.load(sys.stdin)["device"]["platform_id"])' 2>/dev/null)"
        [ -n "$PLATFORM_ID" ] || engine_die "device probe failed: $DEVICE_JSON"
    fi
    # `auto` is resolved from the probed platform; a dry run probes nothing, so it keeps `auto` and says so
    # ("auto (resolved at run time)") instead of claiming there is no profiler
    if [ "$COLLECTOR" = auto ] && [ "$DRY_RUN" != 1 ]; then
        case "$PLATFORM_ID" in
            nvidia-*) if collector_available nvidia_nsys; then COLLECTOR=nvidia_nsys; else COLLECTOR=none; fi ;;
            *)        COLLECTOR=none ;;
        esac
    fi
    [ "$PROFILED_RUNS" -gt 0 ] || COLLECTOR=none
    if [ "$COLLECTOR" != none ] && [ "$DRY_RUN" != 1 ]; then
        collector_available "$COLLECTOR" || engine_die "collector $COLLECTOR is not available here"
    fi
    COLLECTOR_VERSION="$(collector_version "$COLLECTOR")"
    case "$RAW_ROOT" in *[[:space:]]*) engine_die "raw root must not contain whitespace: $RAW_ROOT" ;; esac
    bindprobe_setup
    RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-$$"
}

engine_main() {
    local -a resolve=(python3 "$TOOLS/cases.py" resolve --level "$LEVEL" --backend "$BACKEND")
    [ "$REGISTRY" = 1 ] && resolve+=(--registry)
    [ -n "$BUILD_ROOT" ] && resolve+=(--build-root "$BUILD_ROOT")
    local rows
    rows="$("${resolve[@]}" "$@")" || exit 2
    [ -n "$rows" ] || engine_die "no case selected"
    engine_setup

    local n; n=$(printf '%s\n' "$rows" | wc -l)
    echo "measure_level${LEVEL}: run_id=$RUN_ID platform=$PLATFORM_ID collector=$(collector_shown "$COLLECTOR") cases=$n" \
         "protocol=warmup:$WARMUP_RUNS,clean:$CLEAN_RUNS,profiled:$PROFILED_RUNS skip_verify=$SKIP_VERIFY" \
         "bind_probe=$BINDPROBE_ID$([ "$LEVEL" = 2 ] && echo " bind_policy=$BIND_POLICY")"
    if [ "$COLLECTOR" = none ] && [ "$PROFILED_RUNS" -gt 0 ]; then
        echo "measure_level${LEVEL}: no profiler for $PLATFORM_ID -- ROI time and FOM only, device columns will be null"
    fi

    local rc_all=0
    local -a f
    BUILD_FRESH=0 BUILD_STALE="" BUILD_MISSING=""
    while IFS=$'\t' read -r -a f; do
        [ "${#f[@]}" -eq 21 ] || engine_die "malformed case row (${#f[@]} fields)"
        measure_case "${f[@]}" < /dev/null || rc_all=1
    done <<< "$rows"
    if [ "$LEVEL" = 1 ]; then
        local ns nm
        ns=$(printf '%s' "$BUILD_STALE" | wc -w); nm=$(printf '%s' "$BUILD_MISSING" | wc -w)
        echo "measure_level1: build check of $n cases: $BUILD_FRESH fresh, $ns stale_binary, $nm build_not_materialized" \
             "$([ "$DRY_RUN" = 1 ] && echo "(a real run refuses the stale and missing ones)" || echo "(the stale and missing ones were not run)")"
        [ "$ns" -gt 0 ] && echo "  stale_binary:$BUILD_STALE"
        [ "$nm" -gt 0 ] && echo "  build_not_materialized:$BUILD_MISSING"
    fi
    if [ "$DRY_RUN" != 1 ] && [ "$SUMMARIZE" = 1 ]; then
        echo "measure_level${LEVEL}: summarizing run $RUN_ID -> ${RESULTS_ROOT#$REPO/} (JSON, CSV, report/index.html)"
        python3 "$TOOLS/summarize.py" --raw-root "$RAW_ROOT" --out-root "$RESULTS_ROOT" --run-id "$RUN_ID" \
            || { echo "measure_level${LEVEL}: summarize failed (raw data kept in ${RAW_ROOT#$REPO/})"; rc_all=1; }
    fi
    return $rc_all
}
