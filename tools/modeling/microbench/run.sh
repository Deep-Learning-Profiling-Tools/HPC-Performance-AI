#!/usr/bin/env bash
# Build and run the microbenchmarks of tools/modeling on the first visible GPU.
#
#   bash tools/modeling/microbench/run.sh [sync_cost|loop_gap|roi_vs_event|peaks|copy_alloc|l2_cache|first_call|d2h_dest ...]
#   (default: the first four; copy_alloc and l2_cache need ~3 GB of device memory and a few minutes)
#
# Binaries go to build/modeling/microbench/. Most results are printed only (peaks, copy_alloc, l2_cache print one
# JSON object); the fresh-process sweeps write new files under build/modeling/platform/, the inputs of
# roi_model.py:
#   first_call  every (size, destination mode) in a fresh process, FIRST_CALL_REPS rounds (default 11), sizes
#               4 B .. 256 MiB, modes written / untouched -> first_call-<UTC stamp>.jsonl (hpcperf-model-first-call-2)
#   d2h_dest    d2h_dest_sweep.sh [D2H_DEST_REPS, default 5] -> d2h_dest-<UTC stamp>.jsonl
# A sweep writes OUT.partial and renames it only when every process succeeded and the line count is complete; a
# failed run leaves the .partial file and exits 1. Every microbenchmark runs under the modeling GPU lock (atomic
# mkdir build/modeling/.gpu.lock, released on exit; a held lock is an error, exit 3). Run it on an otherwise idle
# GPU (the numbers are microseconds; peaks needs ~9 GB of device memory). NVCC and HPCPERF_CUDA_ARCH (default
# native) override the build.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
MODELING="${HPCPERF_MODELING_DIR:-$REPO/build/modeling}"    # tests point it elsewhere
OUT="$MODELING/microbench"
PLATFORM="$MODELING/platform"
NVCC="${NVCC:-nvcc}"
ARCH="${HPCPERF_CUDA_ARCH:-native}"
LOCK="$MODELING/.gpu.lock"
KNOWN="sync_cost, loop_gap, roi_vs_event, peaks, copy_alloc, l2_cache, first_call, d2h_dest"

names=("$@")
[ ${#names[@]} -gt 0 ] || names=(sync_cost loop_gap roi_vs_event peaks)
for n in "${names[@]}"; do
    [ "$n" = d2h_dest ] || [ -f "$HERE/$n.cu" ] || { echo "unknown microbenchmark '$n' ($KNOWN)" >&2; exit 2; }
done
mkdir -p "$OUT" "$PLATFORM"

lock() {
    if ! mkdir "$LOCK" 2>/dev/null; then
        echo "modeling GPU lock held: $LOCK (another microbenchmark runs; remove it only if no such process exists)" >&2
        exit 3
    fi
    trap 'rmdir "$LOCK"' EXIT
}
unlock() { rmdir "$LOCK"; trap - EXIT; }

first_call_sweep() {
    local reps="${FIRST_CALL_REPS:-11}" file="$PLATFORM/first_call-$(date -u +%Y%m%dT%H%M%SZ).jsonl"
    local sizes=(4 64 1024 4096 16384 262144 1048576 16777216 67108864 268435456) modes=(written untouched)
    : > "$file.partial"
    for r in $(seq 1 "$reps"); do
        for s in "${sizes[@]}"; do
            for m in "${modes[@]}"; do
                if ! CUDA_MODULE_LOADING=EAGER "$OUT/first_call" "$s" "$m" >> "$file.partial"; then
                    echo "first_call $s $m failed (round $r): partial results left in $file.partial" >&2
                    exit 1
                fi
            done
        done
    done
    local want=$((reps * ${#sizes[@]} * ${#modes[@]})) got
    got=$(wc -l < "$file.partial")
    [ "$got" -eq "$want" ] || { echo "$file.partial: $got lines, expected $want: left as partial" >&2; exit 1; }
    mv "$file.partial" "$file"
    echo "wrote $file"
}

for n in "${names[@]}"; do
    echo "=== $n"
    if [ "$n" = d2h_dest ]; then                 # its own script takes the lock
        bash "$HERE/d2h_dest_sweep.sh" "${D2H_DEST_REPS:-5}"
        continue
    fi
    "$NVCC" -O2 -std=c++17 --extended-lambda -arch="$ARCH" -o "$OUT/$n" "$HERE/$n.cu" -lcuda
    lock
    if [ "$n" = first_call ]; then
        first_call_sweep
    else
        "$OUT/$n"
    fi
    unlock
done
