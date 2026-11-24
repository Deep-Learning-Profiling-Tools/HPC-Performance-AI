#!/usr/bin/env bash
# Sweep of d2h_dest.cu: every (size, mode) in a fresh process, REPS rounds with the modes interleaved, one JSON
# line per process, into a NEW file per run (default build/modeling/platform/d2h_dest-<UTC stamp>.jsonl).
#
#   bash tools/modeling/microbench/d2h_dest_sweep.sh [REPS]        (default 5; ~1 s per process)
#
# Sizes from 4 B to 512 MiB (eight decades): roi_model.py never extrapolates a copy-back curve below its smallest
# size beyond 4 KiB. Takes the modeling GPU lock (atomic mkdir build/modeling/.gpu.lock, released on exit; a held
# lock is an error, exit 3) -- run it on an otherwise idle GPU. The lines go to OUT.partial and are renamed to OUT
# only when every process succeeded and the line count is REPS x sizes x modes; a failed or interrupted run
# leaves OUT.partial (roi_model.py reads only *.jsonl) and exits 1. An existing OUT is never appended to.
# NVCC and HPCPERF_CUDA_ARCH (default native) override the build.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
MODELING="${HPCPERF_MODELING_DIR:-$REPO/build/modeling}"    # tests point it elsewhere
BIN="$MODELING/microbench/d2h_dest"
OUT="${OUT:-$MODELING/platform/d2h_dest-$(date -u +%Y%m%dT%H%M%SZ).jsonl}"
REPS="${1:-5}"
NVCC="${NVCC:-nvcc}"
ARCH="${HPCPERF_CUDA_ARCH:-native}"
LOCK="$MODELING/.gpu.lock"

case "$REPS" in ''|*[!0-9]*|0) echo "REPS must be a positive integer, got '$REPS'" >&2; exit 2 ;; esac
[ ! -e "$OUT" ] || { echo "$OUT exists: every run writes a new file" >&2; exit 2; }
mkdir -p "$(dirname "$BIN")" "$(dirname "$OUT")" "$(dirname "$LOCK")"
if ! mkdir "$LOCK" 2>/dev/null; then
    echo "modeling GPU lock held: $LOCK (another microbenchmark runs; remove it only if no such process exists)" >&2
    exit 3
fi
trap 'rmdir "$LOCK"' EXIT

"$NVCC" -O2 -std=c++17 -arch="$ARCH" -o "$BIN" "$HERE/d2h_dest.cu"
sizes=(4 64 1024 16384 262144 1048576 16777216 134217728 536870912)
modes=(uploaded uploaded_far written zeroed calloc untouched read_by_host)
: > "$OUT.partial"
for r in $(seq 1 "$REPS"); do
    for s in "${sizes[@]}"; do
        for m in "${modes[@]}"; do
            if ! CUDA_MODULE_LOADING=EAGER "$BIN" "$s" "$m" >> "$OUT.partial"; then
                echo "d2h_dest $s $m failed (round $r): partial results left in $OUT.partial" >&2
                exit 1
            fi
        done
    done
done
want=$((REPS * ${#sizes[@]} * ${#modes[@]}))
got=$(wc -l < "$OUT.partial")
if [ "$got" -ne "$want" ]; then
    echo "$OUT.partial: $got lines, expected $want: left as partial" >&2
    exit 1
fi
mv "$OUT.partial" "$OUT"
echo "wrote $OUT"
