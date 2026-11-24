#!/usr/bin/env bash
# Sweep of d2h_dest.cu: every (size, mode) in a fresh process, REPS rounds with the modes interleaved, one JSON
# line per process appended to OUT (default build/modeling/platform/d2h_dest-<date>.jsonl).
#
#   bash tools/modeling/microbench/d2h_dest_sweep.sh [REPS]        (default 5; ~1 s per process)
#
# Run on an otherwise idle GPU, under the modeling GPU lock. NVCC and HPCPERF_CUDA_ARCH (default native)
# override the build.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
BIN="$REPO/build/modeling/microbench/d2h_dest"
OUT="${OUT:-$REPO/build/modeling/platform/d2h_dest-$(date +%Y%m%d).jsonl}"
REPS="${1:-5}"
NVCC="${NVCC:-nvcc}"
ARCH="${HPCPERF_CUDA_ARCH:-native}"

mkdir -p "$(dirname "$BIN")" "$(dirname "$OUT")"
"$NVCC" -O2 -std=c++17 -arch="$ARCH" -o "$BIN" "$HERE/d2h_dest.cu"
sizes=(1048576 16777216 134217728 536870912)
modes=(uploaded uploaded_far written zeroed calloc untouched read_by_host)
for r in $(seq 1 "$REPS"); do
    for s in "${sizes[@]}"; do
        for m in "${modes[@]}"; do
            CUDA_MODULE_LOADING=EAGER "$BIN" "$s" "$m" >> "$OUT"
        done
    done
done
echo "wrote $OUT"
