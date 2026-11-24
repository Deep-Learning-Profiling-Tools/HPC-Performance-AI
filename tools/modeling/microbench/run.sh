#!/usr/bin/env bash
# Build and run the microbenchmarks of tools/modeling on the first visible GPU.
#
#   bash tools/modeling/microbench/run.sh [sync_cost|loop_gap|roi_vs_event|peaks|copy_alloc|l2_cache|first_call ...]
#   (default: the first four; copy_alloc and l2_cache need ~3 GB of device memory and a few minutes)
#
# Binaries go to build/modeling/microbench/; results are printed only (peaks prints one JSON object,
# hpcperf-model-peaks-1). Run it on an otherwise idle GPU (the numbers are microseconds; peaks needs
# ~9 GB of device memory). NVCC and HPCPERF_CUDA_ARCH (default native) override the build.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="$REPO/build/modeling/microbench"
NVCC="${NVCC:-nvcc}"
ARCH="${HPCPERF_CUDA_ARCH:-native}"

names=("$@")
[ ${#names[@]} -gt 0 ] || names=(sync_cost loop_gap roi_vs_event peaks)
mkdir -p "$OUT"
for n in "${names[@]}"; do
    src="$HERE/$n.cu"
    [ -f "$src" ] || { echo "unknown microbenchmark '$n' (sync_cost, loop_gap, roi_vs_event, peaks, copy_alloc, l2_cache, first_call)" >&2; exit 2; }
    "$NVCC" -O2 -std=c++17 --extended-lambda -arch="$ARCH" -o "$OUT/$n" "$src" -lcuda
    echo "=== $n"
    "$OUT/$n"
done
