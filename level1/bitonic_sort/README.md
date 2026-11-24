# Bitonic Sort

Bitonic sorting network over a power-of-two-sized integer array.

## Source

Source suite: HeCBench (src/bitonic-sort-cuda, src/bitonic-sort-hip)
Upstream repository: https://github.com/ORNL/HeCBench
Upstream commit: 23714d9980070bc5543e99c11fd93ee6f79c6947

## Verified Environment

GCC/G++ 13.3.0 (conda, pinned) | C++20 | CMake 3.28.4 | Ninja 1.13.2 | Python 3.12.3
CUDA Toolkit 13.2 (nvcc 13.2.78, /usr/local/cuda) | NVIDIA B200 (sm_100), driver 595.58.03
HIP/ROCm: source + build config present where noted, unverified (no AMD GPU available)

Reproduce the toolchain from the repository root: `./setup_env.sh` then
`source hpcperf_env.sh` (all user-space versions are pinned in environment.yml).

## Backends

CUDA: working (configure + build + run + validation verified on B200)
HIP: extracted, untested (no AMD GPU / ROCm on the development machine)

## Build

```bash
source hpcperf_env.sh
cmake -S level1/bitonic_sort -B build/bitonic_sort/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/bitonic_sort/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/bitonic_sort -B build/bitonic_sort/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/bitonic_sort/hip
```

## Run

```bash
./build/bitonic_sort/cuda/bitonic_sort_cuda 25 2
```

## Validation

Golden reference (tools/golden): a plain run captures the sorted array (`sorted`, int, compared exactly by sha256 -- `mode: hash`, no bytes are written), and `tools/golden/hpcperf_golden.py check` compares the capture with the frozen B200 reference `reference/<input_id>.json` (inputs.yaml `golden:` / `check:`). ctest runs the registry's default input this way (`hpcperf_golden.py run`). The upstream CPU reference (serial host `BitonicSort` plus `memcmp`) stays in the source and runs only with `HPCPERF_CPU_REFERENCE=1`, which `hpcperf_golden.py make` uses once to validate a new reference.

Run it via:

```bash
ctest --test-dir build/bitonic_sort/cuda --output-on-failure
```


**Measurement switch.** By default the host-side CPU reference is skipped and the benchmark prints `SKIP_VERIFY` (exit 0), so a plain run, ctest, `tools/inputs` and `tools/timing` never execute it; `HPCPERF_CPU_REFERENCE=1` (offline, golden make only) turns it on, `HPCPERF_SKIP_VERIFY=1` keeps it off regardless. Output capture (`HPCPERF_GOLDEN_DUMP`) is outside the timed region. See [tools/golden/hpcperf_golden.h](../../tools/golden/hpcperf_golden.h) and [tools/timing/README.md](../../tools/timing/README.md).

**Measurement markers.** The region of interest `tools/timing` measures is marked with `hpcperf_roi.h` in `cuda/main.cu` and `hip/main.cu` (`ParallelBitonicSort`), under the Level 1 rule (from the input in host memory to the checked result in host memory). Before `HPCPERF_ROI_BEGIN_SYNC`: the 2^n values `rand() % 1000` generated in host memory and `cudaFree(0)` (`hipFree(0)`), the device context. Inside (one entry): the device allocation, the upload, all n(n+1)/2 stage launches with upstream's chrono timer and its `Total kernel execution time` print, and the copy-back of the sorted array. No excludes. After `HPCPERF_ROI_END_SYNC`: a device-error check (the calls inside are unchecked, as upstream; a pending allocation, launch or copy error prints `CUDA error: ...` and exits 1), the golden capture of `sorted`, and the serial CPU sort + `memcmp` only with `HPCPERF_CPU_REFERENCE=1`. Insertions only (context call, markers, error check, golden capture). A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 133 (1 source file, cuda/ + common/; non-blank non-comment lines, recounted 2026-11-24 -- method in level1/README.md)
HIP: 129 (1 source file, hip/ + common/)
