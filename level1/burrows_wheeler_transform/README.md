# Burrows-Wheeler Transform

Burrows-Wheeler transform of a generated string (n random characters from `ATCG`, `srand(123)`): a bitonic sort on
the GPU of the n cyclic rotations, represented by their start indices (table padded with -1 to the next power of two;
rotations compared character by character), then the last character of each sorted rotation. The `ETX` end marker
(`'\0'`) that `common/main.cpp` appends terminates the C string, so the transform covers the n characters only.

## Source

Source suite: HeCBench (src/bwt-cuda, src/bwt-hip)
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
cmake -S level1/burrows_wheeler_transform -B build/burrows_wheeler_transform/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/burrows_wheeler_transform/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/burrows_wheeler_transform -B build/burrows_wheeler_transform/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/burrows_wheeler_transform/hip
```

## Run

```bash
./build/burrows_wheeler_transform/cuda/burrows_wheeler_transform_cuda 10000000
```

## Validation

Golden reference (tools/golden): a plain run captures the GPU's transformed sequence `bwt` (u8, n characters; `HPCPERF_GOLDEN_DUMP`) and `hpcperf_golden.py check` compares it byte for byte (sha256) with the frozen B200 reference `reference/<input>.json`, exactly as upstream compared it with the host transform `bwt_cpu`. The host transform itself (prints PASS/FAIL) runs only on the explicit offline request below. ctest runs `hpcperf_golden.py run` on the registry's default input (`n10000000`, the former ctest argument); the `check:` block of `inputs.yaml` does the same for every registered input.

Run it via:

```bash
ctest --test-dir build/burrows_wheeler_transform/cuda --output-on-failure
```


**CPU reference switch.** By default the host-side CPU check is skipped: the benchmark prints `SKIP_VERIFY` (never PASS/FAIL) and its correctness is the golden check above. `HPCPERF_CPU_REFERENCE=1` runs the CPU reference (offline only: `hpcperf_golden.py make` uses it once to validate a new golden reference; no measurement, check or ctest path sets it, and nothing falls back to it); `HPCPERF_SKIP_VERIFY=1` (tools/timing) keeps it off as well. See [tools/golden](../../tools/golden/) and [tools/timing/README.md](../../tools/timing/README.md).

**Measurement markers.** The region of interest `tools/timing` measures is marked with `hpcperf_roi.h` in `common/main.cpp` around the call `bwt(sequence)`, under the Level 1 rule (from the input in host memory to the checked result in host memory); `cuda/bwt.cu` and `hip/bwt.cu` provide the context and error-check helpers. Before `HPCPERF_ROI_BEGIN_SYNC`: the generated sequence, the host transform `bwt_cpu` (only with `HPCPERF_CPU_REFERENCE=1`) and `hpcperf_device_init()` = `cudaFree(0)` (`hipFree(0)`), the device context. Inside (one entry): upstream's device timer start, the conversion to `std::string`, and all of `bwt()` -- allocations, the rotation-table kernel, the upload, the bitonic sort steps, the reconstruction kernel, the copy-back of the transform and of the whole rotation table (`table_size` ints, which `bwt()` frees unused; upstream `bwt_with_suffix_array`), the frees and the returned string. No excludes. After `HPCPERF_ROI_END_SYNC`: upstream's `Device time` is taken, `hpcperf_device_check()` (the device calls are unchecked, as upstream; a pending allocation, launch or copy error prints `CUDA error: ...` and exits 1), the golden capture of `bwt`, the prints, and the comparison with `bwt_cpu` only with `HPCPERF_CPU_REFERENCE=1`. Insertions only (context and error-check helpers, markers, golden capture). A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 175 (3 source files, cuda/ + common/; non-blank non-comment lines, recounted 2026-11-24 -- method in level1/README.md)
HIP: 175 (3 source files, hip/ + common/)
