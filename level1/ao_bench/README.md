# AO Bench

Ambient-occlusion ray-tracing mini renderer (aobench) producing a PPM image.

## Source

Source suite: HeCBench (src/aobench-cuda, src/aobench-hip)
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
cmake -S level1/ao_bench -B build/ao_bench/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/ao_bench/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/ao_bench -B build/ao_bench/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/ao_bench/hip
```

## Run

```bash
./build/ao_bench/cuda/ao_bench_cuda 100
```

## Validation

Added sanity check (verify.py): PPM structure, non-degenerate image, and byte-identical output across two runs (deterministic per-pixel RNG). Upstream ships no reference. Since 2026-10-27 the ctest also requires the image to be byte-identical to the frozen B200 reference image of the input (`verify.py --reference reference/iter100.sha256`, i.e. `check_ppm.py`, the registry's check): the sanity checks alone accept a wrong but deterministic, non-constant image. Since 2026-11-24 `verify.py` deletes any existing `ao.ppm` before each run and fails when the run exits 0 without writing a new one, so a stale image from an earlier run is never checked.

Run it via:

```bash
ctest --test-dir build/ao_bench/cuda --output-on-failure
```

**Measurement markers.** The region of interest `tools/timing` measures (Level 1 rule: from the input in host memory to the checked result in host memory) is marked with `hpcperf_roi.h` in `cuda/ao.cu` and `hip/ao.cu` (same placement). Before `HPCPERF_ROI_BEGIN_SYNC`: the scene (`init_scene`, three spheres and a plane), then `cudaFree(0)` (`hipFree(0)`) so the device context is created outside. Inside: the host image buffer and the `iterations` calls of upstream's `render()`, each of which allocates the device image and spheres, uploads the spheres, launches the render kernel inside upstream's chrono timer, copies the image back and frees; nothing is excluded. After `HPCPERF_ROI_END_SYNC`: upstream's "Average kernel time" print and `saveppm` writing `ao.ppm` (checked outside the binary). The allocations, copies, frees and synchronizations inside `render()` are checked by upstream's own `gpuErrchk` (non-zero exit). Insertions only (context call, markers); a no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 331 (1 source file, cuda/ + common/; non-blank non-comment lines, recounted 2026-11-24 -- method in level1/README.md)
HIP: 331 (1 source file, hip/ + common/)
