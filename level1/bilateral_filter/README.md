# Bilateral Filter

Edge-preserving bilateral filter over a synthetic image.

## Source

Source suite: HeCBench (src/bilateral-cuda, src/bilateral-hip)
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
cmake -S level1/bilateral_filter -B build/bilateral_filter/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/bilateral_filter/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/bilateral_filter -B build/bilateral_filter/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/bilateral_filter/hip
```

## Run

```bash
./build/bilateral_filter/cuda/bilateral_filter_cuda 2960 1440 0.5 0.5 1000
```

## Validation

Golden reference (tools/golden): a plain run captures the 3x3, 6x6 and 9x9 filtered images (`dst.r3/r6/r9`; max |a - g| <= 1e-3 minus the golden's own deviation from the CPU reference), and `tools/golden/hpcperf_golden.py check` compares the capture with the frozen B200 reference `reference/<input_id>.json` (inputs.yaml `golden:` / `check:`). ctest runs the registry's default input this way (`hpcperf_golden.py run`). The upstream CPU reference (`reference<R>` from `common/reference.h`, |cpu - gpu| <= 1e-3 per pixel) stays in the source and runs only with `HPCPERF_CPU_REFERENCE=1`, which `hpcperf_golden.py make` uses once to validate a new reference.

Run it via:

```bash
ctest --test-dir build/bilateral_filter/cuda --output-on-failure
```


**Measurement switch.** By default the host-side CPU reference is skipped and the benchmark prints `SKIP_VERIFY` (exit 0), so a plain run, ctest, `tools/inputs` and `tools/timing` never execute it; `HPCPERF_CPU_REFERENCE=1` (offline, golden make only) turns it on, `HPCPERF_SKIP_VERIFY=1` keeps it off regardless. Output capture (`HPCPERF_GOLDEN_DUMP`) is outside the timed region. See [tools/golden/hpcperf_golden.h](../../tools/golden/hpcperf_golden.h) and [tools/timing/README.md](../../tools/timing/README.md).

**Measurement markers.** The region of interest `tools/timing` measures (Level 1 rule: from the input in host memory to the checked result in host memory) is marked with `hpcperf_roi.h` in `cuda/main.cu` and `hip/main.cu` (same placement). Before the first `HPCPERF_ROI_BEGIN_SYNC`: argument parsing, then `cudaFree(0)` (`hipFree(0)`) so the device context is created outside. Four entries, summed: the shared set-up (device and host allocations, the image upload), then one entry per filter radius 3x3, 6x6, 9x9 (its `repeat` launches inside upstream's chrono timer, its "Average kernel execution time" print and the copy-back of the filtered image). Excluded inside the set-up entry (`HPCPERF_ROI_EXCLUDE_*`): the `srand(123)` image generation, input provision that upstream performs after the device allocation. After each radius entry's `HPCPERF_ROI_END_SYNC`: a device-error check (the device calls inside the ROI are unchecked, as upstream, so a failed allocation, launch or copy exits 1 there), the golden capture of that image, and the comparison with `reference<R>` (`HPCPERF_CPU_REFERENCE=1` only); the final PASS/FAIL/SKIP_VERIFY print comes last. Insertions only (context call, markers, exclude, error checks); a no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 213 (2 source files, cuda/ + common/; non-blank non-comment lines, recounted 2026-11-24 -- method in level1/README.md)
HIP: 210 (2 source files, hip/ + common/)
