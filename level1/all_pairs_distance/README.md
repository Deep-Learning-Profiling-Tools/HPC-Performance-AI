# All-Pairs Distance

All-pairs Hamming-style distance between 224 instances of 4096 attributes (compile-time constants), stored one
`char` per attribute (values `random() % 3`) and compared four at a time through `char4` loads; three kernel
variants: k1 (registers + atomics), k2 (shared-memory tree reduction), k3 (CUB/hipCUB `BlockReduce`).

## Source

Source suite: HeCBench (src/all-pairs-distance-cuda, src/all-pairs-distance-hip)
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
cmake -S level1/all_pairs_distance -B build/all_pairs_distance/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/all_pairs_distance/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/all_pairs_distance -B build/all_pairs_distance/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/all_pairs_distance/hip
```

## Run

```bash
./build/all_pairs_distance/cuda/all_pairs_distance_cuda 10000
```

## Validation

Golden reference (tools/golden): a plain run captures the three distance matrices (`distance.k1/k2/k3`, int, compared exactly), each after its kernel's timed region; the matrix the three kernels share (`distance_device` and the captured host copy) is poisoned (all-ones bytes, -1) before each timed region, outside it and the timer, so a kernel that does not run fails the check instead of passing on the previous kernel's identical matrix; and `tools/golden/hpcperf_golden.py check` compares the capture with the frozen B200 reference `reference/<input_id>.json` (inputs.yaml `golden:` / `check:`). ctest runs the registry's default input this way (`hpcperf_golden.py run`). The upstream CPU reference (`CPU()` plus one `memcmp` per kernel) stays in the source and runs only with `HPCPERF_CPU_REFERENCE=1`, which `hpcperf_golden.py make` uses once to validate a new reference.

Run it via:

```bash
ctest --test-dir build/all_pairs_distance/cuda --output-on-failure
```


**Measurement switch.** By default the host-side CPU reference is skipped and the benchmark prints `SKIP_VERIFY` (exit 0), so a plain run, ctest, `tools/inputs` and `tools/timing` never execute it; `HPCPERF_CPU_REFERENCE=1` (offline, golden make only) turns it on, `HPCPERF_SKIP_VERIFY=1` keeps it off regardless. Output capture (`HPCPERF_GOLDEN_DUMP`) is outside the timed region. See [tools/golden/hpcperf_golden.h](../../tools/golden/hpcperf_golden.h) and [tools/timing/README.md](../../tools/timing/README.md).

**Measurement markers.** The region of interest `tools/timing` measures (Level 1 rule: from the input in host memory to the checked result in host memory) is marked with `hpcperf_roi.h` in `cuda/main.cu` and `hip/main.cu` (same placement). Before the first `HPCPERF_ROI_BEGIN_SYNC`: the generated attribute data in host memory, then `cudaFree(0)` (`hipFree(0)`) so the device context is created outside. Four entries, summed: the shared set-up (device allocation, upload of the attribute data), then one entry per kernel variant k1, k2, k3 (its `iterations` memset + launch pairs inside upstream's chrono timer, and the copy-back of its distance matrix). Nothing is excluded; the golden poison of the shared matrix and, with `HPCPERF_CPU_REFERENCE=1` only, the CPU reference `CPU()` run between the entries. After each entry's `HPCPERF_ROI_END_SYNC`: a device-error check (the device calls inside the ROI are unchecked, as upstream, so a failed allocation, launch or copy exits 1 there), the golden capture of that matrix, upstream's "Average kernel execution time" print, and the `memcmp` against the CPU reference (`HPCPERF_CPU_REFERENCE=1` only). Insertions only (context call, markers, poison, error checks; the CPU reference sits behind its switch); a no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 240 (1 source file, cuda/ + common/; non-blank non-comment lines, recounted 2026-11-24 -- method in level1/README.md)
HIP: 237 (1 source file, hip/ + common/)
