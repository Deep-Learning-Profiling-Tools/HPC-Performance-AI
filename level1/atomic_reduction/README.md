# Atomic Reduction

Sum reduction of an integer array implemented with atomic operations in several kernel variants.

## Source

Source suite: HeCBench (src/atomicReduction-cuda, src/atomicReduction-hip)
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
cmake -S level1/atomic_reduction -B build/atomic_reduction/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/atomic_reduction/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/atomic_reduction -B build/atomic_reduction/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/atomic_reduction/hip
```

## Run

```bash
./build/atomic_reduction/cuda/atomic_reduction_cuda
```

Optional arguments `<arrayLength> <N>` (both together; default 52428800 ints, N = 100 timed launches per variant). Size guard (HPC-Performance-AI fix, 2026-11-24; CUDA and HIP): the array length must be a multiple of 16 in [16384, 2145386480], otherwise the program prints an error and exits 2 -- the `_v2`..`_v16` kernels read 2..16 consecutive elements without a tail guard, `_v16` launches `blocks/16` blocks (0 below 16*1024 at block size 1024), and the `int` loop index must not overflow.

## Validation

Golden reference (tools/golden): a plain run captures the 20 reduction sums (`sum.<kernel>.b<block size>`, int, compared exactly); the output all 20 variants share (`out` and the captured host copy `sum`) is poisoned (all-ones bytes, -1) before each variant's timed region, outside it and the timer, so a variant that does not run fails the check instead of passing on the previous variant's identical sum; and `tools/golden/hpcperf_golden.py check` compares the capture with the frozen B200 reference `reference/<input_id>.json` (inputs.yaml `golden:` / `check:`). ctest runs the registry's default input this way (`hpcperf_golden.py run`). The upstream CPU reference (`sum == checksum` against the host sum of the input; prints `VERIFICATION: PASS/FAIL`) stays in the source and runs only with `HPCPERF_CPU_REFERENCE=1`, which `hpcperf_golden.py make` uses once to validate a new reference.

Run it via:

```bash
ctest --test-dir build/atomic_reduction/cuda --output-on-failure
```


**Measurement switch.** By default the host-side CPU reference is skipped and the benchmark prints `SKIP_VERIFY` (exit 0), so a plain run, ctest, `tools/inputs` and `tools/timing` never execute it; `HPCPERF_CPU_REFERENCE=1` (offline, golden make only) turns it on, `HPCPERF_SKIP_VERIFY=1` keeps it off regardless. Output capture (`HPCPERF_GOLDEN_DUMP`) is outside the timed region. See [tools/golden/hpcperf_golden.h](../../tools/golden/hpcperf_golden.h) and [tools/timing/README.md](../../tools/timing/README.md).

**Measurement markers.** The region of interest `tools/timing` measures (Level 1 rule: from the input in host memory to the checked result in host memory) is marked with `hpcperf_roi.h` in `cuda/reduction.cu` and `hip/reduction.cu` (same placement). Before the first `HPCPERF_ROI_BEGIN_SYNC`: the generated `rand() % 2` array and its host checksum, the input-independent device query (`cudaGetDeviceProperties` and the "Device name" print, moved there from after the ROI's start, same stdout order), then `cudaFree(0)` (`hipFree(0)`) so the device context is created outside. 21 entries, summed: the shared set-up (device allocation, upload), then one per kernel variant and block size (5 kernels x block sizes 128/256/512/1024): its `N` memset + launch pairs inside upstream's chrono timer, upstream's "average performance ... GBytes/sec" print and the copy-back of its sum. Nothing is excluded; the golden poison of the shared output runs between the entries. After each variant entry's `HPCPERF_ROI_END_SYNC`: a device-error check (the device calls inside the ROI are unchecked, as upstream, so a failed allocation, launch or copy exits 1 there), the golden capture of the sum, and `sum == checksum` (`HPCPERF_CPU_REFERENCE=1` only). Not pure insertions: upstream's `N` untimed warm-up launches before the timed loops are removed (no in-process warm-up), and the device query is moved before the context; a no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 139 (2 source files, cuda/ + common/; non-blank non-comment lines, recounted 2026-11-24 -- method in level1/README.md)
HIP: 136 (2 source files, hip/ + common/)
