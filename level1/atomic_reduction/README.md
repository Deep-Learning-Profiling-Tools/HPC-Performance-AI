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

## Structure: frozen driver + one implementation per version (2026-11-24)

| file | role |
|---|---|
| `cuda/main.cu` | the **driver** (frozen): the optional arguments and the size guard, upstream's input (`rand() % 2` per element, the host checksum) in host memory, the device-name query, the poisoned output, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture, the check against the checksum (`HPCPERF_CPU_REFERENCE=1` only) and the prints |
| `cuda/impl/impl.h` | the **interface**: `Input {array, arrayLength, N}`, `Output {sum}`, `impl_run`, `impl_release`, `impl_version` (names the captured output) |
| `cuda/impl/<version>.cu` | one **implementation** per version: its kernel (formerly `common/kernels.h`, removed), device allocation, the upload, the `N` memset + launch pairs, the copy-back of the sum |
| `hip/` | the same layout for HIP (untested: no ROCm) |

| version (`inputs.yaml` `versions:`) | executable | kernel (elements per thread and step) | grid x block | golden output |
|---|---|---|---|---|
| `v1` | `atomic_reduction_v1_cuda` | `atomic_reduction` (1) | `blocks` x 128 | `sum.atomic_reduction.b128` |
| `v2` | `atomic_reduction_v2_cuda` | `atomic_reduction_v2` (2) | `blocks/2` x 128 | `sum.atomic_reduction_v2.b128` |
| `v4` | `atomic_reduction_v4_cuda` | `atomic_reduction_v4` (4) | `blocks/4` x 128 | `sum.atomic_reduction_v4.b128` |
| `v8` | `atomic_reduction_v8_cuda` | `atomic_reduction_v8` (8) | `blocks/8` x 128 | `sum.atomic_reduction_v8.b128` |
| `v16` | `atomic_reduction_v16_cuda` | `atomic_reduction_v16` (16) | `blocks/16` x 128 | `sum.atomic_reduction_v16.b128` |

`blocks` = min(ceil(arrayLength / 128), 2048) = 2048 for every registered input (each size tier has arrayLength >= 262144). The version is chosen only by which implementation is linked (one CMake target per version, the uniform Level 1 flags, no definitions). One launch configuration per version: upstream's first block size, 128 -- upstream ran every kernel at block sizes 128, 256, 512 and 1024 (20 variants in one process), so the 15 sums `sum.<kernel>.b256/.b512/.b1024` of the frozen reference are no longer produced. With the split upstream's chrono timers, the `cudaDeviceSynchronize` calls that only served them (after the upload and after the timed loop), the throughput print ("The average performance of reduction is ... GBytes/sec") and the golden poison of the device output are gone (each version is its own process; the driver poisons its host output instead; upstream's N untimed warm-up launches were already removed under the Level 1 rule). Kernels and the order of the device calls are upstream's; the kernels' SASS is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24), so the sums are bit-identical by construction (integer atomics; not re-run: no GPU was used for the split).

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
./build/atomic_reduction/cuda/atomic_reduction_v1_cuda   # likewise _v2_, _v4_, _v8_, _v16_
```

Optional arguments `<arrayLength> <N>` (both together; default 52428800 ints, N = 100 repetitions). Since 2026-11-24 (size tiers; CUDA and HIP) any other argument count is refused with a usage message and exit 2 (upstream ignored it silently and ran the default), and so is `N < 1` (`N = 0` left the poisoned sum as the result). Size guard (HPC-Performance-AI fix, 2026-11-24; CUDA and HIP): the array length must be a multiple of 16 in [16384, 2145386480], otherwise the program prints an error and exits 2 -- the `_v2`..`_v16` kernels read 2..16 consecutive elements without a tail guard, `_v16` launches `blocks/16` blocks (0 below 16*1024 at upstream's block size 1024), and the `int` loop index must not overflow. The guard is the driver's and unchanged by the split (at block size 128 alone the second condition would allow smaller arrays).

## Registered inputs (size tiers, 2026-11-24)

Three size tiers of one task (tools/inputs/README.md "Size tiers"; every version runs every tier); `repeat` is 1 in every tier (each of upstream's N passes clears the sum and reduces the same array again: a pure repetition). The `default` input (no arguments, N = 100) is no longer registered; the no-argument run is unchanged.

| id | tier | params | footprint MiB |
|---|---|---|---|
| `n2097152-r1` | s | array_size 2097152, repeat 1 | 8.0 |
| `n16777216-r1` | m | array_size 16777216, repeat 1 | 64.0 |
| `n52428800-r1` (default) | l | array_size 52428800 (upstream's default array), repeat 1 | 200.0 |

Footprint = 4 x array_size + 4 bytes (the int array and the int sum).

## Validation

Golden reference (tools/golden): a plain run of a version captures its sum as `sum.<kernel>.b128` (int, compared exactly) after the ROI; the driver poisons the host output (-1) before the ROI, so an implementation that writes nothing fails the comparison instead of passing on a stale value. The frozen B200 reference `reference/default.json` (of the former `default` input; the size tiers have no reference yet) holds the 20 sums of the pre-split program (5 kernels x 4 block sizes in one process); each version now produces exactly its own `outputs` of `inputs.yaml` `versions:`, and the per-version golden check is not wired yet (the golden tools have no version support). ctest runs every version's executable with no arguments (upstream's default problem) and requires exit 0 (`atomic_reduction_<version>_run`; a device error exits 1). The upstream CPU reference (`sum == checksum` against the host sum of the input; prints `VERIFICATION: PASS/FAIL`) stays in the driver and runs only with `HPCPERF_CPU_REFERENCE=1`, which `hpcperf_golden.py make` uses once to validate a new reference.

Run it via:

```bash
ctest --test-dir build/atomic_reduction/cuda --output-on-failure
```


**Measurement switch.** By default the host-side CPU reference is skipped and the benchmark prints `SKIP_VERIFY` (exit 0), so a plain run, ctest, `tools/inputs` and `tools/timing` never execute it; `HPCPERF_CPU_REFERENCE=1` (offline, golden make only) turns it on, `HPCPERF_SKIP_VERIFY=1` keeps it off regardless. Output capture (`HPCPERF_GOLDEN_DUMP`) is outside the timed region. See [tools/golden/hpcperf_golden.h](../../tools/golden/hpcperf_golden.h) and [tools/timing/README.md](../../tools/timing/README.md).

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cu` (`hip/main.cu` the same): before `HPCPERF_ROI_BEGIN_SYNC` the generated `rand() % 2` array and its host checksum, the input-independent device query (`cudaGetDeviceProperties` and the "Device name" print), the poisoned output and `cudaFree(0)` (`hipFree(0)`); inside exactly `impl_run(in, out)` -- device allocation, upload, the `N` memset + launch pairs, the copy-back of the sum; after `HPCPERF_ROI_END_SYNC` a device-error check (exit 1; the implementation's device calls are unchecked, as upstream's), `impl_release()` (device frees), the golden capture, the kernel line and `SKIP_VERIFY` -- or, with `HPCPERF_CPU_REFERENCE=1`, `sum == checksum`. Nothing is excluded. Before the split the ROI had 21 entries in one process (the shared set-up, then one per kernel and block size); the set-up is now part of every version's single entry. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 258 (7 source files, cuda/ + common/: driver `main.cu` 78, `impl/impl.h` 14, `impl/v1.cu` .. `impl/v16.cu` 33 or 34 each; non-blank non-comment lines, recounted 2026-11-24 after the size-tier argument checks -- method in level1/README.md; one executable compiles the driver, `impl.h` and one version: 125 or 126)
HIP: 258 (7 source files, hip/ + common/; same split)
