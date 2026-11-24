# All-Pairs Distance

All-pairs Hamming-style distance between 224 instances (upstream's compile-time constant; a driver argument since
2026-11-24) of 4096 attributes (compile-time constant), stored one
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

## Structure: frozen driver + one implementation per version (2026-11-24)

| file | role |
|---|---|
| `cuda/main.cu` | the **driver** (frozen): the arguments (`<iterations> [<instances>]`), upstream's input (`srand(2)`, `random() % 3` per attribute) in host memory, the poisoned output buffer, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture, the CPU reference (`HPCPERF_CPU_REFERENCE=1` only) and the prints |
| `cuda/impl/impl.h` | the **interface**: `Input {data, instances, iterations}`, `Output {distance}`, `impl_run`, `impl_release`, `impl_version` (names the captured output); `INSTANCES` = 224 (the driver's default instance count), `ATTRIBUTES` = 4096 |
| `cuda/impl/<version>.cu` | one **implementation** per version: everything between the ROI markers -- device allocation, the upload, the `iterations` clears and launches, the copy-back of the matrix |
| `hip/` | the same layout for HIP (untested: no ROCm) |

| version (`inputs.yaml` `versions:`) | executable | kernel | golden output |
|---|---|---|---|
| `k1` | `all_pairs_distance_k1_cuda` | registers + one `atomicAdd` per thread and `char4` step | `distance.k1` |
| `k2` | `all_pairs_distance_k2_cuda` | registers + shared-memory tree reduction per block | `distance.k2` |
| `k3` | `all_pairs_distance_k3_cuda` | registers + CUB `BlockReduce` per block | `distance.k3` |

The version is chosen only by which implementation is linked (one CMake target per version, the uniform Level 1 flags, no definitions). Launch configuration: upstream's only one, `instances` x `instances` blocks of `THREADS` = 128 threads. Size tiers (2026-11-24; CUDA and HIP): the instance count is the optional second driver argument and the field `Input.instances` (upstream: the compile-time `INSTANCES` = 224, still the default, so upstream's `./main 10000` is unchanged); the kernels take it as an argument `instances` in place of the constant (the index expressions `INSTANCES*gx + gy` / `INSTANCES*gy + gx` become `instances*gx + gy` / `instances*gy + gx`, nothing else in the kernels changes), the device buffers, the copies and the host buffers are sized from it, and the CPU reference `CPU()` takes it as a parameter. The driver parses the arguments strictly and refuses (message, exit 2) a non-integer, `iterations` < 1 (0 left the poisoned matrix as the result) and more than 46340 instances (the kernels index the instances^2 matrix with `int`); a wrong argument count is upstream's usage message (exit 1). With another instance count the random data differ from the first instance on (upstream's generator fills attribute-major: `data[i + 4096 * j]` for attribute i, instance j). Upstream ran the three kernels one after the other in one process, each inside a chrono timer; with the split the timers, the `cudaDeviceSynchronize` that only served them, the "Average kernel execution time" and "CPU time" prints and the golden poison of the device matrix are gone (each version is its own process; the driver poisons its host output buffer instead). Kernels and the order of the device calls are upstream's; the kernels' SASS is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24), so the outputs are bit-identical by construction (not re-run: no GPU was used for the split).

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
./build/all_pairs_distance/cuda/all_pairs_distance_k1_cuda 10000   # upstream's run line; likewise _k2_ and _k3_
./build/all_pairs_distance/cuda/all_pairs_distance_k1_cuda 1 3616  # size tier m: one pass over 3616 instances
```

The arguments are the repetition count (`iterations`) and optionally the instance count (default 224); each version prints a description line and `SKIP_VERIFY` (or the CPU check's PASS/FAIL with `HPCPERF_CPU_REFERENCE=1`).

## Registered inputs (size tiers, 2026-11-24)

Three size tiers of one task (tools/inputs/README.md "Size tiers"; every version runs every tier): the instance count is the root of the footprint target rounded to a multiple of 32; `iterations` is 1 in every tier (each pass clears the matrix and recomputes it from the same data: a pure repetition). The work grows as instances^2 x 4096; no tier had to be shrunk for the time cap. The former input `iter10000` (upstream's `./main 10000`) is no longer registered; it stays the ctest command.

| id | tier | params | footprint MiB |
|---|---|---|---|
| `n1024-iter1` (default) | s | 1024 instances x 4096 attributes, iterations 1 | 8.0 |
| `n3616-iter1` | m | 3616 instances x 4096 attributes, iterations 1 | 64.0 |
| `n6592-iter1` | l | 6592 instances x 4096 attributes, iterations 1 | 191.5 |

Footprint = instances x 4096 (char data) + 4 x instances^2 (int distance matrix) bytes.

## Validation

Golden reference (tools/golden): a plain run of a version captures its distance matrix as `distance.<version>` (int, compared exactly) after the ROI; the driver poisons that host buffer (all-ones bytes, -1) before the ROI, so an implementation that writes nothing fails the comparison instead of passing on stale memory. The frozen B200 reference `reference/iter10000.json` (of the former `iter10000` input; the size tiers have no reference yet) holds the three matrices (frozen from the pre-split program, which ran k1, k2, k3 in one process; each version now produces exactly its own `outputs` of `inputs.yaml` `versions:`). The per-version golden check is not wired yet (the golden tools have no version support); ctest runs every version's executable on upstream's run line (`10000`, 224 instances) and requires exit 0 (`all_pairs_distance_<version>_run`; a device error exits 1). The upstream CPU reference (`CPU()` plus `memcmp`) stays in the driver and runs only with `HPCPERF_CPU_REFERENCE=1`, which `hpcperf_golden.py make` uses once to validate a new reference.

Run it via:

```bash
ctest --test-dir build/all_pairs_distance/cuda --output-on-failure
```


**Measurement switch.** By default the host-side CPU reference is skipped and the benchmark prints `SKIP_VERIFY` (exit 0), so a plain run, ctest, `tools/inputs` and `tools/timing` never execute it; `HPCPERF_CPU_REFERENCE=1` (offline, golden make only) turns it on, `HPCPERF_SKIP_VERIFY=1` keeps it off regardless. Output capture (`HPCPERF_GOLDEN_DUMP`) is outside the timed region. See [tools/golden/hpcperf_golden.h](../../tools/golden/hpcperf_golden.h) and [tools/timing/README.md](../../tools/timing/README.md).

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cu` (`hip/main.cu` the same): before `HPCPERF_ROI_BEGIN_SYNC` the generated attribute data, the poisoned output buffer and `cudaFree(0)` (`hipFree(0)`); inside exactly `impl_run(in, out)` -- device allocation, upload, the `iterations` memset + launch pairs, the copy-back; after `HPCPERF_ROI_END_SYNC` a device-error check (exit 1; the implementation's device calls are unchecked, as upstream's), `impl_release()` (device frees), the golden capture, the prints and the CPU reference (`HPCPERF_CPU_REFERENCE=1` only). Nothing is excluded. Before the split the ROI had four entries in one process (the shared set-up, then one per kernel); the set-up is now part of every version's single entry. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 277 (5 source files, cuda/ + common/: driver `main.cu` 90, `impl/impl.h` 16, `impl/k1.cu` 50, `impl/k2.cu` 63, `impl/k3.cu` 58; non-blank non-comment lines, recounted 2026-11-24 after the instance-count argument -- method in level1/README.md; one executable compiles the driver, `impl.h` and one version: 156 to 169)
HIP: 277 (5 source files, hip/ + common/; same split)
