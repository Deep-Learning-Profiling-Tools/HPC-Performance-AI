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

## Structure: frozen driver + implementation (2026-11-24)

| file | role |
|---|---|
| `cuda/main.cu` | the **driver** (frozen): the arguments `n` (2^n values) and `seed` with upstream's bound check, the sequence `rand() % 1000` in host memory, the poisoned result buffer, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture of `sorted`, the CPU reference (upstream's serial `BitonicSort` + `memcmp`, `HPCPERF_CPU_REFERENCE=1` only) and the prints |
| `cuda/impl/impl.h` | the **interface**: `Input {a, n}`, `Output {a}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `bitonic_sort_cuda`): upstream's `bitonic_sort` kernel and `ParallelBitonicSort` -- device allocation, the upload, the n(n+1)/2 launches (one per step and stage, blocks of `BLOCK_SIZE` = 256 threads, upstream's only configuration), the copy-back |
| `hip/` | the same layout for HIP (untested: no ROCm) |

The driver now keeps the input and the result in separate host buffers (upstream sorted `data_gpu` in place): the input is generated into `data_in` together with the CPU reference's copy `data_cpu` (the same `rand()` stream as before), and the result buffer `data_gpu` is poisoned (all-ones bytes, -1, never a generated value) before the ROI, so an implementation that writes nothing fails the comparison. Upstream's chrono timer, the `cudaDeviceSynchronize` that only served it and its "Total kernel execution time" print are gone. Kernel and the order of the device calls are upstream's; the kernel's SASS and the host code of the CPU reference (`SwapElements`) are identical to the pre-split build's (cuobjdump / objdump of both B200 builds, 2026-11-24), so the sorted array is bit-identical by construction (not re-run: no GPU was used for the split).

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

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cu` (`hip/main.cu` the same): before `HPCPERF_ROI_BEGIN_SYNC` the 2^n values `rand() % 1000` generated in host memory, the poisoned result buffer and `cudaFree(0)` (`hipFree(0)`), the device context; inside exactly `impl_run(in, out)` -- the device allocation, the upload, all n(n+1)/2 stage launches and the copy-back of the sorted array; nothing is excluded and no timer runs. After `HPCPERF_ROI_END_SYNC`: a device-error check (the implementation's calls are unchecked, as upstream's; a pending allocation, launch or copy error prints `CUDA error: ...` and exits 1), `impl_release()` (device free), the golden capture of `sorted`, and the serial CPU sort + `memcmp` only with `HPCPERF_CPU_REFERENCE=1`. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 152 (3 source files, cuda/ + common/: driver `main.cu` 98, `impl/impl.h` 12, `impl/default.cu` 42; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: 152 (3 source files, hip/ + common/; same split)

## Size tiers (Level 1, 2026-11-24)

The registered performance inputs are three size tiers s / m / l of the task (device footprint targets 8 / 64 / 192 MiB; rule and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"). They replaced the earlier performance inputs on 2026-11-24.

- basis: footprint; scaled: exponent, elements
- fixed: the seed 2 (second argument, registered as k)
- footprint: footprint = 4 B x 2^exponent
- default input: `exp24`

| id | tier | params | footprint (MiB) |
|---|---|---|--:|
| `exp22` | s | exponent 22, elements 4194304, k 2 | 16.0 |
| `exp24` | m | exponent 24, elements 16777216, k 2 | 64.0 |
| `exp26` | l | exponent 26, elements 67108864, k 2 | 256.0 |
