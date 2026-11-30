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

## Structure: frozen driver + implementation (2026-11-24)

| file | role |
|---|---|
| `common/main.cpp` | the **driver** (frozen; shared by CUDA and HIP, built by the host compiler): the argument, the string (`srand(123)`, characters of `ATCG`) with the `ETX` terminator appended, its conversion to the n characters before the `ETX` (as upstream's `std::string` conversion inside `bwt()`), the poisoned result buffer, `hpcperf_device_init()`, the ROI around one `impl_run(in, out)`, `hpcperf_device_check()`, `impl_release()`, the golden capture of `bwt`, the host transform `bwt_cpu` and its comparison (`HPCPERF_CPU_REFERENCE=1` only) and the prints; `common/bwt.hpp` defines `ETX` |
| `cuda/device.cu` | the driver's **device helpers** (frozen, part of the driver): `hpcperf_device_init()` = `cudaFree(0)` (device context) and `hpcperf_device_check()` (exit 1 on a pending device error) |
| `cuda/impl/impl.h` | the **interface** (plain C++): `Input {sequence, n}`, `Output {bwt}`, `impl_run`, `impl_release`; the driver includes it as `impl/impl.h` (the backend directory is on the include path) |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `burrows_wheeler_transform_cuda`; formerly `cuda/bwt.cu`, upstream's `bwt_with_suffix_array`): the kernels, device allocation, the rotation table, the upload, the bitonic sort (one launch per step, blocks of 256 threads, upstream's only launch configuration), the reconstruction, the copy-back of the transform; upstream's copy-back of the whole rotation table (`table_size` ints, freed unused by upstream's `bwt()`) is removed as dead work (2026-11-29, the user's decision) |
| `hip/` | the same layout for HIP (`hip/device.cu`, `hip/impl/`; untested: no ROCm) |

The transform is copied straight into the driver's poisoned result buffer (all-ones bytes, no character of the alphabet; upstream copied it into a `malloc`ed buffer and returned a `std::string` built from it), and the device buffer of the transform, which upstream never freed, is freed by `impl_release()` after the ROI. With the split upstream's device timer (`Device time: <ms>` around `bwt()`) and its host-transform timer (`Host time`, `HPCPERF_CPU_REFERENCE=1` only) are gone; the host transform runs after the ROI (before: before the device run, outside the ROI either way). Host memory at the largest registered input (`n40000000`): the string, its converted copy and the result, 3 x 40 MB, plus the 268 MB rotation-table copy the implementation makes inside the ROI. Kernels and the order of the device calls are upstream's; the kernels' SASS (`generate_table`, `bitonic_sort_step` with the inlined `compare_rotations`, `reconstruct_sequence`) is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24), so the transform is bit-identical by construction (not re-run: no GPU was used for the split).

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

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `common/main.cpp` (the same for CUDA and HIP): before `HPCPERF_ROI_BEGIN_SYNC` the generated string and its conversion, the poisoned result buffer and `hpcperf_device_init()` = `cudaFree(0)` (`hipFree(0)`, `cuda/device.cu` / `hip/device.cu`), the device context; inside exactly `impl_run(in, out)` -- the allocations, the rotation-table kernel, the upload, the bitonic sort steps, the reconstruction kernel, the copy-back of the transform, the frees of the device table and string (upstream's copy-back of the whole rotation table into a fresh host buffer, freed unused, is removed as dead work since 2026-11-29: 128 MiB, 37 of the 163 ms ROI at the l tier); after `HPCPERF_ROI_END_SYNC` `hpcperf_device_check()` (the implementation's device calls are unchecked, as upstream's; a pending allocation, launch or copy error prints `CUDA error: ...` and exits 1), `impl_release()`, the golden capture of `bwt`, and the host transform `bwt_cpu` with its comparison only with `HPCPERF_CPU_REFERENCE=1`. Nothing is excluded. Before the split the one entry also held upstream's device timer start and the conversion of the C string to `std::string`; the conversion now precedes the ROI. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 177 (5 source files, cuda/ + common/: driver `common/main.cpp` 72, `common/bwt.hpp` 4, `cuda/device.cu` 9, `impl/impl.h` 12, `impl/default.cu` 80; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: 177 (5 source files, hip/ + common/; same split)

## Size tiers (Level 1, 2026-11-24)

The registered performance inputs are three size tiers s / m / l of the task (device footprint targets 8 / 64 / 192 MiB; rule and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"). They replaced the earlier performance inputs on 2026-11-24.

- basis: footprint; scaled: string_length
- fixed: none
- footprint: footprint = 4 B x table (the next power of two >= n) + 2 n bytes (sequence, transformed)
- default input: `n8388608`

| id | tier | params | footprint (MiB) |
|---|---|---|--:|
| `n1100000` | s | string_length 1100000 | 10.1 |
| `n8388608` | m | string_length 8388608 | 48.0 |
| `n33554432` | l | string_length 33554432 | 192.0 |
