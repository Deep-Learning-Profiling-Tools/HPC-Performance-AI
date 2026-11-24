# MurmurHash3

MurmurHash3 128-bit (x64 variant) hashing of a batch of keys on the GPU, one thread per key. Key i has a random
length (`rand() % 10000` bytes, `srand(3)`) and deterministic contents (byte c = `c % 256`, the same pattern in every
key) and is hashed with seed i. The concatenated keys are addressed with `uint32_t` offsets (no size guard): the key
buffer must stay below 4 GiB, about 850,000 keys (inputs.yaml, `k200000`).

Selection note: this benchmark replaced `triangle_counting` (Kokkos Kernels)
by project decision on 2026-08-31 -- upstream Kokkos Kernels has no GPU
triangle-counting implementation to extract (its GPU functor is an empty
stub; see the repository history / final reports for the evidence).

## Source

Source suite: HeCBench (src/murmurhash3-cuda, src/murmurhash3-hip)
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
| `cuda/main.cu` | the **driver** (frozen; with `cuda/impl/`, formerly `cuda/murmurhash3.cu`): the arguments, upstream's keys (lengths `rand() % 10000` after `srand(3)`, byte `c` = `c % 256`, one host buffer per key) and the host reference hashes (`HPCPERF_CPU_REFERENCE=1` only), the poisoned result buffer, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture of `hash`, the comparison with the host reference and the prints |
| `cuda/impl/impl.h` | the **interface**: `Input {keys, length, numKeys, repeat}`, `Output {hash}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `murmurhash3_cuda`): the hash function and kernel, the packing of the keys into one byte array with an offset array (host steps of the task), device allocation, the three uploads, the `repeat` launches (blocks of `BLOCK_SIZE` = 256 threads, upstream's only configuration), the copy-back |
| `hip/` | the same layout for HIP (untested: no ROCm) |

`MurmurHash3_x64_128` and its helpers exist twice: the kernel's copy in the implementation and the host reference's copy in the driver, which is `static` there (with external linkage the hash function would be a duplicate symbol, and the linker could merge the `inline` helpers, so that a changed implementation could change the CPU reference). Upstream's chrono timer, the two `cudaDeviceSynchronize` that only served it and its "Average kernel execution time" print are gone, and so is upstream's `assert` check of the packing (compiled out by the Release build's `-DNDEBUG`; it was the ROI's one exclude, now none). The host result array (upstream's `d_out`, allocated inside its timed region) is allocated by the driver before the ROI and poisoned (all-ones bytes), so an implementation that writes nothing fails the comparison. Kernel and the order of the device calls are upstream's; the kernel's SASS is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24), so the hashes are bit-identical by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/murmurhash3 -B build/murmurhash3/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/murmurhash3/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/murmurhash3 -B build/murmurhash3/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/murmurhash3/hip
```

## Run

```bash
./build/murmurhash3/cuda/murmurhash3_cuda 100000 100
```

(arguments: number of keys, repeat count -- the upstream canonical run)

## Validation

Golden reference (tools/golden): a plain run captures the GPU hashes `hash` (u64, 2 x numKeys: both 64-bit halves of every key's 128-bit hash; `HPCPERF_GOLDEN_DUMP`) and `hpcperf_golden.py check` compares them byte for byte with the frozen B200 reference `reference/<input>.json`, exactly as upstream compared them with the host MurmurHash3 reference. The host reference itself (prints SUCCESS/FAIL) runs only on the explicit offline request below. ctest runs `hpcperf_golden.py run` on the registry's default input (`k100000`, the former ctest arguments `100000 100`); the `check:` block of `inputs.yaml` does the same for every registered input.

```bash
ctest --test-dir build/murmurhash3/cuda --output-on-failure
```


**CPU reference switch.** By default the host-side CPU check is skipped: the benchmark prints `SKIP_VERIFY` (never SUCCESS/FAIL) and its correctness is the golden check above. `HPCPERF_CPU_REFERENCE=1` runs the CPU reference (offline only: `hpcperf_golden.py make` uses it once to validate a new golden reference; no measurement, check or ctest path sets it, and nothing falls back to it); `HPCPERF_SKIP_VERIFY=1` (tools/timing) keeps it off as well. See [tools/golden](../../tools/golden/) and [tools/timing/README.md](../../tools/timing/README.md).

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cu` (`hip/main.cu` the same): before `HPCPERF_ROI_BEGIN_SYNC` the generated keys in host memory (one buffer per key), the host reference hashes only with `HPCPERF_CPU_REFERENCE=1`, the poisoned result buffer and `cudaFree(0)` (`hipFree(0)`), the device context; inside exactly `impl_run(in, out)` -- the packing of the keys into one buffer with an offset array (data-dependent preprocessing), the device allocations, the three uploads, the `repeat` launches and the copy-back of the 2 x numKeys hash words; nothing is excluded and no timer runs. After `HPCPERF_ROI_END_SYNC`: a device-error check (the implementation's calls are unchecked, as upstream's; a pending allocation, launch or copy error prints `CUDA error: ...` and exits 1), `impl_release()` (the packed host arrays and the device buffers), the golden capture of `hash`, and the comparison with the host reference only with `HPCPERF_CPU_REFERENCE=1`. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 308 (3 source files, cuda/: driver `main.cu` 151, `impl/impl.h` 15, `impl/default.cu` 142; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: 308 (3 source files, hip/; same split)

## Size tiers (Level 1, 2026-11-24)

The registered performance inputs are three size tiers s / m / l of the task (device footprint targets 8 / 64 / 192 MiB; rule and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"). They replaced the earlier performance inputs on 2026-11-24.

- basis: footprint; scaled: keys
- fixed: repeat 1 (pure repetition: every launch hashes the same keys -- cuda/impl/default.cu:183)
- footprint: footprint = the packed key bytes (lengths rand() % 10000 after srand(3)) + 24 B x keys
- default input: `k40000-r1`

| id | tier | params | footprint (MiB) |
|---|---|---|--:|
| `k1700-r1` | s | keys 1700, repeat 1 | 8.1 |
| `k13000-r1` | m | keys 13000, repeat 1 | 62.4 |
| `k40000-r1` | l | keys 40000, repeat 1 | 192.3 |
