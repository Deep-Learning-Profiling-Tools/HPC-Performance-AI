# Adam

Adam optimizer update step over a parameter vector, repeated for multiple time steps.

## Source

Source suite: HeCBench (src/adam-cuda, src/adam-hip)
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
| `cuda/main.cu` | the **driver** (frozen): the arguments, upstream's input (`m`, `v`, `g`, `p` from `std::mt19937(19937)`) in host memory, upstream's constants, the poisoned result buffer, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture of `p`, the CPU reference (`common/reference.h`, `HPCPERF_CPU_REFERENCE=1` only) and the prints |
| `cuda/impl/impl.h` | the **interface**: `Input {m, v, g, p, vector_size, time_step, repeat, beta1, beta2, eps, grad_scale, step_size, decay, mode}`, `Output {p}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `adam_cuda`): upstream's `adam` kernel, device allocation, the uploads of `m`, `v`, `g`, `p`, the `repeat` launches (blocks of 256 threads over `vector_size`, upstream's only configuration), the copy-back of `p` |
| `common/reference.h` | `adamMode_t` and upstream's CPU reference; an include guard added, since the driver and the interface both include it |
| `hip/` | the same layout for HIP (untested: no ROCm) |

The driver now keeps the input `p` and the result in separate host buffers (upstream copied the result back into `p`); the result buffer is poisoned (all-ones bytes, NaN) before the ROI, so an implementation that writes nothing fails the comparison. Upstream's constants (`step_size`, `decay`, `beta1`, `beta2`, `eps`, `grad_scale`, `mode`), which `main()` set between the uploads and the launches, are defined by the driver and passed in `Input` (the CPU reference uses the same values). Upstream's chrono timer, the two `cudaDeviceSynchronize` that only served it and its "Average kernel execution time" print are gone. Kernel and the order of the device calls are upstream's; the kernel's SASS is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24), so `p` is bit-identical by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/adam -B build/adam/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/adam/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/adam -B build/adam/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/adam/hip
```

## Run

```bash
./build/adam/cuda/adam_cuda 10000 200 100
```

## Validation

Golden reference (tools/golden): a plain run captures the updated parameter vector `p` (max |a - g| <= 1e-3 minus the golden's own deviation d0 from the CPU reference), and `tools/golden/hpcperf_golden.py check` compares the capture with the frozen B200 reference `reference/<input_id>.json` (inputs.yaml `golden:` / `check:`). ctest runs the registry's default input this way (`hpcperf_golden.py run`). The upstream CPU reference (`reference.h`, element-wise |cpu - gpu| <= 1e-3; prints PASS/FAIL) stays in the source and runs only with `HPCPERF_CPU_REFERENCE=1`, which `hpcperf_golden.py make` uses once to validate a new reference.

Run it via:

```bash
ctest --test-dir build/adam/cuda --output-on-failure
```


**Measurement switch.** By default the host-side CPU reference is skipped and the benchmark prints `SKIP_VERIFY` (exit 0), so a plain run, ctest, `tools/inputs` and `tools/timing` never execute it; `HPCPERF_CPU_REFERENCE=1` (offline, golden make only) turns it on, `HPCPERF_SKIP_VERIFY=1` keeps it off regardless. Output capture (`HPCPERF_GOLDEN_DUMP`) is outside the timed region. See [tools/golden/hpcperf_golden.h](../../tools/golden/hpcperf_golden.h) and [tools/timing/README.md](../../tools/timing/README.md).

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cu` (`hip/main.cu` the same): before `HPCPERF_ROI_BEGIN_SYNC` the generated vectors `m`, `v`, `g`, `p` in host memory, the poisoned result buffer and `cudaFree(0)` (`hipFree(0)`) so the device context is created outside; inside exactly `impl_run(in, out)` -- the four device allocations and uploads, the `repeat` launches of the Adam kernel and the copy-back of `p`; nothing is excluded and no timer runs. After `HPCPERF_ROI_END_SYNC`: a device-error check (the implementation's device calls are unchecked, as upstream's, so a failed allocation, launch or copy is reported here and exits 1), `impl_release()` (device frees), the golden capture of `p`, and the CPU reference with its PASS/FAIL and checksum prints (`HPCPERF_CPU_REFERENCE=1` only). A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 229 (4 source files, cuda/ + common/: driver `main.cu` 91, `impl/impl.h` 20, `impl/default.cu` 75, `common/reference.h` 43; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: 229 (4 source files, hip/ + common/; same split)

## Size tiers (Level 1, 2026-11-24)

The registered performance inputs are three size tiers s / m / l of the task (device footprint targets 8 / 64 / 192 MiB; rule and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"). They replaced the earlier performance inputs on 2026-11-24.

- basis: footprint; scaled: vector_size
- fixed: time_steps 200 and repeat 100 (accumulating: every one of the repeat launches updates m, v and p in place -- cuda/impl/default.cu:70; owner decision 2026-11-24)
- footprint: footprint = 16 B x vector_size (m, v, g, p floats)
- default input: `n524288-t200`

| id | tier | params | footprint (MiB) |
|---|---|---|--:|
| `n524288-t200` | s | vector_size 524288, time_steps 200, repeat 100 | 8.0 |
| `n4194304-t200` | m | vector_size 4194304, time_steps 200, repeat 100 | 64.0 |
| `n12582912-t200` | l | vector_size 12582912, time_steps 200, repeat 100 | 192.0 |
