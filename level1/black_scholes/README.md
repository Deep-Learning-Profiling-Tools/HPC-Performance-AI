# Black-Scholes

Black-Scholes European option pricing over a random batch.

## Source

Source suite: Hetero-Mark (src/bs (benchmark + cuda + hip))
Upstream repository: https://github.com/NUCAR-DEV/Hetero-Mark
Upstream commit: aa685e02705f4be380cba215c6df10b42262a9cd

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
| `cuda/main.cc` | the **driver** (frozen; replaces upstream's command-line framework and `BenchmarkRunner`): the arguments, `BsBenchmark::Initialize()` (the input), `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture, `Verify()` (`HPCPERF_CPU_REFERENCE=1` only), `Cleanup()` |
| `common/bs_benchmark.{h,cc}` | the driver's part of upstream's `BsBenchmark`: the option generator (`rand_r` seeded with the option count, padded to whole tiles of 256), the poisoned result buffers, the CPU implementation `BlackScholesCPU` and `Verify()`, the golden capture, the host clean-up |
| `common/hpcperf_measure.h` | the correctness switch (CPU reference off by default) |
| `cuda/impl/impl.h` | the **interface**: `Input {rand_array, num_tiles, tile_size}`, `Output {call_price, put_price}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `black_scholes_cuda`): the device allocations, the upload of the options, the stream, the launches 8 tiles (2048 options, blocks of 64 threads) at a time, each issued only after `cudaStreamQuery` found the previous one finished, the copy-back of both price arrays |
| `hip/main.cc`, `hip/impl/` | the same split of upstream's HIP port (`impl/default.cpp`; untested: no ROCm) |

Gone with the split: upstream's `Benchmark` / `BenchmarkRunner` framework (`common/benchmark*`, `time_*`, `timer*`) with its per-phase timers (`HPCPERF_L1_PHASE_TIMING=1`), the CPU/GPU activity logger (`cpu_gpu_activity_logger.h`: its `GPUOn`/`GPUOff` timers inside the ROI, the per-`Run()` line `CPU: .., GPU: .., both: ..` on stderr, which the ROI excluded, and the `cudaDeviceSynchronize()` before the copy-back that only closed the logger's GPU interval -- the copy waits for the last launch anyway: `stream_` is a blocking stream and the copy runs on the legacy default stream), the CPU-assist branch of `Run()` (CPU tiles from the end while the GPU is busy; it ran only with `active_cpu_`, which the driver always set false) and the data dump `Summarize()` (never called: the driver always ran in quiet mode). The GPU chunk (8 tiles per launch, upstream's default `SetGpuChunk(0)` = `GetNumComputeUnits()`) is now a constant of the implementation. The call and put buffers are allocated and poisoned (all-ones bytes, NaN) before the ROI, so an implementation that writes nothing fails the golden check. Kernel, launch configuration, the chunked launches with their polling and the order of the device calls are upstream's; the kernel's SASS is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24), so the prices are bit-identical by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/black_scholes -B build/black_scholes/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/black_scholes/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/black_scholes -B build/black_scholes/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/black_scholes/hip
```

## Run

```bash
./build/black_scholes/cuda/black_scholes_cuda -x 1048576
```

## Validation

Correctness = the call and put prices of the timed run (all num_tiles x 256 padded elements; captured by `BsBenchmark::CaptureGoldenOutputs`, called by the driver `cuda/main.cc` after the ROI) within max |a - g| <= 1e-4 - d0 of the frozen B200 golden reference `reference/<input_id>.json` (d0 = the golden's own deviation from the CPU implementation; rule in `inputs.yaml` `golden:`). The upstream Verify (every call and put price compared against the CPU implementation `BlackScholesCPU`, |cpu - gpu| > 1e-4 fails with "Verification failed" and exit -1, else prints 'Passed.') validated that reference once and runs only on request (below).

```bash
ctest --test-dir build/black_scholes/cuda --output-on-failure   # golden run of the registry's default input
```

**Correctness switch.** By default the host-side CPU check is skipped and the benchmark prints `SKIP_VERIFY` (tools/timing relies on it); a plain run, ctest, `tools/inputs` and `tools/timing` never run the CPU reference and nothing falls back to it. `HPCPERF_CPU_REFERENCE=1` runs the original CPU check (offline only: `tools/golden/hpcperf_golden.py make` uses it once to validate the golden reference); `HPCPERF_SKIP_VERIFY=1` still forces it off. `HPCPERF_GOLDEN_DUMP=<dir>` makes the run capture its outputs. See [tools/golden/README.md](../../tools/golden/README.md) and [tools/timing/README.md](../../tools/timing/README.md).

**Fixes (HPC-Performance-AI, 2026-11-24; CUDA and HIP).** (1) Sticky errors: upstream's `IsGpuCompleted()` took every status of `cudaStreamQuery` other than success for "still busy" and polled forever after a device fault; now any status other than `cudaErrorNotReady` / `hipErrorNotReady` prints the error and exits 1. (2) A failed run exits 1: the driver calls `CheckDeviceErrors()` right after the ROI (device synchronize + last error, a leftover not-ready status of the polling ignored; upstream checks no allocation, copy or launch, and neither does the implementation). (3) HIP build: the driver `hip/main.cc` is compiled as HIP like the implementation (it includes `<hip/hip_runtime.h>`, which a plain C++ compilation rejects, and carries the ROI markers, so that `hpcperf_roi.h` selects ROCTX; untested).

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cc` (`hip/main.cc` the same). Before `HPCPERF_ROI_BEGIN_SYNC`: `BsBenchmark::Initialize()` generates the random input array (`rand_r`, seed = the option count, padded to whole tiles of 256) and allocates and poisons the call / put buffers, then `cudaFree(0)` / `hipFree(0)` (device context). Inside exactly `impl_run(in, out)`: the device allocations, the upload of the input, the stream creation, the launches, the copy-back of both price arrays. Nothing is excluded and no timer runs. After `HPCPERF_ROI_END_SYNC`: the device-error check (exit 1), `impl_release()` (stream and device frees), the golden capture, the CPU check (`HPCPERF_CPU_REFERENCE=1` only), the host clean-up. The ROI is launch/latency bound by upstream design: the implementation issues the tiles 8 per launch (one tile = 256 options, 2048 options per launch of 64-thread blocks) and polls `cudaStreamQuery` until the previous launch has finished before it issues the next, so the 1,048,576 options of the default input take 512 dependent launches. Not pure insertions: upstream's warm-up `Run()` (`warm_up_time_` = 1) is removed; upstream's zero-filled host price arrays and their two uploads are removed as dead work (2026-11-29, the user's decision: the kernel overwrites every element of both device arrays; 2 x 4n bytes of host writes and H2D copies, about 9% of the l-tier ROI in the copies alone); the split replaced upstream's `BenchmarkRunner` (before it the ROI opened inside `Initialize()`, closed after the `Run()` loop and excluded the activity line), and the polling fix above. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 314 (6 source files, cuda/ + common/: driver `main.cc` 47, `common/bs_benchmark.cc` 102, `common/bs_benchmark.h` 40, `common/hpcperf_measure.h` 8, `impl/impl.h` 15, `impl/default.cu` 102; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md; before it 731 in 21 files)
HIP: 314 (6 source files, hip/ + common/; same split, `impl/default.cpp` 102; before it 730 in 21 files)

## Size tiers (Level 1, 2026-11-24)

The registered performance inputs are three size tiers s / m / l of the task (device footprint targets 8 / 64 / 192 MiB; rule and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"). They replaced the earlier performance inputs on 2026-11-24.

- basis: footprint; scaled: options
- fixed: none (no repetition; the option count is the only size)
- footprint: footprint = 12 B x options (rand_array, call_price, put_price floats); the three inputs registered in 2026-10 fall into s / m / l and are kept unchanged
- default input: `x1048576`

| id | tier | params | footprint (MiB) |
|---|---|---|--:|
| `x1048576` | s | options 1048576 | 12.0 |
| `x4194304` | m | options 4194304 | 48.0 |
| `x16777216` | l | options 16777216 | 192.0 |
