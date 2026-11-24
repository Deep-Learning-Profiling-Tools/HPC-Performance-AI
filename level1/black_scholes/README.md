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

Correctness = the call and put prices of the timed run (all num_tiles x 256 padded elements; captured by `BsBenchmark::CaptureGoldenOutputs`, called by `common/benchmark_runner.cc` after the ROI) within max |a - g| <= 1e-4 - d0 of the frozen B200 golden reference `reference/<input_id>.json` (d0 = the golden's own deviation from the CPU implementation; rule in `inputs.yaml` `golden:`). The upstream Verify (every call and put price compared against the CPU implementation `BlackScholesCPU`, |cpu - gpu| > 1e-4 fails with "Verification failed" and exit -1, else prints 'Passed.') validated that reference once and runs only on request (below).

```bash
ctest --test-dir build/black_scholes/cuda --output-on-failure   # golden run of the registry's default input
```

**Correctness switch.** By default the host-side CPU check is skipped and the benchmark prints `SKIP_VERIFY` (tools/timing relies on it); a plain run, ctest, `tools/inputs` and `tools/timing` never run the CPU reference and nothing falls back to it. `HPCPERF_CPU_REFERENCE=1` runs the original CPU check (offline only: `tools/golden/hpcperf_golden.py make` uses it once to validate the golden reference); `HPCPERF_SKIP_VERIFY=1` still forces it off. `HPCPERF_GOLDEN_DUMP=<dir>` makes the run capture its outputs. See [tools/golden/README.md](../../tools/golden/README.md) and [tools/timing/README.md](../../tools/timing/README.md).

**Fixes (HPC-Performance-AI, 2026-11-24; CUDA and HIP).** (1) Sticky errors: upstream's `IsGpuCompleted()` took every status of `cudaStreamQuery` other than success for "still busy" and polled forever after a device fault; now any status other than `cudaErrorNotReady` / `hipErrorNotReady` prints the error and exits 1. (2) A failed run exits 1: `BenchmarkRunner::Run` calls the backend's `CheckDeviceErrors()` right after the ROI (device synchronize + last error, a leftover not-ready status of the polling ignored; upstream checks no allocation, copy or launch). (3) HIP build: `hip/main.cc` is compiled as HIP (it includes `<hip/hip_runtime.h>` through `bs_hip_benchmark.h`, which a plain C++ compilation rejects), and `common/bs_benchmark.cc` / `common/benchmark_runner.cc`, which carry the ROI markers, too, so that `hpcperf_roi.h` selects ROCTX (untested).

**Measurement markers.** The region of interest `tools/timing` measures (Level 1 rule: from the input in host memory to the checked result in host memory) is marked with `hpcperf_roi.h`, identically for CUDA and HIP. Before `HPCPERF_ROI_BEGIN_SYNC`: the backend's `Initialize()` (`cuda/bs_cuda_benchmark.cu`, `hip/bs_hip_benchmark.cpp`) calls `cudaFree(0)` / `hipFree(0)` (device context), then `BsBenchmark::Initialize()` (`common/bs_benchmark.cc`) generates the random input array (`rand_r`, seed = the option count, padded to whole tiles of 256); the ROI opens there. Inside: the host call/put buffers, the device allocations, the upload of the input and of zeroed price arrays, the stream creation (rest of the backend's `Initialize()`), and the one timed `Run()` (`repeat_time_` = 1): the launches, the final synchronize, the copy-back of both price arrays. `HPCPERF_ROI_END_SYNC` follows the `Run()` loop in `common/benchmark_runner.cc`. Excluded inside: upstream's per-`Run()` CPU/GPU activity line (`cpu_gpu_logger_->Summarize()`, stderr). After the ROI: the device-error check (exit 1), the golden capture, the CPU check (`HPCPERF_CPU_REFERENCE=1` only), clean-up. The ROI is launch/latency bound by upstream design: `Run()` issues the tiles 8 per launch (`gpu_chunk_` = the default 8 compute units, one tile = 256 options, 2048 options per launch of 64-thread blocks) and polls `cudaStreamQuery` until the previous launch has finished before it issues the next (the CPU share is off, `SetActiveCPU(false)`), so the 1,048,576 options of the default input take 512 dependent launches. Not pure insertions: upstream's warm-up `Run()` (`warm_up_time_` = 1) is removed -- the runner's `WarmUp` phase is now empty --, the ROI opens inside `Initialize()`, and the polling fix above. With `HPCPERF_L1_PHASE_TIMING=1` the CUDA driver (not the HIP one) prints upstream's per-phase time summary to stderr. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 731 (21 source files, cuda/ + common/; non-blank non-comment lines, recounted 2026-11-24 -- method in level1/README.md)
HIP: 730 (21 source files, hip/ + common/)
