# FIR

Finite impulse response filter over blocked input data.

## Source

Source suite: Hetero-Mark (src/fir (benchmark + cuda + hip))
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
cmake -S level1/fir -B build/fir/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/fir/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/fir -B build/fir/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/fir/hip
```

## Run

```bash
./build/fir/cuda/fir_cuda -y 1024 -x 4096
```

**Input seed.** Upstream seeds the input generator from the clock (`seed = time(NULL)`), so every run drew another random input. Here the seed is fixed to **1** by default (Hetero-Mark's own fixed seed, `kSeedInitValue = 1` of its `ep` benchmark; upstream ships none for fir); the registered inputs (`inputs.yaml` `params.seed`) and their golden references are defined by it. `HPCPERF_RANDOM_SEED=time` restores upstream's clock seed and `HPCPERF_RANDOM_SEED=<n>` (unsigned 32-bit) picks another one; any other value is refused (exit 2). Every run prints the seed it used (`fir: input seed N (...)`), a non-default one marked `NON-DEFAULT SEED`: such a run is not a registered input, and its golden check fails (its outputs differ). The generator itself (glibc `rand_r`) and its call order are upstream's; see `common/hpcperf_measure.h`.

## Validation

Correctness = the filtered signal of the timed run (captured by `FirBenchmark::CaptureGoldenOutputs`, called by `common/benchmark_runner.cc` after the ROI) within max |a - g| <= 1e-5 - d0 of the frozen B200 golden reference `reference/<input_id>.json` (d0 = the golden's own deviation from the CPU FIR, 1.4e-6 on the default input; rule in `inputs.yaml` `golden:`). The upstream Verify (GPU-filtered signal compared against the CPU FIR, abs 1e-5 per point, prints 'Passed!') validated that reference once and runs only on request (below).

```bash
ctest --test-dir build/fir/cuda --output-on-failure   # golden run of the registry's default input
```

**Correctness switch.** By default the host-side CPU check is skipped and the benchmark prints `SKIP_VERIFY` (tools/timing relies on it); a plain run, ctest, `tools/inputs` and `tools/timing` never run the CPU reference and nothing falls back to it. `HPCPERF_CPU_REFERENCE=1` runs the original CPU check (offline only: `tools/golden/hpcperf_golden.py make` uses it once to validate the golden reference; it refuses a run with a non-default seed); `HPCPERF_SKIP_VERIFY=1` still forces it off. `HPCPERF_GOLDEN_DUMP=<dir>` makes the run capture its outputs. `HPCPERF_RANDOM_SEED=time HPCPERF_CPU_REFERENCE=1` reproduces upstream's behaviour (a new random input, validated against the CPU). See [tools/golden/README.md](../../tools/golden/README.md) and [tools/timing/README.md](../../tools/timing/README.md).

**Fixes (HPC-Performance-AI, 2026-11-24; CUDA and HIP).** (1) Size guard: `main.cc` refuses (exit 2) a block size `-x` that is not a non-zero multiple of 64, and `-x` x `-y` above 2^32 - 1 -- the backends launch `-x` / 64 blocks of 64 threads per data block (truncating), so another block size would leave the last outputs of every block uncomputed without any error (with a multiple of 64 the kernel's off-by-one bound `tid > num_data` is never reached, and every block holds at least the 16 taps the history reads back); the total is a 32-bit count and offset. (2) A failed run exits 1: `BenchmarkRunner::Run` calls the backend's `CheckDeviceErrors()` right after the ROI (device synchronize + last error; upstream checks no allocation, copy or launch). (3) HIP build: `hip/memory_manager.h` and `hip/hsa_svm_memory_manager.h` are imported unchanged from upstream Hetero-Mark (`src/common/memory/`, include guards `SRC_COMMON_MEMORY_*`): `hip/fir_hip_benchmark.h` and `.hip` include them but the extraction had left them out; the HSA memory manager they declare is compiled only with `COMPILE_HSA` and the default HIP path (`mem_type_` empty, `HipRun()`) does not use it. `common/fir_benchmark.cc` and `common/benchmark_runner.cc`, which carry the ROI markers, are compiled as HIP so that `hpcperf_roi.h` selects ROCTX (untested).

**Measurement markers.** The region of interest `tools/timing` measures (Level 1 rule: from the input in host memory to the checked result in host memory) is marked with `hpcperf_roi.h`, identically for CUDA and HIP. Before `HPCPERF_ROI_BEGIN_SYNC`: the backend's `Initialize()` (`cuda/fir_cuda_benchmark.cu`, `hip/fir_hip_benchmark.hip`) calls `cudaFree(0)` / `hipFree(0)` (device context), then `FirBenchmark::Initialize()` (`common/fir_benchmark.cc`) allocates the host signal and output and generates the signal and the 16 coefficients from the input seed (see "Input seed"); the ROI opens there. Inside: the host history buffer, the device buffers of one data block, of the coefficients and of the history, the upload of the coefficients and the zeroed history (rest of the backend's `Initialize()`), and the one timed `Run()` (`repeat_time_` = 1). `HPCPERF_ROI_END_SYNC` follows the `Run()` loop in `common/benchmark_runner.cc`. Excluded inside: upstream's per-`Run()` CPU/GPU activity line (`cpu_gpu_logger_->Summarize()`, stderr). After the ROI: the device-error check (exit 1), the golden capture, the CPU check (`HPCPERF_CPU_REFERENCE=1` only), clean-up. The ROI is launch/latency bound by upstream design: for each of the `-y` data blocks `Run()` makes a synchronous upload of the block and of the history, one launch, a synchronous copy-back of the block's output and a host update of the history (1024 such rounds on the default input). Not pure insertions: upstream's warm-up `Run()` (`warm_up_time_` = 1) is removed -- the runner's `WarmUp` phase is now empty -- and the ROI opens inside `Initialize()`. With `HPCPERF_L1_PHASE_TIMING=1` the CUDA driver (not the HIP one) prints upstream's per-phase time summary to stderr. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 669 (21 source files, cuda/ + common/; non-blank non-comment lines, recounted 2026-11-24 -- method in level1/README.md)
HIP: 785 (23 source files, hip/ + common/)
