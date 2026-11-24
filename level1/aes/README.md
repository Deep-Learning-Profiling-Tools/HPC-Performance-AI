# AES

AES-256 ECB encryption of a hex-encoded plaintext file.

## Source

Source suite: Hetero-Mark (src/aes (benchmark + cuda + hip))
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
cmake -S level1/aes -B build/aes/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/aes/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/aes -B build/aes/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/aes/hip
```

## Run

```bash
./build/aes/cuda/aes_cuda -i build/aes/cuda/data/input_1MB.hex -k build/aes/cuda/data/key.hex
```

## Validation

Correctness = the ciphertext of the timed run (captured by `AesBenchmark::CaptureGoldenOutputs`, called by `common/benchmark_runner.cc` after the ROI) byte-identical to the frozen B200 golden reference `reference/<input_id>.json` (rule in `inputs.yaml` `golden:`). The upstream Verify (GPU ciphertext compared byte-wise against the CPU AES-256 reference, prints 'Passed.') validated that reference once and runs only on request (below). Input is generated deterministically at configure time (data/gen_input.py) because the upstream data server is offline.

```bash
ctest --test-dir build/aes/cuda --output-on-failure   # golden run of the registry's default input
```

**Correctness switch.** By default the host-side CPU check is skipped and the benchmark prints `SKIP_VERIFY` (tools/timing relies on it); a plain run, ctest, `tools/inputs` and `tools/timing` never run the CPU reference and nothing falls back to it. `HPCPERF_CPU_REFERENCE=1` runs the original CPU check (offline only: `tools/golden/hpcperf_golden.py make` uses it once to validate the golden reference); `HPCPERF_SKIP_VERIFY=1` still forces it off. `HPCPERF_GOLDEN_DUMP=<dir>` makes the run capture its outputs. See [tools/golden/README.md](../../tools/golden/README.md) and [tools/timing/README.md](../../tools/timing/README.md).

**Fixes (HPC-Performance-AI, 2026-11-24; CUDA and HIP).** (1) Size guard: `AesBenchmark::Initialize()` refuses (exit 2, before the ROI) a plaintext that is empty, not a multiple of 1024 bytes or larger than 4 GiB -- the backends launch (bytes / 16) / 64 blocks of 64 threads (truncating), one 16-byte AES block per thread, with 32-bit byte offsets, so such a plaintext would be encrypted only in part without any error. (2) A failed run exits 1: `BenchmarkRunner::Run` calls the backend's `CheckDeviceErrors()` right after the ROI (device synchronize + last error; upstream checks no allocation, copy or launch). (3) HIP build: `common/aes_benchmark.cc` and `common/benchmark_runner.cc`, which carry the ROI markers, are compiled as HIP so that `hpcperf_roi.h` selects ROCTX (untested).

**Measurement markers.** The region of interest `tools/timing` measures (Level 1 rule: from the input in host memory to the checked result in host memory) is marked with `hpcperf_roi.h`, identically for CUDA and HIP. Before `HPCPERF_ROI_BEGIN_SYNC`: the backend's `Initialize()` (`cuda/aes_cuda_benchmark.cu`, `hip/aes_hip_benchmark.hip`) calls `cudaFree(0)` / `hipFree(0)` (device context), then `AesBenchmark::Initialize()` (`common/aes_benchmark.cc`) reads the plaintext and key files and applies the size guard; the ROI opens there. Inside: the host ciphertext buffer, the three device allocations (rest of the backend's `Initialize()`), and the one timed `Run()` (`repeat_time_` = 1): host key expansion, uploads of plaintext, expanded key and S-box, the kernel, the ciphertext copy-back. `HPCPERF_ROI_END_SYNC` follows the `Run()` loop in `common/benchmark_runner.cc`. Excluded inside: upstream's per-`Run()` CPU/GPU activity line (`cpu_gpu_logger_->Summarize()`, stderr). After the ROI: the device-error check (exit 1), the golden capture, the CPU check (`HPCPERF_CPU_REFERENCE=1` only), clean-up. Not pure insertions: upstream's warm-up `Run()` (`warm_up_time_` = 1) is removed -- the runner's `WarmUp` phase is now empty -- and the ROI opens inside `Initialize()`. With `HPCPERF_L1_PHASE_TIMING=1` the CUDA driver (not the HIP one) prints upstream's per-phase time summary to stderr. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 922 (21 source files, cuda/ + common/; non-blank non-comment lines, recounted 2026-11-24 -- method in level1/README.md)
HIP: 923 (21 source files, hip/ + common/)
