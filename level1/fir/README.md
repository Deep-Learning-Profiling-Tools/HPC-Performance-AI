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

## Structure: frozen driver + implementation (2026-11-24)

| file | role |
|---|---|
| `cuda/main.cc` | the **driver** (frozen; replaces upstream's command-line framework and `BenchmarkRunner`): the arguments and the size guard, `FirBenchmark::Initialize()` (the input), `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture, `Verify()` (`HPCPERF_CPU_REFERENCE=1` only), `Cleanup()` |
| `common/fir_benchmark.{h,cc}` | the driver's part of upstream's `FirBenchmark`: the signal and the 16 coefficients from the input seed, the poisoned result buffer, the CPU FIR `Verify()`, the golden capture, the host clean-up |
| `common/hpcperf_measure.h` | the correctness switch (CPU reference off by default) and the input seed |
| `cuda/impl/impl.h` | the **interface**: `Input {input, coeff, num_tap, num_data_per_block, num_block}`, `Output {output}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `fir_cuda`): upstream's `InitializeBuffers` / `InitializeData` / `Run` -- the host history buffer, the device buffers of one data block, of the coefficients and of the history, the uploads of the zeroed history and of the coefficients, then per data block a synchronous upload of the block and of the history, one launch (blocks of 64 threads), a synchronous copy-back of the block's output and a host update of the history |
| `hip/main.cc`, `hip/impl/` | the same split of upstream's HIP port (`impl/default.hip`; untested: no ROCm) |

Gone with the split: upstream's `Benchmark` / `BenchmarkRunner` framework (`common/benchmark*`, `time_*`, `timer*`) with its per-phase timers (`HPCPERF_L1_PHASE_TIMING=1`), the CPU/GPU activity logger (`cpu_gpu_activity_logger.h`: its `GPUOn`/`GPUOff` timers inside the ROI and the per-`Run()` line `CPU: .., GPU: .., both: ..` on stderr, which the ROI excluded), the data dump `Summarize()` (never called: the driver always ran in quiet mode), and in the HIP port the unreachable "hsa" memory-manager path (`RunMemManager`, `hip/memory_manager.h`, `hip/hsa_svm_memory_manager.h`: `mem_type_` was never set and `mem_manager_` never constructed; the default path `HipRun` is the implementation's `Run`). The output buffer, allocated before the ROI as upstream, is poisoned (all-ones bytes, NaN) there, so an implementation that writes nothing fails the golden check. Kernel, launch configuration, the per-block copies and the order of the device calls are upstream's; the kernel's SASS is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24), so the output is bit-identical by construction (not re-run: no GPU was used for the split).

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

Correctness = the filtered signal of the timed run (captured by `FirBenchmark::CaptureGoldenOutputs`, called by the driver `cuda/main.cc` after the ROI) within max |a - g| <= 1e-5 - d0 of the frozen B200 golden reference `reference/<input_id>.json` (d0 = the golden's own deviation from the CPU FIR, 1.4e-6 on the default input; rule in `inputs.yaml` `golden:`). The upstream Verify (GPU-filtered signal compared against the CPU FIR, abs 1e-5 per point, prints 'Passed!') validated that reference once and runs only on request (below).

```bash
ctest --test-dir build/fir/cuda --output-on-failure   # golden run of the registry's default input
```

**Correctness switch.** By default the host-side CPU check is skipped and the benchmark prints `SKIP_VERIFY` (tools/timing relies on it); a plain run, ctest, `tools/inputs` and `tools/timing` never run the CPU reference and nothing falls back to it. `HPCPERF_CPU_REFERENCE=1` runs the original CPU check (offline only: `tools/golden/hpcperf_golden.py make` uses it once to validate the golden reference; it refuses a run with a non-default seed); `HPCPERF_SKIP_VERIFY=1` still forces it off. `HPCPERF_GOLDEN_DUMP=<dir>` makes the run capture its outputs. `HPCPERF_RANDOM_SEED=time HPCPERF_CPU_REFERENCE=1` reproduces upstream's behaviour (a new random input, validated against the CPU). See [tools/golden/README.md](../../tools/golden/README.md) and [tools/timing/README.md](../../tools/timing/README.md).

**Fixes (HPC-Performance-AI, 2026-11-24; CUDA and HIP).** (1) Size guard: `main.cc` refuses (exit 2) a block size `-x` that is not a non-zero multiple of 64, and `-x` x `-y` above 2^32 - 1 -- the backends launch `-x` / 64 blocks of 64 threads per data block (truncating), so another block size would leave the last outputs of every block uncomputed without any error (with a multiple of 64 the kernel's off-by-one bound `tid > num_data` is never reached, and every block holds at least the 16 taps the history reads back); the total is a 32-bit count and offset. (2) A failed run exits 1: the driver calls `CheckDeviceErrors()` right after the ROI (device synchronize + last error; upstream checks no allocation, copy or launch, and neither does the implementation). (3) HIP build: the driver `hip/main.cc`, which carries the ROI markers, is compiled as HIP like the implementation, so that `hpcperf_roi.h` selects ROCTX (untested). `hip/memory_manager.h` and `hip/hsa_svm_memory_manager.h`, imported from upstream Hetero-Mark for the HIP port's unreachable "hsa" path, went with that path in the split (above).

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cc` (`hip/main.cc` the same). Before `HPCPERF_ROI_BEGIN_SYNC`: `FirBenchmark::Initialize()` allocates the host signal and output, generates the signal and the 16 coefficients from the input seed (see "Input seed") and poisons the output, then `cudaFree(0)` / `hipFree(0)` (device context). Inside exactly `impl_run(in, out)`: the host history buffer, the device buffers of one data block, of the coefficients and of the history, the uploads of the zeroed history and of the coefficients, and the per-block loop. Nothing is excluded and no timer runs. After `HPCPERF_ROI_END_SYNC`: the device-error check (exit 1), `impl_release()` (history and device frees), the golden capture, the CPU check (`HPCPERF_CPU_REFERENCE=1` only), the host clean-up. The ROI is launch/latency bound by upstream design: for each of the `-y` data blocks the implementation makes a synchronous upload of the block and of the history, one launch, a synchronous copy-back of the block's output and a host update of the history (1024 such rounds on the default input). Not pure insertions: upstream's warm-up `Run()` (`warm_up_time_` = 1) is removed, and the split replaced upstream's `BenchmarkRunner` (before it the ROI opened inside `Initialize()`, closed after the `Run()` loop and excluded the activity line). A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 288 (6 source files, cuda/ + common/: driver `main.cc` 55, `common/fir_benchmark.cc` 54, `common/fir_benchmark.h` 32, `common/hpcperf_measure.h` 40, `impl/impl.h` 16, `impl/default.cu` 91; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md; before it 669 in 21 files)
HIP: 284 (6 source files, hip/ + common/; same split, `impl/default.hip` 87; before it 785 in 23 files)

## Size tiers (Level 1, 2026-11-24)

The registered performance inputs are three size tiers s / m / l of the task (device footprint targets 8 / 64 / 192 MiB; rule and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"). They replaced the earlier performance inputs on 2026-11-24.

- basis: work; scaled: blocks
- fixed: block_size 4096 (-x: the data per block, i.e. the device buffers) and seed 1; no repetition
- footprint: the blocks are streamed through device buffers of one block each, so the device footprint does not grow with the input: basis work, blocks x8 per tier around the registered 1024
- default input: `y1024-x4096`

| id | tier | params | footprint (MiB) |
|---|---|---|--:|
| `y128-x4096` | s | blocks 128, block_size 4096, seed 1 | 0.0 |
| `y1024-x4096` | m | blocks 1024, block_size 4096, seed 1 | 0.0 |
| `y8192-x4096` | l | blocks 8192, block_size 4096, seed 1 | 0.0 |
