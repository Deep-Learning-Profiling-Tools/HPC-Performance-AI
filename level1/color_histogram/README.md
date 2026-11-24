# Color Histogram

Histogram of random pixel colors (upstream 'hist' benchmark).

## Source

Source suite: Hetero-Mark (src/hist (benchmark + cuda + hip))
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
| `cuda/main.cc` | the **driver** (frozen; replaces upstream's command-line framework and `BenchmarkRunner`): the arguments and the size guard, `HistBenchmark::Initialize()` (the input), `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture, `Verify()` (`HPCPERF_CPU_REFERENCE=1` only), `Cleanup()` |
| `common/hist_benchmark.{h,cc}` | the driver's part of upstream's `HistBenchmark`: the pixel generator (`rand_r() % colors` from the input seed), the poisoned result buffer, the CPU histogram `Verify()`, the golden capture, the host clean-up |
| `common/hpcperf_measure.h` | the correctness switch (CPU reference off by default) and the input seed |
| `cuda/impl/impl.h` | the **interface**: `Input {pixels, num_pixels, num_colors}`, `Output {histogram}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `color_histogram_cuda`): the two device allocations, the pixel upload, the zeroing of the device histogram, the one kernel launch (128 blocks of 64 threads), the copy-back of the histogram |
| `hip/main.cc`, `hip/impl/` | the same split of upstream's HIP port (`impl/default.hip`; untested: no ROCm) |

Gone with the split: upstream's `Benchmark` / `BenchmarkRunner` framework (`common/benchmark*`, `time_*`, `timer*`) with its per-phase timers (`HPCPERF_L1_PHASE_TIMING=1`), the CPU/GPU activity logger (`cpu_gpu_activity_logger.h`: its `GPUOn`/`GPUOff` timers inside the ROI and the per-`Run()` line `CPU: .., GPU: .., both: ..` on stderr, which the ROI excluded), and the data dump `Summarize()` (never called: the driver always ran in quiet mode). The histogram buffer is allocated and poisoned (all-ones bytes) before the ROI, so an implementation that writes nothing fails the golden check; upstream zeroed it inside the timed region, and the GPU result overwrote it completely. Kernel, launch configuration and the order of the device calls are upstream's; the kernel's SASS is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24), so the histogram is bit-identical by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/color_histogram -B build/color_histogram/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/color_histogram/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/color_histogram -B build/color_histogram/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/color_histogram/hip
```

## Run

```bash
./build/color_histogram/cuda/color_histogram_cuda -x 1048576
```

**Input seed.** Upstream seeds the input generator from the clock (`seed = time(NULL)`), so every run drew another random input. Here the seed is fixed to **1** by default (Hetero-Mark's own fixed seed, `kSeedInitValue = 1` of its `ep` benchmark; upstream ships none for hist); the registered inputs (`inputs.yaml` `params.seed`) and their golden references are defined by it. `HPCPERF_RANDOM_SEED=time` restores upstream's clock seed and `HPCPERF_RANDOM_SEED=<n>` (unsigned 32-bit) picks another one; any other value is refused (exit 2). Every run prints the seed it used (`color_histogram: input seed N (...)`), a non-default one marked `NON-DEFAULT SEED`: such a run is not a registered input, and its golden check fails (its outputs differ). The generator itself (glibc `rand_r`) and its call order are upstream's; see `common/hpcperf_measure.h`.

## Validation

Correctness = the histogram (`-n` bins, 256 by default) of the timed run (captured by `HistBenchmark::CaptureGoldenOutputs`, called by the driver `cuda/main.cc` after the ROI) bin-for-bin identical to the frozen B200 golden reference `reference/<input_id>.json` (rule in `inputs.yaml` `golden:`). The upstream Verify (GPU histogram compared exactly against the CPU histogram, prints 'Passed.') validated that reference once and runs only on request (below).

```bash
ctest --test-dir build/color_histogram/cuda --output-on-failure   # golden run of the registry's default input
```

**Correctness switch.** By default the host-side CPU check is skipped and the benchmark prints `SKIP_VERIFY` (tools/timing relies on it); a plain run, ctest, `tools/inputs` and `tools/timing` never run the CPU reference and nothing falls back to it. `HPCPERF_CPU_REFERENCE=1` runs the original CPU check (offline only: `tools/golden/hpcperf_golden.py make` uses it once to validate the golden reference; it refuses a run with a non-default seed); `HPCPERF_SKIP_VERIFY=1` still forces it off. `HPCPERF_GOLDEN_DUMP=<dir>` makes the run capture its outputs. `HPCPERF_RANDOM_SEED=time HPCPERF_CPU_REFERENCE=1` reproduces upstream's behaviour (a new random input, validated against the CPU). See [tools/golden/README.md](../../tools/golden/README.md) and [tools/timing/README.md](../../tools/timing/README.md).

**Fixes (HPC-Performance-AI, 2026-11-24; CUDA and HIP).** (1) Size guard: `main.cc` refuses (exit 2) `-n` outside 1..256 colors -- the kernel keeps a private 256-bin histogram (`uint32_t priv_hist[256]`) indexed by every color, and the pixel generator takes `rand_r() % num_colors`, so more colors would overrun that array and zero colors divide by zero. (2) A failed run exits 1: the driver calls `CheckDeviceErrors()` right after the ROI (device synchronize + last error; upstream checks no allocation, copy or launch, and neither does the implementation). (3) HIP build: the driver `hip/main.cc`, which carries the ROI markers, is compiled as HIP like the implementation, so that `hpcperf_roi.h` selects ROCTX (untested).

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cc` (`hip/main.cc` the same). Before `HPCPERF_ROI_BEGIN_SYNC`: `HistBenchmark::Initialize()` generates the pixels from the input seed (and prints it) and allocates and poisons the histogram buffer, then `cudaFree(0)` / `hipFree(0)` (device context). Inside exactly `impl_run(in, out)`: the two device allocations, the pixel upload, the histogram memset, one kernel launch (128 blocks of 64 threads), the histogram copy-back. Nothing is excluded and no timer runs. After `HPCPERF_ROI_END_SYNC`: the device-error check (exit 1), `impl_release()` (device frees), the golden capture, the CPU check (`HPCPERF_CPU_REFERENCE=1` only), the host clean-up. Not pure insertions: upstream's warm-up `Run()` (`warm_up_time_` = 1) is removed, and the split replaced upstream's `BenchmarkRunner` (before it the ROI opened inside `Initialize()`, closed after the `Run()` loop and excluded the activity line). A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 215 (6 source files, cuda/ + common/: driver `main.cc` 51, `common/hist_benchmark.cc` 40, `common/hist_benchmark.h` 23, `common/hpcperf_measure.h` 40, `impl/impl.h` 14, `impl/default.cu` 47; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md; before it 612 in 21 files)
HIP: 218 (6 source files, hip/ + common/; same split, `impl/default.hip` 50; before it 615 in 21 files)

## Size tiers (Level 1, 2026-11-24)

The registered performance inputs are three size tiers s / m / l of the task (device footprint targets 8 / 64 / 192 MiB; rule and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"). They replaced the earlier performance inputs on 2026-11-24.

- basis: footprint; scaled: pixels
- fixed: seed 1 (the registered pixel generator's seed); no repetition
- footprint: footprint = 4 B x pixels + 1 KiB (pixels, histogram; plus 8 MiB of per-thread local memory, priv_hist, whatever the size); pixels a multiple of the 8192 threads
- default input: `x2097152`

| id | tier | params | footprint (MiB) |
|---|---|---|--:|
| `x2097152` | s | pixels 2097152, seed 1 | 8.0 |
| `x16777216` | m | pixels 16777216, seed 1 | 64.0 |
| `x50331648` | l | pixels 50331648, seed 1 | 192.0 |
