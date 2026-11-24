# Channel Shuffle

NHWC and NCHW channel-shuffle operator (as used in ShuffleNet) for one group size G (argv[1]) on a W x H feature map,
swept over N in {1, 4, 16, 64} x C in {32, 128, 512} (12 configurations, both layouts, `repeat` launches each).

## Source

Source suite: HeCBench (src/channelShuffle-cuda, src/channelShuffle-hip)
Upstream repository: https://github.com/ORNL/HeCBench
Upstream commit: 23714d9980070bc5543e99c11fd93ee6f79c6947
Licence files: `LICENSE` (HeCBench, BSD 3-Clause) and `LICENSE.channelShuffle` (PyTorch's BSD-style licence with its
PyTorch and Caffe2 copyright notices)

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
| `cuda/main.cu` | the **driver** (frozen): the arguments and the parameter refusal ("Parameter limits" below), the input of every one of the 12 (N, C) configurations (`X[i] = i / numel`) and its two poisoned result buffers in host memory, `cudaFree(0)`, the ROI around the 12 calls `impl_run(in[i], out[i])` (N outer, C inner; the sweep stops at a configuration whose device allocation failed; with `<layout> <N> <C>` the one call of that configuration), the allocation-failure exit, the device-error check, `impl_release()`, then per configuration and layout the golden capture and the CPU reference with upstream's `memcmp` (`HPCPERF_CPU_REFERENCE=1` only) and the prints |
| `cuda/impl/impl.h` | the **interface**: `Input {X, N, C, G, numel, repeat, run_nhwc, run_nchw}` (the layout flags since 2026-11-24), `Output {Y_nhwc, Y_nchw}`, `bool impl_run` (false = the device allocation failed, nothing computed), `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `channel_shuffle_cuda`): the two kernels and per configuration the two device buffers with upstream's allocation check, the upload, the `repeat` NHWC launches (shared-memory size 32, 128 or 512 by C) and the copy-back of their output, the `repeat` NCHW launches and the copy-back (a layout the driver did not select is skipped), the device frees; blocks of 256 threads (upstream's only launch configuration) |
| `hip/` | the same layout for HIP (untested: no ROCm) |

With the four upstream arguments the 12 configurations x 2 layouts stay one task, processed in one run. The form `<group size> <width> <height> <repeat> <layout nhwc|nchw> <N> <C>` (driver change 2026-11-24: the layout is the size tiers' problem parameter) runs only that configuration of upstream's sweep (N one of 1, 4, 16, 64; C one of 32, 128, 512; G dividing C; N * C * W * H <= INT_MAX) in that layout only -- its input and one result buffer, one `impl_run` call with `run_nhwc` / `run_nchw` set, its golden capture `Y.<layout>.N<N>.C<C>`, its CPU reference; anything else is refused (exit 2). The driver generates every configuration's input before the ROI and keeps all inputs and results in host memory at once: 57120 x W x H floats per buffer kind, i.e. 11.5 GB of inputs + 22.9 GB of results for upstream's run line (224x224) and 14.9 GB + 29.7 GB for 255x255 (the single-configuration form holds one input and one result) (upstream held one configuration at a time and generated its input after the device allocation, an excluded part of the ROI); the results are poisoned (all-ones bytes, NaN) before the ROI, so an implementation that writes nothing fails the comparison. The per-configuration device allocation and frees belong to the implementation (inside the ROI; upstream freed after the second entry, outside it); `impl_release()` has nothing left to free. With the split upstream's chrono timer per layout (with the `cudaDeviceSynchronize` that only served it) is gone; the CPU check's pass line, which printed that timer's average, now prints `Average time of channel shuffle (NHWC|NCHW): n/a (timer removed 2026-11-24; check passed)` (the line `hpcperf_golden.py make` recognises, `inputs.yaml` `golden: cpu_check`). Kernels and the order of the device calls are upstream's; the kernels' SASS (`ChannelShuffleNCHWKernel<float, false|true>`, `ChannelShuffleNHWCKernel<float, 32|128|512>`) is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24), so the 24 outputs are bit-identical by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/channel_shuffle -B build/channel_shuffle/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/channel_shuffle/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/channel_shuffle -B build/channel_shuffle/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/channel_shuffle/hip
```

## Run

```bash
./build/channel_shuffle/cuda/channel_shuffle_cuda 2 224 224 100                 # upstream: 12 configurations, both layouts
./build/channel_shuffle/cuda/channel_shuffle_cuda 2 512 512 1 nhwc 1 32         # one configuration, one layout (size tier nhwc m)
```

## Inputs (size tiers)

The registered performance inputs are three size tiers s / m / l per layout (tier group); rule, caps and schema:
[tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers". N 1, C 32 (upstream's first configuration), group 2
(upstream run line), `repeat` 1 (each launch recomputes the same output), square maps. Footprint = 2 x N x C x W x H x
4 B (`d_X`, `d_Y`), the same for both layouts.

| id | tier | group | params | footprint MiB |
|---|---|---|---|--:|
| `nhwc-n1-c32-g2-w224-h224-rep1` | s | nhwc | 224x224, N 1, C 32, group 2, repeat 1 | 12.25 |
| `nhwc-n1-c32-g2-w512-h512-rep1` | m | nhwc | 512x512, N 1, C 32, group 2, repeat 1 | 64.00 |
| `nhwc-n1-c32-g2-w888-h888-rep1` | l | nhwc | 888x888, N 1, C 32, group 2, repeat 1 | 192.52 |
| `nchw-n1-c32-g2-w224-h224-rep1` | s | nchw | 224x224, N 1, C 32, group 2, repeat 1 | 12.25 |
| `nchw-n1-c32-g2-w512-h512-rep1` | m | nchw | 512x512, N 1, C 32, group 2, repeat 1 | 64.00 |
| `nchw-n1-c32-g2-w888-h888-rep1` | l | nchw | 888x888, N 1, C 32, group 2, repeat 1 | 192.52 |

`default_input`: `nhwc-n1-c32-g2-w224-h224-rep1`. The earlier inputs `g2-w224-h224`, `g2-w255-h255`, `g4-w224-h224` (the
whole sweep, `repeat` 100) were replaced by the tiers on 2026-11-24; their frozen references stay in `reference/`.

## Validation

Golden reference (tools/golden): a plain run captures the shuffled output of every (N, C) configuration and both layouts -- 24 outputs `Y.<nhwc|nchw>.N<N>.C<C>` (f32, N * C * W * H each) -- and `hpcperf_golden.py check` compares them byte for byte with the frozen B200 reference `reference/<input>.json`, exactly as upstream memcmp-ed them against the CPU reference (reference.h). The outputs total 11-30 GB per run, so only their sha256 is recorded (`HPCPERF_GOLDEN_MODE=hash`). The CPU reference itself (prints `Average time ...: n/a ...` after each passed comparison -- the timer value is gone since 2026-11-24 --, `Failed to pass ...` on a mismatch) runs only on the explicit offline request below; a default run prints neither, only `SKIP_VERIFY` once at the end. On dgx003 a plain run of upstream's run line (`2 224 224 100`) took ~12 s before the split (since then all 12 inputs and 24 result buffers, 34 GB, are generated and poisoned up front; not re-measured), a captured (hash) run ~90-150 s (the sha256 of ~23 GB), and the offline CPU-reference run of `hpcperf_golden.py make` ~11 min. ctest runs `hpcperf_golden.py run` on the registry's default input (since 2026-11-24 the size tier `nhwc-n1-c32-g2-w224-h224-rep1`, which has no frozen reference yet; before: `g2-w224-h224`, the former ctest arguments); the `check:` block of `inputs.yaml` does the same for every registered input.

Run it via:

```bash
ctest --test-dir build/channel_shuffle/cuda --output-on-failure
```


**CPU reference switch.** By default the host-side CPU check is skipped: the benchmark prints `SKIP_VERIFY` (never PASS/FAIL) and its correctness is the golden check above. `HPCPERF_CPU_REFERENCE=1` runs the CPU reference (offline only: `hpcperf_golden.py make` uses it once to validate a new golden reference; no measurement, check or ctest path sets it, and nothing falls back to it); `HPCPERF_SKIP_VERIFY=1` (tools/timing) keeps it off as well. See [tools/golden](../../tools/golden/) and [tools/timing/README.md](../../tools/timing/README.md).

**Parameter limits (2026-11-24 fix, CUDA and HIP).** (The four-argument sweep form; the single-configuration form has its own refusal, above.) Parameters the sweep cannot run correctly are refused before any device work (`error: refused: ...`, exit 2): G must be >= 1 and divide 32 (so it divides every C; otherwise upstream's `ChannelShuffleNHWC/NCHW` return without launching and the unwritten output is copied anyway), W, H and `repeat` must be >= 1, and 64 * 512 * W * H <= `INT_MAX` (W * H <= 65535; the `int numel` of the largest configuration). An allocation failure during the sweep, which upstream reported with `Device memory allocation failed. Exit` and exit 0, now exits 1. Every registered input passes.

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cu` (`hip/main.cu` the same): before `HPCPERF_ROI_BEGIN_SYNC` the parameter refusal, the inputs of all 12 configurations generated in host memory, the poisoned result buffers and `cudaFree(0)` (`hipFree(0)`); inside exactly the 12 `impl_run` calls (with `<layout> <N> <C>`, as every size tier, the one call of that configuration, that layout only; 2026-11-24) -- per configuration the two device allocations, the upload, the NHWC shuffle (`repeat` launches) and its copy-back, the NCHW shuffle and its copy-back, the device frees; after `HPCPERF_ROI_END_SYNC` the allocation-failure exit (upstream's message, exit 1), a device-error check (exit 1; the implementation's device calls are unchecked, as upstream's), `impl_release()`, then per configuration and layout the golden capture and the CPU reference + `memcmp` + the pass/fail line only with `HPCPERF_CPU_REFERENCE=1`. Nothing is excluded. Before the split the ROI had 24 entries in one process (per configuration: allocation, input generation excluded, upload, NHWC shuffle with upstream's timer and copy-back; then NCHW shuffle with timer and copy-back), the device and host frees outside; now one entry per run. Not pure insertions: the parameter refusal and the exit status ("Parameter limits"), the single-configuration form (2026-11-24). A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## Warnings

* **Feature maps of 256x256 and larger cannot be swept.** Upstream's `main.cu` computes the element count as
  `const int numel = N * C * W * H` ("assume no integer overflow") and sweeps N in
  {1, 4, 16, 64} x C in {32, 128, 512}; at (N=16, C=512) a 512x512 map overflows, `cudaMalloc` fails, and
  upstream prints `Device memory allocation failed. Exit` and **exits 0** after 8 of the 12 configurations.
  Since 2026-11-24 such a map is refused before the sweep (exit 2, see "Parameter limits").
  The derived input `g2-w512-h512` ran that truncated sweep in every measurement and was deregistered on
  2026-09-28 (its records are INVALIDATED in the results directory); `g2-w255-h255` -- the largest square
  map for which the sweep completes (64 * 512 * 255 * 255 < 2^31) -- replaced it (itself replaced by the size
  tiers on 2026-11-24, which run one configuration per process and so are not bound by this limit). HeCBench master still has
  the `int numel` (checked 2026-09-28); the kernels take `int numel` and index in `int`, so a `size_t`
  change would touch the kernels and was not applied. The correctness check (`check:` in `inputs.yaml`, the
  golden check) fails such a run: the outputs of the configurations it never reached are missing.

## LOC

CUDA: 297 (4 source files, cuda/ + common/: driver `main.cu` 118, `common/reference.h` 55, `impl/impl.h` 17, `impl/default.cu` 107; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: 297 (4 source files, hip/ + common/; same split)
