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
./build/channel_shuffle/cuda/channel_shuffle_cuda 2 224 224 100
```

## Validation

Golden reference (tools/golden): a plain run captures the shuffled output of every (N, C) configuration and both layouts -- 24 outputs `Y.<nhwc|nchw>.N<N>.C<C>` (f32, N * C * W * H each) -- and `hpcperf_golden.py check` compares them byte for byte with the frozen B200 reference `reference/<input>.json`, exactly as upstream memcmp-ed them against the CPU reference (reference.h). The outputs total 11-30 GB per run, so only their sha256 is recorded (`HPCPERF_GOLDEN_MODE=hash`). The CPU reference itself (prints `Average time ...` after each passed comparison, `Failed to pass ...` on a mismatch) runs only on the explicit offline request below; a default run prints neither, only `SKIP_VERIFY` once at the end. On dgx003 a plain run of the default input takes ~12 s, a captured (hash) run ~90-150 s (the sha256 of ~23 GB), and the offline CPU-reference run of `hpcperf_golden.py make` ~11 min. ctest runs `hpcperf_golden.py run` on the registry's default input (`g2-w224-h224`, the former ctest arguments); the `check:` block of `inputs.yaml` does the same for every registered input.

Run it via:

```bash
ctest --test-dir build/channel_shuffle/cuda --output-on-failure
```


**CPU reference switch.** By default the host-side CPU check is skipped: the benchmark prints `SKIP_VERIFY` (never PASS/FAIL) and its correctness is the golden check above. `HPCPERF_CPU_REFERENCE=1` runs the CPU reference (offline only: `hpcperf_golden.py make` uses it once to validate a new golden reference; no measurement, check or ctest path sets it, and nothing falls back to it); `HPCPERF_SKIP_VERIFY=1` (tools/timing) keeps it off as well. See [tools/golden](../../tools/golden/) and [tools/timing/README.md](../../tools/timing/README.md).

**Parameter limits (2026-11-24 fix, CUDA and HIP).** Parameters the sweep cannot run correctly are refused before any device work (`error: refused: ...`, exit 2): G must be >= 1 and divide 32 (so it divides every C; otherwise upstream's `ChannelShuffleNHWC/NCHW` return without launching and the unwritten output is copied anyway), W, H and `repeat` must be >= 1, and 64 * 512 * W * H <= `INT_MAX` (W * H <= 65535; the `int numel` of the largest configuration). An allocation failure during the sweep, which upstream reported with `Device memory allocation failed. Exit` and exit 0, now exits 1. Every registered input passes.

**Measurement markers.** The region of interest `tools/timing` measures is marked with `hpcperf_roi.h` in `cuda/main.cu` and `hip/main.cu`, under the Level 1 rule (from the input in host memory to the checked result in host memory). Before the sweep: `cudaFree(0)` (`hipFree(0)`), the device context. Two entries per (N, C) configuration, 24 in all (they sum): entry 1 = the two device allocations, the input generation (`h_X[i] = i / numel`, excluded: input provision that follows the allocation), the host output buffers, the upload, the NHWC shuffle (`repeat` launches with upstream's chrono timer) and its output copied back; entry 2 = the NCHW shuffle (`repeat` launches, timer) and its output copied back. After each `HPCPERF_ROI_END_SYNC`: a device-error check (the calls inside are unchecked, as upstream; a pending allocation, launch or copy error prints `CUDA error after ...` and exits 1), the golden capture of that layout's output, and the CPU reference + `memcmp` + upstream's per-layout `Average time` print only with `HPCPERF_CPU_REFERENCE=1`; the device and host buffers are freed after entry 2, outside the ROI. Not pure insertions: the parameter refusal and the exit status above. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## Warnings

* **Feature maps of 256x256 and larger cannot be swept.** Upstream's `main.cu` computes the element count as
  `const int numel = N * C * W * H` ("assume no integer overflow") and sweeps N in
  {1, 4, 16, 64} x C in {32, 128, 512}; at (N=16, C=512) a 512x512 map overflows, `cudaMalloc` fails, and
  upstream prints `Device memory allocation failed. Exit` and **exits 0** after 8 of the 12 configurations.
  Since 2026-11-24 such a map is refused before the sweep (exit 2, see "Parameter limits").
  The derived input `g2-w512-h512` ran that truncated sweep in every measurement and was deregistered on
  2026-09-28 (its records are INVALIDATED in the results directory); `g2-w255-h255` -- the largest square
  map for which the sweep completes (64 * 512 * 255 * 255 < 2^31) -- replaces it. HeCBench master still has
  the `int numel` (checked 2026-09-28); the kernels take `int numel` and index in `int`, so a `size_t`
  change would touch the kernels and was not applied. The correctness check (`check:` in `inputs.yaml`, the
  golden check) fails such a run: the outputs of the configurations it never reached are missing.

## LOC

CUDA: 254 (2 source files, cuda/ + common/; non-blank non-comment lines, recounted 2026-11-24 -- method in level1/README.md)
HIP: 254 (2 source files, hip/ + common/)
