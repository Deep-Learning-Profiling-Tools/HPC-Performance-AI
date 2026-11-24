# Histogram

256-bin image histograms with shared-memory-atomics and global-memory-atomics kernel variants, on three pixel genres
derived from one image (random by default, `--file=<.tga>` otherwise): `uchar1` (the mean of the first three channels,
one 256-bin histogram), `uchar4` and `float4` (`channel / 256`), each binning 3 of its 4 channels (3 x 256 bins; the
fourth, alpha, channel is not binned) -- 6 variants.

## Source

Source suite: HeCBench (src/histogram-cuda, src/histogram-hip)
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

## Build

```bash
source hpcperf_env.sh
cmake -S level1/histogram -B build/histogram/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/histogram/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/histogram -B build/histogram/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/histogram/hip
```

## Run

```bash
./build/histogram/cuda/histogram_cuda --i=100
```

## Validation

Golden reference (tools/golden): a plain run captures the histogram of every variant after its timed iterations -- 6 outputs `hist.<uchar1|uchar4|float4>.<smem|gmem>` (u32, 256 or 3 x 256 bins). Upstream checked an untimed verification launch before the timed iterations; that launch is removed (Level 1 ROI rule), and the CPU check (`HPCPERF_CPU_REFERENCE=1`) now compares the timed iterations' histogram, after the ROI. Every launch recomputes `d_hist` from scratch (nothing accumulates across launches), so the references frozen from the verification launch (the frozen `basis` text in inputs.yaml still names it) apply unchanged. Before each variant's timed iterations `d_hist` -- shared by the smem and gmem variants of a genre -- is poisoned (all-ones bytes), outside the ROI and the timer, so timed iterations that do not run fail the check instead of passing on the previous variant's histogram. `hpcperf_golden.py check` compares the six byte for byte with the frozen B200 reference `reference/<input>.json`, exactly as upstream compared them with the CPU histogram (`HistogramGold`). The CPU histogram itself (prints PASS/FAIL per variant) runs only on the explicit offline request below; a default run prints `SKIP_VERIFY` per variant and never PASS. ctest runs `hpcperf_golden.py run` on the registry's default input (`w1920-h1080`, the former ctest arguments `--i=100`); the `check:` block of `inputs.yaml` does the same for every registered input.

Run it via:

```bash
ctest --test-dir build/histogram/cuda --output-on-failure
```


**CPU reference switch.** By default the host-side CPU check is skipped: the benchmark prints `SKIP_VERIFY` (never PASS/FAIL) and its correctness is the golden check above. `HPCPERF_CPU_REFERENCE=1` runs the CPU reference (offline only: `hpcperf_golden.py make` uses it once to validate a new golden reference; no measurement, check or ctest path sets it, and nothing falls back to it); `HPCPERF_SKIP_VERIFY=1` (tools/timing) keeps it off as well. See [tools/golden](../../tools/golden/) and [tools/timing/README.md](../../tools/timing/README.md).

**Measurement markers.** The region of interest `tools/timing` measures is marked with `hpcperf_roi.h` in `cuda/histogram_compare.cu` and `hip/histogram_compare.cu`, under the Level 1 rule (from the input in host memory to the checked result in host memory). Nine entries, summed: per genre one set-up entry (`TestMethods`: image allocation and upload, the host and device histogram buffers) and one entry per variant (`RunTest`: the `--i` timed iterations and the histogram copied back). Before them: the image generation (or `.tga` read) and each genre's host conversion, then `cudaFree(0)` (`hipFree(0)`), the device context, at the start of every genre; the `d_hist` poison lies between the entries. Program behaviour kept inside: every timed iteration calls `cudaGetDeviceProperties` and allocates and frees a 1 MB partial histogram (256 blocks x 1024 parts x 4 bytes) around its two kernels; upstream's per-iteration event timer (`Avg time`) covers only the two kernels. No excludes. After each `HPCPERF_ROI_END_SYNC`: a device-error check (the calls inside are unchecked, as upstream; a pending error prints `CUDA error after ...` and exits 1), then the golden capture, and the CPU histogram (`HistogramGold`) and comparison only with `HPCPERF_CPU_REFERENCE=1`, then the timing prints. Not pure insertions: upstream's untimed verification launch per variant is removed and its check moved to the timed iterations' histogram, after the ROI. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 1188 (5 source files, cuda/ + common/; non-blank non-comment lines, recounted 2026-11-24 -- method in level1/README.md)
HIP: 1188 (5 source files, hip/ + common/)
