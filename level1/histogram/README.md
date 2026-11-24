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

## Structure: frozen driver + one implementation per version (2026-11-24)

| file | role |
|---|---|
| `cuda/main.cu` | the **driver** (frozen; formerly `histogram_compare.cu`): the arguments, the image (generated with `RandomBits`, or read from a `.tga`) and its uchar1 and float4 conversions in host memory, the poisoned output histograms, `cudaFree(0)`, the ROI around the `impl_run` calls of the selected genres (`--genre`; default all three), the device-error check, `impl_release()`, then per genre the golden capture, the CPU histogram `HistogramGold` and its comparison (`HPCPERF_CPU_REFERENCE=1` only) and the prints; `test_util.h`, `mersenne.h` are the driver's helpers |
| `cuda/impl/impl.h` | the **interface**: `Input<PixelType> {pixels, width, height, timing_iterations}`, `Output {hist}`, `impl_run` for `uchar1`, `uchar4` and `float4`, `impl_release`, `impl_version` (names the captured outputs) |
| `cuda/impl/<version>.cu` | one **implementation** per version: the pixel decoders, the two kernels (formerly `histogram_{smem,gmem}_atomics.h`, removed) and per genre device allocation, the upload, the `timing_iterations` computations and the copy-back |
| `hip/` | the same layout for HIP (untested: no ROCm) |

| version (`inputs.yaml` `versions:`) | executable | method | golden outputs |
|---|---|---|---|
| `smem` | `histogram_smem_cuda` | per-block privatized histograms in shared memory (`atomicAdd`), stored to a partial-histogram buffer, summed per bin by a second kernel | `hist.uchar1.smem`, `hist.uchar4.smem`, `hist.float4.smem` |
| `gmem` | `histogram_gmem_cuda` | per-block histograms in global memory (`atomicAdd`), summed per bin by a second kernel | `hist.uchar1.gmem`, `hist.uchar4.gmem`, `hist.float4.gmem` |

The version is chosen only by which implementation is linked (one CMake target per version, the uniform Level 1 flags, no definitions). Without `--genre` one run computes the three pixel genres, as upstream (the driver prepares all three inputs before the ROI); `--genre=<uchar1|uchar4|float4>` (driver option, 2026-11-24: the pixel genre is the size tiers' problem parameter) prepares and computes that one genre only, and an unknown genre or a generated image of more than INT_MAX pixels is refused (exit 2). Launch configuration: upstream's only one, 16 x 16 blocks of 32 x 4 threads for the binning kernel and blocks of 128 threads for the accumulation. Each of the `timing_iterations` computations, as upstream, queries the device properties (unused), allocates and frees the 1 MB partial-histogram buffer and launches the two kernels. With the split upstream's per-call GPU event timer (`GpuTimer`, whose `cudaEventSynchronize` only served it), the warm-up flag, the timing prints and the device-bandwidth estimate, and the golden poison of the device histogram are gone (each version is its own process; the driver poisons its host histograms instead). Upstream's `--report` suite (entropy sweeps and eight `.tga` files, never a registered input) is refused (exit 2): one task per run. Kernels and the order of the device calls are upstream's; the kernels' SASS is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24), so the histograms are bit-identical by construction (integer counts; not re-run: no GPU was used for the split).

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
./build/histogram/cuda/histogram_smem_cuda --i=100   # likewise histogram_gmem_cuda; [--width=W --height=H] [--file=<.tga>] [--genre=<uchar1|uchar4|float4>]
```

## Inputs (size tiers)

The registered performance inputs are three size tiers s / m / l per pixel genre (tier group), every version runs every
tier; rule, caps and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers". Footprint = width x
height x sizeof(pixel) + the histogram (channels x 256 x 4 B) + the 1 MiB partial-histogram buffer; `--i=1` (each
computation rebuilds the same histogram), `--entropy=0` (upstream default), 16:9 images.

| id | tier | group | params | footprint MiB |
|---|---|---|---|--:|
| `uchar1-w3584-h2016-i1` | s | uchar1 | 3584x2016, i 1, entropy 0 | 7.89 |
| `uchar1-w10880-h6120-i1` | m | uchar1 | 10880x6120, i 1, entropy 0 | 64.50 |
| `uchar1-w18816-h10584-i1` | l | uchar1 | 18816x10584, i 1, entropy 0 | 190.92 |
| `uchar4-w1920-h1080-i1` | s | uchar4 | 1920x1080, i 1, entropy 0 | 8.91 |
| `uchar4-w5376-h3024-i1` | m | uchar4 | 5376x3024, i 1, entropy 0 | 63.02 |
| `uchar4-w9472-h5328-i1` | l | uchar4 | 9472x5328, i 1, entropy 0 | 193.52 |
| `float4-w896-h504-i1` | s | float4 | 896x504, i 1, entropy 0 | 7.89 |
| `float4-w2688-h1512-i1` | m | float4 | 2688x1512, i 1, entropy 0 | 63.02 |
| `float4-w4736-h2664-i1` | l | float4 | 4736x2664, i 1, entropy 0 | 193.52 |

`default_input`: `uchar1-w3584-h2016-i1`. The earlier inputs `w1920-h1080`, `w3840-h2160`, `w7680-h4320` (all three genres, `--i=100`) were replaced by the tiers on 2026-11-24; their frozen references stay in `reference/`.

## Validation

Golden reference (tools/golden): a plain run of a version captures its three histograms after the ROI -- `hist.<uchar1|uchar4|float4>.<version>` (u32, 256 or 3 x 256 bins), each the histogram of the last of the `--i` computations (every computation rebuilds it from the image; nothing accumulates). The driver poisons those host buffers (all-ones bytes) before the ROI, so an implementation that writes nothing fails the comparison. The frozen B200 references `reference/<input>.json` hold the six histograms of the pre-split program (both variants in one process; the frozen `basis` text in inputs.yaml still names upstream's verification launch); each version now produces exactly its own `outputs` of `inputs.yaml` `versions:`, and the per-version golden check is not wired yet (the golden tools have no version support). ctest runs every version's executable on upstream's run line (`--i=100`, random 1920x1080 image, all three genres) and requires exit 0 (`histogram_<version>_run`; a device error exits 1). The CPU histogram (`HistogramGold`, compared bin by bin on the host copy, PASS/FAIL per genre, exit 1 on a mismatch) runs only on the explicit offline request below; a default run prints `SKIP_VERIFY` per genre and never PASS.

Run it via:

```bash
ctest --test-dir build/histogram/cuda --output-on-failure
```


**CPU reference switch.** By default the host-side CPU check is skipped: the benchmark prints `SKIP_VERIFY` (never PASS/FAIL) and its correctness is the golden check above. `HPCPERF_CPU_REFERENCE=1` runs the CPU reference (offline only: `hpcperf_golden.py make` uses it once to validate a new golden reference; no measurement, check or ctest path sets it, and nothing falls back to it); `HPCPERF_SKIP_VERIFY=1` (tools/timing) keeps it off as well. See [tools/golden](../../tools/golden/) and [tools/timing/README.md](../../tools/timing/README.md).

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cu` (`hip/main.cu` the same): before `HPCPERF_ROI_BEGIN_SYNC` the image generation (or `.tga` read), the uchar1 and float4 conversions (with `--genre` only the one that genre needs), the poisoned output histograms and `cudaFree(0)` (`hipFree(0)`); inside exactly the calls `impl_run(uchar1)`, `impl_run(uchar4)`, `impl_run(float4)` of the selected genres (`--genre=<g>`, as every size tier: that one; without it all three, 2026-11-24) -- per genre the image allocation and upload, the histogram buffer, the `--i` computations and the copy-back; after `HPCPERF_ROI_END_SYNC` a device-error check (exit 1; the implementation's device calls are unchecked, as upstream's), `impl_release()` (device frees), then per genre the golden capture, and the CPU histogram and comparison only with `HPCPERF_CPU_REFERENCE=1`. Nothing is excluded. Before the split the ROI had nine entries in one process (per genre a set-up entry and one per variant); now one entry per run. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 1229 (6 source files, cuda/ + common/: driver `main.cu` + `test_util.h` + `mersenne.h` 877, `impl/impl.h` 22, `impl/smem.cu` 169, `impl/gmem.cu` 161; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md; one executable compiles the driver, `impl.h` and one version: 1060 or 1068)
HIP: 1229 (6 source files, hip/ + common/; same split)
