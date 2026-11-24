# Background Subtraction

Video background-extraction kernel over synthetic frames.

## Source

Source suite: HeCBench (src/background-subtract-cuda, src/background-subtract-hip)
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

## Structure: frozen driver + implementation (2026-11-24)

| file | role |
|---|---|
| `cuda/main.cu` | the **driver** (frozen): the arguments, the initial background (`mt19937(123)`, uniform 0..255) and threshold (128) and all `repeat` frames (the same generator, in frame order) in host memory, the poisoned result buffers, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture of `Tn` and `Bn`, the CPU reference (`merge_ref` over the stored frames, `HPCPERF_CPU_REFERENCE=1` only) and the prints |
| `cuda/impl/impl.h` | the **interface**: `Input {frames, Bn0, Tn0, imgSize, repeat, merged}`, `Output {Tn, Bn}`, `impl_run`, `impl_release`; it states upstream's frame history (for frame i >= 2: `Img` = frame i-2, `Img1` = frame i, `Img2` = frame i-1) |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `background_subtraction_cuda`): the four kernels, the six device allocations, the uploads of the initial state, per frame the upload and the rotation of the three device frame buffers, from frame 2 on the fused kernel `merge` (`merged` = 1) or `findMovingPixels` + `updateBackground` + `updateThreshold` (`merged` = 0), blocks of 256 threads (upstream's only launch configuration), the copy-back of `Tn` and `Bn` |
| `hip/` | the same layout for HIP (untested: no ROCm) |

All frames are generated before the ROI into one host buffer of `repeat` x width x height bytes (0.86 GB for the default input, 3.4 GB for `w8192-h4096-merged0-r102`, 8.4 GB for `w4096-h2048-merged0-r1002`); generator and order are upstream's (the initial background first, then frame 0, 1, ...), so every frame is byte-identical to the one upstream drew inside its frame loop. `merged` stays a registered input parameter: the implementation takes the path it names (both give the same result). The CPU reference runs after the ROI over the stored frames, on the same frame triples (upstream: interleaved with the frame loop). With the split upstream's chrono timer around each frame's kernels, the `cudaDeviceSynchronize` that only served it and the "Average kernel execution time" print are gone; the driver keeps the result in buffers separate from the initial state and poisons them (all-ones bytes) before the ROI. Kernels and the order of the device calls are upstream's; the kernels' SASS is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24), so `Tn` and `Bn` are bit-identical by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/background_subtraction -B build/background_subtraction/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/background_subtraction/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/background_subtraction -B build/background_subtraction/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/background_subtraction/hip
```

## Run

```bash
./build/background_subtraction/cuda/background_subtraction_cuda 4096 2048 0 102
```

## Validation

Golden reference (tools/golden): a plain run captures the final `Tn` and `Bn` images (unsigned char, compared exactly), and `tools/golden/hpcperf_golden.py check` compares the capture with the frozen B200 reference `reference/<input_id>.json` (inputs.yaml `golden:` / `check:`). ctest runs the registry's default input this way (`hpcperf_golden.py run`). The upstream CPU reference (`merge_ref` on every frame, max error must be 0) stays in the source and runs only with `HPCPERF_CPU_REFERENCE=1`, which `hpcperf_golden.py make` uses once to validate a new reference.

Run it via:

```bash
ctest --test-dir build/background_subtraction/cuda --output-on-failure
```

## Registered inputs (`inputs.yaml`, 2026-09-21)

Four inputs are registered for `tools/inputs/hpcperf_inputs.py` (Level 1 has no
run.sh; the tool runs the binary with the input's arguments, the ctest default
above is unchanged):

| id | what varies | source | args |
|---|---|---|---|
| `w4096-h2048-merged0-r102` (default) | -- (4096 x 2048 frames; repeat = 102 frames in total, 100 of them timed) | upstream `make run` line 1 | `4096 2048 0 102` |
| `w4096-h2048-merged1-r102` | implementation path (one fused kernel instead of three), same frames | upstream `make run` line 2 | `4096 2048 1 102` |
| `w8192-h4096-merged0-r102` | frame size 4x (8192 x 4096 = 33.5 M pixels); 102 frames, 100 timed | derived (upstream has one size) | `8192 4096 0 102` |
| `w4096-h2048-merged0-r1002` | repeat = 1002 frames in total, 1000 timed (instead of 102 / 100) | derived (repeat is the upstream parameter) | `4096 2048 0 1002` |

Timer since 2026-11-24: the ROI (`inputs.yaml` `timing: kind: roi`; see "Measurement
markers"), the whole task from the generated frames in host memory to `Tn`/`Bn` in host
memory. Until then (and in the pilot calibration below) it was upstream's
`Average kernel execution time`, removed with the driver / implementation split: kernel-only time per
frame (device sync included; host frame generation, H2D copies and the CPU
reference are outside), multiplied by the `repeat - 2` timed frames (cuda/main.cu:
the loop runs `repeat` frames, the kernels run and the timer accumulates for
`i >= 2` only and the average divides by `repeat - 2`; the first two frames are
only uploaded to fill the three-frame history). Three different numbers therefore exist for one run and are reported
separately, never mixed: the per-frame average the benchmark prints, the
cumulative timed section (average x (repeat - 2) = `main_compute_s`) and the
process wall (E2E, which includes the host RNG frame generation and the CPU
reference pass -- neither is ever added to the main compute; the CPU reference
pass now runs only with `HPCPERF_CPU_REFERENCE=1`, the calibration below predates
that). Baseline: `Tn`/`Bn` bit-exact against the frozen golden reference (before
2026-10: `Max error is 0` + `PASS` against the in-process CPU reference). The
binary exits 0 whatever the numerical result (only a device error exits 1, since
2026-11-24), so the exit code alone says nothing about correctness; the golden
check decides.

Pilot calibration on dgx003 (1x B200, 1 warm-up + 3 measured runs, medians):

| id | main compute | spread | process wall (E2E) | main >= 1 s |
|---|---|---|---|---|
| `w4096-h2048-merged0-r102` | 0.0115 s (115 us/frame) | 12.3 % over 3 runs (0.0115, 0.0129, 0.0115 s); re-measured with 5 runs: 0.0114-0.0115 s, 0.9 % | 6.18 s | no |
| `w4096-h2048-merged1-r102` | 0.0070 s | 0.5 % | 6.18 s | no |
| `w8192-h4096-merged0-r102` | 0.0495 s | < 0.1 % (below the 1e-6 s x 100 print resolution) | 23.6 s | no |
| `w4096-h2048-merged0-r1002` | 0.113 s | 0.6 % | 39.8 s | no |

Spread = (max - min) / median of the measured runs; "stable" = 3 or more runs
and spread <= 10 %. Within the measured range (frame sizes 4096x2048 and
8192x4096, 100 and 1000 timed frames) the timed kernel section stays between
0.007 s and 0.113 s per run and the GPU work is a few percent of the wall time
(host RNG + CPU reference dominate). This says nothing about sizes outside that
range; the inputs are kept as registered, the ~1 s value is a reference for the
timing protocol, not a deletion gate. Raw runs:
`HPC-Performance-AI-results/inputs-pilot-2026-09-21/measurements/level1-background_subtraction/`
(the 5-run re-measurement is `w4096-h2048-merged0-r102.remeasure-5reps/`).

**Measurement switch.** By default the host-side CPU reference is skipped and the benchmark prints `SKIP_VERIFY` (exit 0), so a plain run, ctest, `tools/inputs` and `tools/timing` never execute it; `HPCPERF_CPU_REFERENCE=1` (offline, golden make only) turns it on, `HPCPERF_SKIP_VERIFY=1` keeps it off regardless. Output capture (`HPCPERF_GOLDEN_DUMP`) is outside the timed region. See [tools/golden/hpcperf_golden.h](../../tools/golden/hpcperf_golden.h) and [tools/timing/README.md](../../tools/timing/README.md).

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cu` (`hip/main.cu` the same): before `HPCPERF_ROI_BEGIN_SYNC` the arguments, the initial background/threshold and all frames generated in host memory, the poisoned result buffers and `cudaFree(0)` (`hipFree(0)`); inside exactly `impl_run(in, out)` -- the six device allocations, the uploads of the initial `Bn` and `Tn`, the `repeat`-frame loop (per frame the upload; from frame 2 on the kernels) and the copy-back of `Tn` and `Bn`; after `HPCPERF_ROI_END_SYNC` a device-error check (exit 1; the implementation's device calls are unchecked, as upstream's), `impl_release()` (device frees), the golden capture of `Tn` and `Bn`, and the CPU reference `merge_ref` over the stored frames with the max-error comparison (`HPCPERF_CPU_REFERENCE=1` only). Nothing is excluded. Before the split the single entry excluded three pieces of work the code did after the device set-up -- the generation of the initial background/threshold, the generation of every frame and the per-frame CPU reference (`HPCPERF_CPU_REFERENCE=1` only) -- and held upstream's timer and print; now the first two precede the ROI and the third follows it. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 226 (4 source files, cuda/ + common/: driver `main.cu` 89, `common/reference.h` 16, `impl/impl.h` 17, `impl/default.cu` 104; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: 226 (4 source files, hip/ + common/; same split)
