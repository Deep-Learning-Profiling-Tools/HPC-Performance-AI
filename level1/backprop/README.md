# Backprop

One training step of a fully-connected neural network (face recognition workload shape).

## Source

Source suite: Rodinia (cuda/backprop)
Upstream repository: https://github.com/HPC-FAIR/rodinia_3.1
Upstream commit: 366b283456506ef2fe2c2b7dc5e83e941ffc5524

## Verified Environment

GCC/G++ 13.3.0 (conda, pinned) | C++20 | CMake 3.28.4 | Ninja 1.13.2 | Python 3.12.3
CUDA Toolkit 13.2 (nvcc 13.2.78, /usr/local/cuda) | NVIDIA B200 (sm_100), driver 595.58.03
HIP/ROCm: source + build config present where noted, unverified (no AMD GPU available)

Reproduce the toolchain from the repository root: `./setup_env.sh` then
`source hpcperf_env.sh` (all user-space versions are pinned in environment.yml).

## Backends

CUDA: working (configure + build + run + validation verified on B200)
HIP: pending (upstream provides no HIP implementation)

## Structure: frozen driver + implementation (2026-11-24)

| file | role |
|---|---|
| `cuda/backprop_cuda.cu`, `cuda/facetrain.c`, `cuda/imagenet.c`, `cuda/backprop.c`, `cuda/backprop.h` | the **driver** (frozen; with `cuda/impl/`): `main`, `setup` / `backprop_face` (the network `bpnn_create(layer_size, 16, 1)` with seed 7 and `load`, the golden capture, the offline CPU reference), upstream's host network library (`backprop.c`, also used by the implementation's host layers and the CPU reference) and `bpnn_train_cuda`: the poisoned result array and errors, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, `*eo` / `*eh` and the reflection of the adjusted input weights into the 2-D net |
| `cuda/impl/impl.h` | the **interface**: `Input {net}` (the network; the step trains `hidden_weights` in place, as upstream), `Output {input_weights, out_err, hid_err}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `backprop_cuda`): upstream's `bpnn_train_cuda` body with `GPU` defined -- the weight flattening, device allocation, the uploads, the forward kernel (16 x 16 threads per 16 input units, upstream's only launch configuration) with upstream's error check, the host hidden units, `bpnn_layerforward` / `bpnn_output_error` / `bpnn_hidden_error` / `bpnn_adjust_weights` of `backprop.c` for the output layer, the adjust kernel, the copy-backs |
| `cuda/impl/backprop_cuda_kernel.cu` | upstream's two kernels, moved from `cuda/`; the only change is its include `"backprop.h"` -> `"../backprop.h"` |

`backprop_cuda.cu` keeps its mixed line endings (upstream's CRLF; the retained HPC-Performance-AI lines of the device-error check and the reflection keep their LF), `impl.h`, `default.cu` and the kernel file are CRLF. Removed: the unused `gettime` and upstream's dead `#ifdef CPU` branches (`GPU` is defined in `backprop.h`); `Performing GPU computation` is printed before the ROI. Kernels, host code and the order of the device and host calls are upstream's; the SASS of both kernels is identical to the pre-split build's and so is the floating-point instruction and library-call sequence of the host code (`impl_run` against the former `bpnn_train_cuda`; cuobjdump / objdump of both B200 builds, 2026-11-24), so the weights are unchanged by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/backprop -B build/backprop/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/backprop/cuda
```

## Run

```bash
./build/backprop/cuda/backprop_cuda 65536
```

## Validation

Golden reference (tools/golden): a plain run captures the trained weights `input_weights` ((in + 1) x (hid + 1)) and `hidden_weights` ((hid + 1) x (out + 1)), f32, streamed row by row from the row-pointer matrices (`HPCPERF_GOLDEN_DUMP`), and `hpcperf_golden.py check` compares them with the frozen B200 reference `reference/<input>.json`: max |a - g| / (1 + |g|) <= 1e-3 - d0 per matrix, i.e. the added check's tolerance against an identically-initialized network trained with the upstream CPU `bpnn_train`, minus the golden's own deviation d0 from it (measured once when the reference was frozen). That CPU training step (prints PASS/FAIL) runs only on the explicit offline request below. **Defect fixed 2026-10-27:** upstream's `bpnn_train_cuda` never wrote its `*eo`/`*eh` arguments, so the output/hidden error scalars the added check also compares were uninitialized on the GPU path (they read 0 on dgx003 and dominated the printed "Max relative difference"); it now returns them, as the CPU `bpnn_train` does (two host scalar stores inside the ROI, before the weight copy-back -- since 2026-11-24 into `Output` in `cuda/impl/default.cu`, handed to `*eo` / `*eh` by the driver; no weight or kernel changes, the captured weights of every performance input are bit-identical). The golden check does not compare them (the frozen spec is unchanged). So the fix affects only the offline CPU check's error-scalar comparison: before it, the printed "Max relative difference" at `n65536` was 5.5e-5, i.e. the real output error 5.5e-5 against an uninitialized 0 (4.3e-4 at `n262144`, 2.3x below the 1e-3 limit). Re-checked 2026-10-28 (B200): a default `n65536` run's captured `input_weights` / `hidden_weights` have exactly the sha256 of the committed reference (golden PASS); with `HPCPERF_CPU_REFERENCE=1` it prints output error 0.000055 / hidden error 0.000000 on both the GPU and the CPU side and a max relative difference of 0; `probe-dpn1-n32` prints 0.119931 / 0.176782 on both sides, max relative difference 3.8e-8. ctest runs `hpcperf_golden.py run` on the registry's default input (`n65536`, the former ctest argument); the `check:` block of `inputs.yaml` does the same for every registered input.

Run it via:

```bash
ctest --test-dir build/backprop/cuda --output-on-failure
```


**Correctness probes (`probe-dpn1-n32`, `probe-dpn1-n1024`).** With upstream's weights in [0, 1] every hidden sum is ~in/4 (16384 for `n65536`), all 16 hidden units saturate to exactly 1.0f, `hidden_delta = 0` and the input-weight update is exactly 0: skipping `bpnn_adjust_weights_cuda`, replacing the forward kernel by hidden units = 1, or skipping the whole training step passes every performance input. The registry's two correctness-probe inputs (`backprop_cuda 32 --probe`, `backprop_cuda 1024 --probe`; `inputs.yaml` `purpose: correctness-probe`: never timed, never the default) run the same kernels and host code with set-up data selected in `setup()` / `bpnn_randomize_weights` only: input and hidden weights from upstream's own commented-out alternative `dpn1()` (symmetric, [-1, 1]; same seed 7 and number of `rand()` calls) and a small input layer, so the hidden units do not saturate (32 units, 2 thread blocks: 14 of 16 hidden units unsaturated; 1024 units, 64 thread blocks: 5 of 16). Measured 2026-10-27 on the B200 (max |a - g| / (1 + |g|), tolerance 1e-3): the skipped weight adjustment fails both (7.2e-3), hidden units = 1 fails both (1.8e-2 / 2.5e-2 in `hidden_weights`), no training fails both (3.2e-2 / 3.5e-2), `--fmad=false` passes (0); the CPU reference's deviation is <= 4e-8. Sizes 256 and 4096 were tried and rejected: at 256 the output unit nearly reaches its target 0.1 (`delta_o` = -4e-3), at 4096 only 2 of 16 hidden units are unsaturated, and a skipped update stays within 1e-3 (2.7e-4 / 4.8e-4). The probes' CPU validation needs the `*eo`/`*eh` fix above: their error scalars are far from 0. ctest `backprop_probe_n32` / `backprop_probe_n1024` run them against their frozen references.

**CPU reference switch.** By default the host-side CPU check is skipped: the benchmark prints `SKIP_VERIFY` (never PASS/FAIL) and its correctness is the golden check above. `HPCPERF_CPU_REFERENCE=1` runs the CPU reference (offline only: `hpcperf_golden.py make` uses it once to validate a new golden reference; no measurement, check or ctest path sets it, and nothing falls back to it); `HPCPERF_SKIP_VERIFY=1` (tools/timing) keeps it off as well. See [tools/golden](../../tools/golden/) and [tools/timing/README.md](../../tools/timing/README.md).

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `bpnn_train_cuda` (`cuda/backprop_cuda.cu`): before `HPCPERF_ROI_BEGIN_SYNC` the network built and loaded in host memory (`bpnn_create`, `load`; with `HPCPERF_CPU_REFERENCE=1` also the clone for the CPU reference), the poisoned result array and errors and `cudaFree(0)` (device context); inside exactly `impl_run(in, out)` -- flattening the input weights into 1-D host buffers, the device allocations, the uploads, the forward kernel (with upstream's error check, which exits on a kernel error) and the partial-sum copy-back, the host hidden-unit sums, output layer, output/hidden errors and hidden-weight adjustment, the weight-adjust kernel, and the copy-back of the input units and the adjusted input weights. No excludes. After `HPCPERF_ROI_END_SYNC`: a device-error check (a failed allocation, launch or copy exits 1), `impl_release()` (host and device frees), the reflection of the 1-D weights into the 2-D net, then in `facetrain.c` the golden capture of both weight matrices and the CPU reference (`HPCPERF_CPU_REFERENCE=1` only). A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 753 (8 source files, cuda/ + common/: driver `backprop_cuda.cu` 47, `facetrain.c` 109, `imagenet.c` 18, `backprop.c` 360, `backprop.h` 34, `impl/impl.h` 14, `impl/default.cu` 109, `impl/backprop_cuda_kernel.cu` 62; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: - (pending)

## Size tiers (Level 1, 2026-11-24)

The registered performance inputs are three size tiers s / m / l of the task (device footprint targets 8 / 64 / 192 MiB; rule and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"). They replaced the earlier performance inputs on 2026-11-24; correctness-probe inputs are unchanged.

- basis: footprint; scaled: input_layer_size
- fixed: none (16 hidden units and 1 output: upstream's compile-time network shape)
- footprint: footprint ~ 144 B x input_layer_size (input, weights, partial sums); l is bound by the launch: bpnn_layerforward_CUDA runs on grid(1, n / 16) and gridDim.y <= 65535 (cuda/impl/default.cu:57-58), so n <= 1048560 (~144 MiB, below the l range)
- default input: `n65536`

| id | tier | params | footprint (MiB) |
|---|---|---|--:|
| `n65536` | s | input_layer_size 65536 | 9.0 |
| `n524288` | m | input_layer_size 524288 | 72.0 |
| `n1048560` | l | input_layer_size 1048560 | 144.0 |
