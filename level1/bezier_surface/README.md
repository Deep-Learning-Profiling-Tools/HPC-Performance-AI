# Bezier Surface

Tessellation of a Bezier surface from a control-point grid.

## Source

Source suite: HeCBench (src/bezier-surface-cuda, src/bezier-surface-hip)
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
| `cuda/main.cu` | the **driver** (frozen): the options (`-f`, `-m`, `-n`) with their checks and the `-n` resolution guard, reading the control points (`read_input`) into host memory, the CPU reference `BezierCPU` (`HPCPERF_CPU_REFERENCE=1` only), the poisoned result surface, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture of `surface`, `compare_output` and the prints |
| `cuda/impl/impl.h` | the **interface**: upstream's `FLOAT` / `XYZ`, `Input {in, in_size_i, in_size_j, out_size_i, out_size_j}`, `Output {surface}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `bezier_surface_cuda`): `BezierBlend` and the `BezierGPU` kernel, device allocation (upstream's `int` buffer sizes, formerly in `run()`), the upload of the control points, one launch in blocks of 256 threads, the copy-back of the surface |
| `hip/` | the same layout for HIP (untested: no ROCm; the launch keeps upstream HIP's `hipLaunchKernelGGL`) |

One fixed launch configuration: blocks of 256 threads, upstream's default work-group size. Upstream's `-g <G>` option set it at run time; the launch configuration belongs to the implementation now, so the driver refuses `-g` with an error and exit 1 (no registered input passes it; `-g 0` used to divide by zero, fixed 2026-10-28, see below). `BezierBlend` exists twice: the kernel's copy in the implementation and the CPU reference's copy in the driver, which is `static` there (an `inline` function with external linkage in both translation units would be merged by the linker, so a changed implementation could change the CPU reference). Upstream's chrono timers -- around the kernel (with the two `cudaDeviceSynchronize` that only served it) and around the CPU reference -- and their "kernel execution time" / "host execution time" prints are gone. The result buffer is poisoned (all-ones bytes, NaN) before the ROI, so an implementation that writes nothing fails the comparison. Kernel and the order of the device calls are upstream's; the kernel's SASS and the host code of `BezierCPU` are identical to the pre-split build's (cuobjdump / objdump of both B200 builds, 2026-11-24), so the surface is bit-identical by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/bezier_surface -B build/bezier_surface/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/bezier_surface/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/bezier_surface -B build/bezier_surface/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/bezier_surface/hip
```

## Run

```bash
./build/bezier_surface/cuda/bezier_surface_cuda -f level1/bezier_surface/data/control.txt -n 8192
```

## Validation

Golden reference (tools/golden): a plain run captures the evaluated surface (`surface`, 3 floats per point; relative L1 norm <= 1e-6 minus the golden's own deviation from the CPU reference), and `tools/golden/hpcperf_golden.py check` compares the capture with the frozen B200 reference `reference/<input_id>.json` (inputs.yaml `golden:` / `check:`). ctest runs the registry's default input this way (`hpcperf_golden.py run`). The upstream CPU reference (`BezierCPU` plus `compare_output`, relative L1 norm < 1e-6) stays in the source and runs only with `HPCPERF_CPU_REFERENCE=1`, which `hpcperf_golden.py make` uses once to validate a new reference.

Run it via:

```bash
ctest --test-dir build/bezier_surface/cuda --output-on-failure
```


**Fixes (HPC-Performance-AI, 2026-10-27; CUDA and HIP).** (1) Kernel bound, class D: `BezierGPU` returned only for `i > RESOLUTIONI`, so thread `i == RESOLUTIONI` -- present whenever `-n` is not a multiple of the 256-thread block, e.g. the registered `-n 300` -- wrote a whole row past `outp` (compute-sanitizer memcheck: "Invalid __global__ write of size 4 ... after the allocation of size 1,080,000 bytes"; upstream HeCBench@23714d9 has the same line in its CUDA and HIP ports, while its SYCL port tests `i >= out_size_i` and its OpenMP port loops `i < out_size_i`). Now `i >= RESOLUTIONI`. The surface is unchanged: the extra thread only wrote outside the output; memcheck is clean at `-n 300` and `-n 8192`, the captured surfaces are byte-identical to the frozen references (sha256 5658f0cd... / 7c129b8a...), stdout is identical, the kernel-only ROI of that date was unchanged (2.40 / 62.7 ms median, before and after). (2) Resolution guard: `run()` sizes the buffers with `int out_size = n * n * sizeof(XYZ)`, which wraps for `n >= 13378` (the point index `i * RESOLUTIONJ + j` wraps from `n >= 46341`), and `mu = i / (n - 1)` divides by zero at `n = 1`. Measured at `-n 16384`: `cudaMalloc` fails ("out of memory" for the wrapped size), the kernel writes through the unset `d_out`, and the upstream check prints FAIL -- with `out_size` as `size_t` (a scratch experiment, not applied) the same run PASSes, as does `-n 32768`. This, not the float evaluation, is why the unregistered x2 / x4 resolutions failed (inputs.yaml `coverage`). `main()` now refuses `-n` outside `2..13377` (`2..9459` with `DOUBLE_PRECISION`) with "error: unsupported output resolution" and exit 1; every accepted `n` runs unchanged. (3) Host input handling (2a6304d, 2026-10-28): `read_input` stored any number of control points into the stack array `v[10000]` (17000 points: SIGSEGV) and used `v[0..15]` even when the file held fewer than 16 (5 points: uninitialized values, exit 0); `-g 0` divided by zero (SIGFPE); an unrecognized option exited 0. Each is now an error with exit 1 (`-h` exits 0); a valid run's computation and output are unchanged (golden runs of n300 and n8192 PASS, captures identical, stdout identical with timers masked).

**Measurement switch.** By default the host-side CPU reference is skipped and the benchmark prints `SKIP_VERIFY` (exit 0), so a plain run, ctest, `tools/inputs` and `tools/timing` never execute it; `HPCPERF_CPU_REFERENCE=1` (offline, golden make only) turns it on, `HPCPERF_SKIP_VERIFY=1` keeps it off regardless. Output capture (`HPCPERF_GOLDEN_DUMP`) is outside the timed region. See [tools/golden/hpcperf_golden.h](../../tools/golden/hpcperf_golden.h) and [tools/timing/README.md](../../tools/timing/README.md).

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `run()` of `cuda/main.cu` (`hip/main.cu` the same): before `HPCPERF_ROI_BEGIN_SYNC` reading the control points (`read_input`), the host output buffers (the result poisoned), the CPU reference `BezierCPU` (`HPCPERF_CPU_REFERENCE=1` only), then `cudaFree(0)` (`hipFree(0)`) so the device context is created outside; inside exactly `impl_run(in, out)` -- the device allocation, the upload of the control points, the one `BezierGPU` launch and the copy-back of the surface; nothing is excluded and no timer runs. After `HPCPERF_ROI_END_SYNC`: a device-error check (the implementation's device calls are unchecked, as upstream's, so a failed allocation, launch or copy exits 1), `impl_release()` (device frees), the golden capture of the surface, and `compare_output` against the CPU reference (`HPCPERF_CPU_REFERENCE=1` only). A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 318 (3 source files, cuda/ + common/: driver `main.cu` 223, `impl/impl.h` 25, `impl/default.cu` 70; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: 318 (3 source files, hip/ + common/; same split)

## Size tiers (Level 1, 2026-11-24)

The registered performance inputs are three size tiers s / m / l of the task (device footprint targets 8 / 64 / 192 MiB; rule and schema: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"). They replaced the earlier performance inputs on 2026-11-24.

- basis: footprint; scaled: n
- fixed: the control points data/control.txt (upstream)
- footprint: footprint = 12 B x n^2 (the output surface) + the control points
- default input: `n4096`

| id | tier | params | footprint (MiB) |
|---|---|---|--:|
| `n832` | s | control_points_file data/control.txt, n 832 | 7.9 |
| `n2368` | m | control_points_file data/control.txt, n 2368 | 64.2 |
| `n4096` | l | control_points_file data/control.txt, n 4096 | 192.0 |
