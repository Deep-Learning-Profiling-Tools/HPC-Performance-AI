# HotSpot

2D thermal simulation of chip temperature (pyramid-blocked stencil).

## Source

Source suite: Rodinia (cuda/hotspot, data/hotspot)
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
| `cuda/main.cu` | the **driver** (frozen; with `cuda/impl/`, formerly `cuda/hotspot.cu`): the arguments, reading the temperature and power files into host memory (with `--expand <multiplier>` expanding them, below), the poisoned result field, `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture of `temperature` and `output.out` |
| `cuda/impl/impl.h` | the **interface**: `Input {temp, power, grid_rows, grid_cols, pyramid_height, total_iterations}`, `Output {temp}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `hotspot_cuda`): the chip constants, `calculate_temp`, `compute_tran_temp`, the pyramid geometry from `pyramid_height` and `BLOCK_SIZE` = 16 (upstream's only launch configuration), device allocation, the uploads, all pyramid launches, the copy-back |

All three files keep upstream's CRLF line endings. The port's never-called `pin_stats_*` timer macros are removed. The driver prints only the input description (`pyramidHeight`, `gridSize`): the work-group size and the pyramid geometry upstream printed (`WG size of kernel`, `border`, `blockGrid`, `targetBlock`) belong to the implementation now. `Start computing the transient temperature` is printed before the ROI, `Ending simulation` after it. Kernel, host-side constants and the order of the device calls are upstream's; the kernel's SASS and the host code of `compute_tran_temp` (which computes the coefficients passed to the kernel) are identical to the pre-split build's (cuobjdump / objdump of both B200 builds, 2026-11-24), so the field is bit-identical by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/hotspot -B build/hotspot/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/hotspot/cuda
```

## Run

```bash
cd <run dir> && ./build/hotspot/cuda/hotspot_cuda 512 2 2 level1/hotspot/data/temp_512 level1/hotspot/data/power_512 output.out
cd <run dir> && ./build/hotspot/cuda/hotspot_cuda 2048 2 2 level1/hotspot/data/temp_512 level1/hotspot/data/power_512 output.out --expand 4
```

**Generated larger grids (`--expand <multiplier>`, 2026-11-24).** An optional 7th/8th argument pair after upstream's six: the two files hold a (grid / multiplier)^2 grid, which the driver expands to grid x grid in host memory before the ROI by repeating every cell multiplier x multiplier times -- upstream's own generator for larger hotspot inputs, `data/hotspot/inputGen/hotspotex.cpp` (Rodinia 3.1, `expand()`), ported into `cuda/main.cu` (`expandinput`). The vendored files are `%.6f` text, as hotspotex writes, so the field equals what the file form reads from hotspotex's output: checked 2026-11-24 for 512 -> 1024, upstream hotspotex vs `--expand 2`, both input arrays byte-identical (a scratch dump of the driver's `Input`). An invalid multiplier, a grid that is not a multiple of it, a missing value or another option exit 2 with a message; without the option nothing changes.

## Inputs (size tiers, 2026-11-24)

The performance inputs are three size tiers by device footprint (rule: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"; per-input definitions in `inputs.yaml`); they replaced `g512-p2-t2` / `g512-p2-t20` / `g512-p2-t200`. The correctness probe `g512-p2-t21-pnoise9` is unchanged.

| id | tier | group | params | footprint MiB |
|---|---|---|---|--:|
| `g1024-p2-t2-ex2` (default) | s | - | grid 1024 (vendored 512 pair, `--expand 2`), pyramid_height 2, sim_time 2 | 12 |
| `g2048-p2-t2-ex4` | m | - | grid 2048 (`--expand 4`), pyramid_height 2, sim_time 2 | 48 |
| `g4096-p2-t2-ex8` | l | - | grid 4096 (`--expand 8`), pyramid_height 2, sim_time 2 | 192 |

Footprint = 3 x 4 x grid^2 bytes (two temperature buffers, the power map). sim_time 2 and pyramid height 2 are upstream's run; the grids are the powers of two in the tier ranges, hotspotex's own sizes. The tiers have no frozen golden reference yet, so ctest `hotspot_run` (which runs the registry's default input) reports a missing reference until one is made.

## Validation

Correctness = the float32 temperature field (`MatrixOut` after the final copy-back, captured as `temperature`; output.out holds the same field as `%g` text) within max |a - g| / (1 + |g|) <= 1e-3 - d0 of the frozen B200 golden reference `reference/<input_id>.json` (d0 = the golden's own deviation from the CPU re-simulation; rule in `inputs.yaml` `golden:`). The added check `verify.py` (numpy float32 re-simulation with the upstream constants, compared to output.out, rel tol 1e-3) validated that reference once and runs only on request (below). Uses the upstream canonical 512x512 input.

```bash
ctest --test-dir build/hotspot/cuda --output-on-failure   # golden run of the registry's default input
python3 tools/golden/hpcperf_golden.py run level1/hotspot [<input_id>]   # the same for any registered input
```

**Correctness probe (`g512-p2-t21-pnoise9`).** On the vendored inputs every cell changes by only 0.016-0.018 K per step, almost all of it the leakage term `(amb_temp - T) * Rz_1` (`cuda/impl/default.cu:132-135`, formerly `cuda/hotspot.cu:197-200`); the power term is at most 0.00096 K per step because the time step is chosen so that the maximum power density heats a cell by `PRECISION` = 0.001 K per step (`cuda/impl/default.cu:172-173`, formerly `cuda/hotspot.cu:237-238`), and the field is smooth (rms of its 5-point Laplacian 0.009 K, max 0.11 K). Against the denominator 1 + |T| ~ 324 K of `max_rel1p` a step is 5.7e-5 and the tolerance 1e-3 is 0.32 K, about 19 steps: a no-op passes `g512-p2-t2` (1.2e-4), one skipped iteration (5.4e-5..5.9e-5), a dropped power term (<= 5.7e-4) and an f16-rounded output (3.9e-4) pass all three performance inputs, a stale block in the last launch passes `g512-p2-t20`/`t200` (2.0e-4; `g512-p2-t2` catches it only because its single launch writes into the never-initialized second buffer: with both buffers initialized from the input it passes, 1.0e-4) (measured 2026-10-28). The registry's correctness-probe input (`inputs.yaml` `purpose: correctness-probe`: never timed, never the default) runs the unmodified binary for 21 steps (10 pyramid launches of 2 steps and a 1-step remainder) on the vendored `temp_512` with the power map `power_512` + 9 W x u(k), u(k) = lowbias32(k) / 2^32 of the cell index, which `data/gen_probe.py` writes at configure time to `build/hotspot/cuda/data/power_512_pnoise9`: every cell is heated by 0..3.1 K per step, differently in every cell, so the power, the four neighbours and the leakage move every cell of every block by far more than f32 rounding in every step. Its own rule is `max_rel1p` 3e-5, set from measurements on the probe (B200, 2026-10-28): legitimate variants (fmad off, fast math, blocks 8/32, pyramid heights 1-7 and 12, f32 or f64 arithmetic, f64 state, precomputed, centre-coefficient and delta forms, other summation orders, one step per launch) deviate by <= 2.7e-6; no-op 0.147, one iteration fewer or more 6.4e-3, one stale block in the last launch 1.65e-2..1.74e-2, stale pyramid halo 3.4e-3, frozen boundary 0.147, dropped power / leakage term 0.148 / 1.1e-3, wrong neighbour 2.9e-2, f16 state 3.6e-3, ambient 0 instead of 80 3.4e-4 and f16-rounded input / output field 3.5e-4 / 3.7e-4 fail, the last three with about 11x margin (3e-5 is the geometric mean of 2.7e-6 and 3.4e-4). An f16-stored power map (4.3e-5) fails by 1.4x only and f16-rounded increments on an f32 state (1.3e-5) pass. ctest `hotspot_probe` runs it against its frozen reference `reference/g512-p2-t21-pnoise9.json`. Precision: the benchmark's state is float32 (`MatrixTemp`, the shared tiles); within a step the `2.0` literals (`cuda/impl/default.cu:133-134`) promote the update to double before it is stored as float.

**Correctness switch.** The binary has no built-in CPU check (nothing to skip, so it prints no `SKIP_VERIFY`); its CPU reference is `verify.py`, which a plain run, ctest, `tools/inputs` and `tools/timing` never run and nothing falls back to. `tools/golden/hpcperf_golden.py make` runs it once, offline (`HPCPERF_CPU_REFERENCE=1`, `HPCPERF_GOLDEN_DUMP`), to validate the golden reference; verify.py then also captures its CPU reference array (`temperature.cpu`, same order) so make can measure d0. `HPCPERF_GOLDEN_DUMP=<dir>` makes the binary capture its output. See [tools/golden/README.md](../../tools/golden/README.md).

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cu`: before `HPCPERF_ROI_BEGIN_SYNC` reading the temperature and power files into host arrays (and their expansion, `--expand`, 2026-11-24), the poisoned result field and `cudaFree(0)` (device context); inside exactly `impl_run(in, out)` -- the device allocations (two temperature buffers, the power map), the uploads, `compute_tran_temp` (all pyramid launches) and the copy-back of the final field. No excludes. After `HPCPERF_ROI_END_SYNC`: a device-error check (a failed allocation, launch or copy exits 1), `impl_release()` (device frees), the golden capture of `temperature`, output.out -- skipped in a measurement run (`HPCPERF_SKIP_OUTPUT=1`, set by tools/timing and `hpcperf_inputs.py measure`; the file lies outside the ROI and only lengthened the run; ctest and the checks never set it), clean-up. A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 286 (3 source files, cuda/ + common/: driver `main.cu` 111, `impl/impl.h` 16, `impl/default.cu` 159; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md)
HIP: - (pending)
