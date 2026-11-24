# tools/modeling -- performance-model inputs for Level 1-3

This directory turns the profiled runs of `tools/timing` into the quantities a runtime model needs:
how a measured region splits into kernels, copies, launch/sync, MPI and host work, how many
kernels, synchronizations and copies one step issues, and the latency constants of the platform.
It is the first part of the performance-modeling work (counter modeling and time modeling) for
all three levels. Nothing here measures an application: it reads raw runs read-only, and only
the microbenchmarks run on a GPU.

**Status 2026-11-24.** Every Level 1 number below comes from runs of 50 benchmarks built with the
earlier per-benchmark flags (run 20261110T080052Z-3860707 and before). Since then the four Kokkos
Kernels ports (graph_coloring, spadd, spgemm, spmv; their registry modules and 13 inputs) are removed
and every Level 1 benchmark builds with one uniform flag set (`level1/hpcperf_level1_flags.cmake`,
incl. CUDA `-use_fast_math`), so the counts, fits and error tables are to be redone on new runs of the
46 benchmarks; statements below that name the removed ports are historical.

## Target model

Layered (decided 2026-11-03). Per kernel launch k:

```
t_k = t0 + max_r ( W_k,r / (P_r * u_k) ) / eps_k
```

- `r` runs over the resources a kernel can be bound by: FP64, FP32, FP16 / tensor pipes, instruction
  issue, L1 / shared memory, L2, DRAM, atomics. `W_k,r` is the kernel's work on `r` (counters.py),
  `P_r` the attainable peak (microbench/peaks.cu).
- `u_k` is the share of the GPU the launch can use: SMs it occupies, wave quantization, and, when its
  occupancy cannot hide the load latency, the bandwidth Little's law allows (bytes in flight / latency).
- `t0` is the fixed cost of a launch (empty-kernel device time, peaks.cu).
- `eps_k` is what is left unexplained; it should be near 1 and stable across sizes.

The region is composed along its critical path, one segment between two synchronizations at a time:

```
T = sum_segments max(host issue time, sum_k t_k) + N_sync * c_sync + sum_copies (L + B / beta_link)
    + host work (+ MPI for Level 3)
```

Each term is added only if it lowers the error on held-out input sizes; the plain roofline
`max(F / pi, Q_DRAM / beta) / eps` is kept as the baseline to compare against.

First evaluation (`time_model.py`, the 14 inputs registered 2026-11-03, 2 sizes per benchmark at
most), median |ROI error|:

| Level | F0 roofline | F1 all resources | F2 + waves | F3 + dispatch, t0 | F4 + critical path | F5 + eps from the other size |
|---|--:|--:|--:|--:|--:|--:|
| error | 63 % | 38 % | 37.7 % | 36.8 % | 31.6 % | 0.9 % (10 inputs; max 28 %) |

Every F0-F4 prediction is too fast: the kernels attain 55-75 % of the bound the model names, and that
fraction (eps) is nearly the same at both sizes of a benchmark (spmv, lud, srad_v1, floyd_warshall:
F5 within 1.5 %). It carries less well across the L2 capacity: spadd m 1e5 (matrices inside the L2) vs
m 1e6 (DRAM bound) misses by -0.7 / +28 %. F2 first scaled sub-wave launches by their occupancy and
took ncu's rounded waves_per_sm (one block reads 0.0); both fixed (u = share of SMs in use below one wave). Adding the empty-launch time of the
same grid to every kernel (instead of block dispatch as a resource inside the max) looked like a gain
(F3 18 %) but counted dispatch twice; it was dropped.

| Term | Source today | Status |
|---|---|---|
| W_k,r (work per resource) | `counters.py` | done (Level 1) |
| P_r (peaks), t0, host launch cost, latencies, atomics, copy bandwidth | `microbench/peaks.cu` | done (B200) |
| launches per shape, copies, syncs | `features.py` (`launch_shapes`, `per_rank`) | done |
| u_k inputs (grid, block, waves, occupancy limits) | `counters.py` (launch metrics) | done |
| c_sync, small-copy latency | `microbench/loop_gap.cu`, `sync_cost.cu` | done (B200) |
| segments between synchronizations | `segments.py` | done |
| MPI share / messages | `breakdown.py` / pml monitoring | share done, messages not yet |
| host share | `breakdown.py` | done |
| inner iterations per step (SCF, Krylov) | application logs | not yet |

The record the model reads and predicts -- problem, implementation, platform, outcome, and the stage
at which each field is known -- is defined in `SCHEMA.md` and assembled by `record.py`.

### Under the Level 1 rule (2026-11-10): `roi_model.py`

Since 2026-11-09 a Level 1 ROI also holds the allocations, uploads and copy-back, so the kernels alone no longer
make up its time. `roi_model.py` composes, per input, with every count from the counter model (exact against
the nsys trace) and every constant from a microbenchmark or from the OTHER inputs of the benchmark:

```
T = max(launches x (launch host cost + 0.4 us loop), sum_k F3_k / eps_k)        eps_k from the other inputs
    + sync_calls x 8.7 us + sum copies t_copy(size) + allocs x t_malloc(size) + frees x t_free(size)
    + memsets x t0 + sum_j c_j HOST_j                                           c_j from the other inputs
```

F3's DRAM bytes are the flushed bytes scaled per kernel by the cache model (`cache_model.py`, no run). Copies,
allocations, frees and the first launch take FRESH-PROCESS costs (`microbench/first_call.cu`: a new process
per run, context created, then each call twice): every Level 1 ROI runs right after its process created the
context, and there the first cudaMalloc costs ~145 us more than later small ones, and D2H into a freshly
written pageable buffer runs at ~1.4 GB/s at 1 MiB and ~3.5 GB/s at 16-256 MiB (hotspot's 1 MiB copy-back:
0.77 ms). Copies go size by size (the trace's copy sizes, a code property like the counts): the first and
second at the fresh-process costs, every later one at the long-lived process's fresh-buffer cost
(`microbench/copy_alloc.cu`), because the copy path keeps speeding up after its first calls. No Level 1
source uses pinned host memory. HOST constants are fitted on each input's clean-run host time,
clean ROI - (profiled ROI - profiled host time outside CUDA calls).

Result on the 2026-11-10 measurement (143 inputs with an eps from another input; error = predicted / clean
median - 1):

| Level | median abs error | within 20 % | within 2x |
|---|--:|--:|--:|
| R0 kernels only (the old ROI's model) | 69 % | 16 | 51 |
| R1 + issue, syncs, copies, allocations, frees, memsets, first launch | 25 % | 59 | 125 |
| R2 + host code (HOST terms) | 20 % | 71 | 138 |
| R2 with the measured real-pass DRAM bytes (oracle) | 19 % | 72 | 137 |
| R2 with each input's own host time (oracle) | 19 % | 73 | 138 |

With the copies and allocations of a long-lived process instead (copy_alloc.cu only, mean copy size) R2 was
21 % / 70 / 128: the fresh-process costs fix the short ROIs (hotspot, bfs, color_histogram), the per-size
copies fix the mixed ones (srad_v1's 200 small reduction copies next to one large). The cache model costs
nothing measurable at ROI level. Remaining error: ep (local memory: its eps differs by an order of magnitude
between classes A and C), spadd's bimodal host sort, murmurhash3's host packing, D2H into a host buffer the
code used before (as fast as a warm copy).

## Counter model: the workload registry

The work of a benchmark is not fitted: it is read from the code and written down per kernel as a
formula of the input's params (`workloads/<benchmark>.py`), and `workload_check.py` holds every formula
against the measured counters of every registered input. Three kinds of quantity:

| Kind | Quantities | Check |
|---|---|---|
| fixed by the code | launches, thread blocks, FLOPs per precision, sector bytes of the global loads / stores (Nsight Compute's L1 traffic), synchronizing calls, copies and their bytes | measured / formula = 1 |
| form fixed by the code, constant by the compiler | instructions, shared-memory wavefronts, and FLOPs where the compiler decides them (exp / log, mixed FP32 / FP64 expressions): per block or per unit of work | the constant is the same at every input |
| fixed by the cache | L2 bytes (and DRAM, from the range pass) | reported only |

All 39 modeled benchmarks have a registry module (2026-11-03; 32 of them written in parallel by five
delegated sessions from the same brief and reviewed here). Over all 117 registered inputs (counters of
every one; graph_coloring's two skipped by the sampling gate): 973 / 973 structure checks (launches,
blocks, synchronizing calls, copies and their bytes), 193 / 193 FLOP checks and 263 / 265 sector-byte
checks pass at ratio 1.000000 (spmv's gather as an upper bound: measured / bound 0.974-0.9999), and
190 / 217 per-unit compiler constants are equal across inputs (15 of the 27 failures are mg, whose thread
counts differ per level). Open byte mismatch: histogram's smem atomics on 1-byte pixels read 0.76 / 0.50 B
per pixel more than the formula at widths 1920 / 3840 and match at 7680. graph_coloring's rounds are
decided at run time by races between threads (`dynamic`): two runs of one input differ, so its
counters cannot be matched shape by shape. First checked set: lud, floyd_warshall, pathfinder, spmv,
spadd, srad_v1, pagerank. Every launch count, block count, FLOP count, sector byte count, copy byte count
and synchronization count matches with ratio 1.000000, except pathfinder's sector bytes (1.044 = the
one-launch-per-shape sampling of that collection: 13 x the first launch; to be collected again with
every launch profiled) and spmv's (0.9996 / 0.9999: the formula assumes no two lanes of a warp share an
x sector, which the random columns break a few times in ten thousand). Facts the checks established:

- An FP32 division costs 10 counted FLOPs with nvcc 13.2 on sm_100 (a reciprocal and its refinement),
  an FP64 division 15 FP64 + 2 FP32 FLOPs (burgers_equation: measured on one input, confirmed on the two
  others): compiler constants (`workloads.COMPILER`), not algorithm properties.
- Nsight Compute's per-launch-config filter names kernels without template arguments by default, so the
  instantiations of one template share one profiled launch; counters.py names them by their mangled name.
- nvcc loads constants with `HFMA2.MMA`, which Nsight Compute counts as FP16 fmas (spadd's integer kernel:
  32 per row). FP16 FLOPs of a kernel without FP16 source operations are not FLOPs.
- `HPCPERF_ROI_END()` does not synchronize; only `END_SYNC` does (floyd_warshall: 1 synchronize in its ROI,
  not 2). `BEGIN_SYNC` synchronizes before the window opens.
- nvcc reuses a value it loaded even after storing it through a pointer that may alias the source,
  because the store writes that same value (srad_v1 prepare: 3 accesses per pixel, not 4).
- Work that follows from a data file is known before the run from the file's header (pagerank: the
  edge count on its first line gives the FLOPs exactly; `problem.py` `data_stats`).

## Tools

| File | What it gives | Output |
|---|---|---|
| `trace_lib.py` | loads a raw run (meta, timers, `prof/trace.sqlite`), finds the measured window, interval arithmetic, `--latest` run selection | library |
| `features.py` | kernel types, launches / syncs / copies / bytes per step and per rank, kernel median and mean, busy fraction, top 6 kernels with grid, block, registers, shared memory | one JSON line per run |
| `breakdown.py` | the GPU timeline split into kernel / copy / launch_sync / mpi / cpu / profiler / unattributed, plus how much copy time hides under kernels | one JSON line per run |
| `idle_api.py` | which CUDA runtime and driver calls the host was in while the GPU sat idle | one JSON line per run |
| `counters.py` | Nsight Compute counters of a registered Level 1 input inside its ROI: a range pass (ROI totals in the real cache state, copies included), a real pass (per-kernel DRAM / L2 bytes in the real cache state, no flush) and a per-launch-shape kernel pass (FLOPs per precision, instructions per pipe, L1/L2/shared traffic, atomics, launch shape, occupancy), weighted with the launch counts of the input's nsys trace | `build/modeling/counters/level1/<b>/<input>/<utc>/counters.json` |
| `segments.py` | the window cut at host-blocking CUDA calls: per run the segments, launches, host time inside / outside CUDA calls, blocking time, device busy time and their critical path, the most frequent segment shapes | one JSON line per run |
| `static.py` | per kernel: registers, stack, static shared memory, spills (cuobjdump), SASS instruction count by class | one JSON line per executable |
| `problem.py` | the problem block: registry params (plus the NPB class headers), size and repeat params, predictability class, workload identity hash | one JSON object |
| `workloads/<benchmark>.py` | counter model: per kernel, the launches, thread blocks, floating-point operations and global sector bytes of a registered input as formulas of its params, read from the code with file:line citations | Python registry |
| `workload_check.py` | checks every registry formula against the counters of every registered input (exact quantities: ratio 1; per-unit compiled constants: equal across inputs; ROI copies, allocations, frees, syncs against the nsys trace; footprints against the flushed-cache DRAM reads; host work terms as a fit of the host time outside CUDA calls); nothing else is fitted | PASS / FAIL / INFO lines |
| `roi_model.py` | time model of the Level 1 ROI under the Level 1 rule: `time_model.py`'s kernels plus issue, syncs, copies, allocations, frees, memsets and HOST terms, with oracle variants (measured DRAM, measured host time) | one JSON line per input + summary |
| `cache_model.py` | DRAM reads of the ROI's kernels from the registry's footprints and the measured L2 curves, checked against the real pass (only the profiled launches) | one JSON line per input + summaries |
| `time_model.py` | time model (step F): kernel and ROI times from a record's counters and the platform peaks, level by level (F0 roofline ... F5 eps carried from the other inputs), with the error of each level | one JSON line per input + summary |
| `record.py` | one model record (SCHEMA.md) per input from the above, the timing run record and the platform peaks | JSON |
| `microbench/run.sh` | builds and runs `sync_cost.cu`, `loop_gap.cu`, `roi_vs_event.cu`, `peaks.cu` on the first visible GPU; on request also `first_call.cu` (fresh-process first and second call of cudaMalloc, H2D, launch, D2H, cudaFree; one process per run, `CUDA_MODULE_LOADING=EAGER first_call <bytes>`), `copy_alloc.cu` (cudaMalloc / cudaFree and synchronous H2D / D2H copies, pageable / pinned / untouched pageable, vs size) and `l2_cache.cu` (working-set sweep across the L2, how much of an upload the L2 keeps, copy-back after a write; argument `ncu` for a run under `ncu --replay-mode application --cache-control none`) | printed (`peaks`, `copy_alloc`, `l2_cache`: JSON) |
| `tests/run_all.sh` | CPU-only self-tests on synthetic traces and synthetic ncu / cuobjdump output | ok / FAIL lines |

```bash
python3 tools/modeling/breakdown.py --latest 3                  # newest profiled run of every Level 3 app/case
python3 tools/modeling/features.py  --latest 1 --app daxpy      # Level 1 / 2 work the same way
python3 tools/modeling/breakdown.py build/timing/level3/lammps/strong.s8/20261006T171356Z-1306895
bash    tools/modeling/microbench/run.sh
bash    tools/modeling/tests/run_all.sh
```

`--latest LEVEL` picks, per app and case, the newest run under `build/timing/level<L>/` whose
`run_meta.txt` says `status=ok` and that has a trace. A run that cannot be analysed prints
`{"dir": ..., "error": ...}` on its own line and the script exits 1.

## Inputs

A raw run of `tools/timing` with a profiled run: `build/timing/level<L>/<app>/<case>/<run id>/`
holding `run_meta.txt`, `clean.0/` and `prof/trace.sqlite`. The default profiled run traces CUDA
and NVTX only. The MPI / host split needs CPU sampling, switched on per measurement:

```bash
HPCPERF_NSYS_SAMPLE=process-tree tools/timing/measure_level3.sh lammps
```

`HPCPERF_NSYS_TRACE` overrides the nsys trace list (default `cuda,nvtx`), but `mpi` is not usable
on this site: nsys's MPI interposer makes the ranks of Open MPI 5.0.10 abort in `MPI_Comm_rank`
(2026-10-06). Sampling costs 6-7 % of the loop for Nyx and LAMMPS and 2 % or less elsewhere; it
shows up in the `profiler` slice. Whether a trace was sampled is read from the trace itself
(`COMPOSITE_EVENTS`), so the output says `"mode": "sampled"` or `"unsampled"`.

## Measured window

| `window_source` | When | Window |
|---|---|---|
| `roi_markers` | Level 1/2 | the `hpcperf:roi` NVTX ranges minus `hpcperf:exclude`, per process (the same region `tools/timing` reports) |
| `nvtx_range` | `run_meta.txt` names an application NVTX range (WarpX: `WarpX::Evolve()`) | that range, per process |
| `loop_anchor` | other Level 3 applications | [last end of the dominant loop kernel - the profiled run's application timer, that end], for every process |

`loop_anchor` is an approximation: the dominant loop kernel is the kernel with the most total time
among those launched at least 0.9 x steps x ranks times, and the window assumes the loop ends with
its last instance. Counts and sums cover the whole window; interval unions (busy fraction,
breakdown, idle API) cover its last 20 s (`--cap-s`). ExaCA's timer reports no step count; its
steps come from the last `Current time step N` line of its log.

## Breakdown rules

`kernel` is time a kernel executes, `copy` time a copy or memset executes while no kernel does
(both exact from CUPTI). The rest is GPU idle time, attributed by what the process's host
threads were doing:

- inside a CUDA runtime call (`cuda*`): `launch_sync`;
- inside a driver call (`cu*`) or in no CUDA call: shared out by the CPU samples that fall into
  that time -- a call chain with an MPI library (`libmpi`, `libopen-pal`, `mca_*`, UCX, PMIx,
  hwloc, libevent) is `mpi`, else a CUDA library (`libcuda`, `libcudart`, cuBLAS, cuSOLVER, cuFFT,
  `libomptarget`, NVRTC) is `launch_sync`, else nsys/CUPTI is `profiler`, else `cpu`; MPI wins
  over CUDA wins over nsys. No sample in that time: `unattributed`.

Driver calls matter because Open MPI's smcuda transport issues `cuMemcpyAsync` and
`cuStreamSynchronize` itself: counted as CUDA, LAMMPS and Nyx looked launch-bound, while the
samples show they are MPI-bound. Unsampled traces cannot make that split and report
`cuda_runtime_api`, `cuda_driver_api` (CUDA work or MPI, not separable) and `outside_cuda` (host
work or MPI, not separable) instead.

## Level 3 at 2 GPUs

dgx003, 2 x B200, one rank per GPU, the timing inputs of `tools/timing/cases/level3_cases.tsv`.
Runs: 2026-10-06 (sampled) for CP2K, DFT-FE, ExaCA, LAMMPS, SPARTA, WarpX and Nyx (run
`20261006T171156Z-1303910`); 2026-09-29 (unsampled) for SPECFEM3D, QMCPACK and nekRS. Shares are
% of loop time per GPU, from `breakdown.py`; kernel figures from `features.py`.

| App | Kernel | Copy | MPI | Launch/sync | Host CPU | Other | Kernel types | Launches/step/rank | Median kernel (us) | Copy under kernels |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| SPECFEM3D | 96.1 | 0.6 | -- | 2.5 * | 0.7 * | -- | 9 | 8 | 16.6 | 82 % |
| WarpX | 66.8 | 0.1 | 21.0 | 8.6 | 1.6 | 1.9 | 39 | 117 | 49.3 | 0 % |
| ExaCA | 61.6 | 3.5 | 10.1 | 20.1 | 3.1 | 1.6 | 11 | 6 | 2.2 | 0 % |
| Nyx | 35.1 | 8.5 | 39.3 | 8.4 | 2.3 | 6.5 | 104 | 62,228 | 5.4 | 0.3 % |
| SPARTA | 33.4 | 60.3 | 5.6 | 0.4 | 0.3 | 0.1 | 7 | 6 | 1,923 | 0 % |
| QMCPACK | 21.7 | 18.0 | -- | 55.6 * | 4.7 * | -- | 26 | 11,188 | 2.0 | 23 % |
| LAMMPS | 17.9 | 14.0 | 60.4 | 1.7 | 0.0 | 6.0 | 34 | 16 | 3.5 | 0 % |
| CP2K | 4.2 | 4.3 | 2.0 | 1.6 | 87.9 | 0.0 | 31 | 4,230 | 25.4 | 9 % |
| DFT-FE | 1.3 | 0.9 | 6.2 | 3.7 | 87.2 | 0.6 | 64 | 45,115 | 1.9 | 0 % |
| nekRS | 4.3 | 1.7 | -- | 0.9 * | 93.1 * | -- | 81 | 777 | 28.5 | 0 % |

\* unsampled trace: launch/sync = runtime + driver API time (QMCPACK: 27.0 runtime + 28.6 driver,
its OpenMP-offload runtime), host = time outside any CUDA call, which may include MPI. Other =
profiler + unattributed. nekRS's host time is its per-step diagnostics in this input (82 % of its
timed loop by its own timers).

## Platform constants (microbench, B200)

| Quantity | 2026-09-29 | 2026-11-03 | Benchmark |
|---|--:|--:|---|
| gap between back-to-back async launches | 1.16 us | 0.85 us | `loop_gap` |
| `cudaDeviceSynchronize` round trip per iteration | 9.02 us | 8.66 us | `loop_gap` |
| 4-byte D2H copy per iteration (a convergence check) | 20.88 us | 20.83 us | `loop_gap` |
| `cuCtxSynchronize` on an idle GPU (ROI begin) | 1.7 us | 1.69 us | `sync_cost` |
| host clock + END sync vs CUDA events, same region | ~9.3 us | ~9.3 us | `roi_vs_event` |

The launch gap moved by 27 % between two days on the same node and code, so it depends on the host
state and is calibrated with each campaign, not taken as a constant.

Attainable peaks (`microbench/peaks.cu`, 2026-11-03, fastest of 7 repetitions; two runs agree to 0.1 %
except DRAM write/copy, 1 %). Work is counted by construction; the SASS was checked for the intended
instructions (no folded chains, no merged atomics). Against Nsight Compute's own peak of the same
kernel: FMA pipe 97.7 % busy, FP64 pipe 91.3 %, DRAM read 93 %, L2 53 % (the B200's L2 is split over
two dies; uniform access crosses them).

| Quantity | B200 | Per SM per cycle (1965 MHz) |
|---|--:|--:|
| FP32 FMA | 72.5 TFLOP/s | 249 FLOP (125 FMA) |
| FP64 FMA | 33.9 TFLOP/s | 117 FLOP (58 FMA) |
| FP16 HFMA2 | 74.2 TFLOP/s | 255 FLOP (64 HFMA2) |
| INT32 multiply-add (shares the FMA pipe at half rate) | 18.6 Top/s | 64 |
| MUFU rsqrt | 4.63 Top/s | 16 |
| DRAM read / write / copy | 7.13 / 6.25 / 6.07 TB/s | |
| L2 read (plain loads that miss L1) | 19.1 TB/s | 66 B |
| L1 read (hits) / shared memory read | 36.9 / 37.0 TB/s | 127 B |
| load latency L1 / L2 / DRAM | 16.4 / 151 / 417 ns | 32 / 297 / 820 cycles |
| empty kernel, device time per launch, grid 1 / 148 / 1184 / 9472 blocks | 0.90 / 1.14 / 1.54 / 5.74 us | |
| host cost of one `cudaLaunchKernel` | 2.14 us | |
| global atomicAdd: one address / one per thread (int, float) | 0.047 / 1.08, 0.96 Top/s | |
| shared atomicAdd: one address / one per thread | 8.87 / 8.86 Top/s | |
| host<->device copy, pinned / pageable | 55.6 / 12-14 GB/s | |

The host issues a launch more slowly (2.14 us) than the device runs an empty one (0.90 us): a stream of
short kernels is bound by the host. A 2.6 s FFMA run held 1963 MHz (no throttling at ~450 W).
Microbenchmark pitfalls found on the way: `__ldca` / `__ldcg` compile to STRONG loads on sm_100 (another
path, slower), and one dependent sum per load stream caps a bandwidth test at a quarter of L1. `roi_vs_event` also shows the
case CUDA events miss: work on another non-blocking stream (a 5 ms kernel read as 4-6 us).

## Verification (2026-11-03)

- `tests/run_all.sh`: 7 checks on synthetic traces with hand-computed answers (window rules,
  sampled and unsampled splits, copy overlap, features, idle API, `--latest`). Each of six injected
  faults (MPI-wins rule, exclude ranges, anchor choice, copy under kernels, status filter, sync
  classification) makes at least one check fail.
- Level 3: `breakdown.py --latest 3` reproduces the five-way table of the 2026-10-06
  characterization report to within 0.1 percentage point (QMCPACK launch/sync 55.63, printed
  there as 55.7).
- Level 1/2: on daxpy and CloverLeaf the busy fraction and kernel count equal those of the
  `tools/timing` record of the same run (0.8838 and 500; 0.9220 and 369,965).
- Median kernel duration is now exact (hashed sample only above 1,000,000 kernels). The earlier
  scratch version used a 2 % random sample; on the same 2026-09-29 runs it gave SPARTA 5,600 us
  (exact 1,924), SPECFEM3D 14 (16.6) and ExaCA 2.6 (2.3).

## Limits and open items

- One input and 2 GPUs per Level 3 application, B200 only: shares move with scale (LAMMPS has no
  MPI at 1 GPU).
- `loop_anchor` windows are approximate; the MPI / host split is statistical (CPU samples).
- Not yet: MPI message counts (pml monitoring); inner iteration counts from logs; Level 2/3 counters
  (counters.py reads the Level 1 registry and needs the ROI markers' NVTX range); per-benchmark
  working-set formulas; sync-delimited segments for the critical-path term; fitting the model.
