# Level 1: Standalone GPU Benchmarks

46 selected small GPU benchmarks extracted from five upstream suites (HeCBench,
RAJAPerf, NPB-GPU, Hetero-Mark, Rodinia) and repackaged so each one can be
configured, built, run, and validated independently of its original suite
framework. Extraction preserves upstream algorithms and workloads, but not
upstream's compile flags: every benchmark builds with the one uniform Level 1
flag set (below). The other deliberate exceptions (each documented in the benchmark's README and
commit) are bug fixes -- srad_v1's reduction index (class D), binary_search's query range at
2^27 elements, bezier_surface's kernel guard and input handling, hotspot_3d's final iterate (the output is
now the temperature after N steps, upstream returned step N-1), nearest_neighbor's k-nearest selection
(upstream lost records from k = 364 on) and input handling, backprop's host code -- and correctness
criteria that replace upstream checks shown to pass wrong results or reject legitimate ones (nbody,
pagerank, hotspot_3d's per-element gate, lud's residual evaluation, binary_search's verify() on by
default, nearest_neighbor's record identities, needleman_wunsch's alignment score).

Build and validate (per benchmark, after `source hpcperf_env.sh`):

```bash
cmake -S level1/<benchmark> -B build/<benchmark>/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/<benchmark>/cuda
ctest --test-dir build/<benchmark>/cuda --output-on-failure
```

**Build flags (since 2026-11-24): one uniform set for every benchmark**, defined once in
[hpcperf_level1_flags.cmake](hpcperf_level1_flags.cmake) and included by every benchmark's
CMakeLists.txt, which sets no flags of its own (`tools/timing/tests/run_all.sh` test 9b checks this).
A speed-up of a benchmark has to come from changing the application, never from its compile flags,
so the upstream suites' per-benchmark flags are not reproduced (HeCBench aobench and Rodinia lud
`-use_fast_math`, RAJAPerf `-restrict`, NPB `-use_fast_math -fopenmp`, Rodinia hotspot3D `-g -G`, Rodinia
Makefiles without `-O`). The set: Release `-O3 -DNDEBUG` for C, C++, CUDA and HIP; C++20; CUDA
`-use_fast_math` (device single precision only: flush-to-zero, approximate division, square root and
transcendentals; double precision and host code unaffected) and HIP `-ffast-math` for the device
compilation only (untested); host code IEEE (no `-ffast-math`, no `-march`); no OpenMP (ft's three
OpenMP-dispatched set-up steps run one after the other, as in upstream's HIP version); no `-restrict`
(a global no-alias assertion -- restrict belongs in the source); CUDA architecture `native` unless
given for the whole build; nvcc's host compiler pinned to the configure's C++ compiler (`-ccbin`).
Program configuration that an upstream Makefile passed as `-D` lives in the source (needleman_wunsch
`TRACEBACK`). The one per-benchmark definition left is NPB's opt-in `-DHPCPERF_NPB_PROFILING=ON`
diagnostic table (off by default, never in a measurement build). Fast math changes single-precision
results: the golden references frozen before 2026-11-24 come from builds without it, so the benchmarks
with single-precision output need their references re-validated under the uniform flags
(tools/golden/README.md).

Status legend:
- `Working` -- configure + build + run + correctness validation all verified on
  the B200 reference machine (CUDA 13.2, GCC 13.3.0, C++20).
- `HIP untested` -- upstream HIP source extracted and a HIP build configuration
  exists, but there is no AMD GPU / ROCm stack on the development machine, so
  it is not compile- or run-verified.
- `HIP pending` -- upstream has no HIP implementation; porting is deferred.
- `Borderline Level 1` -- standalone source exceeds the ~2000 LOC guideline;
  flagged for review, not removed.
- `Blocked` -- cannot be delivered as specified; see the benchmark README.

LOC measured with cloc over the benchmark's `cuda/` + `common/` (CUDA) and
`hip/` + `common/` (HIP) source directories (shared `common/` code counted in
both; data files, build files, and validation scripts excluded).

## Runtime measurement

`Working` in the catalog above is a correctness statement; it says nothing about
speed. Runtime is measured over each benchmark's **region of interest (ROI)** --
from the input in host memory to the checked result in host memory (device allocation,
uploads and the result copy-back inside; process start-up, the device context and
verification outside; no in-process warm-up -- the "Level 1 rule" of
`tools/timing/roi/README.md`, since 2026-11-09) -- which the sources mark with `tools/timing/roi/hpcperf_roi.h`
(every benchmark, CUDA and HIP; a no-op unless measuring, so ctest is unchanged):

```bash
tools/timing/measure_level1.sh --build-root build/gcc13 all   # 1 warm-up + 5 clean + 1 profiled run per case
python3 tools/timing/summarize.py                             # JSON per run + summary_level1.csv
```

**Correctness.** 38 benchmarks compare their captured outputs with a frozen B200 golden reference
(`reference/<input>.json`, raw bytes in the content-addressed golden store; `tools/golden/README.md`);
several also have correctness-only probe inputs (`purpose: correctness-probe`, never timed). The CPU
reference implementations stay in the sources and run only with `HPCPERF_CPU_REFERENCE=1`
(`hpcperf_golden.py make`, once per input) -- no plain run, ctest, registry check or measurement runs
them. The others: NPB `cg ep ft is mg` (official class values), ao_bench (frozen image hash), lud (the
residual max|A - L*U| of the captured factors, post-run), gaussian_elimination (property check). **A fresh clone has no golden store**: until the bundles are published, the
tolerance-rule golden checks (most ctests) FAIL with "golden blob ... missing" -- restore it with
`python3 tools/golden/golden_artifacts.py fetch --from <staging dir>` (tools/golden/DISTRIBUTION.md).
Measurement sets `HPCPERF_SKIP_VERIFY=1`, which now only switches off the remaining property checks
(binary_search's `verify()`); they lie outside the ROI either way. NPB `is` verifies
inside its timed kernels and is recorded as such. See [tools/timing/README.md](../tools/timing/README.md) and
[tools/timing/roi/README.md](../tools/timing/roi/README.md).

## Catalog

| Benchmark | Source suite | Brief summary | CUDA | HIP | CUDA LOC | HIP LOC | Status |
|-----------|--------------|---------------|------|-----|----------|---------|--------|
| adam | HeCBench | Updates model parameters using Adam optimization. | working | untested | 177 | 177 | Working |
| all_pairs_distance | HeCBench | Computes pairwise distances between point sets. | working | untested | 187 | 187 | Working |
| ao_bench | HeCBench | Renders ambient occlusion through ray sampling. | working | untested | 327 | 327 | Working |
| atomic_reduction | HeCBench | Reduces values using GPU atomic operations. | working | untested | 112 | 112 | Working |
| background_subtraction | HeCBench | Extracts foreground objects from a background model. | working | untested | 180 | 180 | Working |
| bezier_surface | HeCBench | Evaluates points on a Bézier surface. | working | untested | 223 | 223 | Working |
| bilateral_filter | HeCBench | Performs edge-preserving image smoothing. | working | untested | 173 | 173 | Working |
| binary_search | HeCBench | Searches sorted arrays in parallel. | working | untested | 254 | 254 | Working |
| bitonic_sort | HeCBench | Sorts values using a bitonic sorting network. | working | untested | 116 | 116 | Working |
| block_scan | HeCBench | Computes block-level parallel prefix sums. | working | untested | 162 | 160 | Working |
| burgers_equation | HeCBench | Advances a finite-difference Burgers equation solver. | working | untested | 231 | 231 | Working |
| burrows_wheeler_transform | HeCBench | Applies the Burrows-Wheeler data transformation. | working | untested | 149 | 149 | Working |
| channel_shuffle | HeCBench | Rearranges channels in tensor data. | working | untested | 208 | 208 | Working |
| histogram | HeCBench | Counts input values into histogram bins. | working | untested | 1152 | 1152 | Working |
| murmurhash3 | HeCBench | Computes MurmurHash3 hashes for independent keys. | working | untested | 186 | 186 | Working |
| nbody | HeCBench | Simulates pairwise interactions among particles. | working | untested | 362 | 362 | Working |
| daxpy | RAJAPerf | Performs the vector update y = αx + y. | working | untested | 175 | 175 | Working |
| del_dot_vec_2d | RAJAPerf | Computes a 2D divergence-like mesh operator. | working | untested | 309 | 309 | Working |
| energy | RAJAPerf | Updates energy quantities in a hydrodynamics kernel. | working | untested | 340 | 340 | Working |
| fdtd_2d | RAJAPerf | Advances 2D electromagnetic fields using FDTD. | working | untested | 234 | 234 | Working |
| floyd_warshall | RAJAPerf | Computes all-pairs shortest paths. | working | untested | 182 | 182 | Working |
| jacobi_2d | RAJAPerf | Performs iterative 2D Jacobi relaxation. | working | untested | 194 | 194 | Working |
| ltimes | RAJAPerf | Performs a transport tensor contraction. | working | untested | 199 | 199 | Working |
| mat_mat_shared | RAJAPerf | Performs tiled matrix multiplication using shared memory. | working | untested | 238 | 238 | Working |
| matvec_3d_stencil | RAJAPerf | Applies a 3D stencil matrix-vector operator. | working | untested | 319 | 319 | Working |
| pressure | RAJAPerf | Computes cell-wise fluid pressure values. | working | untested | 216 | 216 | Working |
| cg | NPB-GPU | Runs a sparse conjugate-gradient computation. | working | untested | 1741 | 2018 | Working |
| ep | NPB-GPU | Generates Gaussian random pairs independently. | working | untested | 740 | 1017 | Working |
| ft | NPB-GPU | Performs a three-dimensional fast Fourier transform. | working | untested | 1824 | 2084 | Working |
| is | NPB-GPU | Sorts and ranks integer keys. | working | untested | 1265 | 1542 | Working |
| mg | NPB-GPU | Performs multigrid smoothing and grid transfers. | working | untested | 2213 | 2504 | Working, Borderline Level 1 |
| aes | Hetero-Mark | Encrypts data blocks using AES-256. | working | untested | 881 | 739 | Working |
| black_scholes | Hetero-Mark | Prices European options using Black-Scholes. | working | untested | 687 | 687 | Working |
| color_histogram | Hetero-Mark | Builds a histogram of image color values. | working | untested | 541 | 492 | Working |
| fir | Hetero-Mark | Applies a finite impulse response filter. | working | untested | 594 | 522 | Working |
| pagerank | Hetero-Mark | Iteratively computes PageRank scores on a graph. | working | untested | 635 | 562 | Working |
| backprop | Rodinia | Trains a neural network using backpropagation. | working | pending | 694 | - | Working |
| bfs | Rodinia | Traverses graph levels using breadth-first search. | working | pending | 176 | - | Working |
| gaussian_elimination | Rodinia | Solves linear systems using Gaussian elimination. | working | pending | 302 | - | Working |
| hotspot | Rodinia | Simulates two-dimensional chip heat diffusion. | working | pending | 243 | - | Working |
| hotspot_3d | Rodinia | Simulates three-dimensional chip heat diffusion. | working | pending | 246 | - | Working |
| lud | Rodinia | Performs LU decomposition of a dense matrix. | working | pending | 466 | - | Working |
| nearest_neighbor | Rodinia | Finds nearest points based on spatial distance. | working | pending | 236 | - | Working |
| needleman_wunsch | Rodinia | Performs global sequence alignment with dynamic programming. | working | pending | 305 | - | Working |
| pathfinder | Rodinia | Finds minimum-cost paths through a grid. | working | pending | 172 | - | Working |
| srad_v1 | Rodinia | Applies speckle-reducing anisotropic diffusion. | working | pending | 628 | - | Working |

Summary: 46/46 Working (CUDA validated before the 2026-11-24 change to the uniform build flags;
re-validation under those flags pending): 16 HeCBench, 10 RAJAPerf, 5 NPB-GPU, 5 Hetero-Mark,
10 Rodinia. Selection changes: (2026-11-24) the four Kokkos Kernels entries (graph_coloring, spadd,
spgemm, spmv) were removed -- they were manual CUDA/HIP ports written for this repository, not
extractions of upstream code, and a provenance audit against Kokkos Kernels 23a699f found their
workloads, defaults and parts of their algorithms to be the port's own (their sources remain in the
git history); (2026-08-31) triangle_counting (Kokkos Kernels) was removed and replaced by murmurhash3
(HeCBench) because upstream Kokkos Kernels has no GPU triangle-counting implementation to extract
(its GPU functor is an empty stub). One Working benchmark (mg) is
flagged Borderline Level 1 (~2.2k LOC).
