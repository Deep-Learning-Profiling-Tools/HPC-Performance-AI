# BFS

Breadth-first search over a Rodinia graph file.

## Source

Source suite: Rodinia (cuda/bfs, data/bfs)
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

## Build

```bash
source hpcperf_env.sh
cmake -S level1/bfs -B build/bfs/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/bfs/cuda
```

## Run

```bash
cd <run dir> && ./build/bfs/cuda/bfs_cuda level1/bfs/data/graph65536.txt     # writes result.txt to the current directory
```

## Validation

Correctness = every node's hop count (`h_cost` after the final copy-back, captured as `cost`, i32; the values written to result.txt) byte-identical to the frozen B200 golden reference `reference/<input_id>.json` (rule in `inputs.yaml` `golden:`). The added check `verify.py` (CPU BFS from the graph file, exact comparison with result.txt) validated that reference once and runs only on request (below). Test input: graph65536.txt (upstream file); the 64 MB canonical graph1MW_6.txt is not committed but works the same way.

```bash
ctest --test-dir build/bfs/cuda --output-on-failure   # golden run of the registry's default input
python3 tools/golden/hpcperf_golden.py run level1/bfs [<input_id>]   # the same for any registered input
```

**Correctness switch.** The binary has no built-in CPU check (nothing to skip, so it prints no `SKIP_VERIFY`); its CPU reference is `verify.py`, which a plain run, ctest, `tools/inputs` and `tools/timing` never run and nothing falls back to. `tools/golden/hpcperf_golden.py make` runs it once, offline (`HPCPERF_CPU_REFERENCE=1`, `HPCPERF_GOLDEN_DUMP`), to validate the golden reference. `HPCPERF_GOLDEN_DUMP=<dir>` makes the binary capture its output. See [tools/golden/README.md](../../tools/golden/README.md).

**Measurement markers.** The region of interest `tools/timing` measures (Level 1 rule: from the input in host memory to the checked result in host memory) is marked with `hpcperf_roi.h` in `cuda/bfs.cu`, one entry. Before `HPCPERF_ROI_BEGIN_SYNC`: reading the graph file into host arrays (nodes, edges, masks) and `cudaFree(0)` (device context). Inside: the device allocations and uploads, the host cost initialization and its upload, the frontier loop (per level: the stop flag uploaded, `Kernel`, `Kernel2`, the stop flag copied back) and the copy-back of the hop counts. No excludes. After `HPCPERF_ROI_END_SYNC`: a device-error check (a failed allocation, launch or copy exits 1), the golden capture of `cost`, result.txt, clean-up. Insertions only; a no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 185 (3 source files, cuda/ + common/; non-blank non-comment lines, recounted 2026-11-24 -- method in level1/README.md)
HIP: - (pending)
