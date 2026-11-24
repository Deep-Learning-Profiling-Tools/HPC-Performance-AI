# AES

AES-256 ECB encryption of a hex-encoded plaintext file.

## Source

Source suite: Hetero-Mark (src/aes (benchmark + cuda + hip))
Upstream repository: https://github.com/NUCAR-DEV/Hetero-Mark
Upstream commit: aa685e02705f4be380cba215c6df10b42262a9cd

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
| `cuda/main.cc` | the **driver** (frozen; replaces upstream's command-line framework and `BenchmarkRunner`): the arguments (`-i <file>` or `--gen <MiB> [seed]`, `-k <file>`), `AesBenchmark::Initialize()` (the input), `cudaFree(0)`, the ROI around one `impl_run(in, out)`, the device-error check, `impl_release()`, the golden capture, `Verify()` (`HPCPERF_CPU_REFERENCE=1` only), `Cleanup()` |
| `common/aes_benchmark.{h,cc}` | the driver's part of upstream's `AesBenchmark`: reading the plaintext and key files (with the size guard) or generating the plaintext in memory (`GeneratePlaintext`, `--gen`), the poisoned result buffer, the CPU AES-256 reference `Verify()`, the golden capture, the host clean-up |
| `common/hpcperf_measure.h` | the correctness switch (CPU reference off by default) |
| `common/hpcperf_pyrandom.h` | CPython's `random.Random` (MT19937, `randrange`) for `--gen`: the generator of `data/gen_input.py` (2026-11-24) |
| `cuda/impl/impl.h` | the **interface**: `Input {plaintext, text_length, key}`, `Output {ciphertext}`, `impl_run`, `impl_release` |
| `cuda/impl/default.cu` | the **implementation** (the only one; executable `aes_cuda`): upstream's host key expansion (with its S-box and round-constant tables), the three device allocations, the uploads of plaintext, expanded key and S-box, the one kernel launch (blocks of 64 threads, one 16-byte AES block per thread), the copy-back of the ciphertext |
| `hip/main.cc`, `hip/impl/` | the same split of upstream's HIP port (`impl/default.hip`; untested: no ROCm) |

Gone with the split: upstream's `Benchmark` / `BenchmarkRunner` framework (`common/benchmark*`, `time_*`, `timer*`) with its per-phase timers (`HPCPERF_L1_PHASE_TIMING=1`), the CPU/GPU activity logger (`cpu_gpu_activity_logger.h`: its `CPUOn`/`GPUOn` timers inside the ROI and the per-`Run()` line `CPU: .., GPU: .., both: ..` on stderr, which the ROI excluded), and the data dump `Summarize()` (never called: the driver always ran in quiet mode). The ciphertext buffer is allocated and poisoned (all-ones bytes) before the ROI, so an implementation that writes nothing fails the golden check; upstream filled it with a copy of the plaintext inside the timed region, which the GPU result overwrote completely. `impl_release()` also frees the S-box buffer, which upstream leaked. The key expansion is the implementation's own copy of upstream's code (the driver keeps another one for `Verify()`). Kernel, launch configuration and the order of the device calls are upstream's; the kernel's SASS is identical to the pre-split build's (cuobjdump of both B200 builds, 2026-11-24), so the ciphertext is bit-identical by construction (not re-run: no GPU was used for the split).

## Build

```bash
source hpcperf_env.sh
cmake -S level1/aes -B build/aes/cuda -DBACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/aes/cuda
```

HIP (build configuration present, unverified without ROCm):

```bash
cmake -S level1/aes -B build/aes/hip -DBACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build/aes/hip
```

## Run

```bash
./build/aes/cuda/aes_cuda -i build/aes/cuda/data/input_1MB.hex -k build/aes/cuda/data/key.hex
./build/aes/cuda/aes_cuda --gen 64 20260895 -k build/aes/cuda/data/key.hex   # 64 MiB plaintext generated in memory
```

`--gen <MiB> [seed]` (2026-11-24, in place of `-i`) generates the plaintext in host memory before the device context
and the ROI with the content model of `data/gen_input.py` (each byte `random.Random(seed).randrange(256)`; seed default
20260831 + MiB, the generator's rule): the bytes are those of the hex file it writes for the same size and seed
(`--gen 4` = `input_4MB.hex`, `--gen 16` = `input_16MB.hex`; checked byte by byte on the CPU, 2026-11-24). 1..4096
MiB; an invalid value, or `-i` together with `--gen`, is exit 2. The file form is unchanged.

## Inputs (size tiers, 2026-11-24)

The registered performance inputs are three size tiers (`inputs.yaml`; rule: [tools/inputs/README.md](../../tools/inputs/README.md) "Size tiers"); footprint = plaintext + expanded key 240 B + S-box 256 B of device memory.

| id | tier | params | footprint MiB |
|---|---|---|--:|
| `plaintext-8mib` | s (default) | `--gen 8 20260839 -k key.hex` | 8.0 |
| `plaintext-64mib` | m | `--gen 64 20260895 -k key.hex` | 64.0 |
| `plaintext-192mib` | l | `--gen 192 20261023 -k key.hex` | 192.0 |

The former inputs `plaintext-1mib` / `-4mib` / `-16mib` (configure-time hex files) are no longer registered; the files are still generated.

## Validation

Correctness = the ciphertext of the timed run (captured by `AesBenchmark::CaptureGoldenOutputs`, called by the driver `cuda/main.cc` after the ROI) byte-identical to the frozen B200 golden reference `reference/<input_id>.json` (rule in `inputs.yaml` `golden:`). The upstream Verify (GPU ciphertext compared byte-wise against the CPU AES-256 reference, prints 'Passed.') validated that reference once and runs only on request (below). Inputs are generated deterministically because the upstream data server is offline: at configure time (data/gen_input.py, the hex files) or, for the size tiers, in memory by the driver (`--gen`, the same content model).

```bash
ctest --test-dir build/aes/cuda --output-on-failure   # golden run of the registry's default input
```

**Correctness switch.** By default the host-side CPU check is skipped and the benchmark prints `SKIP_VERIFY` (tools/timing relies on it); a plain run, ctest, `tools/inputs` and `tools/timing` never run the CPU reference and nothing falls back to it. `HPCPERF_CPU_REFERENCE=1` runs the original CPU check (offline only: `tools/golden/hpcperf_golden.py make` uses it once to validate the golden reference); `HPCPERF_SKIP_VERIFY=1` still forces it off. `HPCPERF_GOLDEN_DUMP=<dir>` makes the run capture its outputs. See [tools/golden/README.md](../../tools/golden/README.md) and [tools/timing/README.md](../../tools/timing/README.md).

**Fixes (HPC-Performance-AI, 2026-11-24; CUDA and HIP).** (1) Size guard: `AesBenchmark::Initialize()` refuses (exit 2, before the ROI) a plaintext that is empty, not a multiple of 1024 bytes or larger than 4 GiB -- the backends launch (bytes / 16) / 64 blocks of 64 threads (truncating), one 16-byte AES block per thread, with 32-bit byte offsets, so such a plaintext would be encrypted only in part without any error. (2) A failed run exits 1: the driver calls `CheckDeviceErrors()` right after the ROI (device synchronize + last error; upstream checks no allocation, copy or launch, and neither does the implementation). (3) HIP build: the driver `hip/main.cc`, which carries the ROI markers, is compiled as HIP like the implementation, so that `hpcperf_roi.h` selects ROCTX (untested).

**Measurement markers.** One ROI entry (Level 1 rule: from the input in host memory to the checked result in host memory), in `cuda/main.cc` (`hip/main.cc` the same). Before `HPCPERF_ROI_BEGIN_SYNC`: `AesBenchmark::Initialize()` reads the plaintext file (or, with `--gen`, generates the plaintext in memory) and the key file and applies the size guard, the result buffer is allocated and poisoned, then `cudaFree(0)` / `hipFree(0)` (device context). Inside exactly `impl_run(in, out)`: the host key expansion, the three device allocations, the uploads of plaintext, expanded key and S-box, the kernel, the ciphertext copy-back. Nothing is excluded and no timer runs. After `HPCPERF_ROI_END_SYNC`: the device-error check (exit 1), `impl_release()` (device frees), the golden capture, the CPU check (`HPCPERF_CPU_REFERENCE=1` only), the host clean-up. Not pure insertions: upstream's warm-up `Run()` (`warm_up_time_` = 1) is removed, and the split replaced upstream's `BenchmarkRunner` (before it the ROI opened inside `Initialize()`, closed after the `Run()` loop and excluded the activity line). A no-op unless measuring, so ctest is unaffected. Placement rule: [tools/timing/roi/README.md](../../tools/timing/roi/README.md).

## LOC

CUDA: 599 (6 source files, cuda/ + common/: driver `main.cc` 48, `common/aes_benchmark.cc` 194, `common/aes_benchmark.h` 100, `common/hpcperf_measure.h` 8, `impl/impl.h` 14, `impl/default.cu` 235; non-blank non-comment lines, recounted 2026-11-24 after the driver / implementation split -- method in level1/README.md; before it 922 in 21 files)
HIP: 602 (6 source files, hip/ + common/; same split, `impl/default.hip` 238; before it 923 in 21 files)
