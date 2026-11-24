// Minimal standalone driver for the Hetero-Mark FIR filter benchmark (HIP).
// Replaces the upstream command-line-option framework and BenchmarkRunner; the benchmark class,
// its CPU reference implementation, and Verify() are unchanged upstream code (plus the
// tools/golden capture calls; the CPU reference runs only with HPCPERF_CPU_REFERENCE=1; the
// input seed is fixed to 1 unless HPCPERF_RANDOM_SEED asks otherwise, common/hpcperf_measure.h).
//
// fir: the frozen DRIVER (2026-11-24). It generates the signal and the coefficients in host memory
// (common/fir_benchmark.cc, upstream's FirBenchmark::Initialize with the fixed input seed) together with the poisoned
// result buffer, creates the device context and times one call of the implementation (hip/impl/default.hip,
// interface hip/impl/impl.h) as the region of interest; then the device-error check, the device clean-up, the golden
// capture, upstream's Verify (HPCPERF_CPU_REFERENCE=1 only) and the host clean-up.
// Compiled as HIP (CMakeLists.txt). UNTESTED: no ROCm.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include "hpcperf_roi.h"
#include "fir_benchmark.h"
#include "hpcperf_measure.h"
#include "impl/impl.h"

static void usage(const char *prog) {
  fprintf(stderr, "Usage: %s [-x <num data per block>] [-y <num blocks>]\n", prog);
  exit(1);
}

// [HPC-Performance-AI fix] a failed run must never exit 0: the implementation's device calls need not be checked
// (upstream's are not); called right after the ROI, before the golden capture, a pending allocation, copy or launch
// error or a sticky device fault fails the run
static void CheckDeviceErrors() {
  hipError_t err = hipDeviceSynchronize();
  if (err == hipSuccess) err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "HIP error after the timed run: %s\n", hipGetErrorString(err));
    exit(1);
  }
}

int main(int argc, char **argv) {
  uint32_t num_data_per_block = 1024;  // upstream default
  uint32_t num_blocks = 1024;          // upstream default
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-x") && i + 1 < argc) { num_data_per_block = strtoul(argv[++i], nullptr, 10); continue; }
    if (!strcmp(argv[i], "-y") && i + 1 < argc) { num_blocks = strtoul(argv[++i], nullptr, 10); continue; }
    usage(argv[0]);
  }

  // [HPC-Performance-AI fix] size guard: the backends launch num_data_per_block / 64 blocks of 64 threads
  // (truncating) per data block, so a block size that is not a non-zero multiple of 64 leaves the last outputs of
  // every block uncomputed without any error; with a multiple of 64 no thread has tid >= num_data, so the kernel's
  // `if (tid > num_data) return;` bound (off by one, upstream) is never reached; a multiple of 64 is also >= the 16
  // taps the history copy reads back from each block. The total (x * y) is a 32-bit count and offset.
  if (num_data_per_block == 0 || num_data_per_block % 64 != 0 ||
      static_cast<uint64_t>(num_data_per_block) * num_blocks > UINT32_MAX) {
    fprintf(stderr, "error: -x %u -y %u; -x must be a non-zero multiple of 64 (the kernel's thread block) and "
                    "x * y at most %u\n", num_data_per_block, num_blocks, UINT32_MAX);
    exit(2);
  }

  FirBenchmark benchmark;
  benchmark.SetNumDataPerBlock(num_data_per_block);
  benchmark.SetNumBlock(num_blocks);
  // default: the CPU reference (Verify) is skipped; correctness = the captured outputs against the
  // frozen golden reference (tools/golden). HPCPERF_CPU_REFERENCE=1 runs it (offline only).
  const bool verify = !hpcperf_skip_verify();
  if (!verify) printf("SKIP_VERIFY\n");

  benchmark.Initialize();  // the signal and the coefficients in host memory (prints the seed), the poisoned output
  Input in = {benchmark.input(), benchmark.coeff(), benchmark.num_tap(), benchmark.num_data_per_block(),
              benchmark.num_block()};
  Output out = {benchmark.output()};

  hipFree(0);  // tools/timing: HIP context before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the filtered signal is in host memory
  CheckDeviceErrors();  // [HPC-Performance-AI fix] a device error exits 1
  impl_release();

  benchmark.CaptureGoldenOutputs();  // tools/golden: the filtered signal (a no-op unless HPCPERF_GOLDEN_DUMP is set)
  if (verify) benchmark.Verify();    // upstream's CPU FIR
  benchmark.Cleanup();
  return 0;
}
