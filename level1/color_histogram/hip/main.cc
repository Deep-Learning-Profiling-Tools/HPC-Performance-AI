// Minimal standalone driver for the Hetero-Mark color histogram benchmark (HIP).
// Replaces the upstream command-line-option framework and BenchmarkRunner; the benchmark class,
// its CPU reference implementation, and Verify() are unchanged upstream code (plus the
// tools/golden capture calls; the CPU reference runs only with HPCPERF_CPU_REFERENCE=1; the
// input seed is fixed to 1 unless HPCPERF_RANDOM_SEED asks otherwise, common/hpcperf_measure.h).
//
// color_histogram: the frozen DRIVER (2026-11-24). It generates the pixels in host memory (common/hist_benchmark.cc,
// upstream's HistBenchmark::Initialize with the fixed input seed) together with the poisoned result buffer, creates
// the device context and times one call of the implementation (hip/impl/default.hip, interface
// hip/impl/impl.h) as the region of interest; then the device-error check, the device clean-up, the golden capture,
// upstream's Verify (HPCPERF_CPU_REFERENCE=1 only) and the host clean-up.
// Compiled as HIP (CMakeLists.txt). UNTESTED: no ROCm.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include "hpcperf_roi.h"
#include "hist_benchmark.h"
#include "hpcperf_measure.h"
#include "impl/impl.h"

static void usage(const char *prog) {
  fprintf(stderr, "Usage: %s [-n <num colors>] [-x <num pixels>]\n", prog);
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
  uint32_t num_colors = 256;   // upstream default
  uint32_t num_pixels = 65536; // upstream default
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-n") && i + 1 < argc) { num_colors = strtoul(argv[++i], nullptr, 10); continue; }
    if (!strcmp(argv[i], "-x") && i + 1 < argc) { num_pixels = strtoul(argv[++i], nullptr, 10); continue; }
    usage(argv[0]);
  }

  // [HPC-Performance-AI fix] size guard: the kernel keeps a private histogram of 256 bins (uint32_t priv_hist[256])
  // and indexes it with every color, and the pixel generator takes rand_r() % num_colors: more than 256 colors would
  // overrun that array, zero colors divide by zero -- refuse both
  if (num_colors == 0 || num_colors > 256) {
    fprintf(stderr, "error: -n %u colors; the kernel supports 1 to 256 colors\n", num_colors);
    exit(2);
  }

  HistBenchmark benchmark;
  benchmark.SetNumColor(num_colors);
  benchmark.SetNumPixel(num_pixels);
  // default: the CPU reference (Verify) is skipped; correctness = the captured outputs against the
  // frozen golden reference (tools/golden). HPCPERF_CPU_REFERENCE=1 runs it (offline only).
  const bool verify = !hpcperf_skip_verify();
  if (!verify) printf("SKIP_VERIFY\n");

  benchmark.Initialize();  // the pixels in host memory (prints the input seed), the poisoned histogram buffer
  Input in = {benchmark.pixels(), benchmark.num_pixels(), benchmark.num_colors()};
  Output out = {benchmark.histogram()};

  hipFree(0);  // tools/timing: HIP context before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the histogram is in host memory
  CheckDeviceErrors();  // [HPC-Performance-AI fix] a device error exits 1
  impl_release();

  benchmark.CaptureGoldenOutputs();  // tools/golden: the histogram (a no-op unless HPCPERF_GOLDEN_DUMP is set)
  if (verify) benchmark.Verify();    // upstream's CPU histogram
  benchmark.Cleanup();
  return 0;
}
