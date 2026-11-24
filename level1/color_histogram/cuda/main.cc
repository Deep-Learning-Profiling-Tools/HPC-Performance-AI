// Minimal standalone driver for the Hetero-Mark color histogram benchmark (CUDA).
// Replaces the upstream command-line-option framework; the benchmark class,
// its CPU reference implementation, and Verify() are unchanged upstream code (plus the
// tools/golden capture calls; the CPU reference runs only with HPCPERF_CPU_REFERENCE=1; the
// input seed is fixed to 1 unless HPCPERF_RANDOM_SEED asks otherwise, common/hpcperf_measure.h).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "hist_cuda_benchmark.h"
#include "benchmark_runner.h"
#include "hpcperf_measure.h"
#include "time_measurement_impl.h"

static void usage(const char *prog) {
  fprintf(stderr, "Usage: %s [-n <num colors>] [-x <num pixels>]\n", prog);
  exit(1);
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

  HistCudaBenchmark benchmark;
  TimeMeasurementImpl timer;
  BenchmarkRunner runner(&benchmark, &timer);
  benchmark.SetNumColor(num_colors);
  benchmark.SetNumPixel(num_pixels);
  benchmark.SetQuietMode(true);
  runner.SetQuietMode(true);
  runner.SetVerificationMode(!hpcperf_skip_verify());  // CPU reference only with HPCPERF_CPU_REFERENCE=1
  if (hpcperf_skip_verify()) printf("SKIP_VERIFY\n");
  // HPCPERF_L1_PHASE_TIMING=1 prints the six-phase summary the upstream
  // BenchmarkRunner already computes (to stderr). Off by default.
  runner.SetTimingMode(getenv("HPCPERF_L1_PHASE_TIMING") != nullptr);
  runner.Run();
  return 0;
}
