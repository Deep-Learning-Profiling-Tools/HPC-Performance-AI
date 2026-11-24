// Minimal standalone driver for the Hetero-Mark PageRank benchmark (HIP).
// Replaces the upstream command-line-option framework and BenchmarkRunner; the benchmark class,
// its CPU reference implementation, and Verify() are unchanged upstream code (plus the
// tools/golden capture calls; the CPU reference runs only with HPCPERF_CPU_REFERENCE=1).
//
// pagerank: the frozen DRIVER (2026-11-24). It reads the CSR matrix file into host memory (common/pr_benchmark.cc,
// upstream's PrBenchmark::Initialize with the size guard) together with the poisoned result buffer, creates the
// device context and times one call of the implementation (hip/impl/default.hip, interface hip/impl/impl.h) as
// the region of interest; then the device-error check, the device clean-up, the golden capture, upstream's Verify
// (HPCPERF_CPU_REFERENCE=1 only) and the host clean-up.
// Compiled as HIP (CMakeLists.txt). UNTESTED: no ROCm.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include "hpcperf_roi.h"
#include "pr_benchmark.h"
#include "hpcperf_measure.h"
#include "impl/impl.h"

static void usage(const char *prog) {
  fprintf(stderr, "Usage: %s -i <csr matrix file> [-m <max iterations>]\n", prog);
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
  const char *input_file = nullptr;
  uint32_t max_iterations = 500;  // upstream default
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-i") && i + 1 < argc) { input_file = argv[++i]; continue; }
    if (!strcmp(argv[i], "-m") && i + 1 < argc) { max_iterations = strtoul(argv[++i], nullptr, 10); continue; }
    usage(argv[0]);
  }
  if (!input_file) usage(argv[0]);
  PrBenchmark benchmark;
  benchmark.SetMaxIteration(max_iterations);
  benchmark.SetInputFileName(input_file);
  // default: the CPU reference (Verify) is skipped; correctness = the captured outputs against the
  // frozen golden reference (tools/golden). HPCPERF_CPU_REFERENCE=1 runs it (offline only).
  const bool verify = !hpcperf_skip_verify();
  if (!verify) printf("SKIP_VERIFY\n");

  benchmark.Initialize();  // the CSR matrix in host memory (size guard: exit 2), the poisoned rank buffer
  Input in = {benchmark.row_offsets(), benchmark.column_numbers(), benchmark.values(), benchmark.num_nodes(),
              benchmark.num_connections(), benchmark.max_iteration()};
  Output out = {benchmark.page_rank()};

  hipFree(0);  // tools/timing: HIP context before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the rank vector is in host memory
  CheckDeviceErrors();  // [HPC-Performance-AI fix] a device error exits 1
  impl_release();

  benchmark.CaptureGoldenOutputs();  // tools/golden: the rank vector (a no-op unless HPCPERF_GOLDEN_DUMP is set)
  if (verify) benchmark.Verify();    // upstream's CPU PageRank
  benchmark.Cleanup();
  return 0;
}
