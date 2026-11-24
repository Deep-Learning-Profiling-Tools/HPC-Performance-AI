// Minimal standalone driver for the Hetero-Mark Black-Scholes option pricing benchmark (HIP).
// Replaces the upstream command-line-option framework and BenchmarkRunner; the benchmark class,
// its CPU reference implementation, and Verify() are unchanged upstream code (plus the
// tools/golden capture calls; the CPU reference runs only with HPCPERF_CPU_REFERENCE=1).
//
// black_scholes: the frozen DRIVER (2026-11-24). It generates the options in host memory (common/bs_benchmark.cc,
// upstream's BsBenchmark::Initialize: rand_r seeded with the option count, padded to whole tiles of 256) together
// with the poisoned result buffers, creates the device context and times one call of the implementation
// (hip/impl/default.cpp, interface hip/impl/impl.h) as the region of interest; then the device-error check, the
// device clean-up, the golden capture, upstream's Verify (HPCPERF_CPU_REFERENCE=1 only) and the host clean-up.
// Compiled as HIP (CMakeLists.txt). UNTESTED: no ROCm.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include "hpcperf_roi.h"
#include "bs_benchmark.h"
#include "hpcperf_measure.h"
#include "impl/impl.h"

static void usage(const char *prog) {
  fprintf(stderr, "Usage: %s [-x <num elements>]\n", prog);
  exit(1);
}

// [HPC-Performance-AI fix] a failed run must never exit 0: the implementation's device calls need not be checked
// (upstream's are not); called right after the ROI, before the golden capture, a pending allocation, copy or launch
// error or a sticky device fault fails the run
static void CheckDeviceErrors() {
  hipError_t err = hipDeviceSynchronize();
  if (err == hipSuccess) {
    err = hipGetLastError();
    if (err == hipErrorNotReady) err = hipSuccess;  // a "still running" status of the stream polling, not a failure
  }
  if (err != hipSuccess) {
    fprintf(stderr, "HIP error after the timed run: %s\n", hipGetErrorString(err));
    exit(1);
  }
}

int main(int argc, char **argv) {
  uint32_t num_elements = 1024;  // upstream default
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-x") && i + 1 < argc) { num_elements = strtoul(argv[++i], nullptr, 10); continue; }
    usage(argv[0]);
  }

  BsBenchmark benchmark;
  benchmark.SetNumElements(num_elements);
  // default: the CPU reference (Verify) is skipped; correctness = the captured outputs against the
  // frozen golden reference (tools/golden). HPCPERF_CPU_REFERENCE=1 runs it (offline only).
  const bool verify = !hpcperf_skip_verify();
  if (!verify) printf("SKIP_VERIFY\n");

  benchmark.Initialize();  // the options in host memory, the poisoned call / put buffers
  Input in = {benchmark.rand_array(), benchmark.num_tiles(), benchmark.tile_size()};
  Output out = {benchmark.call_price(), benchmark.put_price()};

  hipFree(0);  // tools/timing: HIP context before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the call and put prices are in host memory
  CheckDeviceErrors();  // [HPC-Performance-AI fix] a device error exits 1
  impl_release();

  benchmark.CaptureGoldenOutputs();  // tools/golden: the call / put prices (a no-op unless HPCPERF_GOLDEN_DUMP is set)
  if (verify) benchmark.Verify();    // upstream's CPU implementation BlackScholesCPU
  benchmark.Cleanup();
  return 0;
}
