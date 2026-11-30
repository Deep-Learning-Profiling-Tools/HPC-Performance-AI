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
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include "hpcperf_roi.h"
#include "pr_benchmark.h"
#include "hpcperf_measure.h"
#include "impl/impl.h"

static void usage(const char *prog) {
  fprintf(stderr, "Usage: %s -i <csr matrix file> [-m <max iterations>]\n"
                  "       %s --gen <nodes> [seed] [-m <max iterations>]   (CSR matrix generated in memory)\n", prog, prog);
  exit(1);
}

// [HPC-Performance-AI, Level 1 size tiers 2026-11-24] a decimal unsigned integer in [lo, hi], parsed completely; an
// invalid value is a message and exit 2 (never a silent clamp)
static uint32_t parse_u32(const char *what, const char *s, uint32_t lo, uint32_t hi) {
  char *end = nullptr;
  errno = 0;
  unsigned long long v = strtoull(s, &end, 10);
  if (!isdigit(static_cast<unsigned char>(s[0])) || *end != '\0' || errno == ERANGE || v < lo || v > hi) {
    fprintf(stderr, "error: %s must be an integer %u..%u, got '%s'\n", what, lo, hi, s);
    exit(2);
  }
  return static_cast<uint32_t>(v);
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
  // [HPC-Performance-AI, Level 1 size tiers 2026-11-24] --gen <nodes> [seed] in place of -i: the CSR matrix is
  // generated in host memory before the device context and the ROI (PrBenchmark::GenerateInput, data/gen_input.py's
  // generate()); the seed defaults to gen_input.py's 20260831 + nodes. nodes: a multiple of 64 (the size guard), at
  // most 178956928 (at most 24 links per node within the uint32 link count)
  uint32_t gen_nodes = 0, gen_seed = 0;
  bool gen_seed_given = false;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-i") && i + 1 < argc) { input_file = argv[++i]; continue; }
    if (!strcmp(argv[i], "-m") && i + 1 < argc) { max_iterations = strtoul(argv[++i], nullptr, 10); continue; }
    if (!strcmp(argv[i], "--gen")) {
      if (i + 1 >= argc) {
        fprintf(stderr, "error: --gen needs the number of nodes\n");
        exit(2);
      }
      gen_nodes = parse_u32("the --gen node count", argv[++i], 64, 178956928U);
      if (gen_nodes % 64 != 0) {
        fprintf(stderr, "error: the --gen node count must be a multiple of 64 (the kernel's thread block), got %u\n",
                gen_nodes);
        exit(2);
      }
      if (i + 1 < argc && argv[i + 1][0] != '-') {  // the optional seed (options start with '-')
        gen_seed = parse_u32("the --gen seed", argv[++i], 0, UINT32_MAX);
        gen_seed_given = true;
      }
      continue;
    }
    usage(argv[0]);
  }
  if (input_file && gen_nodes) {
    fprintf(stderr, "error: -i and --gen are exclusive (the matrix comes from a file or from the generator)\n");
    exit(2);
  }
  if (!input_file && !gen_nodes) usage(argv[0]);
  if (gen_nodes && !gen_seed_given) gen_seed = 20260831U + gen_nodes;
  PrBenchmark benchmark;
  benchmark.SetMaxIteration(max_iterations);
  if (gen_nodes) {
    benchmark.SetGenerator(gen_nodes, gen_seed);
    printf("generated graph: %u nodes, seed %u\n", gen_nodes, gen_seed);
  } else {
    benchmark.SetInputFileName(input_file);
  }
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
