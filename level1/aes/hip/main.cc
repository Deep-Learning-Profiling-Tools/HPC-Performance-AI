// Minimal standalone driver for the Hetero-Mark AES-256 ECB encryption benchmark (HIP).
// Replaces the upstream command-line-option framework and BenchmarkRunner; the benchmark class,
// its CPU reference implementation, and Verify() are unchanged upstream code (plus the
// tools/golden capture calls; the CPU reference runs only with HPCPERF_CPU_REFERENCE=1).
//
// aes: the frozen DRIVER (2026-11-24). It reads the plaintext and the key into host memory (common/aes_benchmark.cc,
// upstream's AesBenchmark::Initialize with the size guard) together with the poisoned result buffer, creates the
// device context and times one call of the implementation (hip/impl/default.hip, interface hip/impl/impl.h) as the
// region of interest; then the device-error check, the device clean-up, the golden capture, upstream's Verify
// (HPCPERF_CPU_REFERENCE=1 only) and the host clean-up. Compiled as HIP (CMakeLists.txt). UNTESTED: no ROCm.
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include "hpcperf_roi.h"
#include "aes_benchmark.h"
#include "hpcperf_measure.h"
#include "impl/impl.h"

static void usage(const char *prog) {
  fprintf(stderr, "Usage: %s -i <plaintext hex file> -k <key hex file>\n"
                  "       %s --gen <MiB> [seed] -k <key hex file>   (plaintext generated in memory)\n", prog, prog);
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
  const char *key_file = nullptr;
  // [HPC-Performance-AI, Level 1 size tiers 2026-11-24] --gen <MiB> [seed] in place of -i: the plaintext is generated
  // in host memory before the device context and the ROI (AesBenchmark::GeneratePlaintext, data/gen_input.py's content
  // model); the seed defaults to gen_input.py's 20260831 + MiB. 1..4096 MiB (the size guard's 4 GiB)
  uint32_t gen_mib = 0, gen_seed = 0;
  bool gen_seed_given = false;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-i") && i + 1 < argc) { input_file = argv[++i]; continue; }
    if (!strcmp(argv[i], "-k") && i + 1 < argc) { key_file = argv[++i]; continue; }
    if (!strcmp(argv[i], "--gen")) {
      if (i + 1 >= argc) {
        fprintf(stderr, "error: --gen needs the plaintext size in MiB\n");
        exit(2);
      }
      gen_mib = parse_u32("the --gen size (MiB)", argv[++i], 1, 4096);
      if (i + 1 < argc && argv[i + 1][0] != '-') {  // the optional seed (options start with '-')
        gen_seed = parse_u32("the --gen seed", argv[++i], 0, UINT32_MAX);
        gen_seed_given = true;
      }
      continue;
    }
    usage(argv[0]);
  }
  if (input_file && gen_mib) {
    fprintf(stderr, "error: -i and --gen are exclusive (the plaintext comes from a file or from the generator)\n");
    exit(2);
  }
  if ((!input_file && !gen_mib) || !key_file) usage(argv[0]);
  if (gen_mib && !gen_seed_given) gen_seed = 20260831U + gen_mib;
  AesBenchmark benchmark;
  if (gen_mib) {
    benchmark.SetPlaintextGenerator(gen_mib, gen_seed);
    printf("generated plaintext: %u MiB, seed %u\n", gen_mib, gen_seed);
  } else {
    benchmark.SetInputFileName(input_file);
  }
  benchmark.SetKeyFileName(key_file);
  // default: the CPU reference (Verify) is skipped; correctness = the captured outputs against the
  // frozen golden reference (tools/golden). HPCPERF_CPU_REFERENCE=1 runs it (offline only).
  const bool verify = !hpcperf_skip_verify();
  if (!verify) printf("SKIP_VERIFY\n");

  benchmark.Initialize();  // the plaintext and the key in host memory (size guard: exit 2), the poisoned result buffer
  Input in = {benchmark.plaintext(), benchmark.text_length(), benchmark.key()};
  Output out = {benchmark.ciphertext()};

  hipFree(0);  // tools/timing: HIP context before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the ciphertext is in host memory
  CheckDeviceErrors();  // [HPC-Performance-AI fix] a device error exits 1
  impl_release();

  benchmark.CaptureGoldenOutputs();  // tools/golden: the ciphertext (a no-op unless HPCPERF_GOLDEN_DUMP is set)
  if (verify) benchmark.Verify();    // upstream's CPU AES-256 reference
  benchmark.Cleanup();
  return 0;
}
