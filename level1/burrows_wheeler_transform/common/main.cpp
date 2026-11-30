// burrows_wheeler_transform: the frozen DRIVER (HeCBench bwt, upstream's main.cpp; shared by CUDA and HIP, built by
// the host compiler). It generates the string in host memory (srand(123), characters of "ATCG", the ETX terminator
// appended), creates the device context (hpcperf_device_init, cuda/device.cu) and times one call of the implementation
// (cuda/impl/default.cu, interface cuda/impl/impl.h; hip/ for HIP) as the region of interest; then the device-error
// check, the golden capture of the transform, the optional host transform bwt_cpu and the prints. Upstream's device
// and host timers ("Device time", "Host time") are gone: the ROI is the measured time.
#include <string>
#include <vector>
#include <list>
#include <iostream>
#include <cstdlib>
#include "hpcperf_roi.h"  // tools/timing ROI markers
#include "bwt.hpp"
#include "hpcperf_golden.h"
#include "impl/impl.h"     // cuda/impl/impl.h (hip/impl/impl.h): the backend directory is on the include path
void hpcperf_device_init();  // tools/timing: cuda/device.cu or hip/device.cu (the device context before the ROI)
void hpcperf_device_check();  // [HPC-Performance-AI fix] cuda/device.cu or hip/device.cu: exit 1 on a pending device error

// HPC-Performance-AI correctness switch. The host-side CPU reference below runs ONLY on an
// explicit offline request (HPCPERF_CPU_REFERENCE=1; tools/golden/hpcperf_golden.py make uses it
// once to validate the frozen golden reference); by default it is skipped and correctness is
// judged by comparing the captured output (hpcperf_golden_output, HPCPERF_GOLDEN_DUMP) with the
// frozen B200 golden reference (tools/golden). No kernel, data initialization, tolerance or
// algorithm is touched.
static bool hpcperf_skip_verify() {
  return !hpcperf_cpu_reference_enabled();
}


std::string bwt_cpu(const std::string sequence) {
  const int n = sequence.size();
  const char* sequence_cstr = sequence.c_str();

  std::vector<int> table(n);

  for (int i = 0; i < n; i++){
    table[i] = i;
  }

  std::list<int> sorted_table(table.begin(), table.end());
  sorted_table.sort([sequence_cstr,n](const int& a, const int& b) -> bool {
    for(int i = 0; i < n; i++) {
      if(sequence_cstr[(a + i) % n] != sequence_cstr[(b + i) % n]) {
        return sequence_cstr[(a + i) % n] < sequence_cstr[(b + i) % n];
      }
    }
    return false;
  });

  std::string transformed_sequence;

  for(auto r = sorted_table.begin(); r != sorted_table.end(); ++r) {
    transformed_sequence += sequence_cstr[(n + *r - 1) % n];
  }
  return transformed_sequence;
}

int main(int argc, char const *argv[])
{
  const int N = (argc > 1) ? atoi(argv[1]) : 1E6;
  std::cout << "running a sample sequence of length " << N << std::endl;

  // initialize the alphabet used in bioinformatics
  std::string alphabet("ATCG");

  srand(123);
  char* sequence = (char*) malloc((N+1) * sizeof(char));

  for (int i = 0; i < N; i++) {
    sequence[i] = alphabet[rand() % alphabet.size()];
  }
  sequence[N] = ETX;

  // the transform's input: the characters before the ETX terminator. Upstream passed this C string to
  // bwt(const std::string), whose conversion stops at the ETX ('\0'): the transform covers the N generated characters,
  // the ETX is not part of it (now converted here, before the ROI)
  const std::string input(sequence);

  // tools/golden: the result buffer is poisoned (all-ones bytes, no character of the alphabet) before the ROI, so an
  // implementation that does not write it fails the check instead of passing on stale memory
  std::string gpu_seq(input.size(), (char)0xFF);
  Input in = {input.c_str(), (int)input.size()};
  Output out = {gpu_seq.data()};

  const bool skip_verify = hpcperf_skip_verify();

  // device run
  hpcperf_device_init();
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result (the transform) is in host memory
  hpcperf_device_check();  // [HPC-Performance-AI fix] a failed run must not exit 0
  impl_release();
  // tools/golden: the checked output (the n transformed characters), after the ROI
  hpcperf_golden_output("bwt", gpu_seq.data(), gpu_seq.size(), "u8");

  if (skip_verify) {
    // default: the host transform (bwt_cpu) is skipped; correctness = the captured output against
    // the frozen golden reference (tools/golden)
    std::cout << "SKIP_VERIFY\n";
  } else {
  // host reference (may take a while); HPCPERF_CPU_REFERENCE=1 only, after the ROI
  std::string cpu_seq = bwt_cpu(sequence);

  if(cpu_seq.compare(gpu_seq) == 0) {
    std::cout << "PASS\n";
  } else {
    std::cout << "FAIL\n";
  }
  }

  free(sequence);
  return 0;
}
