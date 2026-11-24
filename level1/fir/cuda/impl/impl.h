// fir: the interface between the frozen driver (cuda/main.cc + common/fir_benchmark.cc) and the implementation
// (cuda/impl/default.cu); fir_cuda = the driver + impl/default.cu.
//
// The driver generates the signal and the filter coefficients (from the input seed) in host memory, creates the
// device context, and then times exactly one call impl_run(in, out) as the region of interest
// (tools/timing/roi/README.md, Level 1 rule); the golden capture, the optional CPU reference check (upstream Verify)
// and the clean-up come afterwards. The implementation does the whole task in between: the FIR filter of the whole
// signal, output[i] = sum over j <= min(i, num_tap - 1) of input[i - j] * coeff[j] (the signal starts from zero
// history; upstream processes it in num_block blocks of num_data_per_block samples, carrying the last num_tap inputs
// of a block over to the next) -- device allocation, the uploads, the filtering and the copy of the output into
// out.output.
#ifndef HPCPERF_FIR_IMPL_H
#define HPCPERF_FIR_IMPL_H

#include <cstdint>

struct Input {
  const float *input;           // num_block * num_data_per_block samples, host memory
  const float *coeff;           // num_tap filter coefficients, host memory
  uint32_t num_tap;             // 16 (upstream FirBenchmark::num_tap_)
  uint32_t num_data_per_block;  // -x, a non-zero multiple of 64 (the driver's size guard)
  uint32_t num_block;           // -y
};

struct Output {
  float *output;                // num_block * num_data_per_block filtered samples, host memory
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif  // HPCPERF_FIR_IMPL_H
