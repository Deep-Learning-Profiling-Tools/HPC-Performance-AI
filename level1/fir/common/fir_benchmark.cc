/*
 * Hetero-mark
 *
 * Copyright (c) 2015 Northeastern University
 * All rights reserved.
 *
 * Developed by:
 *   Northeastern University Computer Architecture Research (NUCAR) Group
 *   Northeastern University
 *   http://www.ece.neu.edu/groups/nucar/
 *
 * Author: Yifan Sun (yifansun@coe.neu.edu)
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal with the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 *   Redistributions of source code must retain the above copyright notice,
 *   this list of conditions and the following disclaimers.
 *
 *   Redistributions in binary form must reproduce the above copyright
 *   notice, this list of conditions and the following disclaimers in the
 *   documentation and/or other materials provided with the distribution.
 *
 *   Neither the names of NUCAR, Northeastern University, nor the names of
 *   its contributors may be used to endorse or promote products derived
 *   from this Software without specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS WITH THE SOFTWARE.
 */

#include "fir_benchmark.h"
#include "hpcperf_golden.h"
#include "hpcperf_measure.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

void FirBenchmark::Initialize() {
  num_total_data_ = num_data_per_block_ * num_block_;

  input_ = new float[num_total_data_];
  output_ = new float[num_total_data_];
  coeff_ = new float[num_tap_];

  // HPC-Performance-AI: a fixed default seed (1) instead of upstream's
  // `unsigned int seed = time(NULL);`, so the registered inputs are reproducible;
  // HPCPERF_RANDOM_SEED=time restores the clock seed (common/hpcperf_measure.h)
  unsigned int seed = hpcperf_input_seed("fir");

  // Initialize input data
  for (unsigned int i = 0; i < num_total_data_; i++) {
    // input_[i] = i;
    input_[i] =
        static_cast<float>(rand_r(&seed)) / static_cast<float>(RAND_MAX);
  }

  // Initialize coefficient
  for (unsigned int i = 0; i < num_tap_; i++) {
    // coeff_[i] = i;
    coeff_[i] =
        static_cast<float>(rand_r(&seed)) / static_cast<float>(RAND_MAX);
  }

  // HPC-Performance-AI (driver / implementation split): the result buffer (allocated above, as upstream) poisoned
  // (all-ones bytes, NaN; tools/golden) so that an implementation that does not write it fails the golden check
  // instead of passing on stale memory
  memset(output_, 0xFF, num_total_data_ * sizeof(float));
}

// tools/golden: the filtered signal Verify() compares with the CPU FIR (the result of the
// implementation, captured by the driver after the ROI; a no-op unless HPCPERF_GOLDEN_DUMP is set)
void FirBenchmark::CaptureGoldenOutputs() {
  hpcperf_golden_output("output", output_, num_total_data_, "f32");
}

void FirBenchmark::Verify() {
  bool has_error = false;
  float *cpu_output = new float[num_total_data_];
  for (unsigned int i = 0; i < num_total_data_; i++) {
    float sum = 0;
    for (unsigned int j = 0; j < num_tap_; j++) {
      if (i < j) continue;
      sum += input_[i - j] * coeff_[j];
    }
    cpu_output[i] = sum;
    if (std::abs(cpu_output[i] - output_[i]) > 1e-5) {
      has_error = true;
      printf("At position %d, expected %f, but was %f.\n", i, cpu_output[i],
             output_[i]);
      exit(-1);
    }
  }
  // the CPU reference (golden make only)
  hpcperf_golden_output("output.cpu", cpu_output, num_total_data_, "f32");

  if (!has_error) {
    printf("Passed! %d data points filtered\n", num_total_data_);
  }

  delete[] cpu_output;
}

void FirBenchmark::Cleanup() {
  delete[] input_;
  delete[] output_;
  delete[] coeff_;
}
