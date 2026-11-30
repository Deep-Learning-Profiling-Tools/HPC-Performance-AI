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

#ifndef SRC_FIR_FIR_BENCHMARK_H_
#define SRC_FIR_FIR_BENCHMARK_H_

#include <cstdint>

// HPC-Performance-AI (driver / implementation split, 2026-11-24): the DRIVER's part of upstream's FirBenchmark --
// the input (Initialize: the signal and the coefficients from the input seed), the CPU reference (Verify), the golden
// capture and the clean-up. The GPU part (upstream FirCudaBenchmark / FirHipBenchmark) is the implementation,
// <backend>/impl/; the upstream Benchmark / BenchmarkRunner framework with its timers and CPU/GPU activity logger is
// gone, and so is the data dump Summarize() (never called: the driver always ran in quiet mode).
class FirBenchmark {
 protected:
  uint32_t num_tap_ = 16;
  uint32_t num_data_per_block_ = 0;
  uint32_t num_block_ = 0;
  uint32_t num_total_data_ = 0;

  float *input_ = nullptr;
  float *output_ = nullptr;
  float *coeff_ = nullptr;

 public:
  FirBenchmark() {}
  virtual ~FirBenchmark() {}
  void Initialize();  // the input in host memory and the poisoned result buffer (before the ROI)
  void Verify();
  void Cleanup();
  void CaptureGoldenOutputs();  // tools/golden

  void SetNumBlock(uint32_t num_block) { num_block_ = num_block; }
  void SetNumDataPerBlock(uint32_t num_data_per_block) {
    num_data_per_block_ = num_data_per_block;
  }
  void SetNumTap(uint32_t num_tap) { num_tap_ = num_tap; }

  // HPC-Performance-AI: what the driver hands to the implementation (impl/impl.h Input / Output)
  const float *input() const { return input_; }
  const float *coeff() const { return coeff_; }
  uint32_t num_tap() const { return num_tap_; }
  uint32_t num_data_per_block() const { return num_data_per_block_; }
  uint32_t num_block() const { return num_block_; }
  float *output() { return output_; }
};

#endif  // SRC_FIR_FIR_BENCHMARK_H_
