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

#ifndef SRC_BS_BS_BENCHMARK_H_
#define SRC_BS_BS_BENCHMARK_H_

#include <cstdint>

// HPC-Performance-AI (driver / implementation split, 2026-11-24): the DRIVER's part of upstream's BsBenchmark --
// the input (Initialize: the random option array), the CPU reference (Verify, BlackScholesCPU), the golden capture
// and the clean-up. The GPU part (upstream BsCudaBenchmark / BsHipBenchmark, with the GPU chunk and the CPU-assist
// switch) is the implementation, <backend>/impl/; the upstream Benchmark / BenchmarkRunner framework with its timers
// and CPU/GPU activity logger is gone, and so is the data dump Summarize() (never called: the driver always ran in
// quiet mode).
class BsBenchmark {
 protected:
  // upstream Benchmark::work_group_size: the tile size the input is padded to
  uint32_t work_group_size = 256;

  // fixed constants, used in the calculations
  const float kSLowerLimit = 10.0;
  const float kSUpperLimit = 100.0;
  const float kKLowerLimit = 10.0;
  const float kKUpperLimit = 100.0;
  const float kTLowerLimit = 1.0;
  const float kTUpperLimit = 10.0;
  const float kRLowerLimit = 0.01;
  const float kRUpperLimit = 0.05;
  const float kSigmaLowerLimit = 0.01;
  const float kSigmaUpperLimit = 0.10;

  // Number of elements passed as input by user
  uint32_t num_elements_;

  // number of tiles of the final array, and size of tiles
  uint32_t num_tiles_;
  uint32_t tile_size_;

  // Shared buffer for the random array
  float* rand_array_;

  // The put price and call price
  float* put_price_;
  float* call_price_;

  //
  // member function
  //
  // Phi is the cumulative normal distribution function
  float Phi(float X);

  /**
   * The CPU code for running the BS on a tile
   */
  void BlackScholesCPU(float* rand_array, float* call_price, float* put_price,
                       uint32_t index, uint32_t extent);

 public:
  BsBenchmark() {}
  void Initialize();  // the input in host memory and the poisoned result buffers (before the ROI)
  void Verify();
  void Cleanup();
  void CaptureGoldenOutputs();  // tools/golden

  // Setters
  void SetNumElements(uint32_t num_elements) { num_elements_ = num_elements; }

  // Getter for the Work Group Size (upstream Benchmark)
  uint32_t GetWorkGroupSize() const { return work_group_size; }

  // HPC-Performance-AI: what the driver hands to the implementation (impl/impl.h Input / Output)
  const float *rand_array() const { return rand_array_; }
  uint32_t num_tiles() const { return num_tiles_; }
  uint32_t tile_size() const { return tile_size_; }
  float *call_price() { return call_price_; }
  float *put_price() { return put_price_; }
};

#endif  // SRC_BS_BS_BENCHMARK_H_
