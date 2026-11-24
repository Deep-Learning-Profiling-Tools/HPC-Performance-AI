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

#ifndef SRC_HIST_HIST_BENCHMARK_H_
#define SRC_HIST_HIST_BENCHMARK_H_

#include <cstdint>

// HPC-Performance-AI (driver / implementation split, 2026-11-24): the DRIVER's part of upstream's HistBenchmark --
// the input (Initialize: the pixels from the input seed), the CPU reference (Verify), the golden capture and the
// clean-up. The GPU part (upstream HistCudaBenchmark / HistHipBenchmark) is the implementation, <backend>/impl/; the
// upstream Benchmark / BenchmarkRunner framework with its timers and CPU/GPU activity logger is gone, and so is the
// data dump Summarize() (never called: the driver always ran in quiet mode).
class HistBenchmark {
 protected:
  uint32_t num_color_;
  uint32_t num_pixel_;

  uint32_t *pixels_;
  uint32_t *histogram_;

 public:
  HistBenchmark() {}
  void Initialize();  // the input in host memory and the poisoned result buffer (before the ROI)
  void Verify();
  void Cleanup();
  void CaptureGoldenOutputs();  // tools/golden

  // Setters
  void SetNumColor(uint32_t num_color) { num_color_ = num_color; }
  void SetNumPixel(uint32_t num_pixel) { num_pixel_ = num_pixel; }

  // HPC-Performance-AI: what the driver hands to the implementation (impl/impl.h Input / Output)
  const uint32_t *pixels() const { return pixels_; }
  uint32_t num_pixels() const { return num_pixel_; }
  uint32_t num_colors() const { return num_color_; }
  uint32_t *histogram() { return histogram_; }
};

#endif  // SRC_HIST_HIST_BENCHMARK_H_
