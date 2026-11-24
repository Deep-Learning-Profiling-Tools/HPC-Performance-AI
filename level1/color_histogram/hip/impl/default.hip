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

// color_histogram, the implementation: the whole task between the driver's ROI markers (hip/main.cc) -- the two
// device allocations (upstream HistHipBenchmark::Initialize), the pixel upload, the zeroing of the device histogram,
// the one launch of upstream's kernel (128 blocks of 64 threads, a private 256-bin histogram per thread, merged with
// atomics) and the copy of the histogram back to the host (upstream HistHipBenchmark::Run). Kernel, launch
// configuration and the order of the device calls are upstream's; upstream's CPU/GPU activity logger (its
// GPUOn/GPUOff timers and the per-Run summary line on stderr) is gone.
#include "impl.h"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

__global__ void Histogram(uint32_t *pixels,
                          uint32_t *histogram, 
                          uint32_t num_colors,
                          uint32_t num_pixels) {
  int tid = hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x;
  int gsize = hipGridDim_x * hipBlockDim_x;

  if (tid >= num_pixels) {
    return;
  }

  uint32_t priv_hist[256];
  for (uint32_t i = 0; i < num_colors; i++) {
    priv_hist[i] = 0;
  }

  // Private histogram
  uint32_t index = tid;
  while (index < num_pixels) {
    uint32_t color = pixels[index];
    priv_hist[color]++;
    index += gsize;
  }

  __syncthreads();

  // Copy to global memory
  for (uint32_t i = 0; i < num_colors; i++) {
    if (priv_hist[i] > 0) {
      atomicAdd(histogram + i, priv_hist[i]);
    }
  }
}

// upstream HistHipBenchmark's device buffers
static uint32_t *d_pixels_;
static uint32_t *d_histogram_;

void impl_run(const Input &in, Output &out) {
  const uint32_t num_pixel_ = in.num_pixels;
  const uint32_t num_color_ = in.num_colors;

  // upstream HistHipBenchmark::Initialize (its device part)
  hipMalloc(&d_pixels_, num_pixel_ * sizeof(uint32_t));
  hipMalloc(&d_histogram_, num_color_ * sizeof(uint32_t));

  // upstream HistHipBenchmark::Run
  hipMemcpy(d_pixels_, in.pixels, num_pixel_ * sizeof(uint32_t),
            hipMemcpyHostToDevice);
  hipMemset(d_histogram_, 0, num_color_ * sizeof(uint32_t));

  hipLaunchKernelGGL(HIP_KERNEL_NAME(Histogram), dim3(8192 / 64), dim3(64), 0, 0,
                  d_pixels_, d_histogram_, num_color_, num_pixel_);

  hipMemcpy(out.histogram, d_histogram_, num_color_ * sizeof(uint32_t),
            hipMemcpyDeviceToHost);
}

// upstream HistHipBenchmark::Cleanup (its device part)
void impl_release() {
  hipFree(d_pixels_);
  hipFree(d_histogram_);
}
