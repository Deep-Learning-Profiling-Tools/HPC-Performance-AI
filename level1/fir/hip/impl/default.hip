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
 * CONTRIBU TORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS WITH THE SOFTWARE.
 */

// fir, the implementation: the whole task between the driver's ROI markers (hip/main.cc) -- upstream
// FirHipBenchmark::InitializeBuffers / InitializeData / Run, verbatim apart from the logger: the host history
// buffer, the four device allocations, the uploads of the history and the coefficients, then per signal block a
// synchronous upload of the block and of the history (the last 16 inputs of the previous block), one launch of
// upstream's kernel and a synchronous copy of the block's output back to the host. Kernel, launch configuration
// (blocks of 64 threads) and the order of the device calls are upstream's; upstream's CPU/GPU activity logger (its
// GPUOn/GPUOff timers and the per-Run summary line on stderr) is gone.
// The unreachable "hsa" memory-manager path of upstream's HIP port (RunMemManager with hip/memory_manager.h and
// hip/hsa_svm_memory_manager.h: mem_type_ was never set, mem_manager_ never constructed) is gone; the default path
// (upstream HipRun) is this Run().
#include "impl.h"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

__global__ void fir_hip(float *input, float *output,
                        float *coeff, float *history, uint32_t num_tap,
                        uint32_t num_data) {
  uint32_t tid = hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x;
  if (tid > num_data) return;

  float sum = 0;
  uint32_t i = 0;
  for (i = 0; i < num_tap; i++) {
    if (tid >= i) {
      sum = sum + coeff[i] * input[tid - i];
    } else {
      sum = sum + coeff[i] * history[num_tap - (i - tid)];
    }
  }
  output[tid] = sum;
}

// upstream FirBenchmark's sizes and buffers (the driver's input and result, set by impl_run)
static uint32_t num_tap_ = 0;
static uint32_t num_data_per_block_ = 0;
static uint32_t num_block_ = 0;
static const float *input_ = nullptr;
static const float *coeff_ = nullptr;
static float *output_ = nullptr;

// upstream FirHipBenchmark's members
static float *input_buffer_ = nullptr;
static float *output_buffer_ = nullptr;
static float *coeff_buffer_ = nullptr;
static float *history_buffer_ = nullptr;
static float *history_ = nullptr;

static void InitializeBuffers() {
  history_ = reinterpret_cast<float *>(malloc(num_tap_ * sizeof(float)));

  hipMalloc(&input_buffer_, sizeof(float) * num_data_per_block_);
  hipMalloc(&output_buffer_, sizeof(float) * num_data_per_block_);
  hipMalloc(&coeff_buffer_, sizeof(float) * num_tap_);
  hipMalloc(&history_buffer_, sizeof(float) * num_tap_);
}

static void InitializeData() {
  hipMemcpy(coeff_buffer_, coeff_, num_tap_ * sizeof(float),
            hipMemcpyHostToDevice);

  hipMemcpy(history_buffer_, history_, num_tap_ * sizeof(float),
            hipMemcpyHostToDevice);
}

static void Run() {
  unsigned int count = 0;

  for (unsigned i = 0; i < num_tap_; i++) {
    history_[i] = 0.0;
  }

  dim3 grid_size(num_data_per_block_ / 64);
  dim3 block_size(64);

  while (count < num_block_) {
    hipMemcpy(input_buffer_, input_ + (count * num_data_per_block_),
              (num_data_per_block_) * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(history_buffer_, history_, num_tap_ * sizeof(float),
              hipMemcpyHostToDevice);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(fir_hip), dim3(grid_size), dim3(block_size),
                    0, 0, input_buffer_, output_buffer_, coeff_buffer_,
                    history_buffer_, num_tap_, num_data_per_block_);
    hipMemcpy(output_ + count * num_data_per_block_, output_buffer_,
              num_data_per_block_ * sizeof(float), hipMemcpyDeviceToHost);

    for (uint32_t i = 0; i < num_tap_; i++) {
      history_[i] = input_[count * num_data_per_block_ + num_data_per_block_ -
                           num_tap_ + i];
    }

    count++;
  }
}

void impl_run(const Input &in, Output &out) {
  num_tap_ = in.num_tap;
  num_data_per_block_ = in.num_data_per_block;
  num_block_ = in.num_block;
  input_ = in.input;
  coeff_ = in.coeff;
  output_ = out.output;

  // upstream FirHipBenchmark::Initialize (after the input) and the one timed Run()
  InitializeBuffers();
  InitializeData();
  Run();
}

// upstream FirHipBenchmark::Cleanup (its own part)
void impl_release() {
  free(history_);
  hipFree(output_buffer_);
  hipFree(coeff_buffer_);
  hipFree(input_buffer_);
  hipFree(history_buffer_);
}
