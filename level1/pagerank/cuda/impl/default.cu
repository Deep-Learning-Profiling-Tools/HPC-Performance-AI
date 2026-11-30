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

// pagerank, the implementation: the whole task between the driver's ROI markers (cuda/main.cc) -- the five device
// allocations (upstream PrCudaBenchmark::Initialize after the input), the uploads of the CSR matrix and of the start
// vector 1/n (built on the host), the max_iteration ping-pong launches of upstream's kernel (one thread per node,
// blocks of 64) and the copy of the last rank vector back to the host (upstream PrCudaBenchmark::Run, verbatim
// apart from the logger). Kernel, launch configuration and the order of the device calls are upstream's; upstream's
// CPU/GPU activity logger (its GPUOn/GPUOff timers and the per-Run summary line on stderr) is gone.
#include "impl.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

// upstream PrBenchmark's sizes and arrays (the driver's input and result, set by impl_run)
static uint32_t max_iteration_ = 0;
static uint32_t num_connections_ = 0;
static uint32_t num_nodes_ = 0;
static const uint32_t *row_offsets_ = nullptr;
static const uint32_t *column_numbers_ = nullptr;
static const float *values_ = nullptr;
static float *page_rank_ = nullptr;

// upstream PrCudaBenchmark's members
static uint32_t *device_row_offsets;
static uint32_t *device_column_numbers;
static float *device_values;
static float *device_mtx_1;
static float *device_mtx_2;

static void InitializeDevice() {
  cudaMalloc(&device_row_offsets, (num_nodes_ + 1) * sizeof(uint32_t));
  cudaMalloc(&device_column_numbers, (num_connections_) * sizeof(uint32_t));
  cudaMalloc(&device_values, (num_connections_) * sizeof(float));
  cudaMalloc(&device_mtx_1, (num_nodes_) * sizeof(float));
  cudaMalloc(&device_mtx_2, (num_nodes_) * sizeof(float));
}

__global__ void pr_cuda(uint32_t *device_row_offsets,
                        uint32_t *device_column_numbers, float *device_values,
                        float *device_mtx_1, float *device_mtx_2) {
  uint tid = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t initialize = device_row_offsets[tid];
  uint32_t limit = device_row_offsets[tid + 1];
  float new_value = 0;
  for (uint32_t j = initialize; j < limit; j++) {
    uint32_t index = device_column_numbers[j];
    new_value += device_values[j] * device_mtx_1[index];
  }
  device_mtx_2[tid] = new_value;
}

static void Run() {
  uint32_t i;

  cudaMemcpy(device_row_offsets, row_offsets_,
             (num_nodes_ + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice);
  cudaMemcpy(device_column_numbers, column_numbers_,
             (num_connections_) * sizeof(uint32_t), cudaMemcpyHostToDevice);
  cudaMemcpy(device_values, values_, (num_connections_) * sizeof(float),
             cudaMemcpyHostToDevice);

  dim3 block_size(64);
  dim3 grid_size(num_nodes_ / 64);

  float *temp_mtx =
      reinterpret_cast<float *>(malloc(num_nodes_ * sizeof(float)));
  for (i = 0; i < num_nodes_; i++) {
    temp_mtx[i] = 1.0 / num_nodes_;
  }
  cudaMemcpy(device_mtx_1, temp_mtx, num_nodes_ * sizeof(float),
             cudaMemcpyHostToDevice);
  free(temp_mtx);

  for (i = 0; i < max_iteration_; i++) {
    if (i % 2 == 0) {
      pr_cuda<<<grid_size, block_size>>>(device_row_offsets,
                                         device_column_numbers, device_values,
                                         device_mtx_1, device_mtx_2);
    } else {
      pr_cuda<<<grid_size, block_size>>>(device_row_offsets,
                                         device_column_numbers, device_values,
                                         device_mtx_2, device_mtx_1);
    }
  }

  if (i % 2 != 0) {
    cudaMemcpy(page_rank_, device_mtx_2, num_nodes_ * sizeof(float),
               cudaMemcpyDeviceToHost);
  } else {
    cudaMemcpy(page_rank_, device_mtx_1, num_nodes_ * sizeof(float),
               cudaMemcpyDeviceToHost);
  }
}

void impl_run(const Input &in, Output &out) {
  max_iteration_ = in.max_iteration;
  num_connections_ = in.num_connections;
  num_nodes_ = in.num_nodes;
  row_offsets_ = in.row_offsets;
  column_numbers_ = in.column_numbers;
  values_ = in.values;
  page_rank_ = out.page_rank;

  InitializeDevice();
  Run();
}

// upstream PrCudaBenchmark::Cleanup (its own part)
void impl_release() {
  cudaFree(device_row_offsets);
  cudaFree(device_column_numbers);
  cudaFree(device_values);
  cudaFree(device_mtx_1);
  cudaFree(device_mtx_2);
}
