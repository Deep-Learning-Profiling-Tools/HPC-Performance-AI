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

// black_scholes, the implementation: the whole task between the driver's ROI markers (cuda/main.cc) -- the device
// allocations, the upload of the options and of zeroed price arrays and the stream creation (upstream
// BsCudaBenchmark::Initialize), the launches of upstream's kernel 8 tiles of 256 options at a time, each issued only
// after cudaStreamQuery has found the previous one finished, and the copy-back of both price arrays (upstream
// BsCudaBenchmark::Run). Kernel, launch configuration (blocks of 64 threads), the chunking with its polling and the
// order of the device calls are upstream's. Gone: upstream's CPU/GPU activity logger (its GPUOn/GPUOff timers and
// the per-Run summary line on stderr) with the cudaDeviceSynchronize that only closed its GPU interval, and the
// CPU-assist branch, which ran only with active_cpu_ (always false: the driver set SetActiveCPU(false)).
#include "impl.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

__device__ float Phi(float X) {
  float y, absX, t;

  // the coefficients
  const float c1 = 0.319381530f;
  const float c2 = -0.356563782f;
  const float c3 = 1.781477937f;
  const float c4 = -1.821255978f;
  const float c5 = 1.330274429f;

  const float oneBySqrt2pi = 0.398942280f;

  absX = fabs(X);
  t = 1.0f / (1.0f + 0.2316419f * absX);

  y = 1.0f -
      oneBySqrt2pi * exp(-X * X / 2.0f) * t *
          (c1 + t * (c2 + t * (c3 + t * (c4 + t * c5))));

  return (X < 0) ? (1.0f - y) : y;
}

__global__ void bs_cuda(float *rand_array, float *d_call_price_,
                        float *d_put_price_) {
  uint tid = blockIdx.x * blockDim.x + threadIdx.x;

  // the variable representing the value in the array[i]
  float i_rand = rand_array[tid];

  // calculating the initial S,K,T, and R
  float s = 10.0 * i_rand + 100.0 * (1.0f - i_rand);
  float k = 10.0 * i_rand + 100.0 * (1.0f - i_rand);
  float t = 1.0 * i_rand + 10.0 * (1.0f - i_rand);
  float r = 0.01 * i_rand + 0.05 * (1.0f - i_rand);
  float sigma = 0.01 * i_rand + 0.10 * (1.0f - i_rand);

  // Calculating the sigmaSqrtT
  float sigma_sqrt_t_ = sigma * sqrt(t);

  // Calculating the derivatives
  float d1 = (log(s / k) + (r + sigma * sigma / 2.0f) * t) / sigma_sqrt_t_;
  float d2 = d1 - sigma_sqrt_t_;

  // Calculating exponent
  float k_exp_minus_rt_ = k * exp(-r * t);

  // Getting the output call and put prices
  d_call_price_[tid] = s * Phi(d1) - k_exp_minus_rt_ * Phi(d2);
  d_put_price_[tid] = k_exp_minus_rt_ * Phi(-d2) - s * Phi(-d1);
}

// upstream BsCudaBenchmark's device buffers and stream
static float *d_rand_array_ = nullptr;
static float *d_call_price_ = nullptr;
static float *d_put_price_ = nullptr;

static cudaStream_t stream_;

// upstream's GPU chunk: the driver called SetGpuChunk(0), i.e. Benchmark::GetNumComputeUnits() = 8 tiles per launch
static const uint32_t gpu_chunk_ = 8;

static bool IsGpuCompleted() {
  cudaError_t ret = cudaStreamQuery(stream_);
  if (ret == cudaSuccess) {
    return true;
  }
  // [HPC-Performance-AI fix] upstream took every non-success status for "still busy" and polled forever on a
  // sticky device error: only cudaErrorNotReady means busy, any other status fails the run
  if (ret != cudaErrorNotReady) {
    fprintf(stderr, "CUDA error while polling the stream: %s\n", cudaGetErrorString(ret));
    exit(1);
  }
  return false;
}

void impl_run(const Input &in, Output &out) {
  const uint32_t num_tiles_ = in.num_tiles;
  const uint32_t tile_size_ = in.tile_size;

  // upstream BsCudaBenchmark::Initialize (its device part)
  cudaMalloc(&d_rand_array_, num_tiles_ * tile_size_ * sizeof(float));
  cudaMalloc(&d_call_price_, num_tiles_ * tile_size_ * sizeof(float));
  cudaMalloc(&d_put_price_, num_tiles_ * tile_size_ * sizeof(float));

  cudaMemcpy(d_rand_array_, in.rand_array,
             num_tiles_ * tile_size_ * sizeof(float), cudaMemcpyHostToDevice);

  float *temp_call_price = reinterpret_cast<float *>(
      malloc(num_tiles_ * tile_size_ * sizeof(float)));
  float *temp_put_price = reinterpret_cast<float *>(
      malloc(num_tiles_ * tile_size_ * sizeof(float)));
  for (unsigned int i = 0; i < num_tiles_ * tile_size_; i++) {
    temp_call_price[i] = 0;
    temp_put_price[i] = 0;
  }
  cudaMemcpy(d_call_price_, temp_call_price,
             num_tiles_ * tile_size_ * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_put_price_, temp_put_price,
             num_tiles_ * tile_size_ * sizeof(float), cudaMemcpyHostToDevice);
  free(temp_call_price);
  free(temp_put_price);

  cudaStreamCreate(&stream_);

  // upstream BsCudaBenchmark::Run
  // The main while loop
  uint32_t done_tiles_ = 0;
  uint32_t last_tile_ = num_tiles_;

  // while the done tiles are less than num_tiles, continue
  while (done_tiles_ < last_tile_) {
    // First check to make sure that we are launching the first set
    if (IsGpuCompleted()) {
      // Set the size of the section based on the number of tiles
      // and the number of compute units
      uint32_t section_tiles = (gpu_chunk_ < last_tile_ - done_tiles_)
                                   ? gpu_chunk_
                                   : last_tile_ - done_tiles_;

      unsigned int offset = done_tiles_ * tile_size_;

      done_tiles_ += section_tiles;

      dim3 block_size(64);
      dim3 grid_size((section_tiles * tile_size_) / 64.00);

      bs_cuda<<<grid_size, block_size, 0, stream_>>>(d_rand_array_ + offset,
                                                     d_call_price_ + offset,
                                                     d_put_price_ + offset);
    }
  }

  // [HPC-Performance-AI] upstream's cudaDeviceSynchronize() + cpu_gpu_logger_->GPUOff() stood here; the copy below
  // waits for the last launch anyway (stream_ is a blocking stream, the copy runs on the legacy default stream)
  cudaMemcpy(out.call_price, d_call_price_,
             done_tiles_ * tile_size_ * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(out.put_price, d_put_price_, done_tiles_ * tile_size_ * sizeof(float),
             cudaMemcpyDeviceToHost);
}

// upstream BsCudaBenchmark::Cleanup (its device part)
void impl_release() {
  cudaStreamDestroy(stream_);
  cudaFree(d_rand_array_);
  cudaFree(d_call_price_);
  cudaFree(d_put_price_);
}
