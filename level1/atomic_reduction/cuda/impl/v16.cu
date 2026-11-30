/*
   Copyright (c) 2015-2016 Advanced Micro Devices, Inc. All rights reserved.

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
   THE SOFTWARE.
 */

// atomic_reduction, implementation v16: kernel atomic_reduction_v16 (HeCBench atomicReduction-cuda, formerly
// common/kernels.h) -- each thread sums 16 consecutive elements per grid-stride step and adds its partial sum to the
// result with one atomicAdd. The whole task between the driver's ROI markers (cuda/main.cu): device allocation, the
// upload, the N repetitions (each clears the sum and launches the kernel) and the copy of the sum back to the host.
// One launch configuration: upstream's first block size, 128 threads, with upstream's grid of blocks/16 blocks
// (blocks = min(ceil(arrayLength / 128), 2048)); upstream also ran block sizes 256, 512 and 1024. Upstream's chrono
// timer, its synchronizes, the throughput print and the untimed warm-up launches are gone (the driver's ROI is the
// measured time).
#include "impl.h"
#include <cuda_runtime.h>
#include <algorithm>

__global__ void atomic_reduction_v16(int *in, int* out, int arrayLength) {
  int sum=0;
  int idx = blockIdx.x*blockDim.x+threadIdx.x;
  for(int i= idx*16;i<arrayLength;i+=blockDim.x*gridDim.x*16) {
    sum+=in[i] + in[i+1] + in[i+2] + in[i+3] +in[i+4] +in[i+5] +in[i+6] +in[i+7]
      +in[i+8] +in[i+9] +in[i+10] +in[i+11] +in[i+12] +in[i+13] +in[i+14] +in[i+15] ;
  }
  atomicAdd(out,sum);
}

extern const char impl_version[] = "v16";

static int *in, *out;

void impl_run(const Input &inp, Output &outp)
{
  const int arrayLength = inp.arrayLength;
  const int block_size = 128;   // upstream's block_sizes[0]

  size_t size=sizeof(int)*arrayLength;

  cudaMalloc(&in,size);
  cudaMalloc(&out,sizeof(int));

  cudaMemcpy(in,inp.array,arrayLength*sizeof(int),cudaMemcpyHostToDevice);

  int blocks=std::min((arrayLength+block_size-1)/block_size,2048);
  for(int i=0;i<inp.N;i++) {
    cudaMemset(out,0,sizeof(int));
    atomic_reduction_v16<<< dim3(blocks/16), dim3(block_size) >>>(in,out,arrayLength);
  }
  cudaMemcpy(outp.sum,out,sizeof(int),cudaMemcpyDeviceToHost);
}

void impl_release()
{
  cudaFree(in);
  cudaFree(out);
}
