/*
 * Copyright (c) 2016 University of Cordoba and University of Illinois
 * All rights reserved.
 *
 * Developed by:    IMPACT Research Group
 *                  University of Cordoba and University of Illinois
 *                  http://impact.crhc.illinois.edu/
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * with the Software without restriction, including without limitation the 
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 *      > Redistributions of source code must retain the above copyright notice,
 *        this list of conditions and the following disclaimers.
 *      > Redistributions in binary form must reproduce the above copyright
 *        notice, this list of conditions and the following disclaimers in the
 *        documentation and/or other materials provided with the distribution.
 *      > Neither the names of IMPACT Research Group, University of Cordoba, 
 *        University of Illinois nor the names of its contributors may be used 
 *        to endorse or promote products derived from this Software without 
 *        specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE 
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
 * THE SOFTWARE.
 *
 */

// bezier_surface, the implementation (HeCBench bezier-surface-hip): the whole task between the driver's ROI markers
// (hip/main.cu) -- device allocation, the upload of the control points, one BezierGPU launch over the out_size_i
// rows (one thread per row, blocks of 256 threads: upstream's default work-group size, formerly the -g option) and the
// copy of the surface back to the host. Kernel, BezierBlend and the order of the device calls are upstream's;
// upstream's chrono timer around the launch, the two hipDeviceSynchronize that only served it and its "kernel
// execution time" print are gone (the driver's ROI is the measured time).
#include "impl.h"
#include <math.h>
#include <hip/hip_runtime.h>

// BezierBlend (http://paulbourke.net/geometry/bezier/)
__host__ __device__
inline FLOAT BezierBlend(int k, FLOAT mu, int n) {
  int nn, kn, nkn;
  FLOAT   blend = 1;
  nn        = n;
  kn        = k;
  nkn       = n - k;
  while(nn >= 1) {
    blend *= nn;
    nn--;
    if(kn > 1) {
      blend /= (FLOAT)kn;
      kn--;
    }
    if(nkn > 1) {
      blend /= (FLOAT)nkn;
      nkn--;
    }
  }
  if(k > 0)
    blend *= pow(mu, (FLOAT)k);
  if(n - k > 0)
    blend *= pow(1 - mu, (FLOAT)(n - k));
  return (blend);
}

__global__
void BezierGPU(const XYZ *inp, XYZ *outp, const int NI, const int NJ, const int RESOLUTIONI, const int RESOLUTIONJ) {
  int i, j, ki, kj;
  FLOAT   mui, muj, bi, bj;

  i = blockDim.x * blockIdx.x + threadIdx.x;
  // [HPC-Performance-AI fix, class D] was `i > RESOLUTIONI`, which let thread i == RESOLUTIONI write row
  // RESOLUTIONI, one row past outp (compute-sanitizer memcheck at -n 300: invalid __global__ write after the
  // 1,080,000-byte allocation); upstream's own SYCL port has `i >= out_size_i`, its OpenMP port `i < out_size_i`
  if (i >= RESOLUTIONI) return;

  mui = i / (FLOAT)(RESOLUTIONI - 1);
  for(j = 0; j < RESOLUTIONJ; j++) {
    muj     = j / (FLOAT)(RESOLUTIONJ - 1);
    XYZ out = {0, 0, 0};
    //#pragma unroll
    for(ki = 0; ki <= NI; ki++) {
      bi = BezierBlend(ki, mui, NI);
      //#pragma unroll
      for(kj = 0; kj <= NJ; kj++) {
        bj = BezierBlend(kj, muj, NJ);
        out.x += (inp[ki * (NJ + 1) + kj].x * bi * bj);
        out.y += (inp[ki * (NJ + 1) + kj].y * bi * bj);
        out.z += (inp[ki * (NJ + 1) + kj].z * bi * bj);
      }
    }
    outp[i * RESOLUTIONJ + j] = out;
  }

}

static XYZ *d_in;
static XYZ *d_out;

void impl_run(const Input &in, Output &out) {
  const int work_group_size = 256;   // upstream's default -g, the one launch configuration
  const int in_size_i = in.in_size_i, in_size_j = in.in_size_j;
  const int out_size_i = in.out_size_i, out_size_j = in.out_size_j;

  int in_size   = (in_size_i + 1) * (in_size_j + 1) * sizeof(XYZ);
  int out_size  = out_size_i * out_size_j * sizeof(XYZ);

  hipMalloc((void**)&d_in, in_size);
  hipMalloc((void**)&d_out, out_size);

  hipMemcpy(d_in, in.in, in_size, hipMemcpyHostToDevice);

  dim3 block(work_group_size);
  dim3 grid((out_size_i + work_group_size - 1) / work_group_size);

  hipLaunchKernelGGL(BezierGPU, grid, block , 0, 0, d_in, d_out, in_size_i, in_size_j, out_size_i, out_size_j);

  hipMemcpy(out.surface, d_out, out_size, hipMemcpyDeviceToHost);
}

void impl_release() {
  hipFree(d_in);
  hipFree(d_out);
}
