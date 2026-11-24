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

#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <limits.h>   // INT_MAX: the -n guard in main()
#include <math.h>
#include <stdio.h>
#include <assert.h>
#include <unistd.h>
#include <chrono>
#include <iostream>
#include <cuda.h>

#include <cstdlib>

// HPC-Performance-AI correctness switch. The host-side CPU reference below runs ONLY on an
// explicit offline request (HPCPERF_CPU_REFERENCE=1; tools/golden/hpcperf_golden.py make uses it
// once to validate the frozen golden reference); by default it is skipped and correctness is
// judged by comparing the captured output (hpcperf_golden_output, HPCPERF_GOLDEN_DUMP) with the
// frozen B200 golden reference (tools/golden). No kernel, data initialization, tolerance or
// algorithm is touched.
static bool hpcperf_skip_verify() {
  return !hpcperf_cpu_reference_enabled();
}



#if DOUBLE_PRECISION
#define FLOAT double
#else
#define FLOAT float
#endif

typedef struct {
  FLOAT x;
  FLOAT y;
  FLOAT z;
} XYZ;

#define divceil(n, m) (((n)-1) / (m) + 1)

// Params ---------------------------------------------------------------------
struct Params {

  int         work_group_size;
  const char *file_name;
  int         in_size_i;
  int         in_size_j;
  int         out_size_i;
  int         out_size_j;

  Params(int argc, char **argv) {
    work_group_size = 256;
    file_name = "input/control.txt";
    in_size_i = in_size_j = 3;
    out_size_i = out_size_j = 300;
    int opt;
    while((opt = getopt(argc, argv, "hp:d:i:g:t:w:r:a:f:m:n:")) >= 0) {
      switch(opt) {
        case 'h':
          usage();
          exit(0);
          break;
        case 'g': work_group_size = atoi(optarg); break;
        case 'f': file_name = optarg; break;
        case 'm': in_size_i = in_size_j = atoi(optarg); break;
        case 'n': out_size_i = out_size_j = atoi(optarg); break;
        default:
            fprintf(stderr, "\nUnrecognized option!\n");
            usage();
            exit(1);   // [HPC-Performance-AI] upstream exited 0 on an unrecognized option
      }
    }
    // [HPC-Performance-AI] input checks: upstream divided by a zero work-group size (-g 0: SIGFPE) and accepted
    // non-positive sizes; the output resolution -n is checked in main()
    if(work_group_size < 1 || in_size_i < 1) {
      fprintf(stderr, "error: -g (work-group size) and -m (input size) must be >= 1 (got -g %d -m %d)\n",
              work_group_size, in_size_i);
      exit(1);
    }
  }

  void usage() {
    fprintf(stderr,
        "\nUsage:  ./main [options]"
        "\n"
        "\nGeneral options:"
        "\n    -h        help"
        "\n    -g <G>    # device work-group size (default=256)"
        "\n"
        "\n"
        "\nBenchmark-specific options:"
        "\n    -f <F>    name of input file with control points (default=input/control.txt)"
        "\n    -m <N>    input size in both dimensions (default=3)"
        "\n    -n <R>    output resolution in both dimensions (default=300)"
        "\n");
  }
};

// Input Data -----------------------------------------------------------------
void read_input(XYZ *in, const Params &p) {

  // Open input file
  FILE *f = NULL;
  f       = fopen(p.file_name, "r");
  if(f == NULL) {
    puts("Error opening file");
    exit(-1);
  } else {
    printf("Read data from file %s\n", p.file_name);
  } 


  // Store points from input file to array
  // [HPC-Performance-AI] bounded: upstream read any number of points into the stack array v[10000] (an overflow
  // beyond 10000) and used v[0..15] (k cycles mod 16) even when the file held fewer than 16 points
  // (uninitialized values); both are refused now. A valid file reads exactly as before.
  int k = 0, ic = 0;
  XYZ v[10000];
#if DOUBLE_PRECISION
  while(ic < 10000 && fscanf(f, "%lf,%lf,%lf", &v[ic].x, &v[ic].y, &v[ic].z) == 3)
#else
    while(ic < 10000 && fscanf(f, "%f,%f,%f", &v[ic].x, &v[ic].y, &v[ic].z) == 3)
#endif
    {
      ic++;
    }
  if(ic == 10000) {
    XYZ extra;
#if DOUBLE_PRECISION
    if(fscanf(f, "%lf,%lf,%lf", &extra.x, &extra.y, &extra.z) == 3) {
#else
    if(fscanf(f, "%f,%f,%f", &extra.x, &extra.y, &extra.z) == 3) {
#endif
      fprintf(stderr, "error: %s holds more than 10000 control points\n", p.file_name);
      exit(1);
    }
  }
  fclose(f);
  if(ic < 16) {
    fprintf(stderr, "error: %s holds %d control points; at least 16 are needed (the surface uses v[0..15])\n",
            p.file_name, ic);
    exit(1);
  }
  for(int i = 0; i <= p.in_size_i; i++) {
    for(int j = 0; j <= p.in_size_j; j++) {
      in[i * (p.in_size_j + 1) + j].x = v[k].x;
      in[i * (p.in_size_j + 1) + j].y = v[k].y;
      in[i * (p.in_size_j + 1) + j].z = v[k].z;
      //k++;
      k = (k + 1) % 16;
    }
  }
}

inline int compare_output(XYZ *outp, XYZ *outpCPU, int NI, int NJ, int RESOLUTIONI, int RESOLUTIONJ) {
  double sum_delta2, sum_ref2, L1norm2;
  sum_delta2 = 0;
  sum_ref2   = 0;
  L1norm2    = 0;
  for(int i = 0; i < RESOLUTIONI; i++) {
    for(int j = 0; j < RESOLUTIONJ; j++) {
      sum_delta2 += fabs(outp[i * RESOLUTIONJ + j].x - outpCPU[i * RESOLUTIONJ + j].x);
      sum_ref2 += fabs(outpCPU[i * RESOLUTIONJ + j].x);
      sum_delta2 += fabs(outp[i * RESOLUTIONJ + j].y - outpCPU[i * RESOLUTIONJ + j].y);
      sum_ref2 += fabs(outpCPU[i * RESOLUTIONJ + j].y);
      sum_delta2 += fabs(outp[i * RESOLUTIONJ + j].z - outpCPU[i * RESOLUTIONJ + j].z);
      sum_ref2 += fabs(outpCPU[i * RESOLUTIONJ + j].z);
    }
  }
  L1norm2 = (double)(sum_delta2 / sum_ref2);
  if(L1norm2 >= 1e-6){
    printf("Test failed\n");
    return 1;
  }
  return 0;
}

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

// Sequential implementation for comparison purposes
void BezierCPU(const XYZ *inp, XYZ *outp, const int NI, const int NJ, const int RESOLUTIONI, const int RESOLUTIONJ) {
  int i, j, ki, kj;
  FLOAT   mui, muj, bi, bj;
  for(i = 0; i < RESOLUTIONI; i++) {
    mui = i / (FLOAT)(RESOLUTIONI - 1);
    for(j = 0; j < RESOLUTIONJ; j++) {
      muj     = j / (FLOAT)(RESOLUTIONJ - 1);
      XYZ out = {0, 0, 0};
      for(ki = 0; ki <= NI; ki++) {
        bi = BezierBlend(ki, mui, NI);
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

void run(XYZ *in, int in_size_i, int in_size_j, int out_size_i, int out_size_j, const Params &p) {

  XYZ *cpu_out = (XYZ *)malloc(out_size_i * out_size_j * sizeof(XYZ));
  XYZ *gpu_out = (XYZ *)malloc(out_size_i * out_size_j * sizeof(XYZ));

  // CPU run -- reference for the verification below; runs only with HPCPERF_CPU_REFERENCE=1 (golden make)
  if (!hpcperf_skip_verify()) {
  auto start = std::chrono::steady_clock::now();
  BezierCPU(in, cpu_out, in_size_i, in_size_j, out_size_i, out_size_j);
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
  std::cout << "host execution time: " << time << " ms" << std::endl;
  }

  cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): from the control points in host memory: allocation, upload, the kernel, the surface copied back
  // Device run

  XYZ *d_in;
  XYZ *d_out;
  int in_size   = (in_size_i + 1) * (in_size_j + 1) * sizeof(XYZ);
  int out_size  = out_size_i * out_size_j * sizeof(XYZ);

  cudaMalloc((void**)&d_in, in_size);
  cudaMalloc((void**)&d_out, out_size);

  cudaMemcpy(d_in, in, in_size, cudaMemcpyHostToDevice);

  dim3 block(p.work_group_size);
  dim3 grid((out_size_i + p.work_group_size - 1) / p.work_group_size);

  cudaDeviceSynchronize();
  auto kstart = std::chrono::steady_clock::now();

  BezierGPU <<< grid, block >>> (d_in, d_out, in_size_i, in_size_j, out_size_i, out_size_j);

  cudaDeviceSynchronize();
  auto kend = std::chrono::steady_clock::now();
  auto ktime = std::chrono::duration_cast<std::chrono::milliseconds>(kend - kstart).count();
  std::cout << "kernel execution time: " << ktime << " ms" << std::endl;

  cudaMemcpy(gpu_out, d_out, out_size, cudaMemcpyDeviceToHost);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result (the surface) is in host memory
  // [HPC-Performance-AI fix] a failed run must not exit 0: the device calls inside the ROI are unchecked (as upstream),
  // so an allocation, launch or copy error is still pending here
  { cudaError_t hpcperf_err = cudaDeviceSynchronize();
    if (hpcperf_err == cudaSuccess) hpcperf_err = cudaGetLastError();
    if (hpcperf_err != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(hpcperf_err)); exit(1); } }
  // tools/golden: the checked output, the XYZ surface as a flat array of 3 * out_size_i * out_size_j FLOATs
  hpcperf_golden_output("surface", gpu_out, sizeof(XYZ) / sizeof(FLOAT) * (size_t)out_size_i * out_size_j,
                        sizeof(FLOAT) == 8 ? "f64" : "f32");

  if (hpcperf_skip_verify()) {
    // default: the CPU reference (BezierCPU) was skipped; correctness = the captured surface
    // against the frozen golden reference (tools/golden)
    printf("SKIP_VERIFY\n");
  } else {
    hpcperf_golden_output("surface.cpu", cpu_out, sizeof(XYZ) / sizeof(FLOAT) * (size_t)out_size_i * out_size_j,
                          sizeof(FLOAT) == 8 ? "f64" : "f32");   // the CPU reference (golden make only)
    // Verify
    int status = compare_output(gpu_out, cpu_out, in_size_i, in_size_j, out_size_i, out_size_j);
    printf("%s\n", (status == 0) ? "PASS" : "FAIL");
  }


  free(cpu_out);
  free(gpu_out);
  cudaFree(d_in);
  cudaFree(d_out);
}

int main(int argc, char **argv) {

  const Params p(argc, argv);
  // [HPC-Performance-AI guard] run() sizes the buffers with int arithmetic (int out_size = out_size_i * out_size_j *
  // sizeof(XYZ), passed to the device allocation and copies; the point index i * RESOLUTIONJ + j is int as well) and
  // evaluates mu = i / (RESOLUTION - 1): refuse an output resolution for which that wraps (n * n * sizeof(XYZ) >
  // INT_MAX: n >= 13378 in float) or divides by zero (n < 2) instead of computing on a wrapped size. Every accepted
  // n (the registered inputs: 300, 8192) runs unchanged.
  const int hpcperf_n_max = (int)floor(sqrt((double)INT_MAX / sizeof(XYZ)));
  if (p.out_size_i < 2 || p.out_size_i > hpcperf_n_max || p.out_size_j < 2 || p.out_size_j > hpcperf_n_max) {
    fprintf(stderr, "error: unsupported output resolution -n %d: this port needs 2 <= n <= %d (n * n * %d bytes must "
                    "fit its int buffer size)\n", p.out_size_i, hpcperf_n_max, (int)sizeof(XYZ));
    return 1;
  }
  int in_size   = (p.in_size_i + 1) * (p.in_size_j + 1) * sizeof(XYZ);
  //int out_size  = p.out_size_i * p.out_size_j * sizeof(XYZ);

  // load data into h_in
  XYZ* h_in = (XYZ *)malloc(in_size);
  read_input(h_in, p);

  // run the app on the cpu and gpu
  run(h_in, p.in_size_i, p.in_size_j, p.out_size_i, p.out_size_j, p);

  free(h_in);
  return 0;
}
