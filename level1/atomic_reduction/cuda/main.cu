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

// atomic_reduction: the frozen DRIVER (HeCBench atomicReduction-cuda). It generates upstream's input array (and its
// host checksum) in host memory, creates the device context and times one call of the linked implementation
// (cuda/impl/<version>.cu, interface cuda/impl/impl.h) as the region of interest; then the device-error check, the
// golden capture, the optional check of the sum and the prints. One executable per version
// (atomic_reduction_<version>_cuda): upstream ran its five kernels at four block sizes one after the other in one
// process (20 variants, each with N untimed warm-up launches and a chrono-timed throughput); here each version is
// one kernel at upstream's first block size (128) in its own process, and its ROI is the only measured time.

#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <iostream>
#include <cuda_runtime.h>
#include "impl/impl.h"

// HPC-Performance-AI correctness switch. The host-side CPU reference below runs ONLY on an
// explicit offline request (HPCPERF_CPU_REFERENCE=1; tools/golden/hpcperf_golden.py make uses it
// once to validate the frozen golden reference); by default it is skipped and correctness is
// judged by comparing the captured output (hpcperf_golden_output, HPCPERF_GOLDEN_DUMP) with the
// frozen B200 golden reference (tools/golden). No kernel, data initialization, tolerance or
// algorithm is touched.
static bool hpcperf_skip_verify() {
  return !hpcperf_cpu_reference_enabled();
}


// [HPC-Performance-AI fix] a failed run must not exit 0: the device calls of an implementation need not be checked
// (upstream's are not); called after the ROI (outside it, before the golden capture), it fails the run on a pending
// allocation, launch or copy error
static void hpcperf_check_device(const char *where) {
  cudaError_t err = cudaDeviceSynchronize();
  if (err == cudaSuccess) err = cudaGetLastError();
  if (err != cudaSuccess) { fprintf(stderr, "CUDA error after %s: %s\n", where, cudaGetErrorString(err)); exit(1); }
}

int main(int argc, char** argv)
{
  int arrayLength = 52428800;
  int N = 100;

  // [HPC-Performance-AI, size tiers 2026-11-24] the two arguments come together or not at all (upstream silently
  // ignored any other argument count) and N >= 1 (N = 0 left the poisoned sum as the result): refused with exit 2
  if (argc != 1 && argc != 3) {
    fprintf(stderr, "Usage: %s [<arrayLength> <N>]\n", argv[0]);
    exit(2);
  }
  if (argc == 3) {
    arrayLength=atoi(argv[1]);
    N=atoi(argv[2]);
  }
  if (N < 1) {
    fprintf(stderr, "error: N (repetitions) %d must be at least 1\n", N);
    exit(2);
  }
  // [HPC-Performance-AI fix] refuse sizes the kernels cannot handle instead of computing a wrong sum: _v2.._v16 read
  // 2..16 consecutive elements per step without a tail guard (arrayLength % 16 != 0 reads past the array), _v16 runs
  // blocks/16 blocks (0 = an invalid launch for arrayLength < 16*1024 at upstream's block size 1024), and the int loop
  // index i += blockDim.x*gridDim.x*k (at most 1024*2048) must not overflow. The default 52428800 satisfies all three.
  if (arrayLength < 16 * 1024 || arrayLength % 16 != 0 || arrayLength > INT_MAX - 1024 * 2048) {
    fprintf(stderr, "error: array length %d must be a multiple of 16 in [%d, %d]\n", arrayLength, 16 * 1024,
            (INT_MAX - 1024 * 2048) / 16 * 16);
    exit(2);
  }

  std::cout << "Array size: " << arrayLength*sizeof(int)/1024.0/1024.0 << " MB"<<std::endl;
  std::cout << "Repeat the kernel execution: " << N << " times" << std::endl;

  int* array=(int*)malloc(arrayLength*sizeof(int));
  int checksum =0;
  for(int i=0;i<arrayLength;i++) {
    array[i]=rand()%2;
    checksum+=array[i];
  }
  // tools/timing: the input-independent device query (and its print, in the same stdout order) before the context
  // and the ROI
  // Get device properties
  cudaDeviceProp props;
  cudaGetDeviceProperties(&props, 0);
  std::cout << "Device name: " << props.name << std::endl;

  // tools/golden: the output is poisoned (-1) before the ROI, so an implementation that does not write it fails the
  // check instead of passing on a stale value
  int sum = -1;
  Input in = {array, arrayLength, N};
  Output out = {&sum};

  cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the linked implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the sum is in host memory
  hpcperf_check_device(impl_version);  // [HPC-Performance-AI fix] fail the run on a device error
  impl_release();

  // tools/golden: the checked output, named as before the split into versions -- upstream's kernel name and the
  // block size of the registered launch configuration: sum.atomic_reduction.b128, sum.atomic_reduction_v2.b128, ...
  char kernel_name[64];
  if (strcmp(impl_version, "v1") == 0)
    snprintf(kernel_name, sizeof(kernel_name), "atomic_reduction");
  else
    snprintf(kernel_name, sizeof(kernel_name), "atomic_reduction_%s", impl_version);
  {
    char hpcperf_name[96];
    snprintf(hpcperf_name, sizeof(hpcperf_name), "sum.%s.b%d", kernel_name, 128);
    hpcperf_golden_output(hpcperf_name, &sum, 1, "i32");
  }

  std::cout << "Kernel " << kernel_name << ", thread block size: 128" << std::endl;
  if(hpcperf_skip_verify())
    std::cout<<"SKIP_VERIFY"<<std::endl<<std::endl;
  else if(sum==checksum)
    std::cout<<"VERIFICATION: PASS"<<std::endl<<std::endl;
  else
    std::cout<<"VERIFICATION: FAIL!!"<<std::endl<<std::endl;

  free(array);
  return 0;
}
