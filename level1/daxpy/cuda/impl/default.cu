//
// DAXPY benchmark, extracted standalone from the RAJA Performance Suite
// (src/basic/DAXPY.*, BSD-3-Clause). The GPU kernel is the upstream
// Base_CUDA variant.
//
// daxpy, the implementation: the whole task between the driver's ROI markers (cuda/main.cu) -- device allocation,
// the uploads of y and x, the `reps` launches of the upstream Base_CUDA kernel and the copy of y back to the host.
// Kernel, launch configuration (blocks of 256 threads) and the order of the device calls are upstream's.
#include "impl.h"

// upstream DAXPY.hpp
#define DAXPY_BODY  \
  y[i] += a * x[i] ;

constexpr size_t block_size = 256;  // upstream default_gpu_block_size

// upstream DAXPY-Cuda.cpp (Base_CUDA kernel)
__launch_bounds__(block_size)
__global__ void daxpy(Real_ptr y, Real_ptr x,
                      Real_type a,
                      Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) {
     DAXPY_BODY;
   }
}

static Real_ptr dx, dy;

void impl_run(const Input &in, Output &out)
{
  const Index_type size = in.size;
  const Index_type run_reps = in.reps;
  const Index_type iend = size;
  const Real_type a = in.a;

  GPU_CHECK(cudaMalloc(&dy, size * sizeof(Real_type)));
  GPU_CHECK(cudaMalloc(&dx, size * sizeof(Real_type)));
  GPU_CHECK(cudaMemcpy(dy, in.y, size * sizeof(Real_type), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(dx, in.x, size * sizeof(Real_type), cudaMemcpyHostToDevice));

  for (Index_type irep = 0; irep < run_reps; ++irep) {
    const size_t grid_size = RP_DIVIDE_CEILING_INT(iend, block_size);
    daxpy<<<grid_size, block_size>>>(dy, dx, a, iend);
  }
  GPU_CHECK(cudaGetLastError());
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaMemcpy(out.y, dy, size * sizeof(Real_type), cudaMemcpyDeviceToHost));
}

void impl_release()
{
  GPU_CHECK(cudaFree(dx));
  GPU_CHECK(cudaFree(dy));
}
