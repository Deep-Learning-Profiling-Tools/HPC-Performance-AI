//
// PRESSURE benchmark, extracted standalone from the RAJA Performance Suite
// (src/apps/PRESSURE.*, BSD-3-Clause). The GPU kernels are the upstream
// Base_CUDA variant.
//
// pressure, the implementation: the whole task between the driver's ROI markers (hip/main.cpp) -- device allocation,
// the uploads of the five arrays, the `reps` repetitions of the two upstream Base_CUDA kernels and the copy of p_new
// and bvc back to the host. Kernels, launch configuration (blocks of 256 threads) and the order of the device calls
// are upstream's.
#include "impl.h"

// upstream PRESSURE.hpp
#define PRESSURE_BODY1 \
  bvc[i] = cls * (compression[i] + 1.0);

#define PRESSURE_BODY2 \
  p_new[i] = bvc[i] * e_old[i] ; \
  if ( fabs(p_new[i]) < p_cut ) p_new[i] = 0.0 ; \
  if ( vnewc[i] >= eosvmax ) p_new[i] = 0.0 ; \
  if ( p_new[i] < pmin ) p_new[i] = pmin ;

constexpr size_t block_size = 256;  // upstream default_gpu_block_size

// upstream PRESSURE-Cuda.cpp (Base_CUDA kernels)
__launch_bounds__(block_size)
__global__ void pressurecalc1(Real_ptr bvc, Real_ptr compression,
                              const Real_type cls,
                              Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) {
     PRESSURE_BODY1;
   }
}

__launch_bounds__(block_size)
__global__ void pressurecalc2(Real_ptr p_new, Real_ptr bvc, Real_ptr e_old,
                              Real_ptr vnewc,
                              const Real_type p_cut, const Real_type eosvmax,
                              const Real_type pmin,
                              Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) {
     PRESSURE_BODY2;
   }
}

static Real_ptr d_compression, d_bvc, d_p_new, d_e_old, d_vnewc;

void impl_run(const Input &in, Output &out)
{
  const Index_type iend = in.size;
  const Index_type run_reps = in.reps;
  const size_t bytes = in.size * sizeof(Real_type);

  GPU_CHECK(cudaMalloc(&d_compression, bytes));
  GPU_CHECK(cudaMalloc(&d_bvc, bytes));
  GPU_CHECK(cudaMalloc(&d_p_new, bytes));
  GPU_CHECK(cudaMalloc(&d_e_old, bytes));
  GPU_CHECK(cudaMalloc(&d_vnewc, bytes));
  GPU_CHECK(cudaMemcpy(d_compression, in.compression, bytes, cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_bvc, in.bvc, bytes, cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_p_new, in.p_new, bytes, cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_e_old, in.e_old, bytes, cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_vnewc, in.vnewc, bytes, cudaMemcpyHostToDevice));

  for (Index_type irep = 0; irep < run_reps; ++irep) {
    const size_t grid_size = RP_DIVIDE_CEILING_INT(iend, block_size);
    pressurecalc1<<<grid_size, block_size>>>(d_bvc, d_compression, in.cls, iend);
    pressurecalc2<<<grid_size, block_size>>>(d_p_new, d_bvc, d_e_old, d_vnewc,
                                             in.p_cut, in.eosvmax, in.pmin, iend);
  }
  GPU_CHECK(cudaGetLastError());
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaMemcpy(out.p_new, d_p_new, bytes, cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(out.bvc, d_bvc, bytes, cudaMemcpyDeviceToHost));
}

void impl_release()
{
  cudaFree(d_compression); cudaFree(d_bvc); cudaFree(d_p_new);
  cudaFree(d_e_old); cudaFree(d_vnewc);
}
