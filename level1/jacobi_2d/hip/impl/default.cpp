//
// POLYBENCH_JACOBI_2D benchmark, extracted standalone from the RAJA
// Performance Suite (src/polybench/POLYBENCH_JACOBI_2D.*, BSD-3-Clause).
// The GPU kernels are the upstream Base_CUDA variant.
//
// jacobi_2d, the implementation: the whole task between the driver's ROI markers (hip/main.cpp) -- device allocation,
// the uploads of A and B, the reps x 2 launches of the upstream Base_CUDA kernels and the copy of A and B back to the
// host. Kernels, launch configuration (32 x 8 thread blocks) and the order of the device calls are upstream's.
#include "impl.h"

// upstream POLYBENCH_JACOBI_2D.hpp
#define POLYBENCH_JACOBI_2D_BODY1 \
  B[j + i*N] = 0.2 * (A[j + i*N] + A[j-1 + i*N] + A[j+1 + i*N] + A[j + (i+1)*N] + A[j + (i-1)*N]);

#define POLYBENCH_JACOBI_2D_BODY2 \
  A[j + i*N] = 0.2 * (B[j + i*N] + B[j-1 + i*N] + B[j+1 + i*N] + B[j + (i+1)*N] + B[j + (i-1)*N]);

// upstream POLYBENCH_JACOBI_2D-Cuda.cpp launch configuration
constexpr size_t block_size = 256;   // upstream default_gpu_block_size
constexpr size_t j_block_sz = 32;
constexpr size_t i_block_sz = block_size / j_block_sz;

__launch_bounds__(j_block_sz*i_block_sz)
__global__ void poly_jacobi_2D_1(Real_ptr A, Real_ptr B, Index_type N)
{
  Index_type i = 1 + blockIdx.y * i_block_sz + threadIdx.y;
  Index_type j = 1 + blockIdx.x * j_block_sz + threadIdx.x;
  if ( i < N-1 && j < N-1 ) {
    POLYBENCH_JACOBI_2D_BODY1;
  }
}

__launch_bounds__(j_block_sz*i_block_sz)
__global__ void poly_jacobi_2D_2(Real_ptr A, Real_ptr B, Index_type N)
{
  Index_type i = 1 + blockIdx.y * i_block_sz + threadIdx.y;
  Index_type j = 1 + blockIdx.x * j_block_sz + threadIdx.x;
  if ( i < N-1 && j < N-1 ) {
    POLYBENCH_JACOBI_2D_BODY2;
  }
}

static Real_ptr dA, dB;

void impl_run(const Input &in, Output &out)
{
  const Index_type N = in.N;
  const Index_type run_reps = in.reps;
  const size_t bytes = N * N * sizeof(Real_type);

  GPU_CHECK(cudaMalloc(&dA, bytes));
  GPU_CHECK(cudaMalloc(&dB, bytes));
  GPU_CHECK(cudaMemcpy(dA, in.A, bytes, cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(dB, in.B, bytes, cudaMemcpyHostToDevice));

  dim3 nthreads_per_block(j_block_sz, i_block_sz, 1);
  dim3 nblocks((size_t)RP_DIVIDE_CEILING_INT(N-2, (Index_type)j_block_sz),
               (size_t)RP_DIVIDE_CEILING_INT(N-2, (Index_type)i_block_sz), 1);
  for (Index_type irep = 0; irep < run_reps; ++irep) {
    poly_jacobi_2D_1<<<nblocks, nthreads_per_block>>>(dA, dB, N);
    poly_jacobi_2D_2<<<nblocks, nthreads_per_block>>>(dA, dB, N);
  }
  GPU_CHECK(cudaGetLastError());
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaMemcpy(out.A, dA, bytes, cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(out.B, dB, bytes, cudaMemcpyDeviceToHost));
}

void impl_release()
{
  cudaFree(dA); cudaFree(dB);
}
