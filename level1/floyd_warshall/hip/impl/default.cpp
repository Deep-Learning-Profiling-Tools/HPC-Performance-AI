//
// POLYBENCH_FLOYD_WARSHALL benchmark, extracted standalone from the RAJA
// Performance Suite (src/polybench/POLYBENCH_FLOYD_WARSHALL.*, BSD-3-Clause).
// The GPU kernel is the upstream Base_CUDA variant.
//
// floyd_warshall, the implementation: the whole task between the driver's ROI markers (hip/main.cpp) -- device
// allocation, the uploads of pin and pout, the reps x N launches of the upstream Base_CUDA kernel and the copy of pout
// back to the host. Kernel, launch configuration (32 x 8 thread blocks) and the order of the device calls are
// upstream's.
#include "impl.h"

// upstream POLYBENCH_FLOYD_WARSHALL.hpp
#define POLYBENCH_FLOYD_WARSHALL_BODY \
  pout[j + i*N] = pin[j + i*N] < pin[k + i*N] + pin[j + k*N] ? \
                  pin[j + i*N] : pin[k + i*N] + pin[j + k*N];

// upstream POLYBENCH_FLOYD_WARSHALL-Cuda.cpp launch configuration
constexpr size_t block_size = 256;   // upstream default_gpu_block_size
constexpr size_t j_block_sz = 32;
constexpr size_t i_block_sz = block_size / j_block_sz;

__launch_bounds__(j_block_sz*i_block_sz)
__global__ void poly_floyd_warshall(Real_ptr pout, Real_ptr pin,
                                    Index_type k,
                                    Index_type N)
{
  Index_type i = blockIdx.y * i_block_sz + threadIdx.y;
  Index_type j = blockIdx.x * j_block_sz + threadIdx.x;
  if ( i < N && j < N ) {
    POLYBENCH_FLOYD_WARSHALL_BODY;
  }
}

static Real_ptr d_pin, d_pout;

void impl_run(const Input &in, Output &out)
{
  const Index_type N = in.N;
  const Index_type run_reps = in.reps;
  const size_t bytes = N * N * sizeof(Real_type);

  GPU_CHECK(cudaMalloc(&d_pin, bytes));
  GPU_CHECK(cudaMalloc(&d_pout, bytes));
  GPU_CHECK(cudaMemcpy(d_pin, in.pin, bytes, cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_pout, in.pout, bytes, cudaMemcpyHostToDevice));

  dim3 nthreads_per_block(j_block_sz, i_block_sz, 1);
  dim3 nblocks((size_t)RP_DIVIDE_CEILING_INT(N, (Index_type)j_block_sz),
               (size_t)RP_DIVIDE_CEILING_INT(N, (Index_type)i_block_sz), 1);
  for (Index_type irep = 0; irep < run_reps; ++irep) {
    for (Index_type k = 0; k < N; ++k) {
      poly_floyd_warshall<<<nblocks, nthreads_per_block>>>(d_pout, d_pin, k, N);
    }
  }
  GPU_CHECK(cudaGetLastError());
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaMemcpy(out.pout, d_pout, bytes, cudaMemcpyDeviceToHost));
}

void impl_release()
{
  cudaFree(d_pin); cudaFree(d_pout);
}
