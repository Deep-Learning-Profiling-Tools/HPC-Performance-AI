//
// POLYBENCH_FLOYD_WARSHALL benchmark, extracted standalone from the RAJA
// Performance Suite (src/polybench/POLYBENCH_FLOYD_WARSHALL.*, BSD-3-Clause).
// The GPU kernel is the upstream Base_CUDA variant.
//
// floyd_warshall, the implementation: the whole task between the driver's ROI markers (hip/main.cpp) -- device
// allocation of two N x N matrices, the upload of pin, the N Floyd-Warshall steps (one launch of the upstream Base_CUDA
// kernel each) and the copy of the final matrix back to the host. Kernel and launch configuration (32 x 8 thread
// blocks) are upstream's.
//
// Task redefined 2026-11-29 (the user's decision, class E): upstream launched the kernel for k = 0 .. N-1 always from
// the same pin into pout, so the result was the single relaxation of step N-1 and the first N-1 launches were dead
// work. Now step k reads the matrix of step k-1 and writes step k's (two device buffers used in turn; the first step
// reads the uploaded pin), which is the Floyd-Warshall recurrence D_k(i,j) = min(D_{k-1}(i,j), D_{k-1}(i,k) +
// D_{k-1}(k,j)): the result is the all-pairs shortest-path matrix of pin. The kernel's code is unchanged; upstream's
// upload of the initial pout (all 0.0, overwritten by the first step) is gone.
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

static Real_ptr d_a, d_b;   // the two matrices the steps use in turn

void impl_run(const Input &in, Output &out)
{
  const Index_type N = in.N;
  const Index_type run_reps = in.reps;
  const size_t bytes = N * N * sizeof(Real_type);

  GPU_CHECK(cudaMalloc(&d_a, bytes));
  GPU_CHECK(cudaMalloc(&d_b, bytes));

  dim3 nthreads_per_block(j_block_sz, i_block_sz, 1);
  dim3 nblocks((size_t)RP_DIVIDE_CEILING_INT(N, (Index_type)j_block_sz),
               (size_t)RP_DIVIDE_CEILING_INT(N, (Index_type)i_block_sz), 1);
  Real_ptr result = d_a;
  for (Index_type irep = 0; irep < run_reps; ++irep) {
    // every repetition starts from the input (a pure repetition: reps is 1 in every registered input)
    GPU_CHECK(cudaMemcpy(d_a, in.pin, bytes, cudaMemcpyHostToDevice));
    Real_ptr src = d_a, dst = d_b;
    for (Index_type k = 0; k < N; ++k) {
      // step k: reads the matrix of step k-1 (src; step 0 reads pin), writes step k's (dst)
      poly_floyd_warshall<<<nblocks, nthreads_per_block>>>(dst, src, k, N);
      Real_ptr t = src; src = dst; dst = t;
    }
    result = src;
  }
  GPU_CHECK(cudaGetLastError());
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaMemcpy(out.pout, result, bytes, cudaMemcpyDeviceToHost));
}

void impl_release()
{
  cudaFree(d_a); cudaFree(d_b);
}
