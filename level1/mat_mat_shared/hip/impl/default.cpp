//
// MAT_MAT_SHARED benchmark, extracted standalone from the RAJA Performance
// Suite (src/basic/MAT_MAT_SHARED.*, BSD-3-Clause). Shared-memory-tiled
// matrix multiply. The GPU kernel is the upstream Base_CUDA variant.
//
// mat_mat_shared, the implementation: the whole task between the driver's ROI markers (hip/main.cpp) -- device
// allocation, the uploads of A, B and C, the `reps` launches of the upstream Base_CUDA kernel and the copy of C back
// to the host. Kernel, launch configuration (16 x 16 thread blocks, one per 16 x 16 tile of C) and the order of the
// device calls are upstream's.
#include "impl.h"

constexpr Index_type TL_SZ = 16;  // upstream tile size

// upstream MAT_MAT_SHARED.hpp
#define MAT_MAT_SHARED_BODY_0(tile_size)                                       \
  __shared__ Real_type As[tile_size][tile_size];                               \
  __shared__ Real_type Bs[tile_size][tile_size];                               \
  __shared__ Real_type Cs[tile_size][tile_size];

#define MAT_MAT_SHARED_BODY_1(tile_size)                                       \
  Cs[ty][tx] = 0;

#define MAT_MAT_SHARED_BODY_2(tile_size)                                       \
  const Index_type Row = by * tile_size + ty;                                  \
  const Index_type Col = bx * tile_size + tx;                                  \
  if (k * tile_size + tx < N && Row < N)                                       \
    As[ty][tx] = A[Row * N + k * tile_size + tx];                              \
  else                                                                         \
    As[ty][tx] = 0.0;                                                          \
  if (k * tile_size + ty < N && Col < N)                                       \
    Bs[ty][tx] = B[(k * tile_size + ty) * N + Col];                            \
  else                                                                         \
    Bs[ty][tx] = 0.0;

#define MAT_MAT_SHARED_BODY_3(tile_size)                                       \
  for (Index_type n = 0; n < tile_size; ++n)                                   \
    Cs[ty][tx] += As[ty][n] * Bs[n][tx];

#define MAT_MAT_SHARED_BODY_4(tile_size)                                       \
  const Index_type Row = by * tile_size + ty;                                  \
  const Index_type Col = bx * tile_size + tx;                                  \
  if (Row < N && Col < N)                                                      \
    C[Col + N * Row] = Cs[ty][tx];

// upstream MAT_MAT_SHARED-Cuda.cpp (Base_CUDA kernel)
__launch_bounds__(TL_SZ*TL_SZ)
__global__ void mat_mat_shared(Index_type N, Real_ptr C, Real_ptr A,
                               Real_ptr B) {
  Index_type tx = threadIdx.x;
  Index_type ty = threadIdx.y;
  Index_type bx = blockIdx.x;
  Index_type by = blockIdx.y;

  MAT_MAT_SHARED_BODY_0(TL_SZ)
  MAT_MAT_SHARED_BODY_1(TL_SZ)
  for (Index_type k = 0; k < (TL_SZ + N - 1) / TL_SZ; k++) {
    MAT_MAT_SHARED_BODY_2(TL_SZ)
    __syncthreads();
    MAT_MAT_SHARED_BODY_3(TL_SZ)
    __syncthreads();
  }
  MAT_MAT_SHARED_BODY_4(TL_SZ)
}

static Real_ptr dA, dB, dC;

void impl_run(const Input &in, Output &out)
{
  const Index_type N = in.N;
  const Index_type run_reps = in.reps;
  const size_t bytes = N * N * sizeof(Real_type);

  GPU_CHECK(cudaMalloc(&dA, bytes));
  GPU_CHECK(cudaMalloc(&dB, bytes));
  GPU_CHECK(cudaMalloc(&dC, bytes));
  GPU_CHECK(cudaMemcpy(dA, in.A, bytes, cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(dB, in.B, bytes, cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(dC, in.C, bytes, cudaMemcpyHostToDevice));

  {
    dim3 blockDim(TL_SZ, TL_SZ, 1);
    dim3 gridDim((size_t)RP_DIVIDE_CEILING_INT(N, TL_SZ),
                 (size_t)RP_DIVIDE_CEILING_INT(N, TL_SZ), 1);
    for (Index_type irep = 0; irep < run_reps; ++irep) {
      mat_mat_shared<<<gridDim, blockDim>>>(N, dC, dA, dB);
    }
  }
  GPU_CHECK(cudaGetLastError());
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaMemcpy(out.C, dC, bytes, cudaMemcpyDeviceToHost));
}

void impl_release()
{
  cudaFree(dA); cudaFree(dB); cudaFree(dC);
}
