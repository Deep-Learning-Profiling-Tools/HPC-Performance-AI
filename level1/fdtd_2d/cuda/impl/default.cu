//
// POLYBENCH_FDTD_2D benchmark, extracted standalone from the RAJA Performance
// Suite (src/polybench/POLYBENCH_FDTD_2D.*, BSD-3-Clause). The GPU kernels are
// the upstream Base_CUDA variant.
//
// fdtd_2d, the implementation: the whole task between the driver's ROI markers (cuda/main.cu) -- device allocation,
// the uploads of hz, ex, ey and fict, the `reps` time steps of four upstream Base_CUDA kernel launches each and the
// copy of hz, ex and ey back to the host. Kernels, launch configuration (256 threads for the row update, 32 x 8
// thread blocks for the three 2D updates) and the order of the device calls are upstream's.
#include "impl.h"

// upstream POLYBENCH_FDTD_2D.hpp
#define POLYBENCH_FDTD_2D_BODY1 \
  ey[j + 0*ny] = fict[t];

#define POLYBENCH_FDTD_2D_BODY2 \
  ey[j + i*ny] = ey[j + i*ny] - 0.5*(hz[j + i*ny] - hz[j + (i-1)*ny]);

#define POLYBENCH_FDTD_2D_BODY3 \
  ex[j + i*ny] = ex[j + i*ny] - 0.5*(hz[j + i*ny] - hz[j-1 + i*ny]);

#define POLYBENCH_FDTD_2D_BODY4 \
  hz[j + i*ny] = hz[j + i*ny] - 0.7*(ex[j+1 + i*ny] - ex[j + i*ny] + \
                                     ey[j + (i+1)*ny] - ey[j + i*ny]);

// upstream POLYBENCH_FDTD_2D-Cuda.cpp launch configuration
constexpr size_t block_size = 256;   // upstream default_gpu_block_size
constexpr size_t j_block_sz = 32;
constexpr size_t i_block_sz = block_size / j_block_sz;

__launch_bounds__(block_size)
__global__ void poly_fdtd2d_1(Real_ptr ey, Real_ptr fict,
                              Index_type ny, Index_type t)
{
  Index_type j = blockIdx.x * block_size + threadIdx.x;
  if (j < ny) { POLYBENCH_FDTD_2D_BODY1; }
}

__launch_bounds__(j_block_sz*i_block_sz)
__global__ void poly_fdtd2d_2(Real_ptr ey, Real_ptr hz,
                              Index_type nx, Index_type ny)
{
  Index_type i = blockIdx.y * i_block_sz + threadIdx.y;
  Index_type j = blockIdx.x * j_block_sz + threadIdx.x;
  if (i > 0 && i < nx && j < ny) { POLYBENCH_FDTD_2D_BODY2; }
}

__launch_bounds__(j_block_sz*i_block_sz)
__global__ void poly_fdtd2d_3(Real_ptr ex, Real_ptr hz,
                              Index_type nx, Index_type ny)
{
  Index_type i = blockIdx.y * i_block_sz + threadIdx.y;
  Index_type j = blockIdx.x * j_block_sz + threadIdx.x;
  if (i < nx && j > 0 && j < ny) { POLYBENCH_FDTD_2D_BODY3; }
}

__launch_bounds__(j_block_sz*i_block_sz)
__global__ void poly_fdtd2d_4(Real_ptr hz, Real_ptr ex, Real_ptr ey,
                              Index_type nx, Index_type ny)
{
  Index_type i = blockIdx.y * i_block_sz + threadIdx.y;
  Index_type j = blockIdx.x * j_block_sz + threadIdx.x;
  if (i < nx-1 && j < ny-1) { POLYBENCH_FDTD_2D_BODY4; }
}

static Real_ptr d_hz, d_ex, d_ey, d_fict;

void impl_run(const Input &in, Output &out)
{
  const Index_type nx = in.nx;
  const Index_type ny = in.ny;
  const Index_type m_tsteps = in.tsteps;
  const Index_type run_reps = in.reps;
  const size_t bytes = nx * ny * sizeof(Real_type);
  const size_t fict_bytes = m_tsteps * sizeof(Real_type);

  GPU_CHECK(cudaMalloc(&d_hz, bytes));
  GPU_CHECK(cudaMalloc(&d_ex, bytes));
  GPU_CHECK(cudaMalloc(&d_ey, bytes));
  GPU_CHECK(cudaMalloc(&d_fict, fict_bytes));
  GPU_CHECK(cudaMemcpy(d_hz, in.hz, bytes, cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_ex, in.ex, bytes, cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_ey, in.ey, bytes, cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_fict, in.fict, fict_bytes, cudaMemcpyHostToDevice));

  {
    Index_type t = 0;
    dim3 nthreads_per_block234(j_block_sz, i_block_sz, 1);
    dim3 nblocks234((size_t)RP_DIVIDE_CEILING_INT(ny, (Index_type)j_block_sz),
                    (size_t)RP_DIVIDE_CEILING_INT(nx, (Index_type)i_block_sz), 1);
    for (Index_type irep = 0; irep < run_reps; ++irep) {
      const size_t grid_size1 = RP_DIVIDE_CEILING_INT(ny, (Index_type)block_size);
      poly_fdtd2d_1<<<grid_size1, block_size>>>(d_ey, d_fict, ny, t);
      poly_fdtd2d_2<<<nblocks234, nthreads_per_block234>>>(d_ey, d_hz, nx, ny);
      poly_fdtd2d_3<<<nblocks234, nthreads_per_block234>>>(d_ex, d_hz, nx, ny);
      poly_fdtd2d_4<<<nblocks234, nthreads_per_block234>>>(d_hz, d_ex, d_ey, nx, ny);
      t = (t+1) % m_tsteps;
    }
  }
  GPU_CHECK(cudaGetLastError());
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaMemcpy(out.hz, d_hz, bytes, cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(out.ex, d_ex, bytes, cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(out.ey, d_ey, bytes, cudaMemcpyDeviceToHost));
}

void impl_release()
{
  cudaFree(d_hz); cudaFree(d_ex); cudaFree(d_ey); cudaFree(d_fict);
}
