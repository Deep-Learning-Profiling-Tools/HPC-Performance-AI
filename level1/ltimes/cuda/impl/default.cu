//
// LTIMES benchmark, extracted standalone from the RAJA Performance Suite
// (src/apps/LTIMES.*, BSD-3-Clause). Discrete-ordinates moment update:
// phi(z,g,m) += ell(m,d) * psi(z,g,d), RAJA TypedViews expressed with raw
// row-major indexing (see cuda/main.cu). The GPU kernel and launch shape are
// the upstream Base_CUDA variant.
//
// ltimes, the implementation: the whole task between the driver's ROI markers (cuda/main.cu) -- device allocation,
// the uploads of phi, ell and psi, the `reps` launches of the upstream Base_CUDA kernel and the copy of phi back to
// the host. Kernel, launch configuration (32 x 4 x 2 thread blocks over m, g, z) and the order of the device calls
// are upstream's.
#include "impl.h"

#define LTIMES_BODY \
  phidat[m + num_m*(g + num_g*z)] += \
      elldat[d + num_d*m] * psidat[d + num_d*(g + num_g*z)];

// upstream LTIMES-Cuda.cpp launch configuration (block_size 256)
constexpr size_t m_block_sz = 32;
constexpr size_t g_block_sz = 4;  // greater_of_squarest_factor_pair(256/32)
constexpr size_t z_block_sz = 2;  // lesser_of_squarest_factor_pair(256/32)

__launch_bounds__(m_block_sz*g_block_sz*z_block_sz)
__global__ void ltimes(Real_ptr phidat, Real_ptr elldat, Real_ptr psidat,
                       Index_type num_d, Index_type num_m,
                       Index_type num_g, Index_type num_z)
{
   Index_type m = blockIdx.x * m_block_sz + threadIdx.x;
   Index_type g = blockIdx.y * g_block_sz + threadIdx.y;
   Index_type z = blockIdx.z * z_block_sz + threadIdx.z;

   if (m < num_m && g < num_g && z < num_z) {
     for (Index_type d = 0; d < num_d; ++d ) {
       LTIMES_BODY;
     }
   }
}

static Real_ptr d_phi, d_ell, d_psi;

void impl_run(const Input &in, Output &out)
{
  const Index_type num_d = in.num_d;
  const Index_type num_g = in.num_g;
  const Index_type num_m = in.num_m;
  const Index_type num_z = in.num_z;
  const Index_type run_reps = in.reps;
  const Index_type philen = num_m * num_g * num_z;
  const Index_type elllen = num_d * num_m;
  const Index_type psilen = num_d * num_g * num_z;

  GPU_CHECK(cudaMalloc(&d_phi, philen * sizeof(Real_type)));
  GPU_CHECK(cudaMalloc(&d_ell, elllen * sizeof(Real_type)));
  GPU_CHECK(cudaMalloc(&d_psi, psilen * sizeof(Real_type)));
  GPU_CHECK(cudaMemcpy(d_phi, in.phi, philen * sizeof(Real_type), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_ell, in.ell, elllen * sizeof(Real_type), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_psi, in.psi, psilen * sizeof(Real_type), cudaMemcpyHostToDevice));

  {
    dim3 nthreads_per_block(m_block_sz, g_block_sz, z_block_sz);
    dim3 nblocks((size_t)RP_DIVIDE_CEILING_INT(num_m, (Index_type)m_block_sz),
                 (size_t)RP_DIVIDE_CEILING_INT(num_g, (Index_type)g_block_sz),
                 (size_t)RP_DIVIDE_CEILING_INT(num_z, (Index_type)z_block_sz));
    for (Index_type irep = 0; irep < run_reps; ++irep) {
      ltimes<<<nblocks, nthreads_per_block>>>(d_phi, d_ell, d_psi,
                                              num_d, num_m, num_g, num_z);
    }
  }
  GPU_CHECK(cudaGetLastError());
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaMemcpy(out.phi, d_phi, philen * sizeof(Real_type), cudaMemcpyDeviceToHost));
}

void impl_release()
{
  cudaFree(d_phi); cudaFree(d_ell); cudaFree(d_psi);
}
