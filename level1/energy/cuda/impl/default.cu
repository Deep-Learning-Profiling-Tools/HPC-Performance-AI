//
// ENERGY benchmark, extracted standalone from the RAJA Performance Suite
// (src/apps/ENERGY.*, BSD-3-Clause). The GPU kernels are the upstream
// Base_CUDA variant.
//
// energy, the implementation: the whole task between the driver's ROI markers (cuda/main.cu) -- device allocation
// and upload of the 15 arrays, the `reps` repetitions of the six upstream Base_CUDA kernels and the copy of e_new
// and q_new back to the host. Kernels, launch configuration (blocks of 256 threads) and the order of the device calls
// are upstream's.
#include "impl.h"

// upstream ENERGY.hpp
#define ENERGY_BODY1 \
  e_new[i] = e_old[i] - 0.5 * delvc[i] * \
             (p_old[i] + q_old[i]) + 0.5 * work[i];

#define ENERGY_BODY2 \
  if ( delvc[i] > 0.0 ) { \
     q_new[i] = 0.0 ; \
  } \
  else { \
     Real_type vhalf = 1.0 / (1.0 + compHalfStep[i]) ; \
     Real_type ssc = ( pbvc[i] * e_new[i] \
        + vhalf * vhalf * bvc[i] * pHalfStep[i] ) / rho0 ; \
     if ( ssc <= 0.1111111e-36 ) { \
        ssc = 0.3333333e-18 ; \
     } else { \
        ssc = sqrt(ssc) ; \
     } \
     q_new[i] = (ssc*ql_old[i] + qq_old[i]) ; \
  }

#define ENERGY_BODY3 \
  e_new[i] = e_new[i] + 0.5 * delvc[i] \
             * ( 3.0*(p_old[i] + q_old[i]) \
                 - 4.0*(pHalfStep[i] + q_new[i])) ;

#define ENERGY_BODY4 \
  e_new[i] += 0.5 * work[i]; \
  if ( fabs(e_new[i]) < e_cut ) { e_new[i] = 0.0  ; } \
  if ( e_new[i]  < emin ) { e_new[i] = emin ; }

#define ENERGY_BODY5 \
  Real_type q_tilde ; \
  if (delvc[i] > 0.0) { \
     q_tilde = 0. ; \
  } \
  else { \
     Real_type ssc = ( pbvc[i] * e_new[i] \
         + vnewc[i] * vnewc[i] * bvc[i] * p_new[i] ) / rho0 ; \
     if ( ssc <= 0.1111111e-36 ) { \
        ssc = 0.3333333e-18 ; \
     } else { \
        ssc = sqrt(ssc) ; \
     } \
     q_tilde = (ssc*ql_old[i] + qq_old[i]) ; \
  } \
  e_new[i] = e_new[i] - ( 7.0*(p_old[i] + q_old[i]) \
                         - 8.0*(pHalfStep[i] + q_new[i]) \
                         + (p_new[i] + q_tilde)) * delvc[i] / 6.0 ; \
  if ( fabs(e_new[i]) < e_cut ) { \
     e_new[i] = 0.0  ; \
  } \
  if ( e_new[i]  < emin ) { \
     e_new[i] = emin ; \
  }

#define ENERGY_BODY6 \
  if ( delvc[i] <= 0.0 ) { \
     Real_type ssc = ( pbvc[i] * e_new[i] \
             + vnewc[i] * vnewc[i] * bvc[i] * p_new[i] ) / rho0 ; \
     if ( ssc <= 0.1111111e-36 ) { \
        ssc = 0.3333333e-18 ; \
     } else { \
        ssc = sqrt(ssc) ; \
     } \
     q_new[i] = (ssc*ql_old[i] + qq_old[i]) ; \
     if (fabs(q_new[i]) < q_cut) q_new[i] = 0.0 ; \
  }

constexpr size_t block_size = 256;  // upstream default_gpu_block_size

// upstream ENERGY-Cuda.cpp (Base_CUDA kernels)
__launch_bounds__(block_size)
__global__ void energycalc1(Real_ptr e_new, Real_ptr e_old, Real_ptr delvc,
                            Real_ptr p_old, Real_ptr q_old, Real_ptr work,
                            Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) { ENERGY_BODY1; }
}

__launch_bounds__(block_size)
__global__ void energycalc2(Real_ptr delvc, Real_ptr q_new,
                            Real_ptr compHalfStep, Real_ptr pHalfStep,
                            Real_ptr e_new, Real_ptr bvc, Real_ptr pbvc,
                            Real_ptr ql_old, Real_ptr qq_old,
                            Real_type rho0,
                            Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) { ENERGY_BODY2; }
}

__launch_bounds__(block_size)
__global__ void energycalc3(Real_ptr e_new, Real_ptr delvc,
                            Real_ptr p_old, Real_ptr q_old,
                            Real_ptr pHalfStep, Real_ptr q_new,
                            Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) { ENERGY_BODY3; }
}

__launch_bounds__(block_size)
__global__ void energycalc4(Real_ptr e_new, Real_ptr work,
                            Real_type e_cut, Real_type emin,
                            Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) { ENERGY_BODY4; }
}

__launch_bounds__(block_size)
__global__ void energycalc5(Real_ptr delvc,
                            Real_ptr pbvc, Real_ptr e_new, Real_ptr vnewc,
                            Real_ptr bvc, Real_ptr p_new,
                            Real_ptr ql_old, Real_ptr qq_old,
                            Real_ptr p_old, Real_ptr q_old,
                            Real_ptr pHalfStep, Real_ptr q_new,
                            Real_type rho0, Real_type e_cut, Real_type emin,
                            Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) { ENERGY_BODY5; }
}

__launch_bounds__(block_size)
__global__ void energycalc6(Real_ptr delvc,
                            Real_ptr pbvc, Real_ptr e_new, Real_ptr vnewc,
                            Real_ptr bvc, Real_ptr p_new,
                            Real_ptr q_new,
                            Real_ptr ql_old, Real_ptr qq_old,
                            Real_type rho0, Real_type q_cut,
                            Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) { ENERGY_BODY6; }
}

#define ENERGY_ARRAYS(OP) \
  OP(e_new) OP(e_old) OP(delvc) OP(p_new) OP(p_old) OP(q_new) OP(q_old) \
  OP(work) OP(compHalfStep) OP(pHalfStep) OP(bvc) OP(pbvc) OP(ql_old) \
  OP(qq_old) OP(vnewc)

#define DDECL(n) static Real_ptr d_##n;
ENERGY_ARRAYS(DDECL)
#undef DDECL

void impl_run(const Input &in, Output &out)
{
  const Index_type iend = in.size;
  const Index_type run_reps = in.reps;
  const size_t bytes = in.size * sizeof(Real_type);

#define DALLOC(n) GPU_CHECK(cudaMalloc(&d_##n, bytes)); \
  GPU_CHECK(cudaMemcpy(d_##n, in.n, bytes, cudaMemcpyHostToDevice));
  ENERGY_ARRAYS(DALLOC)
#undef DALLOC

  for (Index_type irep = 0; irep < run_reps; ++irep) {
    const size_t grid_size = RP_DIVIDE_CEILING_INT(iend, block_size);
    energycalc1<<<grid_size, block_size>>>(d_e_new, d_e_old, d_delvc,
                                           d_p_old, d_q_old, d_work, iend);
    energycalc2<<<grid_size, block_size>>>(d_delvc, d_q_new,
                                           d_compHalfStep, d_pHalfStep,
                                           d_e_new, d_bvc, d_pbvc,
                                           d_ql_old, d_qq_old, in.rho0, iend);
    energycalc3<<<grid_size, block_size>>>(d_e_new, d_delvc, d_p_old, d_q_old,
                                           d_pHalfStep, d_q_new, iend);
    energycalc4<<<grid_size, block_size>>>(d_e_new, d_work, in.e_cut, in.emin, iend);
    energycalc5<<<grid_size, block_size>>>(d_delvc, d_pbvc, d_e_new, d_vnewc,
                                           d_bvc, d_p_new, d_ql_old, d_qq_old,
                                           d_p_old, d_q_old, d_pHalfStep, d_q_new,
                                           in.rho0, in.e_cut, in.emin, iend);
    energycalc6<<<grid_size, block_size>>>(d_delvc, d_pbvc, d_e_new, d_vnewc,
                                           d_bvc, d_p_new, d_q_new,
                                           d_ql_old, d_qq_old, in.rho0, in.q_cut, iend);
  }
  GPU_CHECK(cudaGetLastError());
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaMemcpy(out.e_new, d_e_new, bytes, cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(out.q_new, d_q_new, bytes, cudaMemcpyDeviceToHost));
}

void impl_release()
{
#define DFREE(n) cudaFree(d_##n);
  ENERGY_ARRAYS(DFREE)
#undef DFREE
}
