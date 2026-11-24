//
// DEL_DOT_VEC_2D benchmark, extracted standalone from the RAJA Performance
// Suite (src/apps/DEL_DOT_VEC_2D.*, BSD-3-Clause). The GPU kernel is the
// upstream Base_CUDA variant.
//
// del_dot_vec_2d, the implementation: the whole task between the driver's ROI markers (hip/main.cpp) -- device
// allocation, the uploads of x, y, xdot, ydot, div and the real-zone list, the `reps` launches of the upstream
// Base_CUDA kernel and the copy of div back to the host. Kernel, launch configuration (blocks of 256 threads) and the
// order of the device calls are upstream's.
#include "impl.h"
using Index_ptr = Index_type*;

// upstream apps/AppsData.hpp
#define NDSET2D(jp,v,v1,v2,v3,v4)  \
   v4 = v ;   \
   v1 = v4 + 1 ;  \
   v2 = v1 + jp ;  \
   v3 = v4 + jp ;

// upstream DEL_DOT_VEC_2D.hpp
#define DEL_DOT_VEC_2D_BODY_INDEX \
  Index_type i = real_zones[ii];

#define DEL_DOT_VEC_2D_BODY \
\
  Real_type xi  = half * ( x1[i]  + x2[i]  - x3[i]  - x4[i]  ) ; \
  Real_type xj  = half * ( x2[i]  + x3[i]  - x4[i]  - x1[i]  ) ; \
 \
  Real_type yi  = half * ( y1[i]  + y2[i]  - y3[i]  - y4[i]  ) ; \
  Real_type yj  = half * ( y2[i]  + y3[i]  - y4[i]  - y1[i]  ) ; \
 \
  Real_type fxi = half * ( fx1[i] + fx2[i] - fx3[i] - fx4[i] ) ; \
  Real_type fxj = half * ( fx2[i] + fx3[i] - fx4[i] - fx1[i] ) ; \
 \
  Real_type fyi = half * ( fy1[i] + fy2[i] - fy3[i] - fy4[i] ) ; \
  Real_type fyj = half * ( fy2[i] + fy3[i] - fy4[i] - fy1[i] ) ; \
 \
  Real_type rarea  = 1.0 / ( xi * yj - xj * yi + ptiny ) ; \
 \
  Real_type dfxdx  = rarea * ( fxi * yj - fxj * yi ) ; \
 \
  Real_type dfydy  = rarea * ( fyj * xi - fyi * xj ) ; \
 \
  Real_type affine = ( fy1[i] + fy2[i] + fy3[i] + fy4[i] ) / \
                     ( y1[i]  + y2[i]  + y3[i]  + y4[i]  ) ; \
 \
  div[i] = dfxdx + dfydy + affine ;

constexpr size_t block_size = 256;  // upstream default_gpu_block_size

// upstream DEL_DOT_VEC_2D-Cuda.cpp (Base_CUDA kernel)
__launch_bounds__(block_size)
__global__ void deldotvec2d(Real_ptr div,
                            const Real_ptr x1, const Real_ptr x2,
                            const Real_ptr x3, const Real_ptr x4,
                            const Real_ptr y1, const Real_ptr y2,
                            const Real_ptr y3, const Real_ptr y4,
                            const Real_ptr fx1, const Real_ptr fx2,
                            const Real_ptr fx3, const Real_ptr fx4,
                            const Real_ptr fy1, const Real_ptr fy2,
                            const Real_ptr fy3, const Real_ptr fy4,
                            const Index_ptr real_zones,
                            const Real_type half, const Real_type ptiny,
                            Index_type iend)
{
   Index_type ii = blockIdx.x * block_size + threadIdx.x;
   if (ii < iend) {
     DEL_DOT_VEC_2D_BODY_INDEX;
     DEL_DOT_VEC_2D_BODY;
   }
}

static Real_ptr d_x, d_y, d_xdot, d_ydot, d_div;
static Index_ptr d_rz;

void impl_run(const Input &in, Output &out)
{
  const Index_type array_length = in.array_length;
  const Index_type iend = in.n_real_zones;
  const Index_type run_reps = in.reps;
  const size_t rbytes = array_length * sizeof(Real_type);
  const size_t zbytes = in.n_real_zones * sizeof(Index_type);

  GPU_CHECK(cudaMalloc(&d_x, rbytes));    GPU_CHECK(cudaMalloc(&d_y, rbytes));
  GPU_CHECK(cudaMalloc(&d_xdot, rbytes)); GPU_CHECK(cudaMalloc(&d_ydot, rbytes));
  GPU_CHECK(cudaMalloc(&d_div, rbytes));  GPU_CHECK(cudaMalloc(&d_rz, zbytes));
  GPU_CHECK(cudaMemcpy(d_x, in.x, rbytes, cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_y, in.y, rbytes, cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_xdot, in.xdot, rbytes, cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_ydot, in.ydot, rbytes, cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_div, in.div, rbytes, cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_rz, in.real_zones, zbytes, cudaMemcpyHostToDevice));

  {
    // upstream DEL_DOT_VEC_2D_DATA_SETUP (device pointers)
    Real_ptr x1,x2,x3,x4, y1,y2,y3,y4, fx1,fx2,fx3,fx4, fy1,fy2,fy3,fy4;
    NDSET2D(in.jp, d_x, x1,x2,x3,x4) ;
    NDSET2D(in.jp, d_y, y1,y2,y3,y4) ;
    NDSET2D(in.jp, d_xdot, fx1,fx2,fx3,fx4) ;
    NDSET2D(in.jp, d_ydot, fy1,fy2,fy3,fy4) ;
    for (Index_type irep = 0; irep < run_reps; ++irep) {
      const size_t grid_size = RP_DIVIDE_CEILING_INT(iend, (Index_type)block_size);
      deldotvec2d<<<grid_size, block_size>>>(d_div,
          x1, x2, x3, x4, y1, y2, y3, y4,
          fx1, fx2, fx3, fx4, fy1, fy2, fy3, fy4,
          d_rz, in.half, in.ptiny, iend);
    }
  }
  GPU_CHECK(cudaGetLastError());
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaMemcpy(out.div, d_div, rbytes, cudaMemcpyDeviceToHost));
}

void impl_release()
{
  cudaFree(d_x); cudaFree(d_y); cudaFree(d_xdot); cudaFree(d_ydot);
  cudaFree(d_div); cudaFree(d_rz);
}
