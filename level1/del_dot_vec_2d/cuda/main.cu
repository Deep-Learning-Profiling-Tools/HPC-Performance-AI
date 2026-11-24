//
// DEL_DOT_VEC_2D benchmark, extracted standalone from the RAJA Performance
// Suite (src/apps/DEL_DOT_VEC_2D.*, BSD-3-Clause). Divergence of a vector
// field on a staggered 2D mesh over an indirection (real-zone) list.
// The ADomain mesh setup, setMeshPositions_2d, and setRealZones_2d are
// ported verbatim from upstream apps/AppsData.{hpp,cpp}. GPU kernel is the
// upstream Base_CUDA variant; CPU reference is the upstream Base_Seq variant,
// with upstream default problem size, reps, and data initialization.
// Validation: element-wise comparison of div.
//
// del_dot_vec_2d: the frozen DRIVER. It generates RAJAPerf's input (mesh coordinates, vector field, real-zone list)
// in host memory, creates the device context and times one call of the implementation (cuda/impl/default.cu,
// interface cuda/impl/impl.h) as the region of interest; then the device-error check, the golden capture, the
// optional CPU reference check and the prints.
//
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include "rp_common.hpp"
#include <cstring>
#include "impl/impl.h"
using Index_ptr = Index_type*;

// upstream apps/AppsData.hpp
#define NDSET2D(jp,v,v1,v2,v3,v4)  \
   v4 = v ;   \
   v1 = v4 + 1 ;  \
   v2 = v1 + jp ;  \
   v3 = v4 + jp ;

struct ADomain  // upstream apps/AppsData.hpp (2d path)
{
   ADomain( Index_type real_nodes_per_dim, Index_type ndims_ )
      : ndims(ndims_), NPNL(2), NPNR(1)
   {
      imin = NPNL;
      imax = NPNL + real_nodes_per_dim - 1;
      nnalls = (imax + 1 - imin + NPNL + NPNR);
      n_real_zones = (imax - imin);
      n_real_nodes = (imax + 1 - imin);
      jmin = NPNL;
      jmax = NPNL + real_nodes_per_dim - 1;
      jp = nnalls;
      nnalls *= (jmax + 1 - jmin + NPNL + NPNR);
      n_real_zones *= (jmax - jmin);
      n_real_nodes *= (jmax + 1 - jmin);
      kmin = 0; kmax = 0; kp = 0;
   }
   Index_type ndims, NPNL, NPNR;
   Index_type imin, jmin, kmin, imax, jmax, kmax;
   Index_type jp, kp, nnalls;
   Index_type n_real_zones, n_real_nodes;
};

// upstream apps/AppsData.cpp
static void setMeshPositions_2d(Real_ptr x, Real_type dx,
                                Real_ptr y, Real_type dy,
                                const ADomain& domain)
{
  Index_type imin = domain.imin, imax = domain.imax;
  Index_type jmin = domain.jmin, jmax = domain.jmax;
  Index_type jp = domain.jp;
  Index_type npnl = domain.NPNL, npnr = domain.NPNR;
  for (Index_type j = jmin - npnl; j < jmax+1 + npnr; j++) {
     for (Index_type i = imin - npnl; i < imax+1 + npnr; i++) {
        Index_type in = i + j*jp ;
        x[in] = i*dx;
        y[in] = j*dy;
     }
  }
}

static void setRealZones_2d(Index_type* real_zones, const ADomain& domain)
{
  Index_type imin = domain.imin, imax = domain.imax;
  Index_type jmin = domain.jmin, jmax = domain.jmax;
  Index_type jp = domain.jp;
  Index_type j_stride = (imax - imin);
  for (Index_type j = jmin; j < jmax; j++) {
     for (Index_type i = imin; i < imax; i++) {
        Index_type iz = i + j*jp ;
        Index_type il = (i-imin) + (j-jmin)*j_stride ;
        real_zones[il] = iz;
     }
  }
}

// upstream DEL_DOT_VEC_2D.hpp (the CPU reference below; the GPU kernel is in impl/default.cu)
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

struct Data {
  Real_ptr x, y, xdot, ydot, div;
  Index_ptr real_zones;
  Real_type ptiny, half;
};

// upstream DEL_DOT_VEC_2D.cpp setUp (init order preserved)
static void setUp(Data& d, const ADomain& domain)
{
  resetDataInitCount();
  const Index_type array_length = domain.nnalls;
  allocAndInitDataConst(d.x, array_length, 0.0);
  allocAndInitDataConst(d.y, array_length, 0.0);
  allocAndInitDataConst(d.real_zones, domain.n_real_zones,
                        static_cast<Index_type>(-1));
  Real_type dx = 0.2;
  Real_type dy = 0.1;
  setMeshPositions_2d(d.x, dx, d.y, dy, domain);
  setRealZones_2d(d.real_zones, domain);
  allocAndInitData(d.xdot, array_length);
  allocAndInitData(d.ydot, array_length);
  allocAndInitDataConst(d.div, array_length, 0.0);
  d.ptiny = 1.0e-20;
  d.half = 0.5;
}

int main(int argc, char** argv)
{
  Index_type target_size = 1000*1000;  // upstream default problem size
  Index_type run_reps = 100;           // upstream default reps
  if (argc > 1) target_size = atol(argv[1]);
  if (argc > 2) run_reps = atol(argv[2]);
  // upstream setSize
  Index_type rzmax = std::sqrt((double)target_size) + 1 + std::sqrt(2.0) - 1;
  ADomain domain(rzmax, 2);
  const Index_type array_length = domain.nnalls;
  const Index_type iend = domain.n_real_zones;

  // ------------------------- GPU (upstream Base_CUDA) ----------------------
  Data g; setUp(g, domain);
  // the result buffer, separate from the input div (upstream updated div in place; the zones outside the real-zone
  // list keep their initial 0.0): poisoned (all-ones bytes, NaN) before the ROI (tools/golden), so an implementation
  // that does not write it fails the check instead of passing
  Real_ptr div_out;
  allocData(div_out, array_length);
  memset(div_out, 0xFF, array_length * sizeof(Real_type));
  Input in = {g.x, g.y, g.xdot, g.ydot, g.div, g.real_zones, g.half, g.ptiny,
              domain.jp, array_length, iend, run_reps};
  Output out = {div_out};

  GPU_CHECK(cudaFree(0));  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result is in host memory
  // [HPC-Performance-AI fix] a failed run must not exit 0: an error the implementation left pending fails it here
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaGetLastError());
  impl_release();
  hpcperf_golden_output("div", div_out, array_length, "f64");   // tools/golden: the checked output

  bool ok = true;
  if (hpcperf_skip_verify()) {
    // default (hpcperf_skip_verify() = !hpcperf_cpu_reference_enabled(), rp_common.hpp): the
    // CPU reference below (upstream Base_Seq) is skipped; correctness = the captured outputs
    // against the frozen golden reference (tools/golden).
    printf("SKIP_VERIFY\n");
  } else {
    // ------------------------ CPU (upstream Base_Seq) ------------------------
    Data c; setUp(c, domain);
    {
      Real_ptr div = c.div;
      const Real_type ptiny = c.ptiny;
      const Real_type half = c.half;
      Real_ptr x1,x2,x3,x4, y1,y2,y3,y4, fx1,fx2,fx3,fx4, fy1,fy2,fy3,fy4;
      NDSET2D(domain.jp, c.x, x1,x2,x3,x4) ;
      NDSET2D(domain.jp, c.y, y1,y2,y3,y4) ;
      NDSET2D(domain.jp, c.xdot, fx1,fx2,fx3,fx4) ;
      NDSET2D(domain.jp, c.ydot, fy1,fy2,fy3,fy4) ;
      Index_ptr real_zones = c.real_zones;
      for (Index_type irep = 0; irep < run_reps; ++irep) {
        for (Index_type ii = 0; ii < iend; ++ii ) {
          DEL_DOT_VEC_2D_BODY_INDEX;
          DEL_DOT_VEC_2D_BODY;
        }
      }
    }
    hpcperf_golden_output("div.cpu", c.div, array_length, "f64");   // the CPU reference (golden make only)

    // ------------------------------ validate ---------------------------------
    ok = compareArrays("div", c.div, div_out, array_length, 1.0e-10);
    printf("%s\n", ok ? "PASS" : "FAIL");
  }
  deallocData(div_out);
  return ok ? 0 : 1;
}
