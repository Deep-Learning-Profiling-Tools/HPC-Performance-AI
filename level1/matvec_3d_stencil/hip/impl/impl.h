// matvec_3d_stencil: the interface between the frozen driver (hip/main.cpp) and the implementation (hip/impl/default.cpp);
// matvec_3d_stencil_hip = main.cpp + impl/default.cpp (the CUDA source compiled as HIP through rp_common.hpp's aliases).
//
// The driver generates RAJAPerf's input in host memory (x, the stored coefficient arrays of a 27-point matrix on a 3D
// mesh with ghost layers, and the list of real zones), creates the device context, and then times exactly one call
// impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); the golden capture, the
// optional CPU reference check and the prints come afterwards. The implementation does the whole task in between:
// device allocation, the uploads, every one of the `reps` products b = A x over the real zones and the copy of b into
// out.b.
#ifndef HPCPERF_MATVEC_3D_STENCIL_IMPL_H
#define HPCPERF_MATVEC_3D_STENCIL_IMPL_H

#include "rp_common.hpp"   // Index_type, Real_type

struct Input {
  const Real_type *b;            // len values: b before the first product (RAJAPerf: all 0.0)
  const Real_type *x;            // len values
  // The matrix row of zone i: b[i] = sum over the 27 neighbours i + o of coef_o[i] * x[i + o]; the coefficient arrays
  // are named [d|c|u][b|c|f][l|c|r] for the offset o = (-kp|0|+kp) + (-jp|0|+jp) + (-1|0|+1). 14 of them are stored,
  // len values each:
  const Real_type *dbl, *dbc, *dbr, *dcl, *dcc, *dcr, *dfl;
  const Real_type *dfc, *dfr, *cbl, *cbc, *cbr, *ccl, *ccc;
  // the other 13 are not (upstream setUp's pointer aliases; the matrix is symmetric, coef_o[i] = coef_-o[i + o]):
  //   ccr[i] = ccl[i+1]        cfl[i] = cbr[i-1+jp]     cfc[i] = cbc[i+jp]       cfr[i] = cbl[i+1+jp]
  //   ubl[i] = dfr[i-1-jp+kp]  ubc[i] = dfc[i-jp+kp]    ubr[i] = dfl[i+1-jp+kp]
  //   ucl[i] = dcr[i-1+kp]     ucc[i] = dcc[i+kp]       ucr[i] = dcl[i+1+kp]
  //   ufl[i] = dbr[i-1+jp+kp]  ufc[i] = dbc[i+jp+kp]    ufr[i] = dbl[i+1+jp+kp]
  const Index_type *real_zones;  // n_real_zones values: the index i of every real zone (the indirection list)
  Index_type jp;                 // zone stride in j
  Index_type kp;                 // zone stride in k
  Index_type len;                // length of b, x and the stored coefficient arrays (upstream m_zonal_array_length;
                                 // from the registered input parameter size, setSize)
  Index_type n_real_zones;       // length of real_zones
  Index_type reps;               // how often b = A x is computed (registered input parameter reps; each product
                                 // recomputes b[real_zones[ii]] from the same x and coefficients)
};

struct Output {
  Real_type *b;                  // len values, host memory: b at the real zones, in.b everywhere else
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
