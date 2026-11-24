// fdtd_2d: the interface between the frozen driver (hip/main.cpp) and the implementation (hip/impl/default.cpp);
// fdtd_2d_hip = main.cpp + impl/default.cpp (the CUDA source compiled as HIP through rp_common.hpp's aliases).
//
// The driver generates RAJAPerf's input in host memory (the three fields and the source term fict), creates the
// device context, and then times exactly one call impl_run(in, out) as the region of interest
// (tools/timing/roi/README.md, Level 1 rule); the golden capture, the optional CPU reference check and the prints come
// afterwards. The implementation does the whole task in between: device allocation, the uploads, every one of the
// `reps` time steps (the four updates POLYBENCH_FDTD_2D_BODY1..4) and the copy of hz, ex and ey into out.
#ifndef HPCPERF_FDTD_2D_IMPL_H
#define HPCPERF_FDTD_2D_IMPL_H

#include "rp_common.hpp"   // Index_type, Real_type

struct Input {
  // the fields: nx * ny values each, row-major (element (i, j) at j + i*ny)
  const Real_type *hz;    // hz before the first step (RAJAPerf: all 0.0)
  const Real_type *ex;    // ex before the first step
  const Real_type *ey;    // ey before the first step
  const Real_type *fict;  // tsteps values: the source term; step s sets row 0 of ey to fict[s mod tsteps]
  Index_type nx;          // grid rows (registered input parameter size; nx = ny = size)
  Index_type ny;          // grid columns
  Index_type tsteps;      // length of fict (upstream m_tsteps = 40)
  Index_type reps;        // number of time steps (registered input parameter reps; the steps build on each other)
};

struct Output {
  Real_type *hz;          // nx * ny values, host memory: the fields after the reps time steps
  Real_type *ex;
  Real_type *ey;
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
