// daxpy: the interface between the frozen driver (hip/main.cpp) and the implementation (hip/impl/default.cpp);
// daxpy_hip = main.cpp + impl/default.cpp (the CUDA source compiled as HIP through rp_common.hpp's aliases).
//
// The driver generates RAJAPerf's input in host memory, creates the device context, and then times exactly one call
// impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); the golden capture, the
// optional CPU reference check and the prints come afterwards. The implementation does the whole task in between:
// device allocation, the uploads, every one of the `reps` updates y += a * x and the copy of y into out.y.
#ifndef HPCPERF_DAXPY_IMPL_H
#define HPCPERF_DAXPY_IMPL_H

#include "rp_common.hpp"   // Index_type, Real_type

struct Input {
  const Real_type *y;   // size values: y before the first update (RAJAPerf: all 0.0)
  const Real_type *x;   // size values
  Real_type a;          // the scalar
  Index_type size;      // vector length (registered input parameter)
  Index_type reps;      // how often y += a * x is applied (registered input parameter; the updates accumulate)
};

struct Output {
  Real_type *y;         // size values: y after the reps updates, host memory
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
