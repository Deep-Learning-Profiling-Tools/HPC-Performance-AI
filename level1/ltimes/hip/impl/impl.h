// ltimes: the interface between the frozen driver (hip/main.cpp) and the implementation (hip/impl/default.cpp);
// ltimes_hip = main.cpp + impl/default.cpp (the CUDA source compiled as HIP through rp_common.hpp's aliases).
//
// The driver generates RAJAPerf's input in host memory, creates the device context, and then times exactly one call
// impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); the golden capture, the
// optional CPU reference check and the prints come afterwards. The implementation does the whole task in between:
// device allocation, the uploads, every one of the `reps` moment updates phi(z,g,m) += sum_d ell(m,d) * psi(z,g,d)
// (the updates accumulate) and the copy of phi into out.phi.
#ifndef HPCPERF_LTIMES_IMPL_H
#define HPCPERF_LTIMES_IMPL_H

#include "rp_common.hpp"   // Index_type, Real_type

struct Input {
  const Real_type *phi;   // num_z * num_g * num_m values, phi(z,g,m) at m + num_m*(g + num_g*z): phi before the
                          // first update (RAJAPerf: all 0.0)
  const Real_type *ell;   // num_m * num_d values, ell(m,d) at d + num_d*m
  const Real_type *psi;   // num_z * num_g * num_d values, psi(z,g,d) at d + num_d*(g + num_g*z)
  Index_type num_d;       // directions (upstream 6)
  Index_type num_g;       // groups (upstream 32)
  Index_type num_m;       // moments (upstream 25)
  Index_type num_z;       // zones (from the registered input parameter size: max((size + 96) / 192, 1))
  Index_type reps;        // how often the update is applied (registered input parameter reps)
};

struct Output {
  Real_type *phi;         // num_z * num_g * num_m values, host memory: phi after the reps updates
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
