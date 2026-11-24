// energy: the interface between the frozen driver (hip/main.cpp) and the implementation (hip/impl/default.cpp);
// energy_hip = main.cpp + impl/default.cpp (the CUDA source compiled as HIP through rp_common.hpp's aliases).
//
// The driver generates RAJAPerf's input in host memory (the 15 arrays and four scalars of upstream ENERGY's setUp, or
// the correctness-probe data), creates the device context, and then times exactly one call impl_run(in, out) as the
// region of interest (tools/timing/roi/README.md, Level 1 rule); the golden capture, the optional CPU reference check
// and the prints come afterwards. The implementation does the whole task in between: device allocation, the uploads,
// every one of the `reps` repetitions of the six update steps (ENERGY_BODY1..6) and the copy of e_new and q_new into
// out.
#ifndef HPCPERF_ENERGY_IMPL_H
#define HPCPERF_ENERGY_IMPL_H

#include "rp_common.hpp"   // Index_type, Real_type

struct Input {
  // size values each
  const Real_type *e_new;          // e_new before the first repetition (RAJAPerf: all 0.0)
  const Real_type *e_old;
  const Real_type *delvc;
  const Real_type *p_new;
  const Real_type *p_old;
  const Real_type *q_new;          // q_new before the first repetition (RAJAPerf: all 0.0)
  const Real_type *q_old;
  const Real_type *work;
  const Real_type *compHalfStep;
  const Real_type *pHalfStep;
  const Real_type *bvc;
  const Real_type *pbvc;
  const Real_type *ql_old;
  const Real_type *qq_old;
  const Real_type *vnewc;
  Real_type rho0;
  Real_type e_cut;
  Real_type emin;
  Real_type q_cut;
  Index_type size;                 // array length (registered input parameter size)
  Index_type reps;                 // how often the six steps run in sequence (registered input parameter reps)
};

struct Output {
  Real_type *e_new;                // size values, host memory: e_new after the reps repetitions
  Real_type *q_new;                // size values, host memory: q_new after the reps repetitions
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
