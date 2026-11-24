// pressure: the interface between the frozen driver (hip/main.cpp) and the implementation (hip/impl/default.cpp);
// pressure_hip = main.cpp + impl/default.cpp (the CUDA source compiled as HIP through rp_common.hpp's aliases).
//
// The driver generates RAJAPerf's input in host memory (the five arrays and four scalars of upstream PRESSURE's setUp,
// or the correctness-probe data), creates the device context, and then times exactly one call impl_run(in, out) as
// the region of interest (tools/timing/roi/README.md, Level 1 rule); the golden capture, the optional CPU reference
// check and the prints come afterwards. The implementation does the whole task in between: device allocation, the
// uploads, every one of the `reps` repetitions of the two update steps (PRESSURE_BODY1 and 2; each repetition
// recomputes bvc and p_new from the same inputs) and the copy of p_new and bvc into out.
#ifndef HPCPERF_PRESSURE_IMPL_H
#define HPCPERF_PRESSURE_IMPL_H

#include "rp_common.hpp"   // Index_type, Real_type

struct Input {
  // size values each
  const Real_type *compression;
  const Real_type *bvc;          // bvc before the first repetition (overwritten by step 1)
  const Real_type *p_new;        // p_new before the first repetition (RAJAPerf: all 0.0; overwritten by step 2)
  const Real_type *e_old;
  const Real_type *vnewc;
  Real_type cls;
  Real_type p_cut;
  Real_type pmin;
  Real_type eosvmax;
  Index_type size;               // array length (registered input parameter)
  Index_type reps;               // how often the two steps run in sequence (registered input parameter)
};

struct Output {
  Real_type *p_new;              // size values, host memory: p_new after the reps repetitions
  Real_type *bvc;                // size values, host memory: bvc after the reps repetitions
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
