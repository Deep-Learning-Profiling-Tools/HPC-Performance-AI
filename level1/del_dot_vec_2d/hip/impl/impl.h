// del_dot_vec_2d: the interface between the frozen driver (hip/main.cpp) and the implementation (hip/impl/default.cpp);
// del_dot_vec_2d_hip = main.cpp + impl/default.cpp (the CUDA source compiled as HIP through rp_common.hpp's aliases).
//
// The driver generates RAJAPerf's input in host memory (the node coordinates and the vector field of a 2D mesh with
// ghost layers, and the list of real zones), creates the device context, and then times exactly one call
// impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); the golden capture, the
// optional CPU reference check and the prints come afterwards. The implementation does the whole task in between:
// device allocation, the uploads, every one of the `reps` evaluations of the divergence over the real zones and the
// copy of div into out.div.
#ifndef HPCPERF_DEL_DOT_VEC_2D_IMPL_H
#define HPCPERF_DEL_DOT_VEC_2D_IMPL_H

#include "rp_common.hpp"   // Index_type, Real_type

struct Input {
  const Real_type *x;            // array_length values: node x coordinates (row stride jp, ghost layers included)
  const Real_type *y;            // array_length values: node y coordinates
  const Real_type *xdot;         // array_length values: x component of the vector field at the nodes
  const Real_type *ydot;         // array_length values: y component of the vector field at the nodes
  const Real_type *div;          // array_length values: div before the first evaluation (RAJAPerf: all 0.0)
  const Index_type *real_zones;  // n_real_zones values: the index i of every real zone (the indirection list)
  Real_type half;                // 0.5
  Real_type ptiny;               // 1.0e-20, added to the zone area
  Index_type jp;                 // node row stride: the corners of zone i are the nodes i, i+1, i+1+jp, i+jp
  Index_type array_length;       // length of x, y, xdot, ydot, div (from the registered input parameter size, setSize)
  Index_type n_real_zones;       // length of real_zones
  Index_type reps;               // how often div is evaluated (registered input parameter reps; each evaluation
                                 // recomputes div[real_zones[ii]] from the same x, y, xdot, ydot)
};

struct Output {
  Real_type *div;                // array_length values, host memory: div at the real zones, in.div everywhere else
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
