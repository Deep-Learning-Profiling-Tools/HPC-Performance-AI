// mat_mat_shared: the interface between the frozen driver (hip/main.cpp) and the implementation (hip/impl/default.cpp);
// mat_mat_shared_hip = main.cpp + impl/default.cpp (the CUDA source compiled as HIP through rp_common.hpp's aliases).
//
// The driver generates RAJAPerf's input in host memory (or the correctness-probe data), creates the device context,
// and then times exactly one call impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1
// rule); the golden capture, the optional CPU reference check and the prints come afterwards. The implementation does
// the whole task in between: device allocation, the uploads, every one of the `reps` products C = A * B (each
// recomputes C from the same A and B) and the copy of C into out.C.
#ifndef HPCPERF_MAT_MAT_SHARED_IMPL_H
#define HPCPERF_MAT_MAT_SHARED_IMPL_H

#include "rp_common.hpp"   // Index_type, Real_type

struct Input {
  const Real_type *A;   // N * N values, row-major (element (row, col) at col + row*N)
  const Real_type *B;   // N * N values, row-major
  const Real_type *C;   // N * N values: C before the first product (RAJAPerf: all 0.0)
  Index_type N;         // matrix edge (registered input parameter size)
  Index_type reps;      // how often C = A * B is computed (registered input parameter reps)
};

struct Output {
  Real_type *C;         // N * N values, host memory: C = A * B, row-major
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
