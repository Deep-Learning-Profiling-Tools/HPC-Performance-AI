// jacobi_2d: the interface between the frozen driver (hip/main.cpp) and the implementation (hip/impl/default.cpp);
// jacobi_2d_hip = main.cpp + impl/default.cpp (the CUDA source compiled as HIP through rp_common.hpp's aliases).
//
// The driver generates RAJAPerf's input in host memory, creates the device context, and then times exactly one call
// impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); the golden capture, the
// optional CPU reference check and the prints come afterwards. The implementation does the whole task in between:
// device allocation, the uploads, every one of the `reps` repetitions (one A -> B and one B -> A sweep over the
// interior points, POLYBENCH_JACOBI_2D_BODY1 and 2) and the copy of A and B into out.
#ifndef HPCPERF_JACOBI_2D_IMPL_H
#define HPCPERF_JACOBI_2D_IMPL_H

#include "rp_common.hpp"   // Index_type, Real_type

struct Input {
  const Real_type *A;   // N * N values, row-major (element (i, j) at j + i*N): A before the first sweep
  const Real_type *B;   // N * N values: B before the first sweep (its boundary is never written)
  Index_type N;         // grid edge including the boundary (registered input parameter size)
  Index_type reps;      // repetitions of the two sweeps (registered input parameter reps; they build on each other)
};

struct Output {
  Real_type *A;         // N * N values, host memory: A after the reps repetitions
  Real_type *B;         // N * N values, host memory: B after the reps repetitions
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
