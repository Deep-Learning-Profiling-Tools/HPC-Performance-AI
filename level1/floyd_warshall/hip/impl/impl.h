// floyd_warshall: the interface between the frozen driver (hip/main.cpp) and the implementation (hip/impl/default.cpp);
// floyd_warshall_hip = main.cpp + impl/default.cpp (the CUDA source compiled as HIP through rp_common.hpp's aliases).
//
// The driver generates RAJAPerf's input in host memory, creates the device context, and then times exactly one call
// impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); the golden capture, the
// optional CPU reference check and the prints come afterwards. The implementation does the whole task in between:
// device allocation, the uploads, every one of the `reps` x N relaxation steps (POLYBENCH_FLOYD_WARSHALL_BODY, k =
// 0 .. N-1 per repetition) and the copy of pout into out.pout.
#ifndef HPCPERF_FLOYD_WARSHALL_IMPL_H
#define HPCPERF_FLOYD_WARSHALL_IMPL_H

#include "rp_common.hpp"   // Index_type, Real_type

struct Input {
  const Real_type *pin;    // N * N values, row-major (element (i, j) at j + i*N): the path lengths
  const Real_type *pout;   // N * N values: pout before the first step (RAJAPerf: all 0.0)
  Index_type N;            // matrix edge (registered input parameter size)
  Index_type reps;         // repetitions of the k = 0 .. N-1 sweep (registered input parameter reps)
};

struct Output {
  Real_type *pout;         // N * N values, host memory: pout after the reps x N steps
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
