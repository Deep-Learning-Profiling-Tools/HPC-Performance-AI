// floyd_warshall: the interface between the frozen driver (hip/main.cpp) and the implementation (hip/impl/default.cpp);
// floyd_warshall_hip = main.cpp + impl/default.cpp (the CUDA source compiled as HIP through rp_common.hpp's aliases).
//
// The task (redefined 2026-11-29, the user's decision): the all-pairs shortest-path matrix of the N x N non-negative
// weights pin by Floyd-Warshall -- N steps, step k computes D_k(i,j) = min(D_{k-1}(i,j), D_{k-1}(i,k) + D_{k-1}(k,j))
// from D_{k-1} (D_{-1} = pin; POLYBENCH_FLOYD_WARSHALL_BODY with pin = D_{k-1}, pout = D_k). Upstream relaxed the same
// pin N times. The driver generates the weights in host memory, creates the device context, and then times exactly
// one call impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); the golden capture,
// the optional CPU reference check and the prints come afterwards. The implementation does the whole task in between:
// device allocation, the upload, the N steps (per repetition) and the copy of D_{N-1} into out.pout.
#ifndef HPCPERF_FLOYD_WARSHALL_IMPL_H
#define HPCPERF_FLOYD_WARSHALL_IMPL_H

#include "rp_common.hpp"   // Index_type, Real_type

struct Input {
  const Real_type *pin;    // N * N values, row-major (element (i, j) at j + i*N): the edge weights, all >= 0
  Index_type N;            // matrix edge (registered input parameter size)
  Index_type reps;         // repetitions of the whole task, each from pin (registered input parameter reps, 1: a
                           // pure repetition)
};

struct Output {
  Real_type *pout;         // N * N values, host memory: the shortest-path matrix D_{N-1}
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
