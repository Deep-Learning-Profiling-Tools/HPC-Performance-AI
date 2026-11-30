// gaussian_elimination: the interface between the frozen driver (cuda/gaussian.cu) and the implementation
// (cuda/impl/default.cu); gaussian_elimination_cuda = gaussian.cu + impl/default.cu.
//
// The driver reads the system A x = b from the file (-f) or generates it (-s: upstream's Toeplitz matrix, b = 1) in
// host memory, creates the device context, and then times exactly one call impl_run(in, out) as the region of interest
// (tools/timing/roi/README.md, Level 1 rule); the printed matrices (unless -q) and the printed solution, which
// verify.py checks, come afterwards. The implementation does the whole task in between: Gaussian elimination without
// pivoting (the multipliers into out.m, the upper triangular matrix into out.a, the transformed right-hand side into
// out.b) and the back substitution of the solution into out.x.
#ifndef HPCPERF_GAUSSIAN_ELIMINATION_IMPL_H
#define HPCPERF_GAUSSIAN_ELIMINATION_IMPL_H

struct Input {
  const float *a;    // Size x Size matrix A, row-major
  const float *b;    // Size values: the right-hand side
  int Size;          // the order of the system (registered input parameter, or the file's)
};

struct Output {      // all host memory; m, a and b are printed by the driver (verbose mode), x is checked
  float *m;          // Size x Size multipliers: m[i][t] = a[i][t] / a[t][t] of elimination step t below the diagonal,
                     // 0 elsewhere
  float *a;          // Size x Size: A after the elimination (upper triangular part; below it as the steps leave it)
  float *b;          // Size values: b after the elimination
  float *x;          // Size values: the solution of A x = b
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
