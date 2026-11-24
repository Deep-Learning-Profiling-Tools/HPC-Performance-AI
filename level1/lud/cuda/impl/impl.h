// lud: the interface between the frozen driver (cuda/lud.cu) and the implementation (cuda/impl/default.cu);
// lud_cuda = lud.cu + impl/default.cu + common/common.c.
//
// The driver creates the matrix in host memory (create_matrix for -s, or the -i file), creates the device context, and
// then times exactly one call impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule);
// the capture of the factors (checked by lud_residual_check.py) and, offline only, upstream's lud_verify come
// afterwards. The implementation does the whole task in between: device allocation, the upload, the LU decomposition
// without pivoting and the copy of the packed factors into out.lu.
#ifndef HPCPERF_LUD_IMPL_H
#define HPCPERF_LUD_IMPL_H

struct Input {
  const float *m;     // matrix_dim x matrix_dim matrix A, row-major
  int matrix_dim;     // registered input parameter (-s); a multiple of the kernels' block size 16
};

struct Output {
  float *lu;          // matrix_dim x matrix_dim packed factors of A = L U, row-major, host memory: L (unit lower
                      // triangular, its diagonal not stored) strictly below the diagonal, U on and above it
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
