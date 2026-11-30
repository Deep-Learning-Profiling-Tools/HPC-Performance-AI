/*
 * ft: the interface between the frozen driver (cuda/main.cu) and the implementation (cuda/impl/default.cu);
 * ft_cuda = main.cu + impl/default.cu (+ the NPB common files: the driver's report and verification, randlc for the
 * implementation).
 *
 * FT has no input data, and NPB FT times all of its operations, the generation of its initial conditions included:
 * the driver only sets the iteration count and prints the header (NPB's setup), queries and selects the device and
 * creates its context, and then times exactly one call impl_run(in, out) as the region of interest
 * (tools/timing/roi/README.md, Level 1 rule); the per-iteration checksums, their verification against the class
 * values and NPB's result report come afterwards. The implementation does the whole task in between: the GPU set-up
 * (allocation), the index map (the twiddle factors of the time evolution), the initial conditions (NPB's
 * pseudorandom numbers), the FFT tables, the forward 3-D FFT, the NITER_DEFAULT iterations of evolve / inverse 3-D
 * FFT / checksum, and the checksums copied to out.
 */
#ifndef HPCPERF_FT_IMPL_H
#define HPCPERF_FT_IMPL_H

#include "npbparams.hpp"   /* the problem class: NX, NY, NZ, NTOTAL, MAXDIM, NITER_DEFAULT (compile-time input) */

/* dcomplex: NPB's complex type { double real, imag; } (common/npb-CPP.hpp), which the including file has included
 * before this header */

struct Input {
	int max_threads_per_block;  /* device limits the driver queried before the ROI (NPB's setup_gpu_device): */
	int warp_size;              /* upstream's launch configuration falls back to the warp size above the maximum */
};

struct Output {
	dcomplex *sums;             /* NITER_DEFAULT+1 values, host memory: sums[it] = the checksum of iteration it
	                             * (1..NITER_DEFAULT; 1024 elements of the solution summed and divided by NTOTAL),
	                             * the values NPB verifies; sums[0] is not a checksum */
};

/* the task for one run, from nothing but the class to out (host memory); called once, inside the ROI */
void impl_run(const Input &in, Output &out);
/* frees what impl_run left allocated; called after the ROI and its device-error check */
void impl_release();

#endif
