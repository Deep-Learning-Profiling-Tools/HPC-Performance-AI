/*
 * cg: the interface between the frozen driver (hip/main.cpp) and the implementation (hip/impl/default.cpp);
 * cg_hip = main.cpp + impl/default.cpp (+ the NPB common files the driver uses).
 *
 * The driver generates NPB CG's sparse matrix (makea, untimed in NPB) in host memory, queries and selects the device
 * and creates its context, and then times exactly one call impl_run(in, out) as the region of interest
 * (tools/timing/roi/README.md, Level 1 rule); the per-iteration report, the verification of zeta against the class
 * value and NPB's result report come afterwards. The implementation does the whole task in between: the start
 * vectors, the GPU set-up (allocation, uploads), the NITER iterations of the inverse power method (each one conjugate
 * gradient solve of cgitmax = 25 steps) with their host-side reductions, and the per-iteration ||r|| and zeta into out.
 */
#ifndef HPCPERF_CG_IMPL_H
#define HPCPERF_CG_IMPL_H

#include "npbparams.hpp"   /* the problem class: NA, NONZER, NITER, SHIFT, RCOND (compile-time input) */

#define NZ (NA*(NONZER+1)*(NONZER+1))
#define NAZ (NA*(NONZER+1))

struct Input {
	const int *colidx;          /* NZ entries: column indices of the CSR matrix from makea, shifted to local (0-based) */
	const int *rowstr;          /* NA+1 row pointers; rows j have entries rowstr[j] .. rowstr[j+1]-1 */
	const double *a;            /* NZ entries: the matrix values */
	int max_threads_per_block;  /* device limits the driver queried before the ROI (NPB's setup_gpu_device): */
	int warp_size;              /* upstream's launch configuration falls back to the warp size above the maximum */
};

struct Output {
	double *rnorm;              /* NITER values: ||r|| = ||x - A.z|| of each outer iteration, host memory */
	double *zeta;               /* NITER values: zeta = SHIFT + 1/(x.z) of each outer iteration; zeta[NITER-1] is
	                             * the result NPB verifies */
};

/* the task for one run, from in (host memory) to out (host memory); called once, inside the ROI */
void impl_run(const Input &in, Output &out);
/* frees what impl_run left allocated; called after the ROI and its device-error check */
void impl_release();

#endif
