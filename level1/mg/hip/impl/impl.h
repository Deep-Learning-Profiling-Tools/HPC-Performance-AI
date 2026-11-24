/*
 * mg: the interface between the frozen driver (hip/main.cpp) and the implementation (hip/impl/default.cpp);
 * mg_hip = main.cpp + impl/default.cpp (+ the NPB common files the driver uses).
 *
 * The driver sets up NPB MG's problem in host memory as NPB does before its timer (untimed in NPB): the multilevel
 * grid (setup), the zero initial approximation u (zero3) and the right-hand side v (zran3: +1 at ten and -1 at ten
 * pseudorandom points of the finest grid), the coefficients of the residual operator and of the smoother; it queries
 * and selects the device and creates its context, and then times exactly one call impl_run(in, out) as the region
 * of interest (tools/timing/roi/README.md, Level 1 rule); the verification of the residual norm against the class
 * value and NPB's result report come afterwards. The implementation does the whole task in between: the GPU set-up
 * (allocation, uploads), the initial residual and its norm, the nit V-cycles (mg3P + resid), and the L2 norm of the
 * final residual into out.
 */
#ifndef HPCPERF_MG_IMPL_H
#define HPCPERF_MG_IMPL_H

#include "npbparams.hpp"   /* the problem class: NX_DEFAULT, NY_DEFAULT, NZ_DEFAULT, NIT_DEFAULT, LM, LT_DEFAULT, NDIM1..3
                            * (compile-time input) */

#define NM (2+(1<<LM)) /* actual dimension including ghost cells for communications */
#define NV (ONE*(2+(1<<NDIM1))*(2+(1<<NDIM2))*(2+(1<<NDIM3))) /* size of rhs array */
#define NR (((NV+NM*NM+5*NM+7*LM+6)/7)*8) /* size of residual array */
#define MAXLEVEL (LT_DEFAULT+1) /* maximum number of levels */

struct Input {
	const double *u;            /* NR values: the initial approximation in NPB's multilevel layout (level k at offset
	                             * ir[k], m1[k] x m2[k] x m3[k] points with the ghost layer; the finest level lt at
	                             * offset 0): the finest level is zero (NPB's zero3), the coarser levels are not set */
	const double *v;            /* NV values: the right-hand side on the finest level (n1 x n2 x n3 points with the
	                             * ghost layer), from NPB's zran3 */
	const double *a;            /* 4 values: the coefficients of the residual operator A */
	const double *c;            /* 4 values: the coefficients of the smoother (S(a) for classes S, W, A, else S(b)) */
	const int *nx, *ny, *nz;    /* MAXLEVEL+1 values each, [k] for the levels k = 1..lt (NPB's setup): the grid
	                             * points per axis of level k */
	const int *m1, *m2, *m3;    /* the same with the two ghost points */
	const int *ir;              /* the offset of level k in u (and in the residual array) */
	int lt, lb;                 /* the finest and the coarsest level */
	int n1, n2, n3;             /* the finest level's m1, m2, m3 */
	int nit;                    /* the number of V-cycles (NIT_DEFAULT) */
	int max_threads_per_block;  /* device limits the driver queried before the ROI (NPB's setup_gpu_device): */
	int warp_size;              /* upstream's launch configuration falls back to the warp size above the maximum */
};

struct Output {
	double rnm2;                /* the L2 norm of the final residual, the value NPB verifies */
};

/* the task for one run, from in (host memory) to out (host memory); called once, inside the ROI */
void impl_run(const Input &in, Output &out);
/* frees what impl_run left allocated; called after the ROI and its device-error check */
void impl_release();

#endif
