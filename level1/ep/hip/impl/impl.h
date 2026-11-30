/*
 * ep: the interface between the frozen driver (hip/main.cpp) and the implementation (hip/impl/default.cpp);
 * ep_hip = main.cpp + impl/default.cpp (+ the NPB common files: the driver's report, randlc for both).
 *
 * EP has no input data: NPB generates its 2^(M+1) uniform pseudorandom numbers inside the timed computation (the
 * linear congruential generator of NPB from the fixed seed S with the multiplier A), so the driver only queries and
 * selects the device and creates its context, and then times exactly one call impl_run(in, out) as the region of
 * interest (tools/timing/roi/README.md, Level 1 rule); the verification of the sums against the class values and
 * NPB's result report come afterwards. The implementation does the whole task in between: the multiplier of the
 * per-thread seeds, the GPU set-up (allocation), the generation of the gaussian pairs by acceptance-rejection with
 * their per-block sums and counts, the copy of those to the host and their host reduction.
 */
#ifndef HPCPERF_EP_IMPL_H
#define HPCPERF_EP_IMPL_H

#include "npbparams.hpp"   /* the problem class: M (2^(M+1) random numbers, 2^M pairs) (compile-time input) */

#define NQ (10)            /* the number of square annuli the gaussian pairs are counted in */

struct Input {
	int max_threads_per_block;  /* device limits the driver queried before the ROI (NPB's setup_gpu_device): */
	int warp_size;              /* upstream's launch configuration falls back to the warp size above the maximum */
};

struct Output {
	double *q;                  /* NQ values, host memory: q[l] = the number of gaussian pairs (X, Y) with
	                             * l <= max(|X|, |Y|) < l+1 */
	double sx;                  /* the sum of all X */
	double sy;                  /* the sum of all Y */
	double gc;                  /* the number of gaussian pairs, the sum of q */
};

/* the task for one run, from nothing but the class to out (host memory); called once, inside the ROI */
void impl_run(const Input &in, Output &out);
/* frees what impl_run left allocated; called after the ROI and its device-error check */
void impl_release();

#endif
