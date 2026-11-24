// adam: the interface between the frozen driver (cuda/main.cu) and the implementation (cuda/impl/default.cu);
// adam_cuda = main.cu + impl/default.cu.
//
// The driver generates upstream's vectors in host memory, creates the device context, and then times exactly one call
// impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); the golden capture, the
// optional CPU reference check and the prints come afterwards. The implementation does the whole task in between:
// device allocation, the uploads, the `repeat` applications of the Adam update (each runs the time steps
// t = 1..time_step on every element; m, v and p carry over from one application to the next) and the copy of p into
// out.p.
#ifndef HPCPERF_ADAM_IMPL_H
#define HPCPERF_ADAM_IMPL_H

#include "reference.h"   // adamMode_t (common/; the CPU reference template in it is not instantiated here)

struct Input {
  const float *m;       // vector_size values: the first moments before the first update
  const float *v;       // vector_size values: the second moments before the first update
  const float *g;       // vector_size values: the gradients (the same in every step)
  const float *p;       // vector_size values: the parameters before the first update
  int vector_size;      // vector length (registered input parameter)
  int time_step;        // time steps t = 1..time_step per application (registered input parameter)
  int repeat;           // how often the update is applied (registered input parameter; the applications accumulate)
  float beta1, beta2, eps, grad_scale, step_size, decay;   // upstream's constants
  adamMode_t mode;      // upstream: ADAM_MODE_0 (eps under the square root)
};

struct Output {
  float *p;             // vector_size values: the parameters after all applications, host memory
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
