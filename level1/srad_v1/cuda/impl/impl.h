// srad_v1: the interface between the frozen driver (cuda/main.cu) and the implementation (cuda/impl/default.cu);
// srad_v1_cuda = main.cu + impl/default.cu.
//
// The driver reads the image file (502 x 458 grey levels) and resizes it to Nr x Nc in host memory, creates the device
// context, and then times exactly one call impl_run(in, out) as the region of interest (tools/timing/roi/README.md,
// Level 1 rule); the golden capture and image_out.pgm come afterwards. The implementation does the whole task in
// between: speckle reducing anisotropic diffusion (SRAD) of the image -- exp(g / 255), niter SRAD iterations with the
// statistics of the whole image (q0sqr) recomputed in every iteration and replicated borders, log(.) * 255 -- and the
// copy of the filtered image into out.image.
#ifndef HPCPERF_SRAD_V1_IMPL_H
#define HPCPERF_SRAD_V1_IMPL_H

#include "../define.c"   // fp (float); NUMBER_THREADS, the kernels' block size

struct Input {
  const fp *image;   // Nr x Nc grey levels 0..255, column-major (element (i, j) at j * Nr + i)
  int Nr;            // rows (registered input parameter)
  int Nc;            // columns (registered input parameter)
  int niter;         // SRAD iterations (registered input parameter)
  fp lambda;         // update step size (registered input parameter)
};

struct Output {
  fp *image;         // Nr x Nc filtered image (float, before any truncation), column-major, host memory
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
