// color_histogram: the interface between the frozen driver (cuda/main.cc + common/hist_benchmark.cc) and the
// implementation (cuda/impl/default.cu); color_histogram_cuda = the driver + impl/default.cu.
//
// The driver generates the pixels (rand_r() % num_colors from the input seed) in host memory, creates the device
// context, and then times exactly one call impl_run(in, out) as the region of interest (tools/timing/roi/README.md,
// Level 1 rule); the golden capture, the optional CPU reference check (upstream Verify) and the clean-up come
// afterwards. The implementation does the whole task in between: the histogram of the pixel colors -- device
// allocation, the upload, the counting and the copy of the histogram into out.histogram.
#ifndef HPCPERF_COLOR_HISTOGRAM_IMPL_H
#define HPCPERF_COLOR_HISTOGRAM_IMPL_H

#include <cstdint>

struct Input {
  const uint32_t *pixels;   // num_pixels colors, each in [0, num_colors), host memory
  uint32_t num_pixels;      // -x
  uint32_t num_colors;      // -n, 1 to 256 (the driver's size guard)
};

struct Output {
  uint32_t *histogram;      // num_colors counts, host memory: histogram[c] = the number of pixels of color c
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif  // HPCPERF_COLOR_HISTOGRAM_IMPL_H
