// bilateral_filter: the interface between the frozen driver (cuda/main.cu) and the implementation
// (cuda/impl/default.cu, the only one; executable bilateral_filter_cuda).
//
// The task of one run (HeCBench bilateral): the bilateral filter of one w x h float image with the three window radii
// R = 3, 6, 9 (window (2R+1) x (2R+1), edges mirrored; weight a_square * exp(-(spatial distance^2) / (2 variance_spatial)
// - (intensity difference^2) / (2 variance_I)), result = sum(weight * I) / sum(weight); common/reference.h), each
// filter applied `repeat` times; with the driver's sixth argument <radius> (the size tiers' problem parameter,
// 2026-11-24) only that radius. The driver generates the image in host memory, creates the device context, and then
// times the calls impl_run(in, 3, out_r3), impl_run(in, 6, out_r6), impl_run(in, 9, out_r9) of the selected radii,
// in this order and with the same in, as one region of interest (tools/timing/roi/README.md, Level 1 rule); the
// device-error check, the golden capture, the optional CPU reference and the prints come afterwards. An implementation
// does the whole task in between: device allocation, the upload of the image, the `repeat` filter passes of every
// selected radius and the copy of each filtered image into its out.dst. It may keep device state from one call to the next (upstream allocates and uploads
// once, in the first call); impl_release frees it.
#ifndef HPCPERF_BILATERAL_FILTER_IMPL_H
#define HPCPERF_BILATERAL_FILTER_IMPL_H

struct Input {
  const float *src;        // w x h pixels, row-major, host memory; integer values 0..255
  int w;                   // image width (registered input parameter)
  int h;                   // image height (registered input parameter)
  float a_square;          // 0.5 / (variance_I * pi): the square of the height of the curve peak
  float variance_I;        // intensity (range) variance (registered input parameter `intensity`)
  float variance_spatial;  // spatial (domain) variance (registered input parameter `spatial`)
  int repeat;              // how often each filter is applied (registered input parameter; every pass recomputes the
                           // filtered image from src, the result is the last)
};

struct Output {
  float *dst;              // w x h filtered pixels, row-major, host memory
};

// the filter of radius `radius` (3, 6 or 9) from in (host memory) to out (host memory); the driver calls the selected
// radii (all three by default) in the order 3, 6, 9, inside one ROI
void impl_run(const Input &in, int radius, Output &out);
// frees what the impl_run calls left allocated; called after the ROI and its device-error check
void impl_release();

#endif
