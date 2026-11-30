// bilateral_filter: the frozen DRIVER (HeCBench bilateral-cuda). It generates the image in host memory (srand(123),
// rand() % 256), creates the device context and times the three calls of the implementation (cuda/impl/default.cu,
// interface cuda/impl/impl.h; one per filter radius 3, 6, 9) as one region of interest; then the device-error check,
// the golden capture of the three filtered images, the optional CPU reference and the prints. Upstream generated the
// image after the device allocation (input provision that the ROI had to exclude) and timed each radius with its own
// chrono timer; here the image exists before the ROI and the ROI is the only measured time. An optional sixth argument
// <radius> (3, 6 or 9; 2026-11-24, the filter radius as a problem parameter of the size tiers) filters with that radius
// only; without it all three, in upstream's order.
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include <cuda.h>
#include "reference.h"
#include "impl/impl.h"

// HPC-Performance-AI correctness switch. The host-side CPU reference below runs ONLY on an
// explicit offline request (HPCPERF_CPU_REFERENCE=1; tools/golden/hpcperf_golden.py make uses it
// once to validate the frozen golden reference); by default it is skipped and correctness is
// judged by comparing the captured output (hpcperf_golden_output, HPCPERF_GOLDEN_DUMP) with the
// frozen B200 golden reference (tools/golden). No kernel, data initialization, tolerance or
// algorithm is touched.
static bool hpcperf_skip_verify() {
  return !hpcperf_cpu_reference_enabled();
}

// [HPC-Performance-AI fix] a failed run must not exit 0: the implementation's device calls are unchecked (as
// upstream's), so an allocation, launch or copy error is still pending after the ROI's END; checked there
static void hpcperf_check_device(const char *where) {
  cudaError_t hpcperf_err = cudaDeviceSynchronize();
  if (hpcperf_err == cudaSuccess) hpcperf_err = cudaGetLastError();
  if (hpcperf_err != cudaSuccess) {
    fprintf(stderr, "CUDA error after %s: %s\n", where, cudaGetErrorString(hpcperf_err));
    exit(1);
  }
}

//
// reference https://en.wikipedia.org/wiki/Bilateral_filter
//
int main(int argc, char *argv[]) {

  if (argc != 6 && argc != 7) {
    printf("Usage: %s <image width> <image height> <intensity> <spatial> <repeat>"
           " [<radius: 3, 6 or 9; default all three>]\n", argv[0]);
    return 1;
  }

  // image dimensions
  int w = atoi(argv[1]);
  int h = atoi(argv[2]);
  const int img_size = w*h;

   // As the range parameter increases, the bilateral filter gradually
   // approaches Gaussian convolution more closely because the range
   // Gaussian widens and flattens, which means that it becomes nearly
   // constant over the intensity interval of the image.
  float variance_I = atof(argv[3]);

   // As the spatial parameter increases, the larger features get smoothened.
  float variance_spatial = atof(argv[4]);

  // square of the height of the curve peak
  float a_square = 0.5f / (variance_I * (float)M_PI);

  int repeat = atoi(argv[5]);

  // [HPC-Performance-AI] the filter radius is a problem parameter (size tiers, 2026-11-24): a sixth argument 3, 6 or 9
  // filters with that radius only (its impl_run call, its golden capture, its CPU reference); without it all three, as
  // upstream. Another radius and an image whose pixel count the int image code cannot hold are refused (exit 2).
  const int radius = (argc == 7) ? atoi(argv[6]) : 0;
  if (argc == 7 && radius != 3 && radius != 6 && radius != 9) {
    fprintf(stderr, "error: radius %s refused: expected 3, 6 or 9\n", argv[6]);
    exit(2);
  }
  if (w < 1 || h < 1 || (long long) w * h > INT_MAX) {
    fprintf(stderr, "error: image %s x %s refused: need width >= 1, height >= 1 and width * height <= %d\n",
            argv[1], argv[2], INT_MAX);
    exit(2);
  }
  const bool run_r3 = radius == 0 || radius == 3;
  const bool run_r6 = radius == 0 || radius == 6;
  const bool run_r9 = radius == 0 || radius == 9;

  float *h_src = (float*) malloc (img_size * sizeof(float));
  // device results, one per selected radius
  float *h_dst_r3 = run_r3 ? (float*) malloc (img_size * sizeof(float)) : NULL;
  float *h_dst_r6 = run_r6 ? (float*) malloc (img_size * sizeof(float)) : NULL;
  float *h_dst_r9 = run_r9 ? (float*) malloc (img_size * sizeof(float)) : NULL;
  // host results
  float *r_dst = (float*) malloc (img_size * sizeof(float));

  // Input provision: the image
  srand(123);
  for (int i = 0; i < img_size; i++)
    h_src[i] = rand() % 256;

  // tools/golden: the result buffers are poisoned (all-ones bytes, NaN) before the ROI, so an implementation that does
  // not write one fails the check instead of passing on stale memory
  if (run_r3) memset(h_dst_r3, 0xFF, img_size * sizeof(float));
  if (run_r6) memset(h_dst_r6, 0xFF, img_size * sizeof(float));
  if (run_r9) memset(h_dst_r9, 0xFF, img_size * sizeof(float));
  Input in = {h_src, w, h, a_square, variance_I, variance_spatial, repeat};
  Output out_r3 = {h_dst_r3};
  Output out_r6 = {h_dst_r6};
  Output out_r9 = {h_dst_r9};

  cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the selected radii (default: all three)
  if (run_r3) impl_run(in, 3, out_r3);
  if (run_r6) impl_run(in, 6, out_r6);
  if (run_r9) impl_run(in, 9, out_r9);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the selected filtered images are in host memory
  hpcperf_check_device("the filters");  // [HPC-Performance-AI fix] a failed run must not exit 0
  impl_release();

  if (run_r3)
  hpcperf_golden_output("dst.r3", h_dst_r3, img_size, "f32");   // tools/golden: the checked output of the 3x3 filter

  // verify (HPCPERF_CPU_REFERENCE=1 only, golden make; default: the captured outputs against the
  // frozen golden reference, tools/golden)
  bool ok = true;
  if (run_r3 && !hpcperf_skip_verify()) {
  reference<3>(h_src, r_dst, w, h, a_square, variance_I, variance_spatial);
  hpcperf_golden_output("dst.r3.cpu", r_dst, img_size, "f32");   // the CPU reference (golden make only)
  for (int i = 0; i < w*h; i++) {
    if (fabsf(r_dst[i] - h_dst_r3[i]) > 1e-3) {
      ok = false;
      break;
    }
  }
  }

  if (run_r6)
  hpcperf_golden_output("dst.r6", h_dst_r6, img_size, "f32");   // tools/golden: the checked output of the 6x6 filter

  if (run_r6 && !hpcperf_skip_verify()) {
  reference<6>(h_src, r_dst, w, h, a_square, variance_I, variance_spatial);
  hpcperf_golden_output("dst.r6.cpu", r_dst, img_size, "f32");   // the CPU reference (golden make only)
  for (int i = 0; i < w*h; i++) {
    if (fabsf(r_dst[i] - h_dst_r6[i]) > 1e-3) {
      ok = false;
      break;
    }
  }
  }

  if (run_r9)
  hpcperf_golden_output("dst.r9", h_dst_r9, img_size, "f32");   // tools/golden: the checked output of the 9x9 filter

  if (run_r9 && !hpcperf_skip_verify()) {
  reference<9>(h_src, r_dst, w, h, a_square, variance_I, variance_spatial);
  hpcperf_golden_output("dst.r9.cpu", r_dst, img_size, "f32");   // the CPU reference (golden make only)
  for (int i = 0; i < w*h; i++) {
    if (fabsf(r_dst[i] - h_dst_r9[i]) > 1e-3) {
      ok = false;
      break;
    }
  }
  }
  printf("%s\n", hpcperf_skip_verify() ? "SKIP_VERIFY" : (ok ? "PASS" : "FAIL"));

  free(h_dst_r3);
  free(h_dst_r6);
  free(h_dst_r9);
  free(r_dst);
  free(h_src);
  return 0;
}
