// background_subtraction: the frozen DRIVER (HeCBench background-subtract-cuda). It generates the initial background
// and threshold and every frame of the synthetic video in host memory (mt19937(123), in upstream's order), creates the
// device context and times one call of the linked implementation (cuda/impl/<version>.cu, interface cuda/impl/impl.h)
// as the region of interest; then the device-error check, the golden capture of Tn and Bn, the optional CPU reference
// and the prints. Upstream generated each frame inside its frame loop, after the device set-up (input provision that
// the ROI had to exclude); here all frames exist before the ROI and the ROI has no excludes. One executable per
// version (background_subtraction_<version>_cuda): upstream's `merge` argument chose between its two implementations
// of the same task at run time -- they are the versions `split` (findMovingPixels + updateBackground +
// updateThreshold, upstream's merge = 0) and `merged` (the fused kernel merge, upstream's merge = 1) since 2026-11-24.
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <random>
#include <errno.h>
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

// [HPC-Performance-AI, size tiers 2026-11-24] a strictly parsed integer argument in [lo, hi]; anything else is refused
// with a message and exit 2 (never clamped)
static int hpcperf_parse_int(const char *s, const char *what, long lo, long hi) {
  char *end = NULL;
  errno = 0;
  const long v = strtol(s, &end, 10);
  if (errno != 0 || end == s || *end != '\0' || v < lo || v > hi) {
    fprintf(stderr, "error: %s '%s' refused: must be an integer in [%ld, %ld]\n", what, s, lo, hi);
    exit(2);
  }
  return (int)v;
}

int main(int argc, char* argv[]) {
  // [HPC-Performance-AI, versions 2026-11-24] upstream's third argument <merge> selected the implementation; it is the
  // linked version now (background_subtraction_split_* = merge 0, background_subtraction_merged_* = merge 1), so the
  // arguments are <image width> <image height> <repeat>. Upstream's four-argument form is a usage error (exit 1, as
  // upstream's usage error), never reinterpreted.
  if (argc != 4) {
    printf("Usage: %s <image width> <image height> <repeat>\n", argv[0]);
    return 1;
  }

  // [HPC-Performance-AI, size tiers 2026-11-24] width and height >= 1 and repeat >= 0 (upstream's atoi accepted
  // anything); the pixel count is an int (imgSize) and the implementations' grid (imgSize + 255) / 256 is computed in
  // int, so width * height must not exceed INT_MAX - 255: a larger frame is refused (exit 2)
  const int width = hpcperf_parse_int(argv[1], "image width", 1, INT_MAX);
  const int height = hpcperf_parse_int(argv[2], "image height", 1, INT_MAX);
  const int repeat = hpcperf_parse_int(argv[3], "repeat", 0, INT_MAX);
  if ((long long)width * height > (long long)INT_MAX - 255) {
    fprintf(stderr, "error: frame %d x %d refused: width * height must not exceed %d (int pixel count)\n",
            width, height, INT_MAX - 255);
    exit(2);
  }

  const int imgSize = width * height;
  const size_t imgSize_bytes = imgSize * sizeof(unsigned char);
  // Input provision: every frame of the run in one host buffer (repeat x imgSize bytes, 3.4 GB for the largest
  // registered input, the size tier l w8192-h4096-r102)
  const size_t num_frames = repeat > 0 ? (size_t)repeat : 0;
  unsigned char *frames = (unsigned char*) malloc (num_frames * imgSize_bytes);
  if (frames == NULL && num_frames * imgSize_bytes != 0) {
    fprintf(stderr, "error: cannot allocate %zu bytes of host memory for the %zu frames\n",
            num_frames * imgSize_bytes, num_frames);
    exit(1);
  }
  unsigned char *Bn0 = (unsigned char*) malloc (imgSize_bytes);
  unsigned char *Tn0 = (unsigned char*) malloc (imgSize_bytes);
  unsigned char *Bn = (unsigned char*) malloc (imgSize_bytes);
  unsigned char *Bn_ref = (unsigned char*) malloc (imgSize_bytes);
  unsigned char *Tn = (unsigned char*) malloc (imgSize_bytes);
  unsigned char *Tn_ref = (unsigned char*) malloc (imgSize_bytes);

  // the initial background and threshold (also the CPU reference's starting state)
  std::mt19937 generator( 123 );
  std::uniform_int_distribution<int> distribute( 0, 255 );

  for (int j = 0; j < imgSize; j++) {
    Bn_ref[j] = Bn0[j] = distribute(generator);
    Tn_ref[j] = Tn0[j] = 128;
  }

  // synthetic frame generation (a camera in real use): frame i from the same generator, in frame order -- the
  // values upstream drew at the start of iteration i of its frame loop
  for (size_t i = 0; i < num_frames; i++) {
    unsigned char *Img = frames + i * imgSize;
    for (int j = 0; j < imgSize; j++) {
      Img[j] = distribute(generator);
    }
  }

  // tools/golden: the result buffers are poisoned (all-ones bytes) before the ROI, so an implementation that does not
  // write them fails the check instead of passing on stale memory
  memset(Tn, 0xFF, imgSize_bytes);
  memset(Bn, 0xFF, imgSize_bytes);
  Input in = {frames, Bn0, Tn0, imgSize, repeat};
  Output out = {Tn, Bn};

  cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result (Tn, Bn) is in host memory
  // [HPC-Performance-AI fix] a failed run must not exit 0: the implementation's device calls are unchecked (as
  // upstream's), so an allocation, launch or copy error is still pending here
  { cudaError_t hpcperf_err = cudaDeviceSynchronize();
    if (hpcperf_err == cudaSuccess) hpcperf_err = cudaGetLastError();
    if (hpcperf_err != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(hpcperf_err)); exit(1); } }
  impl_release();
  // [HPC-Performance-AI, versions 2026-11-24] one description line naming the linked version
  printf("%s: %d frames of %d x %d pixels\n", impl_version, repeat, width, height);
  hpcperf_golden_output("Tn", Tn, imgSize, "u8");   // tools/golden: the checked outputs
  hpcperf_golden_output("Bn", Bn, imgSize, "u8");

  if (hpcperf_skip_verify()) {
    // default: the CPU reference (merge_ref every frame) was skipped; correctness = the captured
    // Tn/Bn against the frozen golden reference (tools/golden)
    printf("SKIP_VERIFY\n");
  } else {
  // the CPU reference over the same frame sequence (upstream ran it inside its frame loop, after each frame's
  // kernels): for frame i >= 2, Img = frame i-2, Img1 = frame i, Img2 = frame i-1 (upstream's buffer rotation)
  for (size_t i = 2; i < num_frames; i++)
    merge_ref ( imgSize, frames + (i - 2) * imgSize, frames + i * imgSize, frames + (i - 1) * imgSize, Tn_ref, Bn_ref );

  // verification
  int max_error = 0;
  for (int i = 0; i < imgSize; i++) {
    if (abs(Tn[i] - Tn_ref[i]) > max_error)
      max_error = abs(Tn[i] - Tn_ref[i]);
  }
  for (int i = 0; i < imgSize; i++) {
    if (abs(Bn[i] - Bn_ref[i]) > max_error)
      max_error = abs(Bn[i] - Bn_ref[i]);
  }
  printf("Max error is %d\n", max_error);

  printf("%s\n", max_error ? "FAIL" : "PASS");
  }

  free(frames);
  free(Bn0);
  free(Tn0);
  free(Tn);
  free(Bn);
  free(Tn_ref);
  free(Bn_ref);

  return 0;
}
