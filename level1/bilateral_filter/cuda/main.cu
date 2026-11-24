#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda.h>
#include <chrono>
#include "reference.h"

// HPC-Performance-AI correctness switch. The host-side CPU reference below runs ONLY on an
// explicit offline request (HPCPERF_CPU_REFERENCE=1; tools/golden/hpcperf_golden.py make uses it
// once to validate the frozen golden reference); by default it is skipped and correctness is
// judged by comparing the captured output (hpcperf_golden_output, HPCPERF_GOLDEN_DUMP) with the
// frozen B200 golden reference (tools/golden). No kernel, data initialization, tolerance or
// algorithm is touched.
static bool hpcperf_skip_verify() {
  return !hpcperf_cpu_reference_enabled();
}

// [HPC-Performance-AI fix] a failed run must not exit 0: the device calls inside the ROI are unchecked (as upstream),
// so an allocation, launch or copy error is still pending after an entry's END; checked there, outside the ROI
static void hpcperf_check_device(const char *where) {
  cudaError_t hpcperf_err = cudaDeviceSynchronize();
  if (hpcperf_err == cudaSuccess) hpcperf_err = cudaGetLastError();
  if (hpcperf_err != cudaSuccess) {
    fprintf(stderr, "CUDA error after %s: %s\n", where, cudaGetErrorString(hpcperf_err));
    exit(1);
  }
}


template<int R>
__global__ void bilateralFilter(
    const float *__restrict__ in,
    float *__restrict__ out,
    int w, 
    int h, 
    float a_square,
    float variance_I,
    float variance_spatial)
{
  const int idx = blockIdx.x*blockDim.x + threadIdx.x;
  const int idy = blockIdx.y*blockDim.y + threadIdx.y;

  if(idx >= w || idy >= h) return;

  int id = idy*w + idx;
  float I = in[id];
  float res = 0;
  float normalization = 0;

  // window centered at the coordinate (idx, idy)
#ifdef LOOP_UNROLL
  #pragma unroll
#endif
  for(int i = -R; i <= R; i++) {
#ifdef LOOP_UNROLL
    #pragma unroll
#endif
    for(int j = -R; j <= R; j++) {

      int idk = idx+i;
      int idl = idy+j;

      // mirror edges
      if( idk < 0) idk = -idk;
      if( idl < 0) idl = -idl;
      if( idk > w - 1) idk = w - 1 - i;
      if( idl > h - 1) idl = h - 1 - j;

      int id_w = idl*w + idk;
      float I_w = in[id_w];

      // range kernel for smoothing differences in intensities
      float range = -(I-I_w) * (I-I_w) / (2.f * variance_I);

      // spatial (or domain) kernel for smoothing differences in coordinates
      float spatial = -((idk-idx)*(idk-idx) + (idl-idy)*(idl-idy)) /
                      (2.f * variance_spatial);

      // the weight is assigned using the spatial closeness (using the spatial kernel) 
      // and the intensity difference (using the range kernel)
      float weight = a_square * expf(spatial + range);

      normalization += weight;
      res += (I_w * weight);
    }
  }
  out[id] = res/normalization;
}

//
// reference https://en.wikipedia.org/wiki/Bilateral_filter
//
int main(int argc, char *argv[]) {

  if (argc != 6) {
    printf("Usage: %s <image width> <image height> <intensity> <spatial> <repeat>\n",
            argv[0]);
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

  cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): first entry = the shared set-up: allocation, the image (its generation excluded) uploaded; then one entry per filter radius (the timed launches + its image copied back)
  float *d_src, *d_dst;
  cudaMalloc((void**)&d_dst, img_size * sizeof(float));
  cudaMalloc((void**)&d_src, img_size * sizeof(float));

  float *h_src = (float*) malloc (img_size * sizeof(float));
  // host and device results
  float *h_dst = (float*) malloc (img_size * sizeof(float));
  float *r_dst = (float*) malloc (img_size * sizeof(float));

  HPCPERF_ROI_EXCLUDE_BEGIN();  // tools/timing ROI: generating the image (input provision)
  srand(123);
  for (int i = 0; i < img_size; i++)
    h_src[i] = rand() % 256;
  HPCPERF_ROI_EXCLUDE_END();

  cudaMemcpy(d_src, h_src, img_size * sizeof(float), cudaMemcpyHostToDevice); 
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the shared set-up entry
  hpcperf_check_device("the set-up entry");  // [HPC-Performance-AI fix] a failed run must not exit 0

  dim3 threads (16, 16);
  dim3 blocks ((w+15)/16, (h+15)/16);

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI: this variant's entry (its timed launches + its result copy-back)

  for (int i = 0; i < repeat; i++)
    bilateralFilter<3><<<blocks, threads>>>(
        d_src, d_dst, w, h, a_square, variance_I, variance_spatial);

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time (3x3) %f (ms)\n", (time * 1e-6f) / repeat);

  cudaMemcpy(h_dst, d_dst, img_size * sizeof(float), cudaMemcpyDeviceToHost); 
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: this variant's result is in host memory
  hpcperf_check_device("the 3x3 filter");  // [HPC-Performance-AI fix] a failed run must not exit 0
  hpcperf_golden_output("dst.r3", h_dst, img_size, "f32");   // tools/golden: the checked output of the 3x3 filter

  // verify (HPCPERF_CPU_REFERENCE=1 only, golden make; default: the captured outputs against the
  // frozen golden reference, tools/golden)
  bool ok = true;
  if (!hpcperf_skip_verify()) {
  reference<3>(h_src, r_dst, w, h, a_square, variance_I, variance_spatial);
  hpcperf_golden_output("dst.r3.cpu", r_dst, img_size, "f32");   // the CPU reference (golden make only)
  for (int i = 0; i < w*h; i++) {
    if (fabsf(r_dst[i] - h_dst[i]) > 1e-3) {
      ok = false;
      break;
    }
  }
  }

  cudaDeviceSynchronize();
  start = std::chrono::steady_clock::now();
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI: this variant's entry (its timed launches + its result copy-back)

  for (int i = 0; i < repeat; i++)
    bilateralFilter<6><<<blocks, threads>>>(
        d_src, d_dst, w, h, a_square, variance_I, variance_spatial);

  cudaDeviceSynchronize();
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time (6x6) %f (ms)\n", (time * 1e-6f) / repeat);

  cudaMemcpy(h_dst, d_dst, img_size * sizeof(float), cudaMemcpyDeviceToHost); 
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: this variant's result is in host memory
  hpcperf_check_device("the 6x6 filter");  // [HPC-Performance-AI fix] a failed run must not exit 0
  hpcperf_golden_output("dst.r6", h_dst, img_size, "f32");   // tools/golden: the checked output of the 6x6 filter

  if (!hpcperf_skip_verify()) {
  reference<6>(h_src, r_dst, w, h, a_square, variance_I, variance_spatial);
  hpcperf_golden_output("dst.r6.cpu", r_dst, img_size, "f32");   // the CPU reference (golden make only)
  for (int i = 0; i < w*h; i++) {
    if (fabsf(r_dst[i] - h_dst[i]) > 1e-3) {
      ok = false;
      break;
    }
  }
  }

  cudaDeviceSynchronize();
  start = std::chrono::steady_clock::now();
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI: this variant's entry (its timed launches + its result copy-back)

  for (int i = 0; i < repeat; i++)
    bilateralFilter<9><<<blocks, threads>>>(
        d_src, d_dst, w, h, a_square, variance_I, variance_spatial);

  cudaDeviceSynchronize();
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time (9x9) %f (ms)\n", (time * 1e-6f) / repeat);

  cudaMemcpy(h_dst, d_dst, img_size * sizeof(float), cudaMemcpyDeviceToHost); 
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: this variant's result is in host memory
  hpcperf_check_device("the 9x9 filter");  // [HPC-Performance-AI fix] a failed run must not exit 0
  hpcperf_golden_output("dst.r9", h_dst, img_size, "f32");   // tools/golden: the checked output of the 9x9 filter

  if (!hpcperf_skip_verify()) {
  reference<9>(h_src, r_dst, w, h, a_square, variance_I, variance_spatial);
  hpcperf_golden_output("dst.r9.cpu", r_dst, img_size, "f32");   // the CPU reference (golden make only)
  for (int i = 0; i < w*h; i++) {
    if (fabsf(r_dst[i] - h_dst[i]) > 1e-3) {
      ok = false;
      break;
    }
  }
  }
  printf("%s\n", hpcperf_skip_verify() ? "SKIP_VERIFY" : (ok ? "PASS" : "FAIL"));

  free(h_dst);
  free(r_dst);
  free(h_src);
  cudaFree(d_dst);
  cudaFree(d_src);
  return 0;
}
