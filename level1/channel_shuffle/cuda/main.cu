#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <string.h>
#include <chrono>
#include <cuda.h>
#include "reference.h"

#define NUM_THREADS 256
#define GridDimMaxY 65536

template <typename T, bool kNFirst>
__global__ void ChannelShuffleNCHWKernel(
    const int G,
    const int K,
    const int HxW,
    const T* X,
          T* Y)
{
  const int C = G * K;
  const int n = kNFirst ? blockIdx.x : blockIdx.y;
  const int s = kNFirst ? blockIdx.y : blockIdx.x;
  const int g = blockIdx.z % G;
  const int k = blockIdx.z / G;
  const int offset = s * NUM_THREADS + threadIdx.x;
  if (offset < HxW) {
    Y[(n * C + blockIdx.z) * HxW + offset] =
        __ldg(X + (n * C + g * K + k) * HxW + offset);
  }
}

template <typename T, int kSharedSize>
__global__ void
ChannelShuffleNHWCKernel(const int G, const int K, const T* X, T* Y)
{
  __shared__ T sdata[kSharedSize];
  const int C = G * K;
  const int offset = blockIdx.x * C;
  for (int i = threadIdx.x; i < C; i += blockDim.x) {
    sdata[i] = __ldg(X + offset + i);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < C; i += blockDim.x) {
    const int g = i % G;
    const int k = i / G;
    Y[offset + i] = sdata[g * K + k];
  }
}

template <typename T>
bool ChannelShuffleNCHW (T *X, int N, int C, int G, int numel, T *Y,
                         long &time, int repeat)
{
  if (C % G != 0 || numel < N * C) return false;

  const int K = C / G;
  const int HxW = numel / (N * C);
  const int S = (HxW + NUM_THREADS - 1) / NUM_THREADS;

  auto start = std::chrono::steady_clock::now();

  if (N <= GridDimMaxY) {
    const dim3 dim_grid(S, N, C);
    for (int i = 0; i < repeat; i++)
      ChannelShuffleNCHWKernel<float, false>
        <<<dim_grid, NUM_THREADS>>>(G, K, HxW, X, Y);
  } else {
    const dim3 dim_grid(N, S, C);
    for (int i = 0; i < repeat; i++)
      ChannelShuffleNCHWKernel<float, true>
        <<<dim_grid, NUM_THREADS>>>(G, K, HxW, X, Y);
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  return true;
}

template <typename T>
bool ChannelShuffleNHWC (T *X, int N, int C, int G, int numel, T *Y,
                         long &time, int repeat)
{
  if (C % G != 0 || numel < N * C) return false;

  const int K = C / G;
  const int HxW = numel / (N * C);
  const int outer_size = N * HxW;

  auto start = std::chrono::steady_clock::now();

  if (C <= 32) {
    for (int i = 0; i < repeat; i++)
      ChannelShuffleNHWCKernel<float, 32>
        <<<outer_size, NUM_THREADS>>>(G, K, X, Y);
  } else if (C <= 128) {
    for (int i = 0; i < repeat; i++)
      ChannelShuffleNHWCKernel<float, 128>
        <<<outer_size, NUM_THREADS>>>(G, K, X, Y);
  } else if (C <= 512) {
    for (int i = 0; i < repeat; i++)
      ChannelShuffleNHWCKernel<float, 512>
        <<<outer_size, NUM_THREADS>>>(G, K, X, Y);
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  return true;
}

// HPC-Performance-AI correctness switch. The host-side CPU reference below runs ONLY on an
// explicit offline request (HPCPERF_CPU_REFERENCE=1; tools/golden/hpcperf_golden.py make uses it
// once to validate the frozen golden reference); by default it is skipped and correctness is
// judged by comparing the captured outputs (hpcperf_golden_output, HPCPERF_GOLDEN_DUMP) with the
// frozen B200 golden reference (tools/golden). No kernel, data initialization, tolerance or
// algorithm is touched.
static bool hpcperf_skip_verify() {
  return !hpcperf_cpu_reference_enabled();
}

// [HPC-Performance-AI fix] a failed run must not exit 0: the device calls inside the ROI are unchecked (as upstream);
// called after each ROI entry (outside it, before the golden capture), it fails the run on a pending allocation,
// launch or copy error
static void hpcperf_check_device(const char *where) {
  cudaError_t err = cudaDeviceSynchronize();
  if (err == cudaSuccess) err = cudaGetLastError();
  if (err != cudaSuccess) { fprintf(stderr, "CUDA error after %s: %s\n", where, cudaGetErrorString(err)); exit(1); }
}

int main(int argc, char* argv[])
{
  if (argc != 5) {
    printf("Usage: %s <group size> <width> <height> <repeat>\n", argv[0]);
    return 1;
  }
  const int G = atoi(argv[1]);
  const int W = atoi(argv[2]);
  const int H = atoi(argv[3]);
  const int repeat = atoi(argv[4]);
  // [HPC-Performance-AI fix] refuse parameters the sweep cannot run correctly instead of printing a truncated or wrong
  // result: the element count numel = N * C * W * H is an int (upstream: "assume no integer overflow") and overflows at
  // the largest configuration N = 64, C = 512 for W * H >= 65536 (computed here in 64 bits); C % G != 0 (G must divide
  // every C = 32, 128, 512) or W * H < 1 make ChannelShuffleNHWC/NCHW return without launching (the unchecked result
  // is copied anyway); repeat < 1 launches nothing. Every registered input passes.
  if (G < 1 || 32 % G != 0 || W < 1 || H < 1 || repeat < 1 || 64LL * 512 * W * H > INT_MAX) {
    fprintf(stderr, "error: refused: need a group size dividing 32, width >= 1, height >= 1, repeat >= 1 and"
                    " 64 * 512 * width * height <= %d (got %d %d %d %d)\n", INT_MAX, G, W, H, repeat);
    exit(2);
  }
  int hpcperf_failed = 0;  // [HPC-Performance-AI fix] set on the allocation-failure exit: the run is incomplete

  long time;
  float *h_X, *h_Y, *h_Y_ref;
  float *d_X, *d_Y;
  int error;

  cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  // limited by the global device memory
  for (int N = 1; N <= 64; N = N * 4) {
    for (int C = 32; C <= 512; C = C * 4) {

      printf("\n(N=%d C=%d W=%d H=%d)\n", N, C, W, H);

      const int numel = N * C * W * H; // assume no integer overflow
      size_t data_size_bytes = numel * sizeof(float);

      HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): per configuration, entry 1: allocation, the input (its generation excluded) uploaded, the NHWC shuffle (timed launches), its output copied back; entry 2 below: the NCHW shuffle + its output copied back
      auto errorX = cudaMalloc((void**)&d_X, data_size_bytes);
      auto errorY = cudaMalloc((void**)&d_Y, data_size_bytes);
      if (errorX != cudaSuccess || errorY != cudaSuccess) {
        if (errorX == cudaSuccess) cudaFree(d_X);
        if (errorY == cudaSuccess) cudaFree(d_Y);
        printf("Device memory allocation failed. Exit\n");
        HPCPERF_ROI_END_SYNC();  // tools/timing ROI: closed on the allocation-failure exit
        hpcperf_failed = 1;  // [HPC-Performance-AI fix] upstream exited 0 here, after an incomplete sweep
        goto end;
      }

      HPCPERF_ROI_EXCLUDE_BEGIN();  // tools/timing ROI: generating this configuration's input (input provision)
      h_X = (float*) malloc(data_size_bytes);
      for (int i = 0; i < numel; i++) h_X[i] = (float) i / numel;
      HPCPERF_ROI_EXCLUDE_END();

      h_Y = (float*) malloc(data_size_bytes);
      h_Y_ref = (float*) malloc(data_size_bytes);

      cudaMemcpy(d_X, h_X, data_size_bytes, cudaMemcpyHostToDevice);

      ChannelShuffleNHWC (d_X, N, C, G, numel, d_Y, time, repeat);
      cudaMemcpy(h_Y, d_Y, data_size_bytes, cudaMemcpyDeviceToHost);
      HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the NHWC result of this configuration is in host memory
      hpcperf_check_device("the NHWC shuffle");  // [HPC-Performance-AI fix] fail the run on a device error
      { // tools/golden: the checked output of this (N, C) configuration and layout
        char hpcperf_name[64];
        snprintf(hpcperf_name, sizeof(hpcperf_name), "Y.nhwc.N%d.C%d", N, C);
        hpcperf_golden_output(hpcperf_name, h_Y, (size_t)numel, "f32");
      }
      if (hpcperf_skip_verify()) {
        /* default: the NHWC CPU reference (it re-runs the host kernel `repeat` times) is
           skipped; correctness = the captured output against the frozen golden reference */
      } else {
      ChannelShuffleNHWC_cpu (h_X, N, C, G, numel, h_Y_ref, time, repeat);
      error = memcmp(h_Y, h_Y_ref, data_size_bytes);
      if (error)
        printf("Failed to pass channel shuffle (NHWC) check\n");
      else
        printf("Average time of channel shuffle (NHWC): %f (ms)\n", (time * 1e-6f) / repeat);
      }

      HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): entry 2 of this configuration: the NCHW shuffle + its output copied back
      ChannelShuffleNCHW (d_X, N, C, G, numel, d_Y, time, repeat);
      cudaMemcpy(h_Y, d_Y, data_size_bytes, cudaMemcpyDeviceToHost);
      HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the NCHW result of this configuration is in host memory
      hpcperf_check_device("the NCHW shuffle");  // [HPC-Performance-AI fix] fail the run on a device error
      { // tools/golden: the checked output of this (N, C) configuration and layout
        char hpcperf_name[64];
        snprintf(hpcperf_name, sizeof(hpcperf_name), "Y.nchw.N%d.C%d", N, C);
        hpcperf_golden_output(hpcperf_name, h_Y, (size_t)numel, "f32");
      }
      if (hpcperf_skip_verify()) {
        /* default: the NCHW CPU reference (it re-runs the host kernel `repeat` times) is
           skipped; correctness = the captured output against the frozen golden reference */
      } else {
      ChannelShuffleNCHW_cpu (h_X, N, C, G, numel, h_Y_ref, time, repeat);
      error = memcmp(h_Y, h_Y_ref, data_size_bytes);
      if (error)
        printf("Failed to pass channel shuffle (NCHW) check\n");
      else
        printf("Average time of channel shuffle (NCHW): %f (ms)\n", (time * 1e-6f) / repeat);
      }

      cudaFree(d_X);
      cudaFree(d_Y);
      free(h_X);
      free(h_Y);
      free(h_Y_ref);
    }
  }

  end:
  // the CPU reference of every configuration was skipped (default; tools/golden): say so once
  if (hpcperf_skip_verify()) printf("SKIP_VERIFY\n");
  return hpcperf_failed;  // [HPC-Performance-AI fix] was `return 0`, also after the allocation-failure exit
}
