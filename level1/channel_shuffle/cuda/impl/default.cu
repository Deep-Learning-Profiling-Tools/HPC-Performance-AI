// channel_shuffle, implementation default (the only one; HeCBench channelShuffle-cuda). The whole task of one (N, C)
// configuration between the driver's ROI markers (cuda/main.cu): the two device buffers (upstream's allocation check:
// on a failure nothing more is done and false is returned), the upload of the input, the `repeat` launches of the
// NHWC kernel (shared-memory size 32, 128 or 512 by C) and the copy-back of its output, the `repeat` launches of the
// NCHW kernel (grid (S, N, C), or (N, S, C) for N > 65536) and the copy-back of its output, the device frees; a layout
// the driver did not select (in.run_nhwc / in.run_nchw, 2026-11-24) is skipped -- its launches and its copy-back.
// Blocks of 256 threads (upstream's only launch configuration). Upstream's chrono timer per layout (and the
// cudaDeviceSynchronize that only served it) is gone (the driver's ROI is the measured time); the input generation
// moved to the driver, before the ROI. Kernels and the order of the device calls are upstream's.
#include "impl.h"
#include <cuda.h>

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
                         int repeat)
{
  if (C % G != 0 || numel < N * C) return false;

  const int K = C / G;
  const int HxW = numel / (N * C);
  const int S = (HxW + NUM_THREADS - 1) / NUM_THREADS;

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

  return true;
}

template <typename T>
bool ChannelShuffleNHWC (T *X, int N, int C, int G, int numel, T *Y,
                         int repeat)
{
  if (C % G != 0 || numel < N * C) return false;

  const int K = C / G;
  const int HxW = numel / (N * C);
  const int outer_size = N * HxW;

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

  return true;
}

bool impl_run(const Input &in, Output &out)
{
  float *d_X, *d_Y;
  size_t data_size_bytes = in.numel * sizeof(float);

  auto errorX = cudaMalloc((void**)&d_X, data_size_bytes);
  auto errorY = cudaMalloc((void**)&d_Y, data_size_bytes);
  if (errorX != cudaSuccess || errorY != cudaSuccess) {
    if (errorX == cudaSuccess) cudaFree(d_X);
    if (errorY == cudaSuccess) cudaFree(d_Y);
    return false;  // upstream printed "Device memory allocation failed. Exit" here (now the driver, after the ROI)
  }

  cudaMemcpy(d_X, in.X, data_size_bytes, cudaMemcpyHostToDevice);

  if (in.run_nhwc) {
  ChannelShuffleNHWC (d_X, in.N, in.C, in.G, in.numel, d_Y, in.repeat);
  cudaMemcpy(out.Y_nhwc, d_Y, data_size_bytes, cudaMemcpyDeviceToHost);
  }

  if (in.run_nchw) {
  ChannelShuffleNCHW (d_X, in.N, in.C, in.G, in.numel, d_Y, in.repeat);
  cudaMemcpy(out.Y_nchw, d_Y, data_size_bytes, cudaMemcpyDeviceToHost);
  }

  cudaFree(d_X);
  cudaFree(d_Y);
  return true;
}

void impl_release()
{
  // nothing left: every impl_run call frees its own device buffers (upstream freed them per configuration)
}
