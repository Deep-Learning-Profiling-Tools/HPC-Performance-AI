// background_subtraction, implementation default (the only one; HeCBench background-subtract-cuda). The whole task
// between the driver's ROI markers (cuda/main.cu): the six device allocations, the uploads of the initial background
// and threshold, the frame loop -- per frame the upload into the oldest of the three device frame buffers and their
// rotation; from frame 2 on either the fused kernel merge (in.merged = 1) or findMovingPixels + updateBackground +
// updateThreshold (in.merged = 0), blocks of 256 threads (upstream's only launch configuration) -- and the copy-back
// of Tn and Bn. Upstream's chrono timer around each frame's kernels (and the cudaDeviceSynchronize that only served
// it) and its "Average kernel execution time" print are gone (the driver's ROI is the measured time); the generation
// of the initial background/threshold and of the frames moved to the driver, before the ROI. Kernels and the order of
// the device calls are upstream's.
#include "impl.h"
#include <cuda.h>

#define BLOCK_SIZE 256

__global__ void findMovingPixels(
  const size_t imgSize,
  const unsigned char *__restrict__ Img,
  const unsigned char *__restrict__ Img1,
  const unsigned char *__restrict__ Img2,
  const unsigned char *__restrict__ Tn,
        unsigned char *__restrict__ Mp) // moving pixel map
{
  size_t i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= imgSize) return;
  if ( abs(Img[i] - Img1[i]) > Tn[i] || abs(Img[i] - Img2[i]) > Tn[i] )
    Mp[i] = 255;
  else {
    Mp[i] = 0;
  }
}

// alpha = 0.92
__global__ void updateBackground(
  const size_t imgSize,
  const unsigned char *__restrict__ Img,
  const unsigned char *__restrict__ Mp,
        unsigned char *__restrict__ Bn)
{
  size_t i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= imgSize) return;
  if ( Mp[i] == 0 ) Bn[i] = 0.92 * Bn[i] + 0.08 * Img[i];
}

// alpha = 0.92, c = 3
__global__ void updateThreshold(
  const size_t imgSize,
  const unsigned char *__restrict__ Img,
  const unsigned char *__restrict__ Mp,
  const unsigned char *__restrict__ Bn,
        unsigned char *__restrict__ Tn)
{
  size_t i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= imgSize) return;
  if (Mp[i] == 0) {
    float th = 0.92 * Tn[i] + 0.24 * (Img[i] - Bn[i]);
    Tn[i] = fmaxf(th, 20.f);
  }
}

//
// merge three kernels into a single kernel
//
__global__ void merge(
  const size_t imgSize,
  const unsigned char *__restrict__ Img,
  const unsigned char *__restrict__ Img1,
  const unsigned char *__restrict__ Img2,
        unsigned char *__restrict__ Tn,
        unsigned char *__restrict__ Bn)
{
  size_t i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= imgSize) return;
  if ( abs(Img[i] - Img1[i]) <= Tn[i] && abs(Img[i] - Img2[i]) <= Tn[i] ) {
    // update background
    Bn[i] = 0.92 * Bn[i] + 0.08 * Img[i];

    // update threshold
    float th = 0.92 * Tn[i] + 0.24 * (Img[i] - Bn[i]);
    Tn[i] = fmaxf(th, 20.f);
  }
}

static unsigned char *d_Img, *d_Img1, *d_Img2;
static unsigned char *d_Bn, *d_Mp, *d_Tn;

void impl_run(const Input &in, Output &out)
{
  const int imgSize = in.imgSize;
  const size_t imgSize_bytes = imgSize * sizeof(unsigned char);

  cudaMalloc((void**)&d_Img, imgSize_bytes);
  cudaMalloc((void**)&d_Img1, imgSize_bytes);
  cudaMalloc((void**)&d_Img2, imgSize_bytes);
  cudaMalloc((void**)&d_Bn, imgSize_bytes);
  cudaMalloc((void**)&d_Mp, imgSize_bytes);
  cudaMalloc((void**)&d_Tn, imgSize_bytes);

  cudaMemcpy(d_Bn, in.Bn0, imgSize_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_Tn, in.Tn0, imgSize_bytes, cudaMemcpyHostToDevice);

  dim3 grids ((imgSize + BLOCK_SIZE - 1) / BLOCK_SIZE);
  dim3 blocks (BLOCK_SIZE);

  for (int i = 0; i < in.repeat; i++) {

    // frame i (upstream generated it here, on the host; the driver now does before the ROI)
    cudaMemcpy(d_Img, in.frames + (size_t)i * imgSize, imgSize_bytes, cudaMemcpyHostToDevice);

    // Time t   : Image   | Image1   | Image2
    // Time t+1 : Image2  | Image    | Image1
    // Time t+2 : Image1  | Image2   | Image
    unsigned char *t = d_Img2;
    d_Img2 = d_Img1;
    d_Img1 = d_Img;
    d_Img = t;

    if (i >= 2) {
      if (in.merged) {
        merge <<< grids, blocks >>> ( imgSize, d_Img, d_Img1, d_Img2, d_Tn, d_Bn );
      }
      else {
        findMovingPixels <<< grids, blocks >>> ( imgSize, d_Img, d_Img1, d_Img2, d_Tn, d_Mp );
        updateBackground <<< grids, blocks >>> ( imgSize, d_Img, d_Mp, d_Bn );
        updateThreshold <<< grids, blocks >>> ( imgSize, d_Img, d_Mp, d_Bn, d_Tn );
      }
    }
  }

  cudaMemcpy(out.Tn, d_Tn, imgSize_bytes, cudaMemcpyDeviceToHost);
  cudaMemcpy(out.Bn, d_Bn, imgSize_bytes, cudaMemcpyDeviceToHost);
}

void impl_release()
{
  cudaFree(d_Img);
  cudaFree(d_Img1);
  cudaFree(d_Img2);
  cudaFree(d_Tn);
  cudaFree(d_Mp);
  cudaFree(d_Bn);
}
