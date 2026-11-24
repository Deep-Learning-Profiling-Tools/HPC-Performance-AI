// bilateral_filter, implementation default (the only one; HeCBench bilateral-cuda). The whole task between the
// driver's ROI markers (cuda/main.cu): the first call allocates the two device images and uploads the input
// (upstream's shared set-up); every call launches bilateralFilter<R> `repeat` times over the image in blocks of
// 16 x 16 threads (upstream's only launch configuration) and copies the filtered image back. Upstream's chrono timer
// per radius (and the two cudaDeviceSynchronize calls that only served it) and its "Average kernel execution time
// (RxR)" prints are gone (the driver's ROI is the measured time); the image generation moved to the driver, before
// the ROI. The kernel and the order of the device calls are upstream's.
#include "impl.h"
#include <cuda.h>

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

static float *d_src, *d_dst;
static bool set_up = false;

// upstream's shared set-up (once, in the first call): the two device images, the upload of the input image
static void setup(const Input &in)
{
  const int img_size = in.w*in.h;
  cudaMalloc((void**)&d_dst, img_size * sizeof(float));
  cudaMalloc((void**)&d_src, img_size * sizeof(float));
  cudaMemcpy(d_src, in.src, img_size * sizeof(float), cudaMemcpyHostToDevice);
  set_up = true;
}

// one radius: the `repeat` launches, the filtered image back to the host
template<int R>
static void run_filter(const Input &in, Output &out)
{
  const int img_size = in.w*in.h;
  dim3 threads (16, 16);
  dim3 blocks ((in.w+15)/16, (in.h+15)/16);

  for (int i = 0; i < in.repeat; i++)
    bilateralFilter<R><<<blocks, threads>>>(
        d_src, d_dst, in.w, in.h, in.a_square, in.variance_I, in.variance_spatial);

  cudaMemcpy(out.dst, d_dst, img_size * sizeof(float), cudaMemcpyDeviceToHost);
}

void impl_run(const Input &in, int radius, Output &out)
{
  if (!set_up) setup(in);
  switch (radius) {
    case 3: run_filter<3>(in, out); break;
    case 6: run_filter<6>(in, out); break;
    case 9: run_filter<9>(in, out); break;
  }
}

void impl_release()
{
  cudaFree(d_dst);
  cudaFree(d_src);
}
