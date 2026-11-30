// binary_search, implementation bs4 (bs3 with the first step size computed once per block by thread 0, in shared memory);
// HeCBench bsearch-cuda.
// The whole task between the driver's ROI markers (cuda/main.cu): device allocation, the uploads of a and z, the
// `repeat` launches of kernel_BS4 over all zSize queries and the copy of the results back to the host. Upstream's
// chrono timer, its synchronize and its "Average kernel execution time" print are gone (the driver's ROI is the
// measured time); the kernel, its launch configuration (blocks of 256 threads) and the order of the device calls are
// upstream's.
#include "impl.h"
#include <cuda_runtime.h>

template <typename T>
__global__ void
kernel_BS4 (const T* __restrict__ acc_a,
            const T* __restrict__ acc_z,
             size_t* __restrict__ acc_r,
            const size_t zSize,
            const size_t n)
{
  __shared__  size_t k;

  size_t i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= zSize) return;
  size_t lid = threadIdx.x; 

  if (lid == 0) {
    unsigned nbits = 0;
    while (n >> nbits) nbits++;
    k = 1ULL << (nbits - 1);
  }
  __syncthreads();

  size_t p = k;
  T z = acc_z[i];
  size_t idx = (acc_a[p] <= z) ? p : 0;
  while (p >>= 1) {
    size_t r = idx | p;
    size_t w = r < n ? r : n;
    if (z >= acc_a[w]) { 
      idx = r;
    }
  }
  acc_r[i] = idx;
}

extern const char impl_version[] = "bs4";

static Real_t* d_a;
static Real_t* d_z;
static size_t *d_r;

void impl_run(const Input &in, Output &out)
{
  cudaMalloc((void**)&d_a, sizeof(Real_t)*in.aSize);
  cudaMalloc((void**)&d_z, sizeof(Real_t)*in.zSize);
  cudaMalloc((void**)&d_r, sizeof(size_t)*in.zSize);
  cudaMemcpy(d_a, in.a, sizeof(Real_t)*in.aSize, cudaMemcpyHostToDevice);
  cudaMemcpy(d_z, in.z, sizeof(Real_t)*in.zSize, cudaMemcpyHostToDevice);

  dim3 grids ((in.zSize + 255) / 256);
  dim3 blocks (256);

  for (int i = 0; i < in.repeat; i++)
    kernel_BS4<<<grids, blocks>>>(d_a, d_z, d_r, in.zSize, in.n);

  cudaMemcpy(out.r, d_r, sizeof(size_t)*in.zSize, cudaMemcpyDeviceToHost);
}

void impl_release()
{
  cudaFree(d_a);
  cudaFree(d_z);
  cudaFree(d_r);
}
