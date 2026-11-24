/* This code is provided as supplementary material for the book
   chapter "Exploiting graphics processing units for computational
   biology and bioinformatics," by Payne, Sinnott-Armstrong, and
   Moore, to appear in "The Handbook of Research on Computational and
   Systems Biology: Interdisciplinary applications," by IGI Global.
 */

// all_pairs_distance, implementation k1 (registers + one atomicAdd per thread and char4 step into the distance matrix).
// The whole task between the driver's ROI markers (cuda/main.cu): device allocation, the upload of the attribute
// data, the `iterations` repetitions (each clears the matrix and launches k1) and the copy of the distance matrix
// back to the host. Upstream's chrono timer and the synchronize that only served it are gone (the driver's ROI is
// the measured time); kernel, launch configuration (INSTANCES x INSTANCES blocks of THREADS threads) and the order
// of the device calls are upstream's. [HPC-Performance-AI, size tiers 2026-11-24] the instance count is Input.instances
// (upstream: the compile-time constant INSTANCES = 224), passed to the kernel as its argument `instances` in place
// of the constant; the launch is instances x instances blocks, the device buffers are sized from it.
#include "impl.h"
#include <cuda_runtime.h>

#define THREADS 128    /* # of threads per block */

/*  coalesced GPU implementation of the all-pairs kernel using
    character data types and registers */
__global__ void k1 (const char *data, int *distance, const int instances) {
  int idx = threadIdx.x;
  int gx = blockIdx.x;
  int gy = blockIdx.y;

  for(int i = 4*idx; i < ATTRIBUTES; i+=THREADS*4) {
    char4 j = *(char4 *)(data + i + ATTRIBUTES*gx);
    char4 k = *(char4 *)(data + i + ATTRIBUTES*gy);

    /* use a local variable (stored in register) to hold intermediate
       values. This reduces writes to global memory */
    char count = 0;

    if(j.x ^ k.x)
      count++;
    if(j.y ^ k.y)
      count++;
    if(j.z ^ k.z)
      count++;
    if(j.w ^ k.w)
      count++;

    /* atomic write to global memory */
    atomicAdd(distance + instances*gx + gy, count);
  }
}

extern const char impl_version[] = "k1";

/* device data */
static char *data_char_device;
static int *distance_device;

void impl_run(const Input &in, Output &out) {
  /* block and grid dimensions */
  dim3 dimBlock;
  dim3 dimGrid;

  /* allocate GPU memory */
  cudaMalloc((void **)&data_char_device,
      (size_t)in.instances * ATTRIBUTES * sizeof(char));

  cudaMalloc((void **)&distance_device,
      (size_t)in.instances * in.instances * sizeof(int));

  cudaMemcpy(data_char_device, in.data,
      (size_t)in.instances * ATTRIBUTES * sizeof(char),
      cudaMemcpyHostToDevice);

  /* specify grid and block dimensions */
  dimBlock.x = THREADS;
  dimBlock.y = 1;
  dimGrid.x = in.instances;
  dimGrid.y = in.instances;

  for (int n = 0; n < in.iterations; n++) {
    /* register GPU kernel */
    cudaMemset(distance_device, 0, (size_t)in.instances * in.instances * sizeof(int));
    k1<<<dimGrid,dimBlock>>>(data_char_device, distance_device, in.instances);
  }

  cudaMemcpy(out.distance, distance_device,
             (size_t)in.instances * in.instances * sizeof(int), cudaMemcpyDeviceToHost);
}

void impl_release() {
  cudaFree(data_char_device);
  cudaFree(distance_device);
}
