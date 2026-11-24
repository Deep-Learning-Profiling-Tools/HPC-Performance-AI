/* This code is provided as supplementary material for the book
   chapter "Exploiting graphics processing units for computational
   biology and bioinformatics," by Payne, Sinnott-Armstrong, and
   Moore, to appear in "The Handbook of Research on Computational and
   Systems Biology: Interdisciplinary applications," by IGI Global.
 */

// all_pairs_distance, implementation k3 (registers + a CUB BlockReduce per block, one plain store per pair).
// The whole task between the driver's ROI markers (hip/main.cu): device allocation, the upload of the attribute
// data, the `iterations` repetitions (each clears the matrix and launches k3) and the copy of the distance matrix
// back to the host. Upstream's chrono timer and the synchronize that only served it are gone (the driver's ROI is
// the measured time); kernel, launch configuration (INSTANCES x INSTANCES blocks of THREADS threads) and the order
// of the device calls are upstream's. [HPC-Performance-AI, size tiers 2026-11-24] the instance count is Input.instances
// (upstream: the compile-time constant INSTANCES = 224), passed to the kernel as its argument `instances` in place
// of the constant; the launch is instances x instances blocks, the device buffers are sized from it.
#include "impl.h"
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>

#define THREADS 128    /* # of threads per block */

/*  coalesced GPU implementation of the all-pairs kernel using
    character data types, registers, and CUB block reduction */
__global__ void k3 (const char *data, int *distance, const int instances) {
  int idx = threadIdx.x;
  int gx = blockIdx.x;
  int gy = blockIdx.y;

  typedef hipcub::BlockReduce<int, THREADS> BlockReduce;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  int dist = 0;

  for(int i = idx*4; i < ATTRIBUTES; i+=THREADS*4) {
    char4 j = *(char4 *)(data + i + ATTRIBUTES*gx);
    char4 k = *(char4 *)(data + i + ATTRIBUTES*gy);
    char count = 0;

    if(j.x ^ k.x)
      count++;
    if(j.y ^ k.y)
      count++;
    if(j.z ^ k.z)
      count++;
    if(j.w ^ k.w)
      count++;

    dist += count;
  }

  int sum = BlockReduce(temp_storage).Sum(dist);

  if(idx == 0) {
    distance[instances*gy + gx] = sum;
  }
}

extern const char impl_version[] = "k3";

/* device data */
static char *data_char_device;
static int *distance_device;

void impl_run(const Input &in, Output &out) {
  /* block and grid dimensions */
  dim3 dimBlock;
  dim3 dimGrid;

  /* allocate GPU memory */
  hipMalloc((void **)&data_char_device,
      (size_t)in.instances * ATTRIBUTES * sizeof(char));

  hipMalloc((void **)&distance_device,
      (size_t)in.instances * in.instances * sizeof(int));

  hipMemcpy(data_char_device, in.data,
      (size_t)in.instances * ATTRIBUTES * sizeof(char),
      hipMemcpyHostToDevice);

  /* specify grid and block dimensions */
  dimBlock.x = THREADS;
  dimBlock.y = 1;
  dimGrid.x = in.instances;
  dimGrid.y = in.instances;

  for (int n = 0; n < in.iterations; n++) {
    /* shared memory GPU kernel */
    hipMemset(distance_device, 0, (size_t)in.instances * in.instances * sizeof(int));
    k3<<<dimGrid,dimBlock>>>(data_char_device, distance_device, in.instances);
  }

  hipMemcpy(out.distance, distance_device,
             (size_t)in.instances * in.instances * sizeof(int), hipMemcpyDeviceToHost);
}

void impl_release() {
  hipFree(data_char_device);
  hipFree(distance_device);
}
