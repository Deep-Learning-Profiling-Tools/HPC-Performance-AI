/* This code is provided as supplementary material for the book
   chapter "Exploiting graphics processing units for computational
   biology and bioinformatics," by Payne, Sinnott-Armstrong, and
   Moore, to appear in "The Handbook of Research on Computational and
   Systems Biology: Interdisciplinary applications," by IGI Global.
 */

// all_pairs_distance, implementation k3 (registers + a CUB BlockReduce per block, one plain store per pair).
// The whole task between the driver's ROI markers (cuda/main.cu): device allocation, the upload of the attribute
// data, the `iterations` repetitions (each clears the matrix and launches k3) and the copy of the distance matrix
// back to the host. Upstream's chrono timer and the synchronize that only served it are gone (the driver's ROI is
// the measured time); kernel, launch configuration (INSTANCES x INSTANCES blocks of THREADS threads) and the order
// of the device calls are upstream's.
#include "impl.h"
#include <cuda_runtime.h>
#include <cub/cub.cuh>

#define THREADS 128    /* # of threads per block */

/*  coalesced GPU implementation of the all-pairs kernel using
    character data types, registers, and CUB block reduction */
__global__ void k3 (const char *data, int *distance) {
  int idx = threadIdx.x;
  int gx = blockIdx.x;
  int gy = blockIdx.y;

  typedef cub::BlockReduce<int, THREADS> BlockReduce;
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
    distance[INSTANCES*gy + gx] = sum;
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
  cudaMalloc((void **)&data_char_device,
      INSTANCES * ATTRIBUTES * sizeof(char));

  cudaMalloc((void **)&distance_device,
      INSTANCES * INSTANCES * sizeof(int));

  cudaMemcpy(data_char_device, in.data,
      INSTANCES * ATTRIBUTES * sizeof(char),
      cudaMemcpyHostToDevice);

  /* specify grid and block dimensions */
  dimBlock.x = THREADS;
  dimBlock.y = 1;
  dimGrid.x = INSTANCES;
  dimGrid.y = INSTANCES;

  for (int n = 0; n < in.iterations; n++) {
    /* shared memory GPU kernel */
    cudaMemset(distance_device, 0, INSTANCES * INSTANCES * sizeof(int));
    k3<<<dimGrid,dimBlock>>>(data_char_device, distance_device);
  }

  cudaMemcpy(out.distance, distance_device,
             INSTANCES * INSTANCES * sizeof(int), cudaMemcpyDeviceToHost);
}

void impl_release() {
  cudaFree(data_char_device);
  cudaFree(distance_device);
}
