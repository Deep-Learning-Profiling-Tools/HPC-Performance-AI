/* This code is provided as supplementary material for the book
   chapter "Exploiting graphics processing units for computational
   biology and bioinformatics," by Payne, Sinnott-Armstrong, and
   Moore, to appear in "The Handbook of Research on Computational and
   Systems Biology: Interdisciplinary applications," by IGI Global.
 */

// all_pairs_distance, implementation k2 (registers + a shared-memory tree reduction per block, one plain store per pair).
// The whole task between the driver's ROI markers (cuda/main.cu): device allocation, the upload of the attribute
// data, the `iterations` repetitions (each clears the matrix and launches k2) and the copy of the distance matrix
// back to the host. Upstream's chrono timer and the synchronize that only served it are gone (the driver's ROI is
// the measured time); kernel, launch configuration (INSTANCES x INSTANCES blocks of THREADS threads) and the order
// of the device calls are upstream's. [HPC-Performance-AI, size tiers 2026-11-24] the instance count is Input.instances
// (upstream: the compile-time constant INSTANCES = 224), passed to the kernel as its argument `instances` in place
// of the constant; the launch is instances x instances blocks, the device buffers are sized from it.
#include "impl.h"
#include <cuda_runtime.h>

#define THREADS 128    /* # of threads per block */

/*  coalesced GPU implementation of the all-pairs kernel using
    character data types, registers, and shared memory */
__global__ void k2 (const char *data, int *distance, const int instances) {
  int idx = threadIdx.x;
  int gx = blockIdx.x;
  int gy = blockIdx.y;

  /* Shared memory is the other major memory (other than registers and
     global). It is used to store values between multiple threads. In
     particular, the shared memory access is defined by the __shared__
     attribute and it is a special area of memory on the GPU
     itself. Because the memory is on the chip, it is a lot faster
     than global memory. Multiple threads can still access it, though,
     provided they are in the same block.
   */
  __shared__ int dist[THREADS];

  /* each thread initializes its own location of the shared array */
  dist[idx] = 0;

  /* At this point, the threads must be synchronized to ensure that
     the shared array is fully initialized. */
  __syncthreads();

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

    /* Increment shared array */
    dist[idx] += count;
  }

  /* Synchronize threads to make sure all have completed their updates
     of the shared array. Since the distances for each thread are read
     by thread 0 below, this must be ensured. Above, it was not
     necessary because each thread was accessing its own memory
   */
  __syncthreads();

  /* Perform balanced tree reduction across the shared memory */
  for (int stride = THREADS/2; stride > 0; stride /= 2) {
    if (idx < stride) {
      dist[idx] += dist[idx + stride];
    }
    __syncthreads();
  }

  if(idx == 0) {
    /* Thread 0 will then write the output to global memory. Note that
       this does not need to be performed atomically, because only one
       thread per block is writing to global memory, and each block
       corresponds to a unique memory address.
     */
    distance[instances*gy + gx] = dist[0];
  }
}

extern const char impl_version[] = "k2";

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
    /* shared memory GPU kernel */
    cudaMemset(distance_device, 0, (size_t)in.instances * in.instances * sizeof(int));
    k2<<<dimGrid,dimBlock>>>(data_char_device, distance_device, in.instances);
  }

  cudaMemcpy(out.distance, distance_device,
             (size_t)in.instances * in.instances * sizeof(int), cudaMemcpyDeviceToHost);
}

void impl_release() {
  cudaFree(data_char_device);
  cudaFree(distance_device);
}
