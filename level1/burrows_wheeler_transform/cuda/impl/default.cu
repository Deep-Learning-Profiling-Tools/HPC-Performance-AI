// burrows_wheeler_transform, implementation default (the only one; HeCBench bwt-cuda, upstream's
// bwt_with_suffix_array). The whole task between the driver's ROI markers (common/main.cpp): the rotation table
// (start indices, padded with -1 to the next power of two) generated on the device, the upload of the string, the
// bitonic sort of the table (one launch per (k, j) step), the reconstruction kernel and the copy of the transform
// into out.bwt; blocks of 256 threads (upstream's only launch configuration). Program behaviour kept: as upstream,
// the whole rotation table (the suffix array, table_size ints) is copied back to a host buffer and freed unused
// (upstream's bwt() discarded it), and the device table and string are freed inside. The transform is copied straight
// into the driver's buffer (upstream: into a malloc'd buffer, then into the std::string bwt() returned). Upstream's
// device timer was in the driver and is gone with the split. Kernels and the order of the device calls are upstream's.
#include "impl.h"
#include <cstdlib>
#include <cuda.h>

const int blockSize = 256;

__global__ void generate_table(int* table, int table_size, int n) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for(int i = index; i < table_size; i+=stride)
    table[i] = (i < n) ? i : -1;
}

__device__ bool compare_rotations(const int& a, const int& b, const char* genome, int n) {
  if (a < 0) return false;
  if (b < 0) return true;
  for(int i = 0; i < n; i++) {
    if (genome[(a + i) % n] != genome[(b + i) % n]) {
      return genome[(a + i) % n] < genome[(b + i) % n];
    }
  }
  return false;
}

__global__ void bitonic_sort_step(int*__restrict table, int table_size, 
                                  int j, int k, const char*__restrict genome, int n) {
  unsigned int i = threadIdx.x + blockDim.x * blockIdx.x;
  unsigned int ixj = i ^ j;
  if (i < table_size && ixj > i) {
    bool f = (i & k) == 0;
    int t1 = table[i];
    int t2 = table[ixj];
    if (compare_rotations(f ? t2 : t1, f ? t1 : t2, genome, n)) {
      table[i] = t2;
      table[ixj] = t1;
    }
  }
}

__global__ void reconstruct_sequence(const int*__restrict table, const char*__restrict sequence, 
                                     char*__restrict transformed_sequence, int n) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for(int i = index; i < n; i += stride) {
    transformed_sequence[i] = sequence[(n + table[i] - 1) % n];
  }
}

static char* d_transformed_sequence;

void impl_run(const Input &in, Output &out) {

  const int n = in.n;
  int table_size = in.n;
  // round the table size up to a power of 2 for bitonic sort
  table_size--;
  table_size |= table_size >> 1;
  table_size |= table_size >> 2;
  table_size |= table_size >> 4;
  table_size |= table_size >> 8;
  table_size |= table_size >> 16;
  table_size++;

  const int table_size_bytes = table_size * sizeof(int);
  const int seq_size_bytes = n * sizeof(char);

  int* d_table;
  cudaMalloc(&d_table, table_size_bytes);
  int* table = (int*) malloc(table_size_bytes);

  int numBlocks = (table_size + blockSize - 1) / blockSize;
  generate_table<<<numBlocks,blockSize>>>(d_table, table_size, n);

  char* d_sequence;
  cudaMalloc(&d_sequence, n * sizeof(char));
  cudaMemcpy(d_sequence, in.sequence, n * sizeof(char), cudaMemcpyHostToDevice);
  for (int k = 2; k <= table_size; k <<= 1) {
    for (int j = k >> 1; j > 0; j = j >> 1) {
      bitonic_sort_step<<<numBlocks,blockSize>>>(d_table, table_size, j, k, d_sequence, n);
    }
  }

  cudaMalloc(&d_transformed_sequence, seq_size_bytes);
  numBlocks = (n + blockSize - 1) / blockSize;
  reconstruct_sequence<<<numBlocks,blockSize>>>(d_table, d_sequence, d_transformed_sequence, n);

  cudaMemcpy(out.bwt, d_transformed_sequence, seq_size_bytes, cudaMemcpyDeviceToHost);

  // the suffix array: copied back and freed unused, as upstream (bwt_with_suffix_array returned it, bwt() freed it)
  cudaMemcpy(table, d_table, table_size_bytes, cudaMemcpyDeviceToHost);
  cudaFree(d_table);
  cudaFree(d_sequence);
  free(table);
}

void impl_release() {
  cudaFree(d_transformed_sequence);  // upstream never freed it
}
