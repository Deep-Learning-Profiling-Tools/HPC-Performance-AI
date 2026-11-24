/******************************************************************************
 * Copyright (c) 2011, Duane Merrill.  All rights reserved.
 * Copyright (c) 2011-2016, NVIDIA CORPORATION.  All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *     * Redistributions of source code must retain the above copyright
 *       notice, this list of conditions and the following disclaimer.
 *     * Redistributions in binary form must reproduce the above copyright
 *       notice, this list of conditions and the following disclaimer in the
 *       documentation and/or other materials provided with the distribution.
 *     * Neither the name of the NVIDIA CORPORATION nor the
 *       names of its contributors may be used to endorse or promote products
 *       derived from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL NVIDIA CORPORATION BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 ******************************************************************************/
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <stdio.h>
#include <string.h>
#include <chrono>
#include <cub/block/block_load.cuh>
#include <cub/block/block_store.cuh>
#include <cub/block/block_scan.cuh>

#include <cstdlib>

// HPC-Performance-AI correctness switch. The host-side CPU reference below runs ONLY on an
// explicit offline request (HPCPERF_CPU_REFERENCE=1; tools/golden/hpcperf_golden.py make uses it
// once to validate the frozen golden reference); by default it is skipped and correctness is
// judged by comparing the captured output (hpcperf_golden_output, HPCPERF_GOLDEN_DUMP) with the
// frozen B200 golden reference (tools/golden). No kernel, data initialization, tolerance or
// algorithm is touched.
static bool hpcperf_skip_verify() {
  return !hpcperf_cpu_reference_enabled();
}


using namespace cub;

#define GPU_CHECK(x) do { \
  cudaError_t err = x; \
  if (err != cudaSuccess) { \
    printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
    exit(1); \
  } \
} while (0)

int grid_size = 1;
int repeat = 100;
bool g_verbose = false;
bool g_probe = false;   // correctness-probe tile data (InitializeProbe, `--probe`); never a performance input

  template <typename T>
int CompareDeviceResults(T *h_reference, T *d_data, size_t num_items)
{
  // Allocate array on host
  T *h_data = (T*) malloc(num_items * sizeof(T));

  // Copy data back
  GPU_CHECK(cudaMemcpy(h_data, d_data, sizeof(T) * num_items, cudaMemcpyDeviceToHost));

  // Check
  int retval = memcmp(h_data, h_reference, num_items * sizeof(T));

  // Cleanup
  if (h_data) free(h_data);

  return retval;
}

/**
 * Simple kernel for performing a block-wide exclusive prefix sum over integers
 */
template <int                     BLOCK_THREADS,
          int                     ITEMS_PER_THREAD,
          BlockScanAlgorithm      ALGORITHM>
__global__ void BlockPrefixSumKernel(
    const int   *d_in,          // Tile of input
    int         *d_out)         // Tile of output
{
  // Specialize BlockLoad type for our thread block (uses warp-striped loads for coalescing, then transposes in shared memory to a blocked arrangement)
  typedef BlockLoad<int, BLOCK_THREADS, ITEMS_PER_THREAD, BLOCK_LOAD_WARP_TRANSPOSE> BlockLoadT;

  // Specialize BlockStore type for our thread block (uses warp-striped loads for coalescing, then transposes in shared memory to a blocked arrangement)
  typedef BlockStore<int, BLOCK_THREADS, ITEMS_PER_THREAD, BLOCK_STORE_WARP_TRANSPOSE> BlockStoreT;

  // Specialize BlockScan type for our thread block
  typedef BlockScan<int, BLOCK_THREADS, ALGORITHM> BlockScanT;

  // Shared memory
  __shared__ union
  {
    typename BlockLoadT::TempStorage    load;
    typename BlockStoreT::TempStorage   store;
    typename BlockScanT::TempStorage    scan;
  } temp_storage;

  // Per-thread tile data
  int data[ITEMS_PER_THREAD];

  // Load items into a blocked arrangement
  BlockLoadT(temp_storage.load).Load(d_in, data);

  // Barrier for smem reuse
  __syncthreads();

  // Compute exclusive prefix sum
  int aggregate;
  BlockScanT(temp_storage.scan).ExclusiveSum(data, data, aggregate);

  // Barrier for smem reuse
  __syncthreads();

  // Store items from a blocked arrangement
  BlockStoreT(temp_storage.store).Store(d_out, data);

  // Store aggregate and elapsed clocks
  if (threadIdx.x == 0)
  {
    d_out[BLOCK_THREADS * ITEMS_PER_THREAD] = aggregate;
  }
}


/**
 * Initialize exclusive prefix sum problem (and solution).
 * Returns the aggregate
 */
int Initialize(
    int *h_in,
    int *h_reference,
    int num_items)
{
  int inclusive = 0;
  for (int i = 0; i < num_items; ++i)
  {
    h_in[i] = i % 17;
    h_reference[i] = inclusive;
    inclusive += h_in[i];
  }
  return inclusive;
}


/**
 * tools/golden correctness probe (`--probe`, registry input probe-randsigned; set-up data only: the kernels, the 18
 * variants, the grid and the timed launches are unchanged). Upstream's tile h_in[i] = i % 17 is a fixed pattern of
 * small non-negative values whose prefix sums stay <= 8166: a scan that never reads d_in (the closed form of the
 * pattern, or the 1025 frozen output values written as constants), a scan in f32 (exact up to 2^24) or in 16-bit
 * integers (exact up to 32767) reproduces the output of every performance input; and since all 18 variants scan
 * that same tile, one scan copied into all 18 outputs does too. The probe tile holds signed values uniform in
 * [-2^21, 2^21) from a splitmix64 stream whose fixed seed differs per variant (a project choice; upstream has no
 * other tile), so the 18 expected outputs differ from each other; the prefix sums leave the f32 and 16-bit ranges
 * (-6.2e7 .. 6.6e7; 33 to 961 of the 1024 beyond 2^24 per variant) and every partial sum of 1024 such values lies
 * in [-2^31, 2^31 - 1024], so no int overflow can occur (on the device or in the host reference below).
 */
int InitializeProbe(
    int *h_in,
    int *h_reference,
    int num_items,
    unsigned long long s)       // per-variant seed
{
  int inclusive = 0;
  for (int i = 0; i < num_items; ++i)
  {
    unsigned long long z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    h_in[i] = static_cast<int>(z >> 42) - (1 << 21);    // 22 random bits -> [-2^21, 2^21)
    h_reference[i] = inclusive;
    inclusive += h_in[i];
  }
  return inclusive;
}


/**
 * Test thread block scan
 */
template <
int                 BLOCK_THREADS,
          int                 ITEMS_PER_THREAD,
  BlockScanAlgorithm  ALGORITHM>
void Test()
{
  const int TILE_SIZE = BLOCK_THREADS * ITEMS_PER_THREAD;

  // Allocate host arrays
  int *h_in        = new int[TILE_SIZE];
  int *h_reference = new int[TILE_SIZE];
  int *h_gpu       = new int[TILE_SIZE + 1];

  // Initialize problem and reference output on host
  const unsigned long long probe_alg =   // 0 / 1 / 2, independent of the enum's values (CUB vs hipCUB)
      (ALGORITHM == BLOCK_SCAN_RAKING) ? 0 : (ALGORITHM == BLOCK_SCAN_RAKING_MEMOIZE) ? 1 : 2;
  const unsigned long long probe_seed = 0x5EED5CA9ull ^ (probe_alg << 32) ^ BLOCK_THREADS;   // per variant
  int h_aggregate = g_probe ? InitializeProbe(h_in, h_reference, TILE_SIZE, probe_seed) : Initialize(h_in, h_reference, TILE_SIZE);
  cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): per variant: from its generated tile -- allocation, upload, the timed launches, the result copied back

  // Initialize device arrays
  int *d_in           = NULL;
  int *d_out          = NULL;
  GPU_CHECK(cudaMalloc((void**)&d_in, sizeof(int) * TILE_SIZE));
  GPU_CHECK(cudaMalloc((void**)&d_out, sizeof(int) * (TILE_SIZE + 1)));

  // Display input problem data
  if (g_verbose)
  {
    printf("Input data: ");
    for (int i = 0; i < TILE_SIZE; i++)
      printf("%d, ", h_in[i]);
    printf("\n\n");
  }

  // Copy problem to device
  GPU_CHECK(cudaMemcpy(d_in, h_in, sizeof(int) * TILE_SIZE, cudaMemcpyHostToDevice));

  printf("BlockScan algorithm %s on %d items (%d timing iterations, %d blocks, %d threads, %d items per thread):\n",
      (ALGORITHM == BLOCK_SCAN_RAKING) ? "BLOCK_SCAN_RAKING" : (ALGORITHM == BLOCK_SCAN_RAKING_MEMOIZE) ? "BLOCK_SCAN_RAKING_MEMOIZE" : "BLOCK_SCAN_WARP_SCANS",
      TILE_SIZE, repeat, grid_size, BLOCK_THREADS, ITEMS_PER_THREAD);

  // tools/timing (Level 1 ROI rule): upstream's 100 untimed warm-up launches are removed -- no in-process warm-up (the measurement's whole-process warm-up run replaces it)

  HPCPERF_ROI_EXCLUDE_BEGIN_SYNC();  // tools/timing ROI: the golden poison is not part of the computation
  // tools/golden: poison d_out on the device and in the host copy (all-ones bytes, -1 in every int) before the
  // timed launches, excluded from the ROI and outside the chrono timer. Every launch rewrites all TILE_SIZE + 1
  // ints of d_out, so correct timed launches overwrite the poison; timed launches that do not run leave -1 in
  // the capture below.
  GPU_CHECK(cudaMemset(d_out, 0xFF, sizeof(int) * (TILE_SIZE + 1)));
  memset(h_gpu, 0xFF, sizeof(int) * (TILE_SIZE + 1));
  GPU_CHECK(cudaDeviceSynchronize());
  HPCPERF_ROI_EXCLUDE_END();

  // Run this several times and average the performance results
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i)
  {
    // Run aggregate/prefix kernel
    BlockPrefixSumKernel<BLOCK_THREADS, ITEMS_PER_THREAD, ALGORITHM><<<grid_size, BLOCK_THREADS>>>(
        d_in,
        d_out);
  }
  GPU_CHECK(cudaDeviceSynchronize());
  auto end = std::chrono::steady_clock::now();
  auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  // tools/golden: the checked output of this variant = d_out after the timed launches (the last one), i.e. the
  // TILE_SIZE exclusive prefix sums followed by the aggregate (what the CPU check below compares); the D2H
  // copy is the last step of the ROI
  GPU_CHECK(cudaMemcpy(h_gpu, d_out, sizeof(int) * (TILE_SIZE + 1), cudaMemcpyDeviceToHost));
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: this variant's result is in host memory
  // [HPC-Performance-AI fix] a failed run must not exit 0: every runtime call above is GPU_CHECKed, but a launch
  // error of the timed kernels (unchecked, as upstream) is not returned by them and is still pending here
  { cudaError_t hpcperf_err = cudaDeviceSynchronize();
    if (hpcperf_err == cudaSuccess) hpcperf_err = cudaGetLastError();
    if (hpcperf_err != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(hpcperf_err)); exit(1); } }
  // Check results (HPCPERF_CPU_REFERENCE=1 only, golden make) -- since the Level 1 ROI rule on the
  // timed launches' output, after the ROI (upstream checked the first of its 100 warm-up launches)
  if (hpcperf_skip_verify()) {
    printf("SKIP_VERIFY\n");
  } else {
    printf("\tOutput items: ");
    int compare = CompareDeviceResults(h_reference, d_out, TILE_SIZE);
    printf("%s\n", compare ? "FAIL" : "PASS");

    // Check total aggregate
    printf("\tAggregate: ");
    compare = CompareDeviceResults(&h_aggregate, d_out + TILE_SIZE, 1);
    printf("%s\n", compare ? "FAIL" : "PASS");
  }
  {
    char hpcperf_name[96];
    snprintf(hpcperf_name, sizeof(hpcperf_name), "scan.%s.t%d.i%d",
             (ALGORITHM == BLOCK_SCAN_RAKING) ? "raking" : (ALGORITHM == BLOCK_SCAN_RAKING_MEMOIZE) ? "raking_memoize" : "warp_scans",
             BLOCK_THREADS, ITEMS_PER_THREAD);
    hpcperf_golden_output(hpcperf_name, h_gpu, TILE_SIZE + 1, "i32");
  }

  // Display timing results
  float avg_millis        = elapsed * 1e-6 / repeat;
  float avg_items_per_sec = float(TILE_SIZE) * grid_size / avg_millis / 1000.0f;

  printf("\tAverage kernel time: %.4f ms\n", avg_millis);
  printf("\tAverage million items / sec: %.4f\n", avg_items_per_sec);

  // Cleanup
  if (h_in) delete[] h_in;
  if (h_reference) delete[] h_reference;
  if (h_gpu) delete[] h_gpu;
  if (d_in) GPU_CHECK(cudaFree(d_in));
  if (d_out) GPU_CHECK(cudaFree(d_out));
}


int main(int argc, char** argv)
{
  if (argc != 3 && !(argc == 4 && strcmp(argv[3], "--probe") == 0)) {
    printf("The benchmark evaluates the impacts of the number of threads ");
    printf("per block and the number of items per thread on the performance ");
    printf("of block-level scans\n"); 
    printf("Usage: %s <grid_size> <repeat> [--probe]\n", argv[0]);
    printf("grid_size specifies the number of thread blocks");
    return 1;
  }

  grid_size = atoi(argv[1]);
  repeat = atoi(argv[2]);
  g_probe = (argc == 4);
  if (g_probe) printf("correctness probe: signed tile values in [-2^21, 2^21) (set-up data only)\n");

  // Run tests
  Test<1024, 1, BLOCK_SCAN_RAKING>();
  Test<512, 2, BLOCK_SCAN_RAKING>();
  Test<256, 4, BLOCK_SCAN_RAKING>();
  Test<128, 8, BLOCK_SCAN_RAKING>();
  Test<64, 16, BLOCK_SCAN_RAKING>();
  Test<32, 32, BLOCK_SCAN_RAKING>();

  printf("-------------\n");

  Test<1024, 1, BLOCK_SCAN_RAKING_MEMOIZE>();
  Test<512, 2, BLOCK_SCAN_RAKING_MEMOIZE>();
  Test<256, 4, BLOCK_SCAN_RAKING_MEMOIZE>();
  Test<128, 8, BLOCK_SCAN_RAKING_MEMOIZE>();
  Test<64, 16, BLOCK_SCAN_RAKING_MEMOIZE>();
  Test<32, 32, BLOCK_SCAN_RAKING_MEMOIZE>();

  printf("-------------\n");

  Test<1024, 1, BLOCK_SCAN_WARP_SCANS>();
  Test<512, 2, BLOCK_SCAN_WARP_SCANS>();
  Test<256, 4, BLOCK_SCAN_WARP_SCANS>();
  Test<128, 8, BLOCK_SCAN_WARP_SCANS>();
  Test<64, 16, BLOCK_SCAN_WARP_SCANS>();
  Test<32, 32, BLOCK_SCAN_WARP_SCANS>();

  return 0;
}
