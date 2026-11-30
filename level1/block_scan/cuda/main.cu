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
// block_scan: the frozen DRIVER (HeCBench block-scan-cuda). It generates grid_size tiles of TILE_SIZE ints and the host
// reference (the tile-wise exclusive prefix sums and each tile's aggregate) in host memory, creates the device context
// and times one call of the linked implementation (cuda/impl/<version>.cu, interface cuda/impl/impl.h) as the region of
// interest; then the device-error check, the golden capture, the optional check against the host reference and the
// prints. One executable per version (block_scan_<version>_cuda): upstream ran the three BlockScan algorithms at six
// (threads, items per thread) pairs one after the other in one process (18 variants, each with 100 untimed warm-up
// launches and a chrono timer); here each version is one algorithm at upstream's first pair (1024 threads x 1 item) in
// its own process, and its ROI is the only measured time.
//
// Task redefined 2026-11-29 (the user's decision, class E). Upstream's every thread block loaded the same 1024-int tile
// (h_in[i] = i % 17) and stored the same 1025 results, so grid_size only replicated one block's work (a candidate that
// launched one block passed every check, measured 2026-10-28). Now block b scans its own tile b of a grid_size x
// TILE_SIZE input: the input is grid_size tiles of signed values uniform in [-2^21, 2^21) from a splitmix64 stream
// (every partial sum of one tile lies in [-2^31, 2^31 - 1024]: no int overflow), the output is the grid_size x
// TILE_SIZE tile-wise exclusive prefix sums followed by the grid_size aggregates. The values are a project choice
// (upstream's i % 17 is the same in every 17th tile and has a closed form); `--probe` uses the same generator with a
// per-version seed.
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <stdio.h>
#include <string.h>
#include <cstdlib>
#include <cuda_runtime.h>
#include "impl/impl.h"

// HPC-Performance-AI correctness switch. The host-side CPU reference below runs ONLY on an
// explicit offline request (HPCPERF_CPU_REFERENCE=1; tools/golden/hpcperf_golden.py make uses it
// once to validate the frozen golden reference); by default it is skipped and correctness is
// judged by comparing the captured output (hpcperf_golden_output, HPCPERF_GOLDEN_DUMP) with the
// frozen B200 golden reference (tools/golden).
static bool hpcperf_skip_verify() {
  return !hpcperf_cpu_reference_enabled();
}


int grid_size = 1;
int repeat = 100;
bool g_probe = false;   // correctness-probe data (per-version seed, `--probe`); never a performance input

// the largest accepted grid_size: 2^20 tiles = 2^30 ints (4 GiB in, 4 GiB + 4 MiB out); every index fits size_t
static const int MAX_GRID_SIZE = 1 << 20;

/**
 * Initialize the problem (num_tiles tiles of TILE_SIZE ints) and the host reference: h_reference[0 .. n) the tile-wise
 * exclusive prefix sums, h_reference[n + t] the aggregate (total) of tile t, n = num_tiles x TILE_SIZE. The values are
 * a splitmix64 stream from seed s, 22 random bits each -> uniform in [-2^21, 2^21): every partial sum of one tile of
 * 1024 such values lies in [-2^31, 2^31 - 1024], so no int overflow can occur (on the device or here).
 */
void Initialize(
    int *h_in,
    int *h_reference,
    size_t num_tiles,
    unsigned long long s)
{
  const size_t n = num_tiles * TILE_SIZE;
  for (size_t t = 0; t < num_tiles; ++t)
  {
    int inclusive = 0;
    for (size_t i = t * TILE_SIZE; i < (t + 1) * TILE_SIZE; ++i)
    {
      unsigned long long z = (s += 0x9E3779B97F4A7C15ull);
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
      z ^= z >> 31;
      h_in[i] = static_cast<int>(z >> 42) - (1 << 21);    // 22 random bits -> [-2^21, 2^21)
      h_reference[i] = inclusive;
      inclusive += h_in[i];
    }
    h_reference[n + t] = inclusive;
  }
}


// [HPC-Performance-AI fix] a failed run must not exit 0: a launch error of an implementation's kernels need not be
// returned by its checked runtime calls and may still be pending after the ROI; checked there
static void hpcperf_check_device(const char *where) {
  cudaError_t hpcperf_err = cudaDeviceSynchronize();
  if (hpcperf_err == cudaSuccess) hpcperf_err = cudaGetLastError();
  if (hpcperf_err != cudaSuccess) { fprintf(stderr, "CUDA error after %s: %s\n", where, cudaGetErrorString(hpcperf_err)); exit(1); }
}


int main(int argc, char** argv)
{
  if (argc != 3 && !(argc == 4 && strcmp(argv[3], "--probe") == 0)) {
    printf("The benchmark computes the exclusive prefix sum of each of grid_size tiles of 1024 ints, ");
    printf("one tile per thread block (cub::BlockScan)\n");
    printf("Usage: %s <grid_size> <repeat> [--probe]\n", argv[0]);
    printf("grid_size specifies the number of tiles (= thread blocks)");
    return 1;
  }

  grid_size = atoi(argv[1]);
  repeat = atoi(argv[2]);
  g_probe = (argc == 4);
  if (grid_size < 1 || grid_size > MAX_GRID_SIZE || repeat < 1) {
    printf("grid_size must be in [1, %d] and repeat >= 1\n", MAX_GRID_SIZE);
    return 1;
  }
  if (g_probe) printf("correctness probe: a per-version seed for the tile values (set-up data only)\n");

  // the registered launch configuration's tile layout (part of the golden output names and of the probe seed)
  const int BLOCK_THREADS = 1024;
  const int ITEMS_PER_THREAD = 1;
  static_assert(BLOCK_THREADS * ITEMS_PER_THREAD == TILE_SIZE, "the registered tile");

  const size_t num_items = (size_t)grid_size * TILE_SIZE;
  const size_t num_out = num_items + (size_t)grid_size;

  // Allocate host arrays
  int *h_in        = new int[num_items];
  int *h_reference = new int[num_out];
  int *h_gpu       = new int[num_out];

  // Initialize problem and reference output on host: the performance inputs use one fixed seed (every version scans
  // the same data); the probe derives its seed from the version (0 / 1 / 2: raking / raking_memoize / warp_scans)
  const unsigned long long probe_alg =
      (strcmp(impl_version, "raking") == 0) ? 0 : (strcmp(impl_version, "raking_memoize") == 0) ? 1 : 2;
  const unsigned long long seed = g_probe ? (0x5EED5CA9ull ^ (probe_alg << 32) ^ BLOCK_THREADS) : 0x5CA75EEDull;
  Initialize(h_in, h_reference, (size_t)grid_size, seed);

  // tools/golden: the output is poisoned (all-ones bytes, -1 in every int) before the ROI, so an implementation that
  // does not write it fails the check instead of passing on stale memory
  memset(h_gpu, 0xFF, sizeof(int) * num_out);
  Input in = {h_in, grid_size, repeat};
  Output out = {h_gpu};

  cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the linked implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the prefix sums and the aggregates are in host memory
  hpcperf_check_device(impl_version);  // [HPC-Performance-AI fix] a failed run must not exit 0
  impl_release();

  printf("BlockScan algorithm %s on %zu items in %d tiles (%d timing iterations, %d threads, %d items per thread):\n",
      (strcmp(impl_version, "raking") == 0) ? "BLOCK_SCAN_RAKING" : (strcmp(impl_version, "raking_memoize") == 0) ? "BLOCK_SCAN_RAKING_MEMOIZE" : "BLOCK_SCAN_WARP_SCANS",
      num_items, grid_size, repeat, BLOCK_THREADS, ITEMS_PER_THREAD);

  // Check results (HPCPERF_CPU_REFERENCE=1 only, golden make): the copied-back output of the launches, after the ROI
  if (hpcperf_skip_verify()) {
    printf("SKIP_VERIFY\n");
  } else {
    printf("\tOutput items: ");
    int compare = memcmp(h_gpu, h_reference, num_items * sizeof(int));
    printf("%s\n", compare ? "FAIL" : "PASS");

    // Check the aggregates of all tiles
    printf("\tAggregate: ");
    compare = memcmp(h_gpu + num_items, h_reference + num_items, (size_t)grid_size * sizeof(int));
    printf("%s\n", compare ? "FAIL" : "PASS");
  }
  {
    char hpcperf_name[96];  // tools/golden: the checked output of this version (scan.<version>.t1024.i1)
    snprintf(hpcperf_name, sizeof(hpcperf_name), "scan.%s.t%d.i%d", impl_version, BLOCK_THREADS, ITEMS_PER_THREAD);
    hpcperf_golden_output(hpcperf_name, h_gpu, num_out, "i32");
  }

  // Cleanup
  if (h_in) delete[] h_in;
  if (h_reference) delete[] h_reference;
  if (h_gpu) delete[] h_gpu;

  return 0;
}
