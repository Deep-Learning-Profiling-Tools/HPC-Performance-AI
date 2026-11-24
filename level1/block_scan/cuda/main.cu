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
// block_scan: the frozen DRIVER (HeCBench block-scan-cuda). It generates the tile (upstream's h_in[i] = i % 17, or the
// correctness probe's signed tile with `--probe`) and the host reference prefix sums in host memory, creates the
// device context and times one call of the linked implementation (cuda/impl/<version>.cu, interface
// cuda/impl/impl.h) as the region of interest; then the device-error check, the golden capture, the optional check
// against the host reference and the prints. One executable per version (block_scan_<version>_cuda): upstream ran
// the three BlockScan algorithms at six (threads, items per thread) pairs one after the other in one process (18
// variants, each with 100 untimed warm-up launches and a chrono timer); here each version is one algorithm at
// upstream's first pair (1024 threads x 1 item) in its own process, and its ROI is the only measured time.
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
// frozen B200 golden reference (tools/golden). No kernel, data initialization, tolerance or
// algorithm is touched.
static bool hpcperf_skip_verify() {
  return !hpcperf_cpu_reference_enabled();
}


int grid_size = 1;
int repeat = 100;
bool g_probe = false;   // correctness-probe tile data (InitializeProbe, `--probe`); never a performance input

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
 * tools/golden correctness probe (`--probe`, registry input probe-randsigned; set-up data only: the kernel, the
 * grid and the launches are unchanged). Upstream's tile h_in[i] = i % 17 is a fixed pattern of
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

  // the registered launch configuration's tile layout (part of the golden output names and of the probe seed)
  const int BLOCK_THREADS = 1024;
  const int ITEMS_PER_THREAD = 1;
  static_assert(BLOCK_THREADS * ITEMS_PER_THREAD == TILE_SIZE, "the registered tile");

  // Allocate host arrays
  int *h_in        = new int[TILE_SIZE];
  int *h_reference = new int[TILE_SIZE];
  int *h_gpu       = new int[TILE_SIZE + 1];

  // Initialize problem and reference output on host
  const unsigned long long probe_alg =   // 0 / 1 / 2: raking / raking_memoize / warp_scans (upstream's 18 variants)
      (strcmp(impl_version, "raking") == 0) ? 0 : (strcmp(impl_version, "raking_memoize") == 0) ? 1 : 2;
  const unsigned long long probe_seed = 0x5EED5CA9ull ^ (probe_alg << 32) ^ BLOCK_THREADS;   // per variant
  int h_aggregate = g_probe ? InitializeProbe(h_in, h_reference, TILE_SIZE, probe_seed) : Initialize(h_in, h_reference, TILE_SIZE);

  // tools/golden: the output is poisoned (all-ones bytes, -1 in every int) before the ROI, so an implementation that
  // does not write it fails the check instead of passing on stale memory
  memset(h_gpu, 0xFF, sizeof(int) * (TILE_SIZE + 1));
  Input in = {h_in, grid_size, repeat};
  Output out = {h_gpu};

  cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the linked implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the prefix sums and the aggregate are in host memory
  hpcperf_check_device(impl_version);  // [HPC-Performance-AI fix] a failed run must not exit 0
  impl_release();

  printf("BlockScan algorithm %s on %d items (%d timing iterations, %d blocks, %d threads, %d items per thread):\n",
      (strcmp(impl_version, "raking") == 0) ? "BLOCK_SCAN_RAKING" : (strcmp(impl_version, "raking_memoize") == 0) ? "BLOCK_SCAN_RAKING_MEMOIZE" : "BLOCK_SCAN_WARP_SCANS",
      TILE_SIZE, repeat, grid_size, BLOCK_THREADS, ITEMS_PER_THREAD);

  // Check results (HPCPERF_CPU_REFERENCE=1 only, golden make): the copied-back output of the launches, after the ROI
  // (upstream checked the first of its 100 warm-up launches, compared on the device copy)
  if (hpcperf_skip_verify()) {
    printf("SKIP_VERIFY\n");
  } else {
    printf("\tOutput items: ");
    int compare = memcmp(h_gpu, h_reference, TILE_SIZE * sizeof(int));
    printf("%s\n", compare ? "FAIL" : "PASS");

    // Check total aggregate
    printf("\tAggregate: ");
    compare = memcmp(h_gpu + TILE_SIZE, &h_aggregate, sizeof(int));
    printf("%s\n", compare ? "FAIL" : "PASS");
  }
  {
    char hpcperf_name[96];  // tools/golden: the checked output of this version (scan.<version>.t1024.i1)
    snprintf(hpcperf_name, sizeof(hpcperf_name), "scan.%s.t%d.i%d", impl_version, BLOCK_THREADS, ITEMS_PER_THREAD);
    hpcperf_golden_output(hpcperf_name, h_gpu, TILE_SIZE + 1, "i32");
  }

  // Cleanup
  if (h_in) delete[] h_in;
  if (h_reference) delete[] h_reference;
  if (h_gpu) delete[] h_gpu;

  return 0;
}
