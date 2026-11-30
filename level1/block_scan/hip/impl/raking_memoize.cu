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

// block_scan, implementation raking_memoize (hipcub::BlockScan with the raking algorithm, the partial sums memoized
// in registers, BLOCK_SCAN_RAKING_MEMOIZE); HeCBench block-scan-hip.
// The whole task between the driver's ROI markers (hip/main.cu): device allocation, the upload of the grid_size
// tiles (TILE_SIZE ints each), the `repeat` launches of BlockPrefixSumKernel over grid_size blocks -- block b scans
// tile b -- and the copy of the grid_size x TILE_SIZE prefix sums and the grid_size aggregates back to the host. One
// launch configuration: upstream's first one, 1024 threads x 1 item per thread (upstream ran 6 (threads, items) pairs
// per algorithm). Upstream's untimed warm-up launches, its chrono timer, the synchronize that only served it and its
// prints are gone (the driver's ROI is the measured time). Task redefined 2026-11-29 (the user's decision, class E):
// upstream's every block loaded the same tile and stored the same TILE_SIZE + 1 ints, so all blocks but one were
// redundant and grid_size only replicated work; now block b reads tile b and writes its own prefix sums and
// aggregate (the tile offset and the aggregate index below are the only device-code change). The order of the
// device calls is upstream's.
#include "impl.h"
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <cstdlib>
#include <hipcub/block/block_load.hpp>
#include <hipcub/block/block_store.hpp>
#include <hipcub/block/block_scan.hpp>

using namespace hipcub;

#define GPU_CHECK(x) do { \
  hipError_t err = x; \
  if (err != hipSuccess) { \
    printf("HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
    exit(1); \
  } \
} while (0)

/**
 * Simple kernel for performing a block-wide exclusive prefix sum over integers
 */
template <int                     BLOCK_THREADS,
          int                     ITEMS_PER_THREAD,
          BlockScanAlgorithm      ALGORITHM>
__global__ void BlockPrefixSumKernel(
    const int   *d_in,          // grid_size tiles of input, block b scans tile b
    int         *d_out)         // grid_size tiles of prefix sums, then grid_size aggregates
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

  // this block's tile (the input and output offset) [HPC-Performance-AI: each block scans its own tile]
  const size_t tile_offset = (size_t)blockIdx.x * (BLOCK_THREADS * ITEMS_PER_THREAD);

  // Per-thread tile data
  int data[ITEMS_PER_THREAD];

  // Load items into a blocked arrangement
  BlockLoadT(temp_storage.load).Load(d_in + tile_offset, data);

  // Barrier for smem reuse
  __syncthreads();

  // Compute exclusive prefix sum
  int aggregate;
  BlockScanT(temp_storage.scan).ExclusiveSum(data, data, aggregate);

  // Barrier for smem reuse
  __syncthreads();

  // Store items from a blocked arrangement
  BlockStoreT(temp_storage.store).Store(d_out + tile_offset, data);

  // Store aggregate and elapsed clocks
  if (threadIdx.x == 0)
  {
    d_out[(size_t)gridDim.x * (BLOCK_THREADS * ITEMS_PER_THREAD) + blockIdx.x] = aggregate;
  }
}

extern const char impl_version[] = "raking_memoize";

static const int BLOCK_THREADS = 1024;
static const int ITEMS_PER_THREAD = 1;
static const BlockScanAlgorithm ALGORITHM = BLOCK_SCAN_RAKING_MEMOIZE;
static_assert(BLOCK_THREADS * ITEMS_PER_THREAD == TILE_SIZE, "one tile per thread block");

static int *d_in = NULL;
static int *d_out = NULL;

void impl_run(const Input &in, Output &out)
{
  // grid_size tiles in; grid_size tiles of prefix sums + grid_size aggregates out
  const size_t num_items = (size_t)in.grid_size * TILE_SIZE;
  const size_t num_out = num_items + (size_t)in.grid_size;

  // Initialize device arrays
  GPU_CHECK(hipMalloc((void**)&d_in, sizeof(int) * num_items));
  GPU_CHECK(hipMalloc((void**)&d_out, sizeof(int) * num_out));

  // Copy problem to device
  GPU_CHECK(hipMemcpy(d_in, in.h_in, sizeof(int) * num_items, hipMemcpyHostToDevice));

  for (int i = 0; i < in.repeat; ++i)
  {
    // Run aggregate/prefix kernel
    BlockPrefixSumKernel<BLOCK_THREADS, ITEMS_PER_THREAD, ALGORITHM><<<in.grid_size, BLOCK_THREADS>>>(
        d_in,
        d_out);
  }

  // the grid_size x TILE_SIZE tile-wise exclusive prefix sums followed by the grid_size aggregates, as written by the
  // last launch (every launch writes the same bits: `repeat` is a pure repetition, 1 in every registered input)
  GPU_CHECK(hipMemcpy(out.h_out, d_out, sizeof(int) * num_out, hipMemcpyDeviceToHost));
}

void impl_release()
{
  if (d_in) GPU_CHECK(hipFree(d_in));
  if (d_out) GPU_CHECK(hipFree(d_out));
}
