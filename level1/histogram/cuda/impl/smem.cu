/******************************************************************************
 * Copyright (c) 2011-2018, NVIDIA CORPORATION.  All rights reserved.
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

// histogram, implementation smem (shared-memory atomics; HeCBench histogram-cuda, CUB's histogram_smem_atomics.h):
// each of the 16 x 16 blocks of 32 x 4 threads bins its pixels into a privatized partial histogram in shared memory
// with atomicAdd and stores it to its slice of a partial-histogram buffer; a second kernel sums the 256 slices per
// bin. The whole task of a genre between the driver's ROI markers (cuda/main.cu): device allocation, the upload of
// the image, the timing_iterations histogram computations -- each, as upstream, queries the device properties
// (unused), allocates and frees the 1 MB partial-histogram buffer and launches the two kernels -- and the copy of
// the histogram back to the host. Upstream's per-call GPU event timer (and the event synchronize that only served
// it), the warm-up flag and the timing prints are gone (the driver's ROI is the measured time); kernels, launch
// configuration and the order of the device calls are upstream's.
#include "impl.h"
#include <cuda_runtime.h>

// Decode float4 pixel into bins
template <int NUM_BINS, int ACTIVE_CHANNELS>
__device__ __forceinline__ void DecodePixel(float4 &pixel, unsigned int (&bins)[ACTIVE_CHANNELS])
{
    float samples[4];
    samples[0] = pixel.x;
    samples[1] = pixel.y;
    samples[2] = pixel.z;
    samples[3] = pixel.w;

    #pragma unroll
    for (int CHANNEL = 0; CHANNEL < ACTIVE_CHANNELS; ++CHANNEL)
        bins[CHANNEL] = (unsigned int) (samples[CHANNEL] * float(NUM_BINS));
}

// Decode uchar4 pixel into bins
template <int NUM_BINS, int ACTIVE_CHANNELS>
__device__ __forceinline__ void DecodePixel(uchar4 pixel, unsigned int (&bins)[ACTIVE_CHANNELS])
{
    unsigned char samples[4];
    samples[0] = pixel.x;
    samples[1] = pixel.y;
    samples[2] = pixel.z;
    samples[3] = pixel.w;

    #pragma unroll
    for (int CHANNEL = 0; CHANNEL < ACTIVE_CHANNELS; ++CHANNEL)
        bins[CHANNEL] = (unsigned int) (samples[CHANNEL]);
}

// Decode uchar1 pixel into bins
template <int NUM_BINS, int ACTIVE_CHANNELS>
__device__ __forceinline__ void DecodePixel(uchar1 pixel, unsigned int (&bins)[ACTIVE_CHANNELS])
{
    bins[0] = (unsigned int) pixel.x;
}

    // First-pass histogram kernel (binning into privatized counters)
    template <
        int         NUM_PARTS,
        int         ACTIVE_CHANNELS,
        int         NUM_BINS,
        typename    PixelType>
    __global__ void histogram_smem_atomics(
        const PixelType *in,
        int width,
        int height,
        unsigned int *out)
    {
        // global position and size
        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;
        int nx = blockDim.x * gridDim.x;
        int ny = blockDim.y * gridDim.y;

        // threads in workgroup
        int t = threadIdx.x + threadIdx.y * blockDim.x; // thread index in workgroup, linear in 0..nt-1
        int nt = blockDim.x * blockDim.y; // total threads in workgroup

        // group index in 0..ngroups-1
        int g = blockIdx.x + blockIdx.y * gridDim.x;

        // initialize smem
        __shared__ unsigned int smem[ACTIVE_CHANNELS * NUM_BINS + 3];
        for (int i = t; i < ACTIVE_CHANNELS * NUM_BINS + 3; i += nt)
            smem[i] = 0;
        __syncthreads();

        // process pixels
        // updates our group's partial histogram in smem
        for (int col = x; col < width; col += nx)
        {
            for (int row = y; row < height; row += ny)
            {
                PixelType pixel = in[row * width + col];

                unsigned int bins[ACTIVE_CHANNELS];
                DecodePixel<NUM_BINS>(pixel, bins);

                #pragma unroll
                for (int CHANNEL = 0; CHANNEL < ACTIVE_CHANNELS; ++CHANNEL)
                    atomicAdd(&smem[(NUM_BINS * CHANNEL) + bins[CHANNEL] + CHANNEL], 1);
            }
        }

        __syncthreads();

        // move to our workgroup's slice of output
        out += g * NUM_PARTS;

        // store local output to global
        for (int i = t; i < NUM_BINS; i += nt)
        {
            #pragma unroll
            for (int CHANNEL = 0; CHANNEL < ACTIVE_CHANNELS; ++CHANNEL)
                out[i + NUM_BINS * CHANNEL] = smem[i + NUM_BINS * CHANNEL + CHANNEL];
        }
    }

    // Second pass histogram kernel (accumulation)
    template <
        int         NUM_PARTS,
        int         ACTIVE_CHANNELS,
        int         NUM_BINS>
    __global__ void histogram_smem_accum(
        const unsigned int *in,
        int n,
        unsigned int *out)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i > ACTIVE_CHANNELS * NUM_BINS) return; // out of range
        unsigned int total = 0;
        for (int j = 0; j < n; j++)
            total += in[i + NUM_PARTS * j];
        out[i] = total;
    }


template <
    int         ACTIVE_CHANNELS,
    int         NUM_BINS,
    typename    PixelType>
static void run_smem_atomics(
    PixelType *d_image,
    int width,
    int height,
    unsigned int *d_hist)
{
    enum
    {
        NUM_PARTS = 1024
    };

    cudaDeviceProp props;
    cudaGetDeviceProperties(&props, 0);

    dim3 block(32, 4);
    dim3 grid(16, 16);
    int total_blocks = grid.x * grid.y;

    // allocate partial histogram
    unsigned int *d_part_hist;
    cudaMalloc(&d_part_hist, total_blocks * NUM_PARTS * sizeof(unsigned int));

    dim3 block2(128);
    dim3 grid2((ACTIVE_CHANNELS * NUM_BINS + block2.x - 1) / block2.x);

    histogram_smem_atomics<NUM_PARTS, ACTIVE_CHANNELS, NUM_BINS><<<grid, block>>>(
        d_image,
        width,
        height,
        d_part_hist);

    histogram_smem_accum<NUM_PARTS, ACTIVE_CHANNELS, NUM_BINS><<<grid2, block2>>>(
        d_part_hist,
        total_blocks,
        d_hist);

    cudaFree(d_part_hist);
}

// one genre (upstream's TestMethods set-up + RunTest of this variant): the image to the device, the histogram buffer,
// the timing_iterations computations, the histogram of the last one back to the host
template <
    int         ACTIVE_CHANNELS,
    int         NUM_BINS,
    typename    PixelType>
static void run_genre(const Input<PixelType> &in, Output &out, PixelType *&d_pixels, unsigned int *&d_hist)
{
    // Copy data to gpu
    size_t pixel_bytes = in.width * in.height * sizeof(PixelType);
    cudaMalloc((void**) &d_pixels, pixel_bytes);
    cudaMemcpy(d_pixels, in.pixels, pixel_bytes, cudaMemcpyHostToDevice);

    // Allocate results array on gpu
    size_t histogram_bytes = NUM_BINS * ACTIVE_CHANNELS * sizeof(unsigned int);
    cudaMalloc((void **) &d_hist, histogram_bytes);

    for (int i = 0; i < in.timing_iterations; i++)
    {
        run_smem_atomics<ACTIVE_CHANNELS, NUM_BINS>(d_pixels, in.width, in.height, d_hist);
    }

    cudaMemcpy(out.hist, d_hist, histogram_bytes, cudaMemcpyDeviceToHost);
}

extern const char impl_version[] = "smem";

static uchar1 *d_uchar1_pixels;
static uchar4 *d_uchar4_pixels;
static float4 *d_float4_pixels;
static unsigned int *d_uchar1_hist;
static unsigned int *d_uchar4_hist;
static unsigned int *d_float4_hist;

void impl_run(const Input<uchar1> &in, Output &out)
{
    run_genre<HPCPERF_CHANNELS_UCHAR1, HPCPERF_NUM_BINS>(in, out, d_uchar1_pixels, d_uchar1_hist);
}

void impl_run(const Input<uchar4> &in, Output &out)
{
    run_genre<HPCPERF_CHANNELS_4, HPCPERF_NUM_BINS>(in, out, d_uchar4_pixels, d_uchar4_hist);
}

void impl_run(const Input<float4> &in, Output &out)
{
    run_genre<HPCPERF_CHANNELS_4, HPCPERF_NUM_BINS>(in, out, d_float4_pixels, d_float4_hist);
}

void impl_release()
{
    cudaFree(d_uchar1_pixels);
    cudaFree(d_uchar1_hist);
    cudaFree(d_uchar4_pixels);
    cudaFree(d_uchar4_hist);
    cudaFree(d_float4_pixels);
    cudaFree(d_float4_hist);
}
