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

// histogram: the frozen DRIVER (HeCBench histogram-cuda, from CUB's experimental histogram_compare.cu). It generates
// (or reads) the image and its uchar1 and float4 conversions in host memory, creates the device context and times the
// three calls of the linked implementation (cuda/impl/<version>.cu, interface cuda/impl/impl.h; one per pixel genre)
// as one region of interest; then the device-error check, the golden capture, the optional check against the CPU
// histograms and the prints. One executable per version (histogram_<version>_cuda): upstream ran both variants
// (shared- and global-memory atomics) of every genre in one process, each with its own GPU event timer; here each
// version is its own process and its ROI is the only measured time. `--genre=<uchar1|uchar4|float4>` (2026-11-24, the
// pixel genre as a problem parameter of the size tiers) computes that one genre only; without it all three, in
// upstream's order.
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <stdio.h>
#include <map>
#include <vector>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <climits>
#include "test_util.h"
#include "impl/impl.h"

#include <cstdlib>

// HPC-Performance-AI correctness switch. The host-side CPU reference below runs ONLY on an
// explicit offline request (HPCPERF_CPU_REFERENCE=1; tools/golden/hpcperf_golden.py make uses it
// once to validate the frozen golden reference); by default it is skipped and correctness is
// judged by comparing the captured outputs (hpcperf_golden_output, HPCPERF_GOLDEN_DUMP) with the
// frozen B200 golden reference (tools/golden). No kernel, data initialization, tolerance or
// algorithm is touched.
static bool hpcperf_skip_verify() {
  return !hpcperf_cpu_reference_enabled();
}

// [HPC-Performance-AI fix] a failed run must not exit 0: the device calls inside the ROI are unchecked (as upstream),
// so an allocation, launch or copy error is still pending after an entry's END; checked there, outside the ROI
static void hpcperf_check_device(const char *where) {
  cudaError_t hpcperf_err = cudaDeviceSynchronize();
  if (hpcperf_err == cudaSuccess) hpcperf_err = cudaGetLastError();
  if (hpcperf_err != cudaSuccess) {
    fprintf(stderr, "CUDA error after %s: %s\n", where, cudaGetErrorString(hpcperf_err));
    exit(1);
  }
}

//---------------------------------------------------------------------
// Globals, constants, and type declarations
//---------------------------------------------------------------------

// Ensure printing of CUDA runtime errors to console

bool                    g_verbose = false;  // Whether to display input/output to console


//---------------------------------------------------------------------
// Targa (.tga) image file parsing
//---------------------------------------------------------------------

/**
 * TGA image header info
 */
struct TgaHeader
{
    char idlength;
    char colormaptype;
    char datatypecode;
    short colormaporigin;
    short colormaplength;
    char colormapdepth;
    short x_origin;
    short y_origin;
    short width;
    short height;
    char bitsperpixel;
    char imagedescriptor;

    void Parse (FILE *fptr)
    {
        idlength = fgetc(fptr);
        colormaptype = fgetc(fptr);
        datatypecode = fgetc(fptr);
        fread(&colormaporigin, 2, 1, fptr);
        fread(&colormaplength, 2, 1, fptr);
        colormapdepth = fgetc(fptr);
        fread(&x_origin, 2, 1, fptr);
        fread(&y_origin, 2, 1, fptr);
        fread(&width, 2, 1, fptr);
        fread(&height, 2, 1, fptr);
        bitsperpixel = fgetc(fptr);
        imagedescriptor = fgetc(fptr);
    }

    void Display (FILE *fptr)
    {
        fprintf(fptr, "ID length:           %d\n", idlength);
        fprintf(fptr, "Color map type:      %d\n", colormaptype);
        fprintf(fptr, "Image type:          %d\n", datatypecode);
        fprintf(fptr, "Color map offset:    %d\n", colormaporigin);
        fprintf(fptr, "Color map length:    %d\n", colormaplength);
        fprintf(fptr, "Color map depth:     %d\n", colormapdepth);
        fprintf(fptr, "X origin:            %d\n", x_origin);
        fprintf(fptr, "Y origin:            %d\n", y_origin);
        fprintf(fptr, "Width:               %d\n", width);
        fprintf(fptr, "Height:              %d\n", height);
        fprintf(fptr, "Bits per pixel:      %d\n", bitsperpixel);
        fprintf(fptr, "Descriptor:          %d\n", imagedescriptor);
    }
};


/**
 * Decode image byte data into pixel
 */
void ParseTgaPixel(uchar4 &pixel, unsigned char *tga_pixel, int bytes)
{
    if (bytes == 4)
    {
        pixel.x = tga_pixel[2];
        pixel.y = tga_pixel[1];
        pixel.z = tga_pixel[0];
        pixel.w = tga_pixel[3];
    }
    else if (bytes == 3)
    {
        pixel.x = tga_pixel[2];
        pixel.y = tga_pixel[1];
        pixel.z = tga_pixel[0];
        pixel.w = 0;
    }
    else if (bytes == 2)
    {
        pixel.x = (tga_pixel[1] & 0x7c) << 1;
        pixel.y = ((tga_pixel[1] & 0x03) << 6) | ((tga_pixel[0] & 0xe0) >> 2);
        pixel.z = (tga_pixel[0] & 0x1f) << 3;
        pixel.w = (tga_pixel[1] & 0x80);
    }
}


/**
 * Reads a .tga image file
 */
void ReadTga(uchar4* &pixels, int &width, int &height, const char *filename)
{
    // Open the file
    FILE *fptr;
    if ((fptr = fopen(filename, "rb")) == NULL)
    {
        fprintf(stderr, "File open failed\n");
        exit(-1);
    }

    // Parse header
    TgaHeader header;
    header.Parse(fptr);
//    header.Display(stdout);
    width = header.width;
    height = header.height;

    // Verify compatibility
    if (header.datatypecode != 2 && header.datatypecode != 10)
    {
        fprintf(stderr, "Can only handle image type 2 and 10\n");
        exit(-1);
    }
    if (header.bitsperpixel != 16 && header.bitsperpixel != 24 && header.bitsperpixel != 32)
    {
        fprintf(stderr, "Can only handle pixel depths of 16, 24, and 32\n");
        exit(-1);
    }
    if (header.colormaptype != 0 && header.colormaptype != 1)
    {
        fprintf(stderr, "Can only handle color map types of 0 and 1\n");
        exit(-1);
    }

    // Skip unnecessary header info
    int skip_bytes = header.idlength + (header.colormaptype * header.colormaplength);
    fseek(fptr, skip_bytes, SEEK_CUR);

    // Read the image
    size_t pixel_bytes = header.bitsperpixel / 8;

    // Allocate and initialize pixel data
    size_t image_bytes = width * height * sizeof(uchar4);
    if ((pixels == NULL) && ((pixels = (uchar4*) malloc(image_bytes)) == NULL))
    {
        fprintf(stderr, "malloc of image failed\n");
        exit(-1);
    }
    memset(pixels, 0, image_bytes);

    // Parse pixels
    unsigned char   tga_pixel[5];
    int             current_pixel = 0;
    while (current_pixel < header.width * header.height)
    {
        if (header.datatypecode == 2)
        {
            // Uncompressed
            if (fread(tga_pixel, 1, pixel_bytes, fptr) != pixel_bytes)
            {
                fprintf(stderr, "Unexpected end of file at pixel %d  (uncompressed)\n", current_pixel);
                exit(-1);
            }
            ParseTgaPixel(pixels[current_pixel], tga_pixel, pixel_bytes);
            current_pixel++;
        }
        else if (header.datatypecode == 10)
        {
            // Compressed
            if (fread(tga_pixel, 1, pixel_bytes + 1, fptr) != pixel_bytes + 1)
            {
                fprintf(stderr, "Unexpected end of file at pixel %d (compressed)\n", current_pixel);
                exit(-1);
            }
            int run_length = tga_pixel[0] & 0x7f;
            ParseTgaPixel(pixels[current_pixel], &(tga_pixel[1]), pixel_bytes);
            current_pixel++;

            if (tga_pixel[0] & 0x80)
            {
                // RLE chunk
                for (int i = 0; i < run_length; i++)
                {
                    ParseTgaPixel(pixels[current_pixel], &(tga_pixel[1]), pixel_bytes);
                    current_pixel++;
                }
            }
            else
            {
                // Normal chunk
                for (int i = 0; i < run_length; i++)
                {
                    if (fread(tga_pixel, 1, pixel_bytes, fptr) != pixel_bytes)
                    {
                        fprintf(stderr, "Unexpected end of file at pixel %d (normal)\n", current_pixel);
                        exit(-1);
                    }
                    ParseTgaPixel(pixels[current_pixel], tga_pixel, pixel_bytes);
                    current_pixel++;
                }
            }
        }
    }

    // Close file
    fclose(fptr);
}



//---------------------------------------------------------------------
// Random image generation
//---------------------------------------------------------------------

/**
 * Generate a random image with specified entropy
 */
void GenerateRandomImage(uchar4* &pixels, int width, int height, int entropy_reduction)
{
    int num_pixels = width * height;
    size_t image_bytes = num_pixels * sizeof(uchar4);
    if ((pixels == NULL) && ((pixels = (uchar4*) malloc(image_bytes)) == NULL))
    {
        fprintf(stderr, "malloc of image failed\n");
        exit(-1);
    }

    for (int i = 0; i < num_pixels; ++i)
    {
        RandomBits(pixels[i].x, entropy_reduction);
        RandomBits(pixels[i].y, entropy_reduction);
        RandomBits(pixels[i].z, entropy_reduction);
        RandomBits(pixels[i].w, entropy_reduction);
    }
}



//---------------------------------------------------------------------
// Histogram verification
//---------------------------------------------------------------------

// Decode float4 pixel into bins
template <int NUM_BINS, int ACTIVE_CHANNELS>
void DecodePixelGold(float4 pixel, unsigned int (&bins)[ACTIVE_CHANNELS])
{
    float* samples = reinterpret_cast<float*>(&pixel);

    for (int CHANNEL = 0; CHANNEL < ACTIVE_CHANNELS; ++CHANNEL)
        bins[CHANNEL] = (unsigned int) (samples[CHANNEL] * float(NUM_BINS));
}

// Decode uchar4 pixel into bins
template <int NUM_BINS, int ACTIVE_CHANNELS>
void DecodePixelGold(uchar4 pixel, unsigned int (&bins)[ACTIVE_CHANNELS])
{
    unsigned char* samples = reinterpret_cast<unsigned char*>(&pixel);

    for (int CHANNEL = 0; CHANNEL < ACTIVE_CHANNELS; ++CHANNEL)
        bins[CHANNEL] = (unsigned int) (samples[CHANNEL]);
}

// Decode uchar1 pixel into bins
template <int NUM_BINS, int ACTIVE_CHANNELS>
void DecodePixelGold(uchar1 pixel, unsigned int (&bins)[ACTIVE_CHANNELS])
{
    bins[0] = (unsigned int) pixel.x;
}


// Compute reference histogram.  Specialized for uchar4
template <
    int         ACTIVE_CHANNELS,
    int         NUM_BINS,
    typename    PixelType>
void HistogramGold(PixelType *image, int width, int height, unsigned int* hist)
{
    memset(hist, 0, ACTIVE_CHANNELS * NUM_BINS * sizeof(unsigned int));

    for (int i = 0; i < width; i++)
    {
        for (int j = 0; j < height; j++)
        {
            PixelType pixel = image[i + j * width];

            unsigned int bins[ACTIVE_CHANNELS];
            DecodePixelGold<NUM_BINS>(pixel, bins);

            for (int CHANNEL = 0; CHANNEL < ACTIVE_CHANNELS; ++CHANNEL)
            {
                hist[(NUM_BINS * CHANNEL) + bins[CHANNEL]]++;
            }
        }
    }
}




//---------------------------------------------------------------------
// Test execution
//---------------------------------------------------------------------

/**
 * Check one genre's histogram (HPCPERF_CPU_REFERENCE=1 only) against its CPU histogram, as upstream's
 * CompareDeviceResults(h_reference, d_data, n, true, g_verbose) did -- on the host copy the ROI produced
 */
template <typename S, typename T>
int CompareHostResults(S *h_reference, T *h_data, size_t num_items, bool verbose, bool display_data)
{
    // Display data
    if (display_data)
    {
        printf("Reference:\n");
        for (int i = 0; i < int(num_items); i++)
        {
            std::cout << CoutCast(h_reference[i]) << ", ";
        }
        printf("\n\nComputed:\n");
        for (int i = 0; i < int(num_items); i++)
        {
            std::cout << CoutCast(h_data[i]) << ", ";
        }
        printf("\n\n");
    }

    // Check
    return CompareResults(h_data, h_reference, num_items, verbose);
}

/**
 * Report one genre: the golden capture of its histogram, and with HPCPERF_CPU_REFERENCE=1 the CPU histogram and the
 * comparison (a mismatch exits 1 through AssertEquals, as upstream)
 */
template <
    int         ACTIVE_CHANNELS,
    int         NUM_BINS,
    typename    PixelType>
void ReportGenre(
    const char *                                    title,
    const char *                                    genre,
    PixelType*                                      h_pixels,
    const int                                       width,
    const int                                       height,
    unsigned int *                                  h_gpu_hist)
{
    printf("%s", title); fflush(stdout);

    {   // tools/golden: the checked output of this genre -- hist.<genre>.<version>
        char hpcperf_name[64];
        snprintf(hpcperf_name, sizeof(hpcperf_name), "hist.%s.%s", genre, impl_version);
        hpcperf_golden_output(hpcperf_name, h_gpu_hist, ACTIVE_CHANNELS * NUM_BINS, "u32");
    }

    printf("%s ", strcmp(impl_version, "smem") == 0 ? "Shared memory atomics" : "Global memory atomics"); fflush(stdout);
    if (hpcperf_skip_verify())
    {
        // default: nothing was compared (the CPU reference is skipped) -> SKIP_VERIFY, never PASS
        printf("SKIP_VERIFY\n");
        fflush(stdout);
        return;
    }
    // Compute reference cpu histogram
    unsigned int *h_hist = (unsigned int *) malloc(NUM_BINS * ACTIVE_CHANNELS * sizeof(unsigned int));
    HistogramGold<ACTIVE_CHANNELS, NUM_BINS>(h_pixels, width, height, h_hist);
    int compare = CompareHostResults(h_hist, h_gpu_hist, ACTIVE_CHANNELS * NUM_BINS, true, g_verbose);
    printf("\t%s\n", compare ? "FAIL" : "PASS");
    fflush(stdout);
    free(h_hist);
    AssertEquals(0, compare);
}


/**
 * Main
 */
int main(int argc, char **argv)
{
    // Initialize command line
    CommandLineArgs args(argc, argv);
    if (args.CheckCmdLineFlag("help"))
    {
        printf(
            "%s "
            "[--device=<device-id>] "
            "[--v] "
            "[--i=<timing iterations>] "
            "[--genre=<uchar1|uchar4|float4> (default: all three)] "
            "\n\t"
                "--file=<.tga filename> "
            "\n\t"
                "--entropy=<-1 (0%%), 0 (100%%), 1 (81%%), 2 (54%%), 3 (34%%), 4 (20%%), ..."
                "[--height=<default: 1080>] "
                "[--width=<default: 1920>] "
            "\n", argv[0]);
        exit(0);
    }

    std::string         filename;
    std::string         genre;              // [HPC-Performance-AI] --genre: one pixel genre (default: all three)
    int                 timing_iterations   = 100;
    int                 entropy_reduction   = 0;
    int                 height              = 1080;
    int                 width               = 1920;

    g_verbose = args.CheckCmdLineFlag("v");
    args.GetCmdLineArgument("i", timing_iterations);
    args.GetCmdLineArgument("file", filename);
    args.GetCmdLineArgument("height", height);
    args.GetCmdLineArgument("width", width);
    args.GetCmdLineArgument("entropy", entropy_reduction);
    args.GetCmdLineArgument("genre", genre);

    // [HPC-Performance-AI] the pixel genre is a problem parameter (size tiers, 2026-11-24): --genre=<uchar1|uchar4|float4>
    // computes that genre only (its conversion, its impl_run, its report); without --genre all three, as upstream.
    // An unknown genre and a generated image whose pixel count the int image code cannot hold are refused (exit 2).
    const bool run_uchar1 = genre.empty() || genre == "uchar1";
    const bool run_uchar4 = genre.empty() || genre == "uchar4";
    const bool run_float4 = genre.empty() || genre == "float4";
    if ((args.CheckCmdLineFlag("genre") && genre.empty()) || !(run_uchar1 || run_uchar4 || run_float4))
    {
        fprintf(stderr, "error: --genre=%s refused: expected uchar1, uchar4 or float4\n", genre.c_str());
        exit(2);
    }
    if (filename.empty() && (width < 1 || height < 1 || (long long) width * height > INT_MAX))
    {
        fprintf(stderr, "error: image %d x %d refused: need width >= 1, height >= 1 and width * height <= %d\n",
            width, height, INT_MAX);
        exit(2);
    }

    // Initialize device
    //args.DeviceInit();

    // (upstream's device bandwidth estimate, used only by its timing report, is gone with the timers)

    // [HPC-Performance-AI] one task per run (tools/timing/roi/README.md, Level 1 rule: one ROI entry): upstream's
    // --report suite (entropy sweeps and eight .tga files, never a registered input) is not supported
    if (args.CheckCmdLineFlag("report"))
    {
        fprintf(stderr, "error: --report (upstream's test suite over several images) is not supported: one image per run\n");
        exit(2);
    }

    // Input provision: the image (generated or read), then its uchar1 and float4 conversions (upstream's TestGenres;
    // with --genre only the one that genre needs)
    uchar4* uchar4_pixels = NULL;
    if (!filename.empty())
    {
        // Parse targa file
        ReadTga(uchar4_pixels, width, height, filename.c_str());
        printf("File %s: width(%d) height(%d)\n\n", filename.c_str(), width, height); fflush(stdout);
    }
    else
    {
        // Generate image
        GenerateRandomImage(uchar4_pixels, width, height, entropy_reduction);
        printf("Random image: entropy-reduction(%d) width(%d) height(%d)\n\n", entropy_reduction, width, height); fflush(stdout);
    }

    int num_pixels = width * height;

    uchar1*     uchar1_pixels   = run_uchar1 ? (uchar1*) malloc(num_pixels * sizeof(uchar1)) : NULL;
    // Convert to 1-channel (averaging first 3 channels)
    for (int i = 0; run_uchar1 && i < num_pixels; ++i)
    {
        uchar1_pixels[i].x = (unsigned char)
            (((unsigned int) uchar4_pixels[i].x +
              (unsigned int) uchar4_pixels[i].y +
              (unsigned int) uchar4_pixels[i].z) / 3);
    }

    float4*     float4_pixels   = run_float4 ? (float4*) malloc(num_pixels * sizeof(float4)) : NULL;
    // Convert to float4 with range [0.0, 1.0)
    for (int i = 0; run_float4 && i < num_pixels; ++i)
    {
        float4_pixels[i].x = float(uchar4_pixels[i].x) / 256;
        float4_pixels[i].y = float(uchar4_pixels[i].y) / 256;
        float4_pixels[i].z = float(uchar4_pixels[i].z) / 256;
        float4_pixels[i].w = float(uchar4_pixels[i].w) / 256;
    }

    // tools/golden: the output histograms are poisoned (all-ones bytes in every bin) before the ROI, so an
    // implementation that does not write one fails the check instead of passing on stale memory
    unsigned int uchar1_hist[HPCPERF_CHANNELS_UCHAR1 * HPCPERF_NUM_BINS];
    unsigned int uchar4_hist[HPCPERF_CHANNELS_4 * HPCPERF_NUM_BINS];
    unsigned int float4_hist[HPCPERF_CHANNELS_4 * HPCPERF_NUM_BINS];
    memset(uchar1_hist, 0xFF, sizeof(uchar1_hist));
    memset(uchar4_hist, 0xFF, sizeof(uchar4_hist));
    memset(float4_hist, 0xFF, sizeof(float4_hist));
    Input<uchar1> in_uchar1 = {uchar1_pixels, width, height, timing_iterations};
    Input<uchar4> in_uchar4 = {uchar4_pixels, width, height, timing_iterations};
    Input<float4> in_float4 = {float4_pixels, width, height, timing_iterations};
    Output out_uchar1 = {uchar1_hist};
    Output out_uchar4 = {uchar4_hist};
    Output out_float4 = {float4_hist};

    cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
    HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the selected genres (default: all three)
    if (run_uchar1) impl_run(in_uchar1, out_uchar1);
    if (run_uchar4) impl_run(in_uchar4, out_uchar4);
    if (run_float4) impl_run(in_float4, out_float4);
    HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the selected histograms are in host memory
    hpcperf_check_device(impl_version);  // [HPC-Performance-AI fix] a failed run must not exit 0
    impl_release();

    if (run_uchar1)
        ReportGenre<HPCPERF_CHANNELS_UCHAR1, HPCPERF_NUM_BINS>("1 channel uchar1 tests (256-bin):\n\n", "uchar1",
            uchar1_pixels, width, height, uchar1_hist);
    if (run_uchar4)
        ReportGenre<HPCPERF_CHANNELS_4, HPCPERF_NUM_BINS>("3/4 channel uchar4 tests (256-bin):\n\n", "uchar4",
            uchar4_pixels, width, height, uchar4_hist);
    if (run_float4)
        ReportGenre<HPCPERF_CHANNELS_4, HPCPERF_NUM_BINS>("3/4 channel float4 tests (256-bin):\n\n", "float4",
            float4_pixels, width, height, float4_hist);

    free(uchar1_pixels);
    free(float4_pixels);
    free(uchar4_pixels);

    printf("\n\n");

    return 0;
}
