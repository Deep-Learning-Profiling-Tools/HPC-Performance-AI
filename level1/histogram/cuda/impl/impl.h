// histogram: the interface between the frozen driver (cuda/main.cu) and one implementation (cuda/impl/<version>.cu).
// One executable per version, histogram_<version>_cuda = main.cu + impl/<version>.cu; the version is chosen by which
// implementation is linked (versions: inputs.yaml).
//
// The task of one run (upstream's TestGenres): the 256-bin histograms of one image in three pixel genres -- uchar1
// (1 channel), uchar4 and float4 (the first 3 of 4 channels active) -- each computed timing_iterations times; with
// the driver's --genre (the size tiers' problem parameter, 2026-11-24) only that genre. The driver generates the image
// and the conversions in host memory, creates the device context, and then times the calls impl_run(uchar1),
// impl_run(uchar4), impl_run(float4) of the selected genres as one region of interest (tools/timing/roi/
// README.md, Level 1 rule); the golden capture, the optional check against the CPU histograms and the prints come
// afterwards. An implementation does the whole task of a genre in a call: device allocation, the upload of the
// image, every one of the timing_iterations histogram computations and the copy of the histogram into out.hist.
#ifndef HPCPERF_HISTOGRAM_IMPL_H
#define HPCPERF_HISTOGRAM_IMPL_H

#include <cuda_runtime.h>   // uchar1, uchar4, float4

#define HPCPERF_NUM_BINS 256          // bins per channel
#define HPCPERF_CHANNELS_UCHAR1 1     // active channels of a uchar1 pixel
#define HPCPERF_CHANNELS_4 3          // active channels of a uchar4 / float4 pixel (the 4th is ignored)

template <typename PixelType>
struct Input {
  const PixelType *pixels;   // width x height pixels, row-major; float4 channels in [0, 1)
  int width;
  int height;
  int timing_iterations;     // how often the histogram is computed (registered input parameter; each computation
                             // rebuilds the histogram from the image, the result is the last one)
};

struct Output {
  unsigned int *hist;        // channels x HPCPERF_NUM_BINS counts, channel-major, host memory
};

// the task for one genre, from in (host memory) to out (host memory); the driver calls the selected ones (all three
// by default) in this order, inside one ROI
void impl_run(const Input<uchar1> &in, Output &out);
void impl_run(const Input<uchar4> &in, Output &out);
void impl_run(const Input<float4> &in, Output &out);
// frees what the impl_run calls left allocated (a genre not run left nothing); called after the ROI and its
// device-error check
void impl_release();
// the version id (smem, gmem): the driver captures the histograms as hist.<uchar1|uchar4|float4>.<impl_version>
extern const char impl_version[];

#endif
