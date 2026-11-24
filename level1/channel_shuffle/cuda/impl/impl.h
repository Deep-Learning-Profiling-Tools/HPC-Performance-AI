// channel_shuffle: the interface between the frozen driver (cuda/main.cu) and the implementation
// (cuda/impl/default.cu, the only one; executable channel_shuffle_cuda).
//
// The task of one run (HeCBench channelShuffle, the ShuffleNet operator of PyTorch/Caffe2): the channel shuffle with
// group size G of a W x H feature map for the 12 (N, C) configurations N in {1, 4, 16, 64} x C in {32, 128, 512}, each
// in both layouts -- NHWC (channels innermost) and NCHW (the H x W plane of each channel contiguous) -- and each
// shuffle applied `repeat` times; with the driver's <layout> <N> <C> (the size tiers' problem parameter, 2026-11-24)
// only that configuration, in that layout. With K = C / G, output channel c = k G + g (g < G, k < K) is input
// channel g K + k (common/reference.h). The driver generates the input of every configuration in host memory, creates
// the device context, and then times the 12 calls impl_run(in[i], out[i]) (N outer, C inner; or the selected one) as
// one region of interest (tools/timing/roi/README.md, Level 1 rule); the device-error check, the golden capture of the
// outputs, the optional CPU reference and the prints come afterwards. An implementation does the whole task of a
// configuration in a call: device allocation, the upload of its input, the `repeat` NHWC and NCHW shuffles of the
// selected layouts (both by default), the copies of their outputs into out and the device frees.
#ifndef HPCPERF_CHANNEL_SHUFFLE_IMPL_H
#define HPCPERF_CHANNEL_SHUFFLE_IMPL_H

struct Input {
  const float *X;   // numel floats, host memory: X[i] = i / numel; the same buffer is the NHWC and the NCHW input
                    // (the layout only says how it is indexed)
  int N;            // batch size of this configuration (1, 4, 16, 64)
  int C;            // channels of this configuration (32, 128, 512)
  int G;            // group size (registered input parameter `group`; divides 32, hence every C)
  int numel;        // N x C x W x H (an int, as upstream: the driver refuses maps where the largest one overflows)
  int repeat;       // how often each shuffle is applied (registered input parameter; every pass recomputes the output
                    // from X, the result is the last)
  bool run_nhwc;    // [HPC-Performance-AI, 2026-11-24] compute the NHWC shuffle (the driver's <layout>; default: both)
  bool run_nchw;    // [HPC-Performance-AI, 2026-11-24] compute the NCHW shuffle
};

struct Output {
  float *Y_nhwc;    // numel floats, host memory: X shuffled in the NHWC layout (NULL when !run_nhwc)
  float *Y_nchw;    // numel floats, host memory: X shuffled in the NCHW layout (NULL when !run_nchw)
};

// one configuration, from in (host memory) to out (host memory). Returns false -- with nothing computed and nothing
// left allocated -- when its device allocation failed; the driver then stops the sweep (as upstream) and exits 1
bool impl_run(const Input &in, Output &out);
// frees what the impl_run calls left allocated; called after the ROI and its device-error check
void impl_release();

#endif
