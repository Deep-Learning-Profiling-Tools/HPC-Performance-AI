// backprop: the interface between the frozen driver (cuda/backprop_cuda.cu with facetrain.c, imagenet.c, backprop.c)
// and the implementation (cuda/impl/default.cu); backprop_cuda = those four files + impl/default.cu.
//
// The driver builds the network in host memory (facetrain.c: bpnn_create(layer_size, 16, 1) with seed 7, imagenet.c
// load: the input units), creates the device context, and then times exactly one call impl_run(in, out) as the region
// of interest (tools/timing/roi/README.md, Level 1 rule); the reflection of out.input_weights into the network, the
// golden capture of both weight matrices and the offline CPU reference come afterwards. The implementation does the
// whole task in between: one training step of the network -- the forward pass through the hidden layer (16 sigmoid
// units) and the output layer (1 unit), the output and hidden errors and the momentum update of both weight layers.
#ifndef HPCPERF_BACKPROP_IMPL_H
#define HPCPERF_BACKPROP_IMPL_H

#include "../backprop.h"   // BPNN (the network) and the constants ETA, MOMENTUM, WIDTH, HEIGHT

struct Input {
  // the network, host memory (sizes net->input_n = layer_size, a multiple of 16; hidden_n = 16; output_n = 1): its
  // input units [1 .. input_n], input and hidden weights (row 0: the bias), their previous changes (all 0) and target
  // are the input. Like upstream's host code the implementation works in place in it: it writes the hidden and
  // output units and deltas, and trains hidden_weights / hidden_prev_weights in place -- net->hidden_weights after
  // impl_run is a checked result (golden hidden_weights). net->input_weights is not a result: the driver overwrites
  // it from out.input_weights after the ROI
  BPNN *net;
};

struct Output {           // host memory
  float *input_weights;   // (input_n + 1) x (hidden_n + 1) values, row-major: the input weights after the step
  float out_err;          // the output error, sum |output delta| (upstream's *eo)
  float hid_err;          // the hidden error, sum |hidden delta| (upstream's *eh)
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
