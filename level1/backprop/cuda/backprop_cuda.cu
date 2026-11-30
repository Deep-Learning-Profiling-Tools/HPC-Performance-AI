

// backprop: the frozen DRIVER (Rodinia cuda/backprop), with facetrain.c (setup, the network, the golden capture and
// the offline CPU reference), imagenet.c (the input layer) and backprop.c (upstream's host network library): main and
// bpnn_train_cuda, which times one call of the implementation (cuda/impl/default.cu, interface cuda/impl/impl.h) as
// the region of interest, checks for device errors and hands the trained weights and errors back to facetrain.c.
// includes, system
#include "hpcperf_roi.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <cuda.h>
#include <sys/time.h>

#include "backprop.h"
#include "impl/impl.h"

////////////////////////////////////////////////////////////////////////////////



extern "C"
int setup(int argc, char** argv);

////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int
main( int argc, char** argv) 
{
	setup(argc, argv);
}


extern "C"
void bpnn_train_cuda(BPNN *net, float *eo, float *eh)
{
  int in, hid;

  in = net->input_n;
  hid = net->hidden_n;

  // the result: the input weights after the step as one row-major (in + 1) x (hid + 1) array (upstream's
  // input_weights_one_dim, which the adjusted weights were copied back into), poisoned (all-ones bytes, NaN) with the
  // two errors before the ROI (tools/golden), so an implementation that does not write them fails the check instead of
  // passing on stale memory; the hidden weights are trained in place in net (upstream's host layers)
  float *input_weights_one_dim = (float *) malloc((in + 1)* (hid + 1) * sizeof(float));
  memset(input_weights_one_dim, 0xFF, (in + 1)* (hid + 1) * sizeof(float));
  Input impl_in = {net};
  Output impl_out;
  impl_out.input_weights = input_weights_one_dim;
  memset(&impl_out.out_err, 0xFF, sizeof(float));
  memset(&impl_out.hid_err, 0xFF, sizeof(float));

  printf("Performing GPU computation\n");
  cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
  impl_run(impl_in, impl_out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result (the adjusted input weights, the hidden weights) is in host memory; the reflection into the 2-D net below only feeds the check
  // [HPC-Performance-AI fix] a failed run must not exit 0: the device calls inside the ROI are unchecked (as upstream),
  // so an allocation, launch or copy error is still pending here
  { cudaError_t hpcperf_err = cudaDeviceSynchronize();
    if (hpcperf_err == cudaSuccess) hpcperf_err = cudaGetLastError();
    if (hpcperf_err != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(hpcperf_err)); exit(1); } }
  impl_release();

  /* [HPC-Performance-AI] return the output/hidden errors, as the CPU bpnn_train (backprop.c) does; upstream never
   * wrote *eo / *eh, so the added check (facetrain.c) compared uninitialized values (README) */
  *eo = impl_out.out_err;
  *eh = impl_out.hid_err;
    
  /* [HPC-Performance-AI] reflect the GPU-adjusted input weights back into the
   * 2D net structure so the result can be validated (upstream discarded them) */
  { int k, j, m = 0;
    for (k = 0; k <= in; k++)
      for (j = 0; j <= hid; j++)
        net->input_weights[k][j] = input_weights_one_dim[m++];
  }

  free(input_weights_one_dim);

}
