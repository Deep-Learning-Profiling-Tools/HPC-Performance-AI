// channel_shuffle: the frozen DRIVER (HeCBench channelShuffle-cuda). It refuses parameters the sweep cannot run,
// generates the input of each of the 12 (N, C) configurations in host memory (X[i] = i / numel), creates the device
// context and times the 12 calls of the implementation (cuda/impl/default.cu, interface cuda/impl/impl.h; one per
// configuration, both layouts) as one region of interest; then the device-error check and, per configuration and
// layout, the golden capture and the optional CPU reference. Upstream generated each configuration's input inside
// the sweep, after its device allocation (input provision that the ROI had to exclude), and timed each layout with
// its own chrono timer; here every input exists before the ROI and the ROI is the only measured time.
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <string.h>
#include <cuda.h>
#include "reference.h"
#include "impl/impl.h"

// HPC-Performance-AI correctness switch. The host-side CPU reference below runs ONLY on an
// explicit offline request (HPCPERF_CPU_REFERENCE=1; tools/golden/hpcperf_golden.py make uses it
// once to validate the frozen golden reference); by default it is skipped and correctness is
// judged by comparing the captured outputs (hpcperf_golden_output, HPCPERF_GOLDEN_DUMP) with the
// frozen B200 golden reference (tools/golden). No kernel, data initialization, tolerance or
// algorithm is touched.
static bool hpcperf_skip_verify() {
  return !hpcperf_cpu_reference_enabled();
}

// [HPC-Performance-AI fix] a failed run must not exit 0: the implementation's device calls are unchecked (as
// upstream's); called after the ROI (before the golden capture), it fails the run on a pending allocation, launch or
// copy error
static void hpcperf_check_device(const char *where) {
  cudaError_t err = cudaDeviceSynchronize();
  if (err == cudaSuccess) err = cudaGetLastError();
  if (err != cudaSuccess) { fprintf(stderr, "CUDA error after %s: %s\n", where, cudaGetErrorString(err)); exit(1); }
}

#define HPCPERF_NUM_CONFIGS 12  // N in {1, 4, 16, 64} x C in {32, 128, 512}

int main(int argc, char* argv[])
{
  if (argc != 5) {
    printf("Usage: %s <group size> <width> <height> <repeat>\n", argv[0]);
    return 1;
  }
  const int G = atoi(argv[1]);
  const int W = atoi(argv[2]);
  const int H = atoi(argv[3]);
  const int repeat = atoi(argv[4]);
  // [HPC-Performance-AI fix] refuse parameters the sweep cannot run correctly instead of printing a truncated or wrong
  // result: the element count numel = N * C * W * H is an int (upstream: "assume no integer overflow") and overflows at
  // the largest configuration N = 64, C = 512 for W * H >= 65536 (computed here in 64 bits); C % G != 0 (G must divide
  // every C = 32, 128, 512) or W * H < 1 make ChannelShuffleNHWC/NCHW return without launching (the unchecked result
  // is copied anyway); repeat < 1 launches nothing. Every registered input passes.
  if (G < 1 || 32 % G != 0 || W < 1 || H < 1 || repeat < 1 || 64LL * 512 * W * H > INT_MAX) {
    fprintf(stderr, "error: refused: need a group size dividing 32, width >= 1, height >= 1, repeat >= 1 and"
                    " 64 * 512 * width * height <= %d (got %d %d %d %d)\n", INT_MAX, G, W, H, repeat);
    exit(2);
  }

  // Input provision: the input of every configuration, and its two result buffers, in host memory (57120 x W x H
  // floats per buffer kind in all: 14.9 GB of inputs and 29.7 GB of results for the largest registered input
  // g2-w255-h255)
  float *h_X[HPCPERF_NUM_CONFIGS], *h_Y_nhwc[HPCPERF_NUM_CONFIGS], *h_Y_nchw[HPCPERF_NUM_CONFIGS];
  Input in[HPCPERF_NUM_CONFIGS];
  Output out[HPCPERF_NUM_CONFIGS];
  int num_configs = 0;
  // limited by the global device memory
  for (int N = 1; N <= 64; N = N * 4) {
    for (int C = 32; C <= 512; C = C * 4) {

      const int numel = N * C * W * H; // assume no integer overflow
      size_t data_size_bytes = numel * sizeof(float);

      float *X = (float*) malloc(data_size_bytes);
      float *Y_nhwc = (float*) malloc(data_size_bytes);
      float *Y_nchw = (float*) malloc(data_size_bytes);
      if (X == NULL || Y_nhwc == NULL || Y_nchw == NULL) {
        fprintf(stderr, "error: cannot allocate 3 x %zu bytes of host memory for (N=%d C=%d)\n", data_size_bytes, N, C);
        exit(1);
      }
      for (int i = 0; i < numel; i++) X[i] = (float) i / numel;

      // tools/golden: the result buffers are poisoned (all-ones bytes, NaN) before the ROI, so an implementation that
      // does not write one fails the check instead of passing on stale memory
      memset(Y_nhwc, 0xFF, data_size_bytes);
      memset(Y_nchw, 0xFF, data_size_bytes);
      h_X[num_configs] = X;
      h_Y_nhwc[num_configs] = Y_nhwc;
      h_Y_nchw[num_configs] = Y_nchw;
      in[num_configs] = {X, N, C, G, numel, repeat};
      out[num_configs] = {Y_nhwc, Y_nchw};
      num_configs++;
    }
  }

  cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the 12 configurations of the implementation
  int done = 0;
  while (done < num_configs && impl_run(in[done], out[done])) done++;
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the 24 results are in host memory (or the sweep stopped, below)

  if (done < num_configs) {
    // [HPC-Performance-AI fix] upstream's allocation-failure exit: its message, but exit 1 (upstream exited 0 after the
    // incomplete sweep); the configurations after this one never ran
    printf("\n(N=%d C=%d W=%d H=%d)\n", in[done].N, in[done].C, W, H);
    printf("Device memory allocation failed. Exit\n");
    if (hpcperf_skip_verify()) printf("SKIP_VERIFY\n");
    return 1;
  }
  hpcperf_check_device("the shuffles");  // [HPC-Performance-AI fix] fail the run on a device error
  impl_release();

  int error;
  for (int c = 0; c < num_configs; c++) {
      const int N = in[c].N;
      const int C = in[c].C;
      const int numel = in[c].numel;
      size_t data_size_bytes = numel * sizeof(float);

      printf("\n(N=%d C=%d W=%d H=%d)\n", N, C, W, H);

      float *h_Y_ref = NULL;
      long time = 0;  // the CPU reference's timer argument (unused; upstream's signature, common/reference.h)

      { // tools/golden: the checked output of this (N, C) configuration and layout
        char hpcperf_name[64];
        snprintf(hpcperf_name, sizeof(hpcperf_name), "Y.nhwc.N%d.C%d", N, C);
        hpcperf_golden_output(hpcperf_name, h_Y_nhwc[c], (size_t)numel, "f32");
      }
      if (hpcperf_skip_verify()) {
        /* default: the NHWC CPU reference (it re-runs the host kernel `repeat` times) is
           skipped; correctness = the captured output against the frozen golden reference */
      } else {
      h_Y_ref = (float*) malloc(data_size_bytes);
      ChannelShuffleNHWC_cpu (h_X[c], N, C, G, numel, h_Y_ref, time, repeat);
      error = memcmp(h_Y_nhwc[c], h_Y_ref, data_size_bytes);
      if (error)
        printf("Failed to pass channel shuffle (NHWC) check\n");
      else  // upstream's pass line (golden make's cpu_check); its value was the removed timer's
        printf("Average time of channel shuffle (NHWC): n/a (timer removed 2026-11-24; check passed)\n");
      }

      { // tools/golden: the checked output of this (N, C) configuration and layout
        char hpcperf_name[64];
        snprintf(hpcperf_name, sizeof(hpcperf_name), "Y.nchw.N%d.C%d", N, C);
        hpcperf_golden_output(hpcperf_name, h_Y_nchw[c], (size_t)numel, "f32");
      }
      if (hpcperf_skip_verify()) {
        /* default: the NCHW CPU reference (it re-runs the host kernel `repeat` times) is
           skipped; correctness = the captured output against the frozen golden reference */
      } else {
      ChannelShuffleNCHW_cpu (h_X[c], N, C, G, numel, h_Y_ref, time, repeat);
      error = memcmp(h_Y_nchw[c], h_Y_ref, data_size_bytes);
      if (error)
        printf("Failed to pass channel shuffle (NCHW) check\n");
      else  // upstream's pass line (golden make's cpu_check pass_regex); its value was the removed timer's
        printf("Average time of channel shuffle (NCHW): n/a (timer removed 2026-11-24; check passed)\n");
      }

      free(h_X[c]);
      free(h_Y_nhwc[c]);
      free(h_Y_nchw[c]);
      free(h_Y_ref);
  }

  // the CPU reference of every configuration was skipped (default; tools/golden): say so once
  if (hpcperf_skip_verify()) printf("SKIP_VERIFY\n");
  return 0;
}
