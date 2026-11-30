// adam: the frozen DRIVER (HeCBench adam-cuda). It generates upstream's vectors in host memory, creates the device
// context and times one call of the implementation (cuda/impl/default.cu, interface cuda/impl/impl.h) as the region
// of interest; then the device-error check, the golden capture, the optional CPU reference check and the prints.
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>
#include <random>
#include "reference.h"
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


int main(int argc, char* argv[])
{
  if (argc != 4) {
    printf("Usage: %s <vector size> <number of time steps> <repeat>\n", argv[0]);
    return 1;
  }

  const int vector_size = atoi(argv[1]);
  const int time_step = atoi(argv[2]);
  const int repeat = atoi(argv[3]);

  size_t size_bytes = vector_size * sizeof(float);

  float *m = (float*) malloc (size_bytes);
  float *v = (float*) malloc (size_bytes);
  float *g = (float*) malloc (size_bytes);
  float *p = (float*) malloc (size_bytes);
  float *r = (float*) malloc (size_bytes);
  // the result buffer, separate from the input p (upstream copied the result back into p): poisoned (all-ones bytes,
  // NaN) before the ROI (tools/golden), so an implementation that does not write it fails the check instead of passing
  float *p_out = (float*) malloc (size_bytes);

  std::mt19937 gen(19937);
  std::uniform_real_distribution<float> dist(0, 1);
  for (int i = 0; i < vector_size; i++) {
    m[i] = dist(gen);
    v[i] = dist(gen);
    g[i] = dist(gen);
    r[i] = p[i] = dist(gen);
  }

  // Arbitrary constants (upstream's; the implementation gets them in Input, the CPU reference below uses them as well)
  const float step_size = 1e-3f;
  const float decay = 0.5f;
  const float beta1 = 0.9f;
  const float beta2 = 0.999f;
  const float eps = 1e-8f;
  const float grad_scale = 256.f;

  adamMode_t mode = ADAM_MODE_0;

  memset(p_out, 0xFF, size_bytes);
  Input in = {m, v, g, p, vector_size, time_step, repeat, beta1, beta2, eps, grad_scale, step_size, decay, mode};
  Output out = {p_out};

  cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result (p) is in host memory
  // [HPC-Performance-AI fix] a failed run must not exit 0: the device calls of the implementation need not be checked
  // (upstream's are not), so an allocation, launch or copy error may still be pending here
  { cudaError_t hpcperf_err = cudaDeviceSynchronize();
    if (hpcperf_err == cudaSuccess) hpcperf_err = cudaGetLastError();
    if (hpcperf_err != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(hpcperf_err)); exit(1); } }
  impl_release();
  hpcperf_golden_output("p", p_out, vector_size, "f32");   // tools/golden: the checked output

  if (hpcperf_skip_verify()) {
    // default: the CPU reference (reference() re-runs the whole update on the host) is skipped;
    // correctness = the captured output against the frozen golden reference (tools/golden)
    printf("SKIP_VERIFY\n");
  } else {
  // verify
  reference<float, float>(
    repeat,
    r, m, v, g,
    beta1, beta2,
    eps,
    grad_scale,
    step_size,
    time_step,
    vector_size,
    mode,
    decay);
  hpcperf_golden_output("p.cpu", r, vector_size, "f32");   // the CPU reference (golden make only)

  bool ok = true; 
  double cr = 0, cp = 0;
  for (int i = 0; i < vector_size; i++) {
    if (fabsf(r[i] - p_out[i]) > 1e-3f) {
      ok = false;
      break;
    }
    cr += r[i]; cp += p_out[i];
  }

  printf("%s\n", ok ? "PASS" : "FAIL");
  printf("Checksum: %lf %lf\n", cr / vector_size, cp / vector_size);
  }

  free(p);
  free(m);
  free(v);
  free(g);
  free(r);
  free(p_out);
  return 0;
}
