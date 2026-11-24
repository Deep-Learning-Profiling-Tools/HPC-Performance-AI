#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <hip/hip_runtime.h>
#include <chrono>
#include <random>
#include "reference.h"

template <typename T, typename G>
__global__
void adam (
        T* __restrict__ p,
        T* __restrict__ m,
        T* __restrict__ v,
  const G* __restrict__ g,
  const float b1,
  const float b2,
  const float eps,
  const float grad_scale,
  const float step_size,
  const int time_step,
  const size_t vector_size,
  adamMode_t mode,
  const float decay)
{
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t totThreads = gridDim.x*blockDim.x;

  for (size_t j = i; j < vector_size; j += totThreads) {
    for (int t = 1; t <= time_step; t++) {
      T scaled_grad = g[j]/grad_scale;
      m[j] = b1*m[j] + (1.f-b1)*scaled_grad;
      v[j] = b2*v[j] + (1.f-b2)*scaled_grad*scaled_grad;
      float m_corrected = m[j] / (1.f-powf(b1, t));
      float v_corrected = v[j] / (1.f-powf(b2, t));
      float denom;
      if (mode == ADAM_MODE_0)
        denom = sqrtf(v_corrected + eps);
      else // Mode 1
        denom = sqrtf(v_corrected) + eps;
      float update = (m_corrected/denom) + (decay*p[j]);
      p[j] -= (step_size*update);
    }
  }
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

  std::mt19937 gen(19937);
  std::uniform_real_distribution<float> dist(0, 1);
  for (int i = 0; i < vector_size; i++) {
    m[i] = dist(gen);
    v[i] = dist(gen);
    g[i] = dist(gen);
    r[i] = p[i] = dist(gen);
  }
  hipFree(0);  // tools/timing: device context before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): from the generated vectors in host memory: allocation, uploads, the repeated launches, p copied back

  float *d_m, *d_v, *d_g, *d_p;

  hipMalloc((void**)&d_m, size_bytes);
  hipMemcpy(d_m, m, size_bytes, hipMemcpyHostToDevice);

  hipMalloc((void**)&d_v, size_bytes);
  hipMemcpy(d_v, v, size_bytes, hipMemcpyHostToDevice);

  hipMalloc((void**)&d_g, size_bytes);
  hipMemcpy(d_g, g, size_bytes, hipMemcpyHostToDevice);

  hipMalloc((void**)&d_p, size_bytes);
  hipMemcpy(d_p, p, size_bytes, hipMemcpyHostToDevice);

  // Arbitrary constants
  const float step_size = 1e-3f;
  const float decay = 0.5f;
  const float beta1 = 0.9f;
  const float beta2 = 0.999f;
  const float eps = 1e-8f;
  const float grad_scale = 256.f;

  const int threadsPerBlock = 256;
  const dim3 grids ((vector_size+threadsPerBlock-1) / threadsPerBlock);
  const dim3 blocks (threadsPerBlock);

  adamMode_t mode = ADAM_MODE_0;

  hipDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    adam<float, float><<<grids, blocks>>> (
      d_p, d_m, d_v, d_g,
      beta1, beta2,
      eps,
      grad_scale,
      step_size,
      time_step,
      vector_size,
      mode,
      decay);
  }

  hipDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time %f (ms)\n", time * 1e-6f / repeat);

  hipMemcpy(p, d_p, size_bytes, hipMemcpyDeviceToHost); 
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result (p) is in host memory
  // [HPC-Performance-AI fix] a failed run must not exit 0: the device calls inside the ROI are unchecked (as upstream),
  // so an allocation, launch or copy error is still pending here
  { hipError_t hpcperf_err = hipDeviceSynchronize();
    if (hpcperf_err == hipSuccess) hpcperf_err = hipGetLastError();
    if (hpcperf_err != hipSuccess) { fprintf(stderr, "HIP error: %s\n", hipGetErrorString(hpcperf_err)); exit(1); } }
  hpcperf_golden_output("p", p, vector_size, "f32");   // tools/golden: the checked output

  hipFree(d_p);
  hipFree(d_m);
  hipFree(d_v);
  hipFree(d_g);

  if (!hpcperf_cpu_reference_enabled()) {
    // default: the CPU reference is skipped; correctness = the captured output against the
    // frozen golden reference (tools/golden). HPCPERF_CPU_REFERENCE=1 runs it (offline only).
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
    if (fabsf(r[i] - p[i]) > 1e-3f) {
      ok = false;
      break;
    }
    cr += r[i]; cp += p[i];
  }

  printf("%s\n", ok ? "PASS" : "FAIL");
  printf("Checksum: %lf %lf\n", cr / vector_size, cp / vector_size);
  }

  free(p);
  free(m);
  free(v);
  free(g);
  free(r);
  return 0;
}
