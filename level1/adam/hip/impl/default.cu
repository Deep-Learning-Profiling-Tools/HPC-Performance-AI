// adam, the implementation (HeCBench adam-hip): the whole task between the driver's ROI markers (hip/main.cu) --
// device allocation, the uploads of m, v, g and p, the `repeat` launches of upstream's Adam kernel and the copy of p
// back to the host. Kernel, launch configuration (blocks of 256 threads over vector_size, upstream's only one) and
// the order of the device calls are upstream's; upstream's chrono timer, the two hipDeviceSynchronize that only
// served it and its "Average kernel execution time" print are gone (the driver's ROI is the measured time).
#include "impl.h"
#include <hip/hip_runtime.h>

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

static float *d_m, *d_v, *d_g, *d_p;

void impl_run(const Input &in, Output &out)
{
  const int vector_size = in.vector_size;
  size_t size_bytes = vector_size * sizeof(float);

  hipMalloc((void**)&d_m, size_bytes);
  hipMemcpy(d_m, in.m, size_bytes, hipMemcpyHostToDevice);

  hipMalloc((void**)&d_v, size_bytes);
  hipMemcpy(d_v, in.v, size_bytes, hipMemcpyHostToDevice);

  hipMalloc((void**)&d_g, size_bytes);
  hipMemcpy(d_g, in.g, size_bytes, hipMemcpyHostToDevice);

  hipMalloc((void**)&d_p, size_bytes);
  hipMemcpy(d_p, in.p, size_bytes, hipMemcpyHostToDevice);

  const int threadsPerBlock = 256;
  const dim3 grids ((vector_size+threadsPerBlock-1) / threadsPerBlock);
  const dim3 blocks (threadsPerBlock);

  for (int i = 0; i < in.repeat; i++) {
    adam<float, float><<<grids, blocks>>> (
      d_p, d_m, d_v, d_g,
      in.beta1, in.beta2,
      in.eps,
      in.grad_scale,
      in.step_size,
      in.time_step,
      vector_size,
      in.mode,
      in.decay);
  }

  hipMemcpy(out.p, d_p, size_bytes, hipMemcpyDeviceToHost);
}

void impl_release()
{
  hipFree(d_p);
  hipFree(d_m);
  hipFree(d_v);
  hipFree(d_g);
}
