// nbody, implementation default (the only one; HeCBench nbody-cuda, upstream's GSimulation::Start). The whole task
// between the driver's ROI markers (cuda/GSimulation.cu): the device particle array and the per-particle energy array
// (uploaded from a zeroed host vector), every integration step -- accelerate_particles and update_particles over blocks
// of 256 threads, accumulate_energy in one thread (upstream's only launch configuration), the copy of the summed
// energy to the host and KE = 0.5 * sum -- and the copy-back of the final particle state. Upstream's step and total
// timers (TimeInterval, with the per-step cudaDeviceSynchronize that only served them), its GFLOPS statistics and its
// DEBUG per-step prints are gone (the driver's ROI is the measured time). Kernels (formerly
// common/GSimulationKernels.hpp) and the order of the device calls are upstream's.
#include "impl.h"
#include <vector>
#include <cuda.h>

__global__ void
accelerate_particles( Particle* p, const int n, const float kSofteningSquared, const float kG )
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;

  auto pi = p[i];
  RealType acc0 = pi.acc[0];
  RealType acc1 = pi.acc[1];
  RealType acc2 = pi.acc[2];
  for (int j = 0; j < n; j++) {
    RealType dx, dy, dz;
    RealType distance_sqr = 0.0f;
    RealType distance_inv = 0.0f;

    auto pj = p[j];
    dx = pj.pos[0] - pi.pos[0];  // 1flop
    dy = pj.pos[1] - pi.pos[1];  // 1flop
    dz = pj.pos[2] - pi.pos[2];  // 1flop

    distance_sqr =
      dx * dx + dy * dy + dz * dz + kSofteningSquared;  // 6flops
    distance_inv = rsqrtf(distance_sqr);       // 1div+1sqrt

    auto strength = kG * pj.mass * distance_inv * distance_inv * distance_inv; // 4 flops

    acc0 += dx * strength;  // 2flops
    acc1 += dy * strength;  // 2flops
    acc2 += dz * strength;  // 2flops
  }
  pi.acc[0] = acc0;
  pi.acc[1] = acc1;
  pi.acc[2] = acc2;
  p[i] = pi;
}

__global__ void
update_particles(Particle *__restrict__ p,
                 RealType *__restrict__ e,
                 const int n, RealType dt)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;

  auto pi = p[i];

  pi.vel[0] += pi.acc[0] * dt;  // 2flops
  pi.vel[1] += pi.acc[1] * dt;  // 2flops
  pi.vel[2] += pi.acc[2] * dt;  // 2flops

  pi.pos[0] += pi.vel[0] * dt;  // 2flops
  pi.pos[1] += pi.vel[1] * dt;  // 2flops
  pi.pos[2] += pi.vel[2] * dt;  // 2flops

  pi.acc[0] = 0.f;
  pi.acc[1] = 0.f;
  pi.acc[2] = 0.f;

  e[i] = pi.mass *
    (pi.vel[0] * pi.vel[0] + pi.vel[1] * pi.vel[1] +
     pi.vel[2] * pi.vel[2]);  // 7flops

  p[i] = pi;
}

__global__ void
accumulate_energy(RealType *e, const int n) 
{
  for (int i = 1; i < n; i++) e[0] += e[i];
}

static Particle *p;
static RealType *e;

void impl_run(const Input &in, Output &out)
{
  RealType dt = in.dt;
  int n = in.n;
  std::vector<RealType> energy(n, 0.f);

  constexpr float kSofteningSquared = 1e-3f;
  // prevents explosion in the case the particles are really close to each other
  constexpr float kG = 6.67259e-11f;

  cudaMalloc((void**)&p, sizeof(Particle) * n);
  cudaMemcpyAsync(p, in.particles, sizeof(Particle) * n, cudaMemcpyHostToDevice, 0);

  cudaMalloc((void**)&e, sizeof(RealType) * n);
  cudaMemcpyAsync(e, energy.data(), sizeof(RealType) * n, cudaMemcpyHostToDevice, 0);

  dim3 grids((n+255)/256);
  dim3 threads(256);

  RealType kenergy = 0.f;
  int nsteps = in.nsteps;
  // Looping across integration steps
  for (int s = 1; s <= nsteps; ++s) {

    accelerate_particles<<<grids, threads>>>(p, n, kSofteningSquared, kG);
    update_particles<<<grids, threads>>>(p, e, n, dt);
    accumulate_energy<<<1,1>>>(e, n);

    cudaMemcpy(energy.data(), e, sizeof(RealType), cudaMemcpyDeviceToHost);

    kenergy = 0.5 * energy[0];
  }  // end of the time step loop
  out.kenergy = kenergy;
  // the final particle state (positions, velocities: checked outputs)
  cudaMemcpy(out.state, p, sizeof(Particle) * n, cudaMemcpyDeviceToHost);
}

void impl_release()
{
  cudaFree(p);
  cudaFree(e);
}
