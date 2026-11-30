// nbody: the interface between the frozen driver (cuda/main.cu, cuda/GSimulation.cu: GSimulation::Start) and the
// implementation (cuda/impl/default.cu, the only one; executable nbody_cuda).
//
// The task of one run (HeCBench nbody, Intel's GSimulation): an all-pairs gravitational N-body simulation of n
// particles over nsteps steps of length dt (common/GSimulationReference.hpp). Each step: the acceleration of every
// particle i from all n particles j (j = i included), a_i += G m_j d / (|d|^2 + 1e-3)^(3/2) with d = x_j - x_i and
// G = 6.67259e-11; then v += a dt, x += v dt, a = 0; then the kinetic energy KE = 0.5 sum_i m_i |v_i|^2. The driver
// initialises the particles in host memory, creates the device context, and then times exactly one call
// impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); the device-error check, the
// prints, the golden capture of the energy and the final state and the optional CPU reference come afterwards. An
// implementation does the whole task in between: device allocation, the upload, all nsteps steps, and the kinetic
// energy of the last step and the final particle state in out.
#ifndef HPCPERF_NBODY_IMPL_H
#define HPCPERF_NBODY_IMPL_H

#include "../Particle.hpp"   // Particle {pos[3], vel[3], acc[3], mass}, RealType = float

struct Input {
  const Particle *particles;  // n particles, host memory: positions in [0, 1), velocities in [-1e-3, 1e-3), zero
                              // accelerations, masses in [0, n)
  int n;                      // number of particles (registered input parameter)
  int nsteps;                 // number of integration steps (registered input parameter, >= 3)
  RealType dt;                // time step (0.1)
};

struct Output {
  RealType kenergy;           // the kinetic energy after the last step
  Particle *state;            // n particles, host memory: the final particle state (the driver checks pos and vel)
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
