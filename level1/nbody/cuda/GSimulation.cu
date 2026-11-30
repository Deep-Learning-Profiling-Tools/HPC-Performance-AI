//==============================================================
// Copyright © 2020 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================

// nbody: the frozen DRIVER's simulation class (HeCBench nbody-cuda; with cuda/main.cu). GSimulation::Start
// initialises the particles in host memory, creates the device context and times one call of the implementation
// (cuda/impl/default.cu, interface cuda/impl/impl.h: the kernels and the time-step loop) as the region of interest;
// then the device-error check, the summary print and the golden capture of the kinetic energy and the final state.
// Upstream's step and total timers, its GFLOPS statistics and their prints are gone: the ROI is the measured time.
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <cstring>
#include <limits>
#include <cuda.h>
#include "GSimulation.hpp"
#include "GSimulationCapture.hpp"
#include "impl/impl.h"

/* Default Constructor for the GSimulation class which sets up the default
 * values for number of particles, number of integration steps, time steo and
 * sample frequency */
GSimulation::GSimulation() {
  std::cout << "==============================="
            << "\n";
  std::cout << " Initialize Gravity Simulation"
            << "\n";
  set_npart(16000);
  set_nsteps(10);
  set_tstep(0.1);
  set_sfreq(1);
}

/* Set the number of particles */
void GSimulation::SetNumberOfParticles(int N) { set_npart(N); }

/* Set the number of integration steps */
void GSimulation::SetNumberOfSteps(int N) { set_nsteps(N); }

/* Initialize the position of all the particles using random number generator
 * between 0 and 1.0 */
void GSimulation::InitPos() {
  std::mt19937 gen(42);
  std::uniform_real_distribution<RealType> unif_d(0, 1.0);

  for (int i = 0; i < get_npart(); ++i) {
    particles_[i].pos[0] = unif_d(gen);
    particles_[i].pos[1] = unif_d(gen);
    particles_[i].pos[2] = unif_d(gen);
  }
}

/* Initialize the velocity of all the particles using random number generator
 * between -1.0 and 1.0 */
void GSimulation::InitVel() {
  std::mt19937 gen(42);
  std::uniform_real_distribution<RealType> unif_d(-1.0, 1.0);

  for (int i = 0; i < get_npart(); ++i) {
    particles_[i].vel[0] = unif_d(gen) * 1.0e-3f;
    particles_[i].vel[1] = unif_d(gen) * 1.0e-3f;
    particles_[i].vel[2] = unif_d(gen) * 1.0e-3f;
  }
}

/* Initialize the acceleration of all the particles to 0 */
void GSimulation::InitAcc() {
  for (int i = 0; i < get_npart(); ++i) {
    particles_[i].acc[0] = 0.f;
    particles_[i].acc[1] = 0.f;
    particles_[i].acc[2] = 0.f;
  }
}

/* Initialize the mass of all the particles using a random number generator
 * between 0 and 1 */
void GSimulation::InitMass() {
  RealType n = static_cast<RealType>(get_npart());
  std::mt19937 gen(42);
  std::uniform_real_distribution<RealType> unif_d(0.0, 1.0);

  for (int i = 0; i < get_npart(); ++i) {
    particles_[i].mass = n * unif_d(gen);
  }
}

/* This function does the simulation logic for Nbody: the input, the ROI around the implementation, the result */
void GSimulation::Start() {
  int n = get_npart();
  // [HPC-Performance-AI fix] host buffer of the final particle state (positions, velocities: checked outputs), filled
  // by the implementation's copy-back at the end of the ROI below
  std::vector<Particle> state(n);
  // allocate particles
  particles_.resize(n);

  InitPos();
  InitVel();
  InitAcc();
  InitMass();

#ifdef DEBUG
  PrintHeader();
#endif

  // tools/golden: the results are poisoned (all-ones bytes / NaN) before the ROI, so an implementation that does not
  // write them fails the check instead of passing on stale memory
  memset((void*)state.data(), 0xFF, sizeof(Particle) * n);
  Input in = {particles_.data(), n, get_nsteps(), get_tstep()};
  Output out = {std::numeric_limits<RealType>::quiet_NaN(), state.data()};

  cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole simulation of the implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the kinetic energy of the last step and the final state are on the host
  // [HPC-Performance-AI fix] a failed run must not exit 0: the implementation's device calls are unchecked (as
  // upstream's), so an allocation, launch or copy error is still pending here
  { cudaError_t hpcperf_err = cudaDeviceSynchronize();
    if (hpcperf_err == cudaSuccess) hpcperf_err = cudaGetLastError();
    if (hpcperf_err != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(hpcperf_err)); exit(1); } }
  impl_release();
  kenergy_ = out.kenergy;

  std::cout << "\n";
  std::cout << "# Total Energy        : " << kenergy_ << "\n";
  std::cout << "===============================\n";
  // tools/golden: the checked output -- the kinetic energy of the last step (the only quantity
  // Verify() compares), after the ROI
  hpcperf_golden_output("kenergy", &kenergy_, 1, "f32");
  // tools/golden: the final particle state (positions, velocities), from its host copy made at the end of the ROI
  if (hpcperf_golden_active())
    hpcperf_capture_particle_state(state.data(), n, "pos", "vel");
}

#ifdef DEBUG
/* Print the headers for the output */
void GSimulation::PrintHeader() {
  std::cout << " nPart = " << get_npart() << "; "
            << "nSteps = " << get_nsteps() << "; "
            << "dt = " << get_tstep() << "\n";

  std::cout << "------------------------------------------------"
            << "\n";
  std::cout << " " << std::left << std::setw(8) << "s" << std::left
            << std::setw(8) << "dt" << std::left << std::setw(12) << "kenergy"
            << std::left << std::setw(12) << "time (s)" << std::left
            << std::setw(12) << "GFLOPS"
            << "\n";
  std::cout << "------------------------------------------------"
            << "\n";
}
#endif
