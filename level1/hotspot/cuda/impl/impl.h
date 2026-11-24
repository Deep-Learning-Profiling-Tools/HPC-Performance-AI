// hotspot: the interface between the frozen driver (cuda/main.cu) and the implementation (cuda/impl/default.cu);
// hotspot_cuda = main.cu + impl/default.cu.
//
// The driver reads the initial temperature and the power map into host memory, creates the device context, and then
// times exactly one call impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); the
// golden capture and output.out come afterwards. The implementation does the whole task in between: device
// allocation, the uploads, the total_iterations time steps of the transient and the copy of the final temperature
// field into out.temp.
#ifndef HPCPERF_HOTSPOT_IMPL_H
#define HPCPERF_HOTSPOT_IMPL_H

struct Input {
  const float *temp;      // grid_rows x grid_cols initial temperatures (K), row-major
  const float *power;     // grid_rows x grid_cols dissipated power per cell (W)
  int grid_rows;
  int grid_cols;
  int pyramid_height;     // time steps per kernel launch (registered input parameter, upstream's pyramid height)
  int total_iterations;   // simulated time steps (registered input parameter sim_time)
};

struct Output {
  float *temp;            // grid_rows x grid_cols temperatures after total_iterations steps, host memory
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
