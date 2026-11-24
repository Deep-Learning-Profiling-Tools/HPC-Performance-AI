// hotspot_3d: the interface between the frozen driver (cuda/3D.cu) and the implementation (cuda/impl/default.cu);
// hotspot_3d_cuda = 3D.cu + impl/default.cu.
//
// The driver reads the power map and the initial temperature into host memory, computes the cell's thermal
// capacitance and resistances and the time step from the chip constants (shared with its CPU reference
// computeTempCPU), creates the device context, and then times exactly one call impl_run(in, out) as the region of
// interest (tools/timing/roi/README.md, Level 1 rule); the golden capture, the optional CPU reference and output.out
// come afterwards. The implementation does the whole task in between: the stencil coefficients, device allocation, the
// uploads, the numiter explicit time steps of the 3D transient and the copy of the final temperature field (iterate
// numiter) into out.temp.
#ifndef HPCPERF_HOTSPOT_3D_IMPL_H
#define HPCPERF_HOTSPOT_3D_IMPL_H

struct Input {
  const float *power;     // nx * ny * nz dissipated power per cell, index x + y * nx + z * nx * ny (the files' order)
  const float *temp;      // nx * ny * nz initial temperatures (K), same layout
  int nx;                 // columns (registered input parameter rows/cols; a multiple of 64)
  int ny;                 // rows (the same value; a multiple of 4)
  int nz;                 // layers (registered input parameter)
  float Cap;              // thermal capacitance of a cell
  float Rx, Ry, Rz;       // thermal resistances in x, y and z
  float dt;               // the time step
  int numiter;            // time steps (registered input parameter iterations)
};

struct Output {
  float *temp;            // nx * ny * nz temperatures after numiter steps, same layout, host memory
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
