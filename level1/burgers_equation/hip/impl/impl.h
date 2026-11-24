// burgers_equation: the interface between the frozen driver (hip/main.cu) and the implementation
// (hip/impl/default.cu); burgers_equation_hip = main.cu + impl/default.cu.
//
// The driver sets up upstream's grid and initial condition in host memory, creates the device context, and then times
// exactly one call impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); the golden
// capture, the optional CPU reference check and the prints come afterwards. The implementation does the whole task in
// between: device allocation, the uploads, the num_itrs explicit time steps of the 2D Burgers equations (interior
// update, boundary conditions u = v = 1 on all four edges, u, v <- u_new, v_new) and the copy of u and v into out.
//
// Every field is x_points * y_points doubles, row-major: point (i, j) -- i the y index, j the x index -- at
// i * x_points + j (upstream's idx(i,j)).
#ifndef HPCPERF_BURGERS_EQUATION_IMPL_H
#define HPCPERF_BURGERS_EQUATION_IMPL_H

struct Input {
  const double *u;        // the initial x velocity
  const double *v;        // the initial y velocity
  const double *u_new;    // the initial values of the work fields (upstream: equal to u and v; uploaded as well)
  const double *v_new;
  int x_points;           // grid points in x (registered input parameter dim_x; the driver accepts >= 3)
  int y_points;           // grid points in y (registered input parameter dim_y; the driver accepts 3..1048562)
  int num_itrs;           // time steps (registered input parameter nt)
  double nu;              // viscosity (upstream: 0.01)
  double del_t;           // time step (upstream: sigma * del_x * del_y / nu, sigma = 0.0009)
  double del_x;           // grid spacing in x (upstream: 2 / (x_points - 1))
  double del_y;           // grid spacing in y (upstream: 2 / (y_points - 1))
};

struct Output {
  double *u;              // the x velocity after num_itrs steps, host memory
  double *v;              // the y velocity after num_itrs steps, host memory
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
