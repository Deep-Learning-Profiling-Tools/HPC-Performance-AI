// bezier_surface: the interface between the frozen driver (cuda/main.cu) and the implementation
// (cuda/impl/default.cu); bezier_surface_cuda = main.cu + impl/default.cu.
//
// The driver reads the control points into host memory, creates the device context, and then times exactly one call
// impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); the golden capture, the
// optional CPU reference check and the prints come afterwards. The implementation does the whole task in between:
// device allocation, the upload of the control points, the evaluation of the Bezier surface at every output point and
// the copy of the surface into out.surface.
#ifndef HPCPERF_BEZIER_SURFACE_IMPL_H
#define HPCPERF_BEZIER_SURFACE_IMPL_H

// upstream's point type (FLOAT = float unless built with DOUBLE_PRECISION)
#if DOUBLE_PRECISION
#define FLOAT double
#else
#define FLOAT float
#endif

typedef struct {
  FLOAT x;
  FLOAT y;
  FLOAT z;
} XYZ;

struct Input {
  const XYZ *in;          // (in_size_i + 1) x (in_size_j + 1) control points, row-major (point (ki, kj) at
                          // ki * (in_size_j + 1) + kj)
  int in_size_i;          // degree of the surface in i (upstream -m, default 3: 4 x 4 control points)
  int in_size_j;          // degree of the surface in j (= in_size_i)
  int out_size_i;         // output resolution in i (registered input parameter -n; the driver accepts 2..13377)
  int out_size_j;         // output resolution in j (= out_size_i)
};

struct Output {
  XYZ *surface;           // out_size_i x out_size_j points, row-major (point (i, j) at i * out_size_j + j), host memory
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
