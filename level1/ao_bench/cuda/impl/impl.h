// ao_bench: the interface between the frozen driver (cuda/main.cu) and the implementation (cuda/impl/default.cu);
// ao_bench_cuda = main.cu + impl/default.cu.
//
// The driver sets up upstream's fixed scene in host memory, creates the device context, and then times exactly one
// call impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); writing the image of
// the last render to ao.ppm comes afterwards (checked outside the binary: verify.py, check_ppm.py). The implementation
// does the whole task in between: `iterations` complete renders of the scene (upstream: each allocates the device
// image and spheres, uploads the spheres, renders, copies the image back and frees), the last one into out.img.
#ifndef HPCPERF_AO_BENCH_IMPL_H
#define HPCPERF_AO_BENCH_IMPL_H

// the scene types (upstream's)
typedef struct _vec
{
  float x;
  float y;
  float z;
} vec;


typedef struct _Sphere
{
  vec    center;
  float radius;

} Sphere;

typedef struct _Plane
{
  vec    p;
  vec    n;

} Plane;

struct Input {
  const Sphere *spheres;  // the three spheres of the scene
  Plane plane;            // the ground plane
  int w, h;               // image width and height (registered input parameters since 2026-11-24, the size tiers;
                          // upstream: WIDTH x HEIGHT = 256 x 256, compile-time constants, the driver's default);
                          // 3 * w * h <= INT_MAX (the driver refuses larger images)
  int nsubsamples;        // sub-samples per pixel and axis (upstream: NSUBSAMPLES = 2)
  int iterations;         // how often the image is rendered (registered input parameter; every render is complete)
};

struct Output {
  unsigned char *img;     // w * h * 3 bytes (RGB, row by row from the top), the image of the last render, host memory
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
