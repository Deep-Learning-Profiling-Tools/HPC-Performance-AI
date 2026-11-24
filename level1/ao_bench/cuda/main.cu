// ao_bench: the frozen DRIVER (HeCBench aobench-cuda). It sets up upstream's fixed scene (three spheres and a plane)
// in host memory, creates the device context and times one call of the implementation (cuda/impl/default.cu,
// interface cuda/impl/impl.h) as the region of interest; then the device-error check and ao.ppm, the image of the
// last render (checked outside the binary: verify.py, check_ppm.py).
#include "hpcperf_roi.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include "impl/impl.h"

#define WIDTH        256
#define HEIGHT       256
#define NSUBSAMPLES  2

void init_scene(Sphere* spheres, Plane &plane)
{
  spheres[0].center.x = -2.0f;
  spheres[0].center.y =  0.0f;
  spheres[0].center.z = -3.5f;
  spheres[0].radius = 0.5f;

  spheres[1].center.x = -0.5f;
  spheres[1].center.y =  0.0f;
  spheres[1].center.z = -3.0f;
  spheres[1].radius = 0.5f;

  spheres[2].center.x =  1.0f;
  spheres[2].center.y =  0.0f;
  spheres[2].center.z = -2.2f;
  spheres[2].radius = 0.5f;

  plane.p.x = 0.0f;
  plane.p.y = -0.5f;
  plane.p.z = 0.0f;

  plane.n.x = 0.0f;
  plane.n.y = 1.0f;
  plane.n.z = 0.0f;

}

void saveppm(const char *fname, int w, int h, unsigned char *img)
{
  FILE *fp;

  fp = fopen(fname, "wb");
  if (!fp) {
    printf("Failed to open the file %s\n", fname);
  } else {
    fprintf(fp, "P6\n");
    fprintf(fp, "%d %d\n", w, h);
    fprintf(fp, "255\n");
    fwrite(img, w * h * 3, 1, fp);
    fclose(fp);
  }
}

int main(int argc, char **argv)
{
  if (argc != 2) {
    printf("Usage: %s <iterations>\n", argv[0]);
    return 1;
  }
  const int LOOPMAX = atoi(argv[1]);

  // three spheres in the image
  Sphere spheres[3];
  Plane plane;

  init_scene(spheres, plane);

  // the image of the last render, allocated before the ROI (upstream: inside its timed region) and poisoned (all-ones
  // bytes, a white image) so an implementation that does not write it fails the image check instead of passing
  unsigned char *img = ( unsigned char * )malloc( WIDTH * HEIGHT * 3 );
  memset( img, 0xFF, WIDTH * HEIGHT * 3 );
  Input in = {spheres, plane, WIDTH, HEIGHT, NSUBSAMPLES, LOOPMAX};
  Output out = {img};

  cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result (the image of the last render) is in host memory
  // [HPC-Performance-AI fix] a failed run must not exit 0: an error the implementation left pending (e.g. a launch
  // error, which upstream checks only with -DDEBUG) fails it here
  { cudaError_t hpcperf_err = cudaDeviceSynchronize();
    if (hpcperf_err == cudaSuccess) hpcperf_err = cudaGetLastError();
    if (hpcperf_err != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(hpcperf_err)); exit(1); } }
  impl_release();
  // [HPC-Performance-AI] the run's one stdout line (upstream printed only its timer, removed with the split; the
  // registry's diagnostic `ppm_written` needs an output line)
  printf( "aobench: %d renders of the %d x %d scene, %d x %d sub-samples per pixel; the last one is %s\n",
          LOOPMAX, WIDTH, HEIGHT, NSUBSAMPLES, NSUBSAMPLES,
          hpcperf_skip_output() ? "not written (HPCPERF_SKIP_OUTPUT: a measurement run)" : "written to ao.ppm" );

  // [HPC-Performance-AI] tools/timing: a measurement run (HPCPERF_SKIP_OUTPUT=1) skips the image -- after the ROI
  // (tools/timing/roi/hpcperf_roi.h, hpcperf_skip_output); the registry's check (check_ppm.py) never sets it
  if ( !hpcperf_skip_output() ) saveppm( "ao.ppm", WIDTH, HEIGHT, img );
  free( img );

  return 0;
}
