// One-time costs at the start of a Level 1 ROI: every benchmark process creates its context (cudaFree(0),
// CUDA_MODULE_LOADING=EAGER) and then, inside the ROI, makes its FIRST cudaMalloc, pageable H2D copy, kernel
// launch, D2H copy and cudaFree. This measures each first call against the same call made a second time, in a
// fresh process per run (the one-time part is first - second):
//
//     CUDA_MODULE_LOADING=EAGER first_call <bytes>      one JSON line (hpcperf-model-first-call-1), host seconds
//
// The order follows a benchmark's ROI: two allocations, two uploads of freshly written host buffers, two launches
// (+ synchronize), two copy-backs into freshly written host buffers, two frees.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <time.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
__global__ void touch(char* p, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) p[i] += 1;
}

int main(int argc, char** argv) {
  size_t b = argc > 1 ? strtoull(argv[1], nullptr, 10) : (1u << 20);
  CK(cudaFree(0));
  char *a, *c;
  double t0 = now(); CK(cudaMalloc(&a, b)); double t1 = now(); CK(cudaMalloc(&c, b)); double t2 = now();
  char* h1 = (char*)malloc(b); memset(h1, 1, b);
  char* h2 = (char*)malloc(b); memset(h2, 2, b);
  double t3 = now(); CK(cudaMemcpy(a, h1, b, cudaMemcpyHostToDevice)); double t4 = now();
  CK(cudaMemcpy(c, h2, b, cudaMemcpyHostToDevice)); double t5 = now();
  unsigned g = (unsigned)((b + 255) / 256);
  double t6 = now(); touch<<<g, 256>>>(a, b); CK(cudaDeviceSynchronize()); double t7 = now();
  touch<<<g, 256>>>(c, b); CK(cudaDeviceSynchronize()); double t8 = now();
  char* d1 = (char*)malloc(b); memset(d1, 0, b);
  char* d2 = (char*)malloc(b); memset(d2, 0, b);
  double t9 = now(); CK(cudaMemcpy(d1, a, b, cudaMemcpyDeviceToHost)); double t10 = now();
  CK(cudaMemcpy(d2, c, b, cudaMemcpyDeviceToHost)); double t11 = now();
  double t12 = now(); CK(cudaFree(a)); double t13 = now(); CK(cudaFree(c)); double t14 = now();
  printf("{\"schema\": \"hpcperf-model-first-call-1\", \"bytes\": %zu, "
         "\"malloc\": [%.9g, %.9g], \"h2d\": [%.9g, %.9g], \"launch_sync\": [%.9g, %.9g], "
         "\"d2h\": [%.9g, %.9g], \"free\": [%.9g, %.9g], \"check\": %d}\n",
         b, t1 - t0, t2 - t1, t4 - t3, t5 - t4, t7 - t6, t8 - t7, t10 - t9, t11 - t10, t13 - t12, t14 - t13,
         (int)d1[0] + (int)d2[0]);
  free(h1); free(h2); free(d1); free(d2);
  return 0;
}
