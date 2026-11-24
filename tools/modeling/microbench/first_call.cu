// One-time costs at the start of a Level 1 ROI: every benchmark process creates its context (cudaFree(0),
// CUDA_MODULE_LOADING=EAGER) and then, inside the ROI, makes its FIRST cudaMalloc, pageable H2D copy, kernel
// launch, D2H copy and cudaFree. This measures each first call against the same call made a second time, in a
// fresh process per run (the one-time part is first - second):
//
//     CUDA_MODULE_LOADING=EAGER first_call <bytes> [written|untouched]
//                                         one JSON line (hpcperf-model-first-call-2), host seconds
//
// The order follows a benchmark's ROI: two allocations (+ a third, untimed, that stays alive until the end), two
// uploads of host buffers written with non-zero bytes, two launches (+ synchronize), two copy-backs into two
// separate host buffers, two frees. The copy-back destinations (the mode, default written):
//   written    malloc'd and written by the host with a non-zero byte (a buffer the host wrote before)
//   untouched  fresh anonymous pages from mmap, never touched: the copy itself faults them in (a result buffer
//              malloc'd / calloc'd / new'd just before the copy-back; mmap makes them untouched at every size,
//              malloc would hand out heap pages that may have been touched below glibc's mmap threshold)
// The third allocation keeps the chunk of the two timed ones alive: without it the second cudaFree released the
// last allocation of its chunk (127-150 us at 4 KiB-1 MiB, 2026-11-10, schema 1) instead of the ~2 us a free
// costs while other allocations live -- unlike every free but the last inside a benchmark.
// Schema 1 (until 2026-11-24): no third allocation, no mode; the destinations were `malloc + memset(0)`, which
// GCC folds into calloc -- lazily zero-filled pages, i.e. the untouched case -- and "check" was d1[0] + d2[0] = 5.
// "check" is 1 when every sampled byte copied back is right, else 0 (and the exit code is 1).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <time.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static char* host_buffer(size_t b, bool untouched, int value) {
  char* p;
  if (untouched) {
    void* m = mmap(nullptr, b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) { perror("mmap"); exit(1); }
    p = (char*)m;
  } else {
    p = (char*)malloc(b);
    if (!p) { fprintf(stderr, "malloc(%zu) failed\n", b); exit(1); }
    memset(p, value, b);                      // non-zero: cannot be folded into calloc
  }
  return p;
}
static void release(char* p, size_t b, bool untouched) { if (untouched) munmap(p, b); else free(p); }
__global__ void touch(char* p, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) p[i] += 1;
}
static bool all(const char* p, size_t b, char v) {     // every 4 KiB page, and the last byte
  for (size_t i = 0; i < b; i += 4096) if (p[i] != v) return false;
  return p[b - 1] == v;
}

int main(int argc, char** argv) {
  size_t b = argc > 1 ? strtoull(argv[1], nullptr, 10) : (1u << 20);
  std::string mode = argc > 2 ? argv[2] : "written";
  if (b == 0 || (mode != "written" && mode != "untouched")) {
    fprintf(stderr, "usage: first_call <bytes > 0> [written|untouched]\n");
    return 2;
  }
  const bool untouched = mode == "untouched";
  CK(cudaFree(0));
  char *a, *c, *keep;
  double t0 = now(); CK(cudaMalloc(&a, b)); double t1 = now(); CK(cudaMalloc(&c, b)); double t2 = now();
  CK(cudaMalloc(&keep, b));
  char* h1 = host_buffer(b, false, 1);
  char* h2 = host_buffer(b, false, 2);
  double t3 = now(); CK(cudaMemcpy(a, h1, b, cudaMemcpyHostToDevice)); double t4 = now();
  CK(cudaMemcpy(c, h2, b, cudaMemcpyHostToDevice)); double t5 = now();
  unsigned g = (unsigned)((b + 255) / 256);
  double t6 = now(); touch<<<g, 256>>>(a, b); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); double t7 = now();
  touch<<<g, 256>>>(c, b); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); double t8 = now();
  char* d1 = host_buffer(b, untouched, 0x5a);
  char* d2 = host_buffer(b, untouched, 0x5b);
  double t9 = now(); CK(cudaMemcpy(d1, a, b, cudaMemcpyDeviceToHost)); double t10 = now();
  CK(cudaMemcpy(d2, c, b, cudaMemcpyDeviceToHost)); double t11 = now();
  double t12 = now(); CK(cudaFree(a)); double t13 = now(); CK(cudaFree(c)); double t14 = now();
  CK(cudaFree(keep));
  // h1 was 1 and h2 2 everywhere, the kernels added 1
  int ok = all(d1, b, 2) && all(d2, b, 3);
  printf("{\"schema\": \"hpcperf-model-first-call-2\", \"bytes\": %zu, \"mode\": \"%s\", "
         "\"malloc\": [%.9g, %.9g], \"h2d\": [%.9g, %.9g], \"launch_sync\": [%.9g, %.9g], "
         "\"d2h\": [%.9g, %.9g], \"free\": [%.9g, %.9g], \"check\": %d}\n",
         b, mode.c_str(), t1 - t0, t2 - t1, t4 - t3, t5 - t4, t7 - t6, t8 - t7, t10 - t9, t11 - t10, t13 - t12,
         t14 - t13, ok);
  release(h1, b, false); release(h2, b, false); release(d1, b, untouched); release(d2, b, untouched);
  return ok ? 0 : 1;
}
