// cost of the ROI markers' device-wide synchronize (cuCtxSynchronize, as hpcperf_roi.h calls it)
#include <cstdio>
#include <vector>
#include <algorithm>
#include <time.h>
#include <cuda.h>
#include <cuda_runtime.h>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
__device__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void spin(long long cycles, unsigned long long* e) { long long s = clock64(); while (clock64() - s < cycles) {} *e = gt(); }
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
int main() {
  int clk; cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0);
  unsigned long long* d; cudaMalloc(&d, 8); cudaFree(0);
  std::vector<double> idle, clockread, tail;
  for (int i = 0; i < 20000; i++) { double a = now(); cuCtxSynchronize(); idle.push_back(now() - a); }
  for (int i = 0; i < 20000; i++) { double a = now(); double b = now(); clockread.push_back(b - a); }
  // GPU-side end of a kernel -> host clock after cuCtxSynchronize returns. Host and GPU clocks differ,
  // so compare against an empty-kernel baseline measured the same way: launch, sync, read.
  for (int i = 0; i < 2000; i++) {
    spin<<<1, 1>>>((long long)(50e-6 * clk * 1e3), d);           // ~50 us kernel
    double a = now(); cuCtxSynchronize(); double b = now();
    unsigned long long e; cudaMemcpy(&e, d, 8, cudaMemcpyDeviceToHost);
    tail.push_back(b - a);
  }
  printf("cuCtxSynchronize on an idle GPU (BEGIN_SYNC case): median %.2f us\n", med(idle) * 1e6);
  printf("host clock read (clock_gettime MONOTONIC):          median %.0f ns\n", med(clockread) * 1e9);
  printf("sync while a 50 us kernel is running (END_SYNC):    median %.2f us wait (kernel remainder + completion latency)\n", med(tail) * 1e6);
}
