// ROI (device sync + host clock) of a host loop of N kernels vs the device busy time, where each
// kernel stamps its own start/end with the GPU's %globaltimer (the same kind of timestamps CUPTI gives)
#include <cstdio>
#include <vector>
#include <algorithm>
#include <time.h>
#include <cuda_runtime.h>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
__device__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void spin(long long cycles, unsigned long long* st, int i, int* flag) {
  unsigned long long a = gt(); long long s = clock64(); while (clock64() - s < cycles) {}
  st[2 * i] = a; st[2 * i + 1] = gt(); *flag = 1;
}
int main() {
  int clk; cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0);
  auto cyc = [&](double us) { return (long long)(us * clk / 1e3); };
  const int N = 1000;
  unsigned long long* dst; int *d, h; cudaMalloc(&dst, 16 * N); cudaMalloc(&d, 4); cudaFree(0);
  std::vector<unsigned long long> st(2 * N);
  struct C { const char* name; double us; int mode; };
  C cs[] = {{"2 us kernels, async launches", 2, 0}, {"20 us kernels, async launches", 20, 0},
            {"200 us kernels, async launches", 200, 0},
            {"20 us kernels, cudaDeviceSynchronize every iteration", 20, 1},
            {"20 us kernels, 4-byte D2H copy every iteration", 20, 2},
            {"20 us kernels, 4-byte D2H copy + 10 us CPU work every iteration", 20, 3}};
  for (auto& c : cs) {
    std::vector<double> roi, busy;
    for (int rep = 0; rep < 7; rep++) {
      cudaDeviceSynchronize(); double t0 = now();
      for (int i = 0; i < N; i++) {
        spin<<<1, 1>>>(cyc(c.us), dst, i, d);
        if (c.mode == 1) cudaDeviceSynchronize();
        if (c.mode >= 2) cudaMemcpy(&h, d, 4, cudaMemcpyDeviceToHost);
        if (c.mode == 3) { double t = now(); while (now() - t < 10e-6) {} }
      }
      cudaDeviceSynchronize(); double t1 = now();
      cudaMemcpy(st.data(), dst, 16 * N, cudaMemcpyDeviceToHost);
      double b = 0; for (int i = 0; i < N; i++) b += (st[2 * i + 1] - st[2 * i]) * 1e-9;   // one stream: no overlap
      if (rep >= 2) { roi.push_back(t1 - t0); busy.push_back(b); }
    }
    std::sort(roi.begin(), roi.end()); std::sort(busy.begin(), busy.end());
    double r = roi[roi.size() / 2], k = busy[busy.size() / 2];
    printf("%-62s ROI %9.1f us  device busy %9.1f us (%5.1f%%)  gap per iteration %6.2f us\n",
           c.name, r * 1e6, k * 1e6, 100 * k / r, (r - k) / N * 1e6);
  }
}
