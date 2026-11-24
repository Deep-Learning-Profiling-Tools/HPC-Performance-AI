// host-clock-with-device-sync (tools/timing ROI _SYNC markers) vs CUDA events, same region
#include <cstdio>
#include <vector>
#include <algorithm>
#include <time.h>
#include <cuda_runtime.h>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
__global__ void spin(long long cycles) { long long s = clock64(); while (clock64() - s < cycles) {} }
static void cpu_work(double sec) { double t = now(); volatile double x = 0; while (now() - t < sec) x += 1; }
struct R { double host, evt; };
template <class F> R measure(F body, cudaStream_t evs) {
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  std::vector<double> h, e;
  for (int rep = 0; rep < 60; rep++) {
    cudaDeviceSynchronize(); double t0 = now();      // == HPCPERF_ROI_BEGIN_SYNC
    cudaEventRecord(a, evs);
    body();
    cudaEventRecord(b, evs);
    cudaDeviceSynchronize(); double t1 = now();      // == HPCPERF_ROI_END_SYNC
    float ms; cudaEventElapsedTime(&ms, a, b);
    if (rep >= 10) { h.push_back(t1 - t0); e.push_back(ms * 1e-3); }
  }
  std::sort(h.begin(), h.end()); std::sort(e.begin(), e.end());
  return {h[h.size() / 2], e[e.size() / 2]};
}
int main() {
  int clk; cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0);    // kHz
  auto cyc = [&](double us) { return (long long)(us * clk / 1e3); };
  cudaFree(0);
  cudaStream_t s2; cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking);
  auto row = [](const char* name, R r) {
    printf("%-46s host+sync %10.1f us   cuda event %10.1f us   diff %8.1f us (%5.1f%%)\n",
           name, r.host * 1e6, r.evt * 1e6, (r.host - r.evt) * 1e6, 100 * (r.host - r.evt) / r.host);
  };
  row("empty region", measure([] {}, 0));
  for (double us : {5.0, 50.0, 500.0, 5000.0, 50000.0}) {
    char n[64]; snprintf(n, sizeof n, "one kernel of %g us", us);
    row(n, measure([&] { spin<<<1, 1>>>(cyc(us)); }, 0));
  }
  row("1000 x 2 us kernels (launch-bound)", measure([&] { for (int i = 0; i < 1000; i++) spin<<<1, 1>>>(cyc(2)); }, 0));
  row("kernel 500 us, then 2 ms CPU work in region", measure([&] { spin<<<1, 1>>>(cyc(500)); cpu_work(2e-3); }, 0));
  row("2 ms CPU work, then kernel 500 us", measure([&] { cpu_work(2e-3); spin<<<1, 1>>>(cyc(500)); }, 0));
  row("kernel 5 ms on a non-blocking stream", measure([&] { spin<<<1, 1>>>(cyc(5000)); }, 0));
  row("  ... same, work on non-blocking stream s2", measure([&] { spin<<<1, 1, 0, s2>>>(cyc(5000)); }, 0));
  row("  ... events recorded on s2", measure([&] { spin<<<1, 1, 0, s2>>>(cyc(5000)); }, s2));
  return 0;
}
