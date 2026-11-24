// Attainable peaks of the first visible GPU, as the time model's platform block needs them:
// arithmetic throughput per pipe, bandwidth per memory level, load latency per level, the fixed cost of
// one kernel launch (device and host side), atomic throughput, host<->device copy bandwidth.
// Prints one JSON object. Every rate is work / time of the fastest of 7 timed repetitions (after one
// warm-up), with the median next to it; work is counted by construction (the code below), never read
// from a profiler.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <time.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define CK(x)                                                                                    \
  do {                                                                                           \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) {                                                                     \
      fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));                 \
      exit(1);                                                                                   \
    }                                                                                            \
  } while (0)

static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}

static int g_sms, g_clk_khz;
static std::vector<std::string> g_out;
static void put(const char* name, double best, double median, const char* unit, const char* how) {
  char b[512];
  snprintf(b, sizeof b, "  \"%s\": {\"value\": %.6g, \"median\": %.6g, \"unit\": \"%s\", \"how\": \"%s\"}", name, best,
           median, unit, how);
  g_out.push_back(b);
}

struct T { double best, median; };
template <class F> static T timeit(F launch, int reps = 7) {
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  launch(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  std::vector<double> t;
  for (int r = 0; r < reps; r++) {
    CK(cudaEventRecord(a)); launch(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b)); t.push_back(ms * 1e-3);
  }
  CK(cudaGetLastError());
  std::sort(t.begin(), t.end());
  CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
  return {t[0], t[t.size() / 2]};
}
// rate = work / time: the fastest repetition gives the best rate
static void rate(const char* name, double work, T t, const char* unit, const char* how) {
  put(name, work / t.best, work / t.median, unit, how);
}

// ------------------------------------------------------------------ arithmetic (8 independent chains)
// clk: clock64 and globaltimer of block 0 (kept for debugging; one short block is too noisy to report:
// a 2.6 s FFMA run held 1963 MHz on 2026-11-03, the per-block reading of the short test said 1704-1983)
template <class V, class Op>
__device__ __forceinline__ void chains(V* a, int iters, Op op) {
  for (int i = 0; i < iters; i++) {
#pragma unroll
    for (int u = 0; u < 16; u++) {
#pragma unroll
      for (int j = 0; j < 8; j++) a[j] = op(a[j]);
    }
  }
}
__global__ void k_ffma(float b, float c, int iters, float* out, long long* clk) {
  long long c0 = clock64(); unsigned long long g0 = gtimer();
  float a[8];
  for (int j = 0; j < 8; j++) a[j] = threadIdx.x * 1e-3f + j;
  chains(a, iters, [=] __device__(float x) { return fmaf(x, b, c); });
  float s = 0; for (int j = 0; j < 8; j++) s += a[j];
  if (s == 1234.5f) out[0] = s;
  if (blockIdx.x == 0 && threadIdx.x == 0) { clk[0] = clock64() - c0; clk[1] = (long long)(gtimer() - g0); }
}
__global__ void k_dfma(double b, double c, int iters, double* out, long long* clk) {
  long long c0 = clock64(); unsigned long long g0 = gtimer();
  double a[8];
  for (int j = 0; j < 8; j++) a[j] = threadIdx.x * 1e-3 + j;
  chains(a, iters, [=] __device__(double x) { return fma(x, b, c); });
  double s = 0; for (int j = 0; j < 8; j++) s += a[j];
  if (s == 1234.5) out[0] = s;
  if (blockIdx.x == 0 && threadIdx.x == 0) { clk[0] = clock64() - c0; clk[1] = (long long)(gtimer() - g0); }
}
__global__ void k_hfma2(__half2 b, __half2 c, int iters, float* out, long long* clk) {
  long long c0 = clock64(); unsigned long long g0 = gtimer();
  __half2 a[8];
  for (int j = 0; j < 8; j++) a[j] = __floats2half2_rn(threadIdx.x * 1e-3f, (float)j);
  chains(a, iters, [=] __device__(__half2 x) { return __hfma2(x, b, c); });
  float s = 0; for (int j = 0; j < 8; j++) s += __low2float(a[j]) + __high2float(a[j]);
  if (s == 1234.5f) out[0] = s;
  if (blockIdx.x == 0 && threadIdx.x == 0) { clk[0] = clock64() - c0; clk[1] = (long long)(gtimer() - g0); }
}
__global__ void k_imad(int b, int c, int iters, float* out, long long* clk) {
  long long c0 = clock64(); unsigned long long g0 = gtimer();
  int a[8];
  for (int j = 0; j < 8; j++) a[j] = threadIdx.x + j;
  chains(a, iters, [=] __device__(int x) { return x * b + c; });
  int s = 0; for (int j = 0; j < 8; j++) s ^= a[j];
  if (s == 1234567) out[0] = s;
  if (blockIdx.x == 0 && threadIdx.x == 0) { clk[0] = clock64() - c0; clk[1] = (long long)(gtimer() - g0); }
}
__global__ void k_mufu(int iters, float* out, long long* clk) {   // rsqrtf -> MUFU.RSQ
  long long c0 = clock64(); unsigned long long g0 = gtimer();
  float a[8];
  for (int j = 0; j < 8; j++) a[j] = 1.0f + threadIdx.x * 1e-3f + j;
  chains(a, iters, [=] __device__(float x) { return rsqrtf(x); });
  float s = 0; for (int j = 0; j < 8; j++) s += a[j];
  if (s == 1234.5f) out[0] = s;
  if (blockIdx.x == 0 && threadIdx.x == 0) { clk[0] = clock64() - c0; clk[1] = (long long)(gtimer() - g0); }
}

// ------------------------------------------------------------------ memory bandwidth
__global__ void k_read(const float4* __restrict__ p, size_t n, float* out) {
  size_t st = (size_t)gridDim.x * blockDim.x, i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  float s = 0;
  for (; i + 3 * st < n; i += 4 * st) {
    float4 v0 = p[i], v1 = p[i + st], v2 = p[i + 2 * st], v3 = p[i + 3 * st];
    s += v0.x + v0.y + v0.z + v0.w + v1.x + v1.y + v1.z + v1.w + v2.x + v2.y + v2.z + v2.w + v3.x + v3.y + v3.z + v3.w;
  }
  for (; i < n; i += st) { float4 v = p[i]; s += v.x + v.y + v.z + v.w; }
  if (s == 1234.5f) out[0] = s;
}
__global__ void k_write(float4* p, size_t n, float v) {
  size_t st = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += st) p[i] = make_float4(v, v, v, v);
}
__global__ void k_copy(const float4* __restrict__ s, float4* __restrict__ d, size_t n) {
  size_t st = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += st) d[i] = s[i];
}
// L2: `passes` sweeps over an L2-resident array with plain loads. The array is cut into one chunk per
// block and every pass hands each block another chunk, so no SM finds its chunk in its own L1.
// (ld.global.cg / .ca compile to STRONG loads on sm_100, which take another path: not used here.)
// (Four independent accumulators: one dependent sum chain per load stream caps both tests at about a
// quarter of the L1 rate, 9.2 TB/s instead of 36.8 on the B200.)
__global__ void k_l2read(const float4* __restrict__ p, size_t n, int passes, float* out) {
  size_t chunk = n / gridDim.x;   // the caller counts gridDim.x * chunk float4 per sweep
  float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  for (int r = 0; r < passes; r++) {
    // step gridDim/2 + 1: a chunk comes back to a block only after many sweeps (37 = 148 / 4 did not)
    const float4* c = p + (size_t)((blockIdx.x + (size_t)r * (gridDim.x / 2 + 1)) % gridDim.x) * chunk;
    size_t i = threadIdx.x;
    for (; i + 3 * blockDim.x < chunk; i += 4 * blockDim.x) {
      float4 v0 = c[i], v1 = c[i + blockDim.x], v2 = c[i + 2 * blockDim.x], v3 = c[i + 3 * blockDim.x];
      s0 += v0.x + v0.y + v0.z + v0.w; s1 += v1.x + v1.y + v1.z + v1.w;
      s2 += v2.x + v2.y + v2.z + v2.w; s3 += v3.x + v3.y + v3.z + v3.w;
    }
    for (; i < chunk; i += blockDim.x) { float4 v = c[i]; s0 += v.x + v.y + v.z + v.w; }
  }
  float s = s0 + s1 + s2 + s3;
  if (s == 1234.5f) out[0] = s;
}
// L1: every block re-reads one 16 KiB window (1024 float4) with plain loads; the index moves with r so
// the loads cannot be hoisted out of the loop
__global__ void k_l1read(const float4* __restrict__ p, int reps, float* out) {
  float s[4] = {0, 0, 0, 0};
  for (int r = 0; r < reps; r++) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
      float4 v = p[(threadIdx.x + k * 256 + r * 32) & 1023]; s[k] += v.x + v.y + v.z + v.w;
    }
  }
  float t = s[0] + s[1] + s[2] + s[3];
  if (t == 1234.5f) out[0] = t;
}
// shared memory: conflict-free 16-byte loads (each quarter warp covers 128 contiguous bytes)
__global__ void k_smem(int reps, float* out) {
  __shared__ float4 sm[1024];
  for (int i = threadIdx.x; i < 1024; i += blockDim.x) sm[i] = make_float4(i, i, i, i);
  __syncthreads();
  float s = 0;
  for (int r = 0; r < reps; r++) {
#pragma unroll
    for (int k = 0; k < 4; k++) { float4 v = sm[(threadIdx.x + k * 256 + r * 32) & 1023]; s += v.x + v.y + v.z + v.w; }
  }
  if (s == 1234.5f) out[0] = s;
}

// ------------------------------------------------------------------ latency: one thread chases pointers
// each element holds the address of the next one: no address arithmetic between dependent loads.
// Plain loads; the array size decides the level that serves them.
__global__ void k_chase(const unsigned long long* p, int steps, unsigned long long* out, long long* res) {
  const unsigned long long* j = p;
  long long c0 = clock64(); unsigned long long g0 = gtimer();
  for (int i = 0; i < steps; i++) j = (const unsigned long long*)*j;
  long long c1 = clock64(); unsigned long long g1 = gtimer();
  out[0] = (unsigned long long)j; res[0] = c1 - c0; res[1] = (long long)(g1 - g0);
}

// ------------------------------------------------------------------ launch cost
__global__ void k_empty() {}
__global__ void k_spin(long long cycles) { long long s = clock64(); while (clock64() - s < cycles) {} }

// ------------------------------------------------------------------ atomics (return value unused -> RED)
__global__ void k_red_same(int* p, int iters) { for (int i = 0; i < iters; i++) atomicAdd(p, 1); }
__global__ void k_red_distinct(int* p, int iters) {
  int* q = p + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = 0; i < iters; i++) atomicAdd(q, 1);
}
__global__ void k_redf_distinct(float* p, int iters) {
  float* q = p + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = 0; i < iters; i++) atomicAdd(q, 1.0f);
}
__global__ void k_satom(int iters, int distinct, int* out) {
  __shared__ int h[256];
  h[threadIdx.x] = 0;
  __syncthreads();
  int* q = distinct ? h + threadIdx.x : h;
  for (int i = 0; i < iters; i++) atomicAdd(q, 1);
  __syncthreads();
  if (threadIdx.x == 0 && h[0] == 123456789) out[0] = h[0];
}

static double median_of(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main() {
  CK(cudaFree(0));
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  CK(cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, 0));
  CK(cudaDeviceGetAttribute(&g_clk_khz, cudaDevAttrClockRate, 0));
  int l2 = 0; CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0));
  float* fout; double* dout; long long* clk; unsigned* uout; int* iout;
  CK(cudaMalloc(&fout, 64)); CK(cudaMalloc(&dout, 64)); CK(cudaMalloc(&clk, 64)); CK(cudaMalloc(&uout, 64));
  CK(cudaMalloc(&iout, 64));
  const int TPB = 256, BPS = 8;                 // 8 x 256 threads = 64 warps per SM (full occupancy)
  const int grid = g_sms * BPS * 4;             // 4 full waves
  const double threads = (double)grid * TPB;
  char how[256];

  // ---- arithmetic
  { int it = 2000; T t = timeit([&] { k_ffma<<<grid, TPB>>>(0.999999f, 1e-6f, it, fout, clk); });
    rate("fp32_flops", threads * it * 16 * 8 * 2, t, "FLOP/s", "FFMA chains, 2 FLOP per FMA"); }
  { int it = 400; T t = timeit([&] { k_dfma<<<grid, TPB>>>(0.999999, 1e-6, it, dout, clk); });
    rate("fp64_flops", threads * it * 16 * 8 * 2, t, "FLOP/s", "DFMA chains, 2 FLOP per FMA"); }
  { int it = 2000; __half2 b = __floats2half2_rn(0.999f, 0.999f), c = __floats2half2_rn(1e-3f, 1e-3f);
    T t = timeit([&] { k_hfma2<<<grid, TPB>>>(b, c, it, fout, clk); });
    rate("fp16_flops", threads * it * 16 * 8 * 4, t, "FLOP/s", "HFMA2 chains, 4 FLOP per HFMA2"); }
  { int it = 2000; T t = timeit([&] { k_imad<<<grid, TPB>>>(1664525, 1013904223, it, fout, clk); });
    rate("int32_mad", threads * it * 16 * 8, t, "op/s", "32-bit integer multiply-add chains"); }
  { int it = 500; T t = timeit([&] { k_mufu<<<grid, TPB>>>(it, fout, clk); });
    rate("mufu_rsqrt", threads * it * 16 * 8, t, "op/s", "rsqrtf chains (MUFU.RSQ)"); }

  // ---- bandwidth
  { size_t bytes = 4ull << 30, n = bytes / 16;    // 4 GiB per array, far above the L2
    float4 *a, *b; CK(cudaMalloc(&a, bytes)); CK(cudaMalloc(&b, bytes));
    CK(cudaMemset(a, 0, bytes)); CK(cudaMemset(b, 0, bytes));
    int g = g_sms * BPS;
    rate("dram_read_bw", (double)bytes, timeit([&] { k_read<<<g, TPB>>>(a, n, fout); }), "B/s", "4 GiB float4 read");
    rate("dram_write_bw", (double)bytes, timeit([&] { k_write<<<g, TPB>>>(a, n, 1.f); }), "B/s", "4 GiB float4 write");
    rate("dram_copy_bw", 2.0 * bytes, timeit([&] { k_copy<<<g, TPB>>>(a, b, n); }), "B/s",
         "4 GiB float4 copy, read + write bytes");
    CK(cudaFree(a)); CK(cudaFree(b)); }
  { size_t bytes = 32ull << 20, n = bytes / 16; int passes = 100;   // 32 MiB, L2-resident
    float4* a; CK(cudaMalloc(&a, bytes)); CK(cudaMemset(a, 0, bytes));
    snprintf(how, sizeof how, "%d sweeps of a 32 MiB array, another chunk per block each sweep (L2 %d B)", passes, l2);
    int g2 = g_sms * BPS;
    rate("l2_read_bw", 16.0 * (n / g2) * g2 * passes, timeit([&] { k_l2read<<<g2, TPB>>>(a, n, passes, fout); }), "B/s",
         how);
    int reps = 4096;
    rate("l1_read_bw", (double)g_sms * BPS * 4 * TPB * 16.0 * 4 * reps,
         timeit([&] { k_l1read<<<g_sms * BPS * 4, TPB>>>(a, reps, fout); }), "B/s",
         "each block re-reads a 16 KiB window");
    rate("smem_read_bw", (double)g_sms * BPS * 4 * TPB * 16.0 * 4 * reps,
         timeit([&] { k_smem<<<g_sms * BPS * 4, TPB>>>(reps, fout); }), "B/s", "conflict-free 16-byte shared loads");
    CK(cudaFree(a)); }

  // ---- latency (single thread, random cyclic permutation of 128-byte lines)
  // L1 and L2: a first walk loads the whole array, then the same walk is timed. DRAM: every walk goes
  // on from where the previous one stopped, so no timed load finds its line already in L2.
  { struct L { const char* name; size_t bytes; int fresh, steps; const char* how; };
    L ls[] = {{"l1_latency", 16u << 10, 0, 200000, "16 KiB array, warmed"},
              {"l2_latency", 16u << 20, 0, 200000, "16 MiB array, warmed (L1 holds < 2 % of it)"},
              {"dram_latency", 2ull << 30, 1, 50000, "2 GiB array, lines never touched before in the run"}};
    for (auto& l : ls) {
      size_t lines = l.bytes / 128;
      unsigned long long* d; CK(cudaMalloc(&d, l.bytes));
      std::vector<unsigned long long> h(l.bytes / 8, 0);
      std::vector<size_t> perm(lines);
      for (size_t i = 0; i < lines; i++) perm[i] = i;
      std::mt19937_64 rng(20261103);
      for (size_t i = lines - 1; i > 0; i--) { std::uniform_int_distribution<size_t> u(0, i - 1); std::swap(perm[i], perm[u(rng)]); }
      for (size_t i = 0; i < lines; i++)                     // Sattolo: one cycle through all lines
        h[perm[i] * 16] = (unsigned long long)(d + perm[(i + 1) % lines] * 16);
      CK(cudaMemcpy(d, h.data(), l.bytes, cudaMemcpyHostToDevice));
      unsigned long long* start = d + perm[0] * 16;
      long long r[2]; std::vector<double> ns, cyc;
      for (int rep = 0; rep < 4; rep++) {
        k_chase<<<1, 1>>>(start, l.steps, (unsigned long long*)uout, clk);
        CK(cudaDeviceSynchronize()); CK(cudaMemcpy(r, clk, 16, cudaMemcpyDeviceToHost));
        if (l.fresh) CK(cudaMemcpy(&start, uout, 8, cudaMemcpyDeviceToHost));
        if (rep) { cyc.push_back((double)r[0] / l.steps); ns.push_back((double)r[1] / l.steps); }   // rep 0 warms
      }
      put(l.name, *std::min_element(ns.begin(), ns.end()), median_of(ns), "ns", l.how);
      std::string cn = std::string(l.name) + "_cycles";
      put(cn.c_str(), *std::min_element(cyc.begin(), cyc.end()), median_of(cyc), "cycles", l.how);
      CK(cudaFree(d));
    }
  }

  // ---- fixed cost of one launch. Device side: N empty kernels queued behind a 20 ms spin kernel, timed
  // between an event after the spin and one after the last kernel, so the host's issue rate is hidden.
  // Host side: the CPU time of the N cudaLaunchKernel calls (the GPU is busy, so none of them waits).
  { const int N = 500; long long spin = (long long)(20e-3 * g_clk_khz * 1e3);
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    int grids[] = {1, g_sms, g_sms * 8, g_sms * 64};
    std::vector<double> host;
    for (int g : grids) {
      std::vector<double> dev;
      for (int rep = 0; rep < 6; rep++) {
        k_spin<<<1, 1>>>(spin); CK(cudaEventRecord(a));
        double h0 = now();
        for (int i = 0; i < N; i++) k_empty<<<g, TPB>>>();
        double h1 = now();
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); CK(cudaGetLastError());
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        if (rep) { dev.push_back(ms * 1e-3 / N); if (g == 1) host.push_back((h1 - h0) / N); }
      }
      char name[64]; snprintf(name, sizeof name, "kernel_cost_grid%d", g);
      snprintf(how, sizeof how, "empty kernel <<<%d, %d>>>, back-to-back, device time per kernel", g, TPB);
      put(name, *std::min_element(dev.begin(), dev.end()) * 1e6, median_of(dev) * 1e6, "us", how);
    }
    put("launch_host_cost", *std::min_element(host.begin(), host.end()) * 1e6, median_of(host) * 1e6, "us",
        "CPU time of one cudaLaunchKernel (<<<1, 256>>>) while the GPU is busy");
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b)); }

  // ---- atomics
  { int it = 100; int* p; float* f; size_t n = (size_t)grid * TPB;
    CK(cudaMalloc(&p, n * 4)); CK(cudaMalloc(&f, n * 4)); CK(cudaMemset(p, 0, n * 4)); CK(cudaMemset(f, 0, n * 4));
    rate("atomic_global_same_addr", threads * it, timeit([&] { k_red_same<<<grid, TPB>>>(p, it); }), "op/s",
         "atomicAdd(int) of every thread to one address");
    rate("atomic_global_distinct", threads * it, timeit([&] { k_red_distinct<<<grid, TPB>>>(p, it); }), "op/s",
         "atomicAdd(int), one address per thread");
    rate("atomic_global_distinct_f32", threads * it, timeit([&] { k_redf_distinct<<<grid, TPB>>>(f, it); }), "op/s",
         "atomicAdd(float), one address per thread");
    int sit = 1000;
    rate("atomic_shared_same_addr", threads * sit, timeit([&] { k_satom<<<grid, TPB>>>(sit, 0, iout); }), "op/s",
         "shared atomicAdd(int) of a block to one address");
    rate("atomic_shared_distinct", threads * sit, timeit([&] { k_satom<<<grid, TPB>>>(sit, 1, iout); }), "op/s",
         "shared atomicAdd(int), one address per thread");
    CK(cudaFree(p)); CK(cudaFree(f)); }

  // ---- host <-> device copies, 256 MiB
  { size_t bytes = 256ull << 20; void* d; void* pin; void* pag;
    CK(cudaMalloc(&d, bytes)); CK(cudaMallocHost(&pin, bytes)); pag = malloc(bytes);
    memset(pin, 1, bytes); memset(pag, 1, bytes);
    rate("h2d_pinned_bw", (double)bytes, timeit([&] { CK(cudaMemcpy(d, pin, bytes, cudaMemcpyHostToDevice)); }), "B/s", "256 MiB");
    rate("d2h_pinned_bw", (double)bytes, timeit([&] { CK(cudaMemcpy(pin, d, bytes, cudaMemcpyDeviceToHost)); }), "B/s", "256 MiB");
    rate("h2d_pageable_bw", (double)bytes, timeit([&] { CK(cudaMemcpy(d, pag, bytes, cudaMemcpyHostToDevice)); }), "B/s", "256 MiB");
    rate("d2h_pageable_bw", (double)bytes, timeit([&] { CK(cudaMemcpy(pag, d, bytes, cudaMemcpyDeviceToHost)); }), "B/s", "256 MiB");
    CK(cudaFree(d)); CK(cudaFreeHost(pin)); free(pag); }

  printf("{\n  \"schema\": \"hpcperf-model-peaks-1\",\n  \"device\": {\"name\": \"%s\", \"cc\": \"%d.%d\", \"sms\": %d, "
         "\"sm_clock_khz\": %d, \"l2_bytes\": %d},\n  \"results\": {\n", prop.name, prop.major, prop.minor, g_sms, g_clk_khz, l2);
  for (size_t i = 0; i < g_out.size(); i++) printf("%s%s\n", g_out[i].c_str(), i + 1 < g_out.size() ? "," : "");
  printf("  }\n}\n");
}
