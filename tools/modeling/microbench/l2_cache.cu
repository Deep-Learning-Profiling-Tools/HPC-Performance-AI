// What the L2 keeps between the steps of a Level 1 ROI (inputs of the cache model):
//   sweep        a streaming read (and a read+write, y += x) of a working set of S bytes, repeated back to
//                back: time per pass and effective bandwidth vs S -- where inter-launch reuse in the L2 stops
//   upload       the first read of S bytes right after a synchronous H2D upload of them (pinned and
//                pageable source), against the same read with a cold L2 (flushed by reading 1 GiB of other
//                data) and with a warm one (read just before): how much of an upload the L2 keeps
//   copyback     a D2H copy of S bytes just written by a kernel, against the same copy after a flush
//   (argument "ncu": only the upload cases, one repetition each, plus empty launches; run under
//    ncu --replay-mode application --cache-control none to read the DRAM bytes of every kernel: rd<0> cold,
//    rd<1> after a pinned upload, rd<2> after a pageable upload, rd<3> warm, nop = the profiler's floor)
//   (arguments "state <MiB> none|read|write": the start of a Level 1 ROI in a fresh process -- cudaMalloc,
//    pageable upload, rd<1> first read, rd<3> second read -- after nothing, after reading 1 GiB of other
//    data (L2 full of clean lines) or after writing it (dirty lines); one configuration per process, run
//    under the same ncu command: what an upload leaves in the L2 depends on what the L2 held before)
// Prints one JSON object (hpcperf-model-l2-cache-1).
// The pageable upload source is written with a non-zero byte (since 2026-11-24): `malloc + memset(0)` was folded by
// GCC into calloc, so the uploads of the 2026-11-10 measurement (l2_state-20261110/, l2_curves-20261110.json) read
// lazily zero-filled pages (the shared zero page), not a buffer the host wrote as a benchmark's input generation
// does. The DRAM shares the cache model reads are to be measured again with this source.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

template <int TAG>
__global__ void rd(const float4* __restrict__ a, size_t n, float* out) {
  float s = 0.f;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float4 v = a[i]; s += v.x + v.y + v.z + v.w;
  }
  if (s == 1234.5f) out[0] = s;          // keeps the loads; never true for the data used here
}
__global__ void rw(float4* __restrict__ y, const float4* __restrict__ x, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float4 a = y[i], b = x[i]; a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; y[i] = a;
  }
}
__global__ void wr(float4* __restrict__ y, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    y[i] = make_float4(1.f, 2.f, 3.f, 4.f);
}
__global__ void nop() {}

static int G;                              // blocks: 8 per SM
static const int B = 256;
static float* d_out;
static cudaEvent_t e0, e1;

template <class F> static double ktime(F f) {
  CK(cudaEventRecord(e0)); f(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
  float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); return ms * 1e-3;
}
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

static int state(size_t mib, const char* prefill) {
  const size_t b = mib << 20, n = b / 16, sb = 1024u << 20;
  CK(cudaFree(0));
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  G = prop.multiProcessorCount * 8;
  CK(cudaMalloc(&d_out, 4));
  char* host = (char*)malloc(b);
  if (!host) { fprintf(stderr, "malloc(%zu) failed\n", b); return 1; }
  memset(host, 1, b);                      // non-zero: written pages, not a calloc (bytes 0x01: tiny floats)
  if (strcmp(prefill, "none")) {
    float4* scr; CK(cudaMalloc(&scr, sb)); CK(cudaMemset(scr, 0, sb)); CK(cudaDeviceSynchronize());
    if (!strcmp(prefill, "read")) rd<9><<<G, B>>>(scr, sb / 16, d_out); else wr<<<G, B>>>(scr, sb / 16);
    CK(cudaDeviceSynchronize());
  }
  float4* a; CK(cudaMalloc(&a, b));
  CK(cudaMemcpy(a, host, b, cudaMemcpyHostToDevice));
  rd<1><<<G, B>>>(a, n, d_out);
  rd<3><<<G, B>>>(a, n, d_out);
  CK(cudaDeviceSynchronize());
  printf("{\"schema\": \"hpcperf-model-l2-cache-1\", \"mode\": \"state\", \"bytes\": %zu, \"prefill\": \"%s\"}\n", b, prefill);
  return 0;
}

int main(int argc, char** argv) {
  if (argc > 3 && !strcmp(argv[1], "state")) return state(strtoull(argv[2], nullptr, 10), argv[3]);
  const bool ncu = argc > 1 && !strcmp(argv[1], "ncu");
  CK(cudaFree(0));
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  G = prop.multiProcessorCount * 8;
  CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaMalloc(&d_out, 4));
  const size_t MiB = 1 << 20, maxb = 1024 * MiB, flushb = 1024 * MiB;
  float4 *a, *x, *scr;
  CK(cudaMalloc(&a, maxb)); CK(cudaMalloc(&x, maxb)); CK(cudaMalloc(&scr, flushb));
  CK(cudaMemset(a, 0, maxb)); CK(cudaMemset(x, 0, maxb)); CK(cudaMemset(scr, 0, flushb));
  char* pin; CK(cudaMallocHost(&pin, maxb)); memset(pin, 0, maxb);
  char* pag = (char*)malloc(maxb);
  if (!pag) { fprintf(stderr, "malloc(%zu) failed\n", maxb); return 1; }
  memset(pag, 1, maxb);                    // non-zero: written pages, not a calloc
  auto flush = [&] { rd<9><<<G, B>>>(scr, flushb / 16, d_out); CK(cudaDeviceSynchronize()); };

  printf("{\n  \"schema\": \"hpcperf-model-l2-cache-1\",\n  \"device\": \"%s\", \"l2_bytes\": %d, \"mode\": \"%s\",\n",
         prop.name, prop.l2CacheSize, ncu ? "ncu" : "timing");
  if (!ncu) {
    const size_t sw[] = {8, 16, 32, 48, 64, 80, 96, 104, 112, 120, 128, 136, 144, 160, 192, 256, 384, 512, 1024};
    printf("  \"sweep\": [");
    bool first = true;
    for (size_t m : sw) {
      size_t b = m * MiB, n = b / 16;
      std::vector<double> tr, tw;
      rd<8><<<G, B>>>(a, n, d_out);
      for (int r = 0; r < 20; r++) tr.push_back(ktime([&] { rd<8><<<G, B>>>(a, n, d_out); }));
      size_t nh = n / 2;                                     // y and x of S / 2 each: footprint S
      rw<<<G, B>>>(a, x, nh);
      for (int r = 0; r < 20; r++) tw.push_back(ktime([&] { rw<<<G, B>>>(a, x, nh); }));
      printf("%s{\"bytes\": %zu, \"read_s\": %.9g, \"read_Bps\": %.6g, \"rw_s\": %.9g, \"rw_Bps\": %.6g}",
             first ? "" : ", ", b, med(tr), b / med(tr), med(tw), (1.5 * b) / med(tw));   // rw moves 3 x S/2
      first = false;
    }
    printf("],\n");
  }
  const size_t up[] = {8, 32, 64, 96, 112, 128, 160, 256};
  const int R = ncu ? 1 : 7;
  printf("  \"upload\": [");
  bool first = true;
  for (size_t m : up) {
    size_t b = m * MiB, n = b / 16;
    std::vector<double> cold, pinned, pageable, warm;
    for (int r = 0; r < R; r++) {
      flush(); cold.push_back(ktime([&] { rd<0><<<G, B>>>(a, n, d_out); }));
      flush(); CK(cudaMemcpy(a, pin, b, cudaMemcpyHostToDevice));
      pinned.push_back(ktime([&] { rd<1><<<G, B>>>(a, n, d_out); }));
      flush(); CK(cudaMemcpy(a, pag, b, cudaMemcpyHostToDevice));
      pageable.push_back(ktime([&] { rd<2><<<G, B>>>(a, n, d_out); }));
      rd<8><<<G, B>>>(a, n, d_out);
      warm.push_back(ktime([&] { rd<3><<<G, B>>>(a, n, d_out); }));
    }
    printf("%s{\"bytes\": %zu, \"cold_s\": %.9g, \"after_pinned_upload_s\": %.9g, \"after_pageable_upload_s\": %.9g, "
           "\"warm_s\": %.9g}", first ? "" : ", ", b, med(cold), med(pinned), med(pageable), med(warm));
    first = false;
  }
  printf("],\n");
  if (ncu) {
    for (int i = 0; i < 20; i++) nop<<<1, 32>>>();
    CK(cudaDeviceSynchronize());
    printf("  \"nop_launches\": 20\n}\n");
  } else {
    printf("  \"copyback\": [");
    first = true;
    for (size_t m : up) {
      size_t b = m * MiB, n = b / 16;
      std::vector<double> hot, cold;
      for (int r = 0; r < 7; r++) {
        wr<<<G, B>>>(a, n); CK(cudaDeviceSynchronize());
        hot.push_back(ktime([&] { CK(cudaMemcpyAsync(pin, a, b, cudaMemcpyDeviceToHost)); }));
        wr<<<G, B>>>(a, n); flush();
        cold.push_back(ktime([&] { CK(cudaMemcpyAsync(pin, a, b, cudaMemcpyDeviceToHost)); }));
      }
      printf("%s{\"bytes\": %zu, \"d2h_after_write_s\": %.9g, \"d2h_after_flush_s\": %.9g}", first ? "" : ", ",
             b, med(hot), med(cold));
      first = false;
    }
    printf("]\n}\n");
  }
  CK(cudaFreeHost(pin)); free(pag);
  CK(cudaFree(a)); CK(cudaFree(x)); CK(cudaFree(scr));
  return 0;
}
