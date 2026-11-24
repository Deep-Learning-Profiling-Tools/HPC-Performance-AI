// Cost of the ROI's set-up and transfer calls as a function of size (time model terms of the Level 1
// rule: allocation, uploads and the result copy-back are inside the ROI):
//   malloc   cudaMalloc / cudaFree of one buffer, host time of each call
//   h2d / d2h synchronous cudaMemcpy, host time of the call, for
//            pageable (malloc'd, written with a non-zero byte) and pinned (cudaMallocHost) host memory, the same
//            buffer copied repeatedly (warm);
//            d2h_pageable_untouched: into host pages never touched before (a result buffer malloc'd just before
//            the copy-back, as most benchmarks do: the first touch happens inside the copy) -- fresh anonymous pages
//            from mmap per repetition, unmapped after it, so they are untouched at every size
//   *_first  the conditions of a Level 1 ROI, where every host buffer is copied once: fresh pages (mmap) per
//            repetition, written once by the host with a non-zero byte (as the benchmark's input generation does),
//            then copied once (the repeated copies above run on a warm buffer and are faster than the benchmarks'
//            copies)
//   malloc_live / free_live  cudaMalloc / cudaFree while other device allocations stay alive (256 MiB + 64
//            small ones), as inside a benchmark: small allocations are then carved out of mapped memory
// Prints one JSON object (hpcperf-model-copy-alloc-2): per case a list of {bytes, median_s, min_s, reps}.
// Schema 1 (until 2026-11-24) took the untouched and *_first buffers from malloc: after free() of an mmap'd
// block glibc raises its mmap threshold (dynamically, up to 32 MiB), so later malloc(b) <= 32 MiB reused heap
// pages touched by earlier repetitions, and d2h_pageable_first's `malloc + memset(0)` was folded by GCC into
// calloc (lazily zero-filled pages: a first touch, not a written buffer). Its untouched / first D2H curves below
// 32 MiB are therefore a mixture of the two cases.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <time.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

struct Pt { size_t bytes; double med, min; int reps; };
static Pt stat(size_t b, std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return {b, v[v.size() / 2], v[0], (int)v.size()};
}
static char* fresh_pages(size_t b) {       // never-touched anonymous pages, whatever glibc's thresholds
  void* p = mmap(nullptr, b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) { perror("mmap"); exit(1); }
  return (char*)p;
}
static int reps_for(size_t b) { return b <= (1u << 20) ? 51 : b <= (64u << 20) ? 15 : 7; }

static void emit(const char* name, const std::vector<Pt>& pts, bool last) {
  printf("  \"%s\": [", name);
  for (size_t i = 0; i < pts.size(); i++)
    printf("%s{\"bytes\": %zu, \"median_s\": %.9g, \"min_s\": %.9g, \"reps\": %d}", i ? ", " : "",
           pts[i].bytes, pts[i].med, pts[i].min, pts[i].reps);
  printf("]%s\n", last ? "" : ",");
}

int main() {
  CK(cudaFree(0));
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  std::vector<size_t> sizes;
  for (size_t b = 4; b <= (1ull << 30); b *= 4) sizes.push_back(b);           // 4 B .. 1 GiB
  const size_t maxb = sizes.back();
  std::vector<Pt> m_alloc, m_free, h2d_pag, h2d_pin, d2h_pag, d2h_pin, d2h_fresh, h2d_first, d2h_first,
      m_alloc_live, m_free_live;

  // allocation: a fresh pair per repetition (the first rounds warm the allocator, dropped)
  for (size_t b : sizes) {
    std::vector<double> ta, tf;
    int n = reps_for(b) + 2;
    for (int r = 0; r < n; r++) {
      void* d; double t0 = now(); CK(cudaMalloc(&d, b)); double t1 = now(); CK(cudaFree(d)); double t2 = now();
      if (r >= 2) { ta.push_back(t1 - t0); tf.push_back(t2 - t1); }
    }
    m_alloc.push_back(stat(b, ta)); m_free.push_back(stat(b, tf));
  }

  {   // allocation with other allocations alive
    void* big; CK(cudaMalloc(&big, 256u << 20));
    std::vector<void*> small(64);
    for (auto& q : small) CK(cudaMalloc(&q, 4096));
    for (size_t b : sizes) {
      std::vector<double> ta, tf;
      int n = reps_for(b) + 2;
      for (int r = 0; r < n; r++) {
        void* d; double t0 = now(); CK(cudaMalloc(&d, b)); double t1 = now(); CK(cudaFree(d)); double t2 = now();
        if (r >= 2) { ta.push_back(t1 - t0); tf.push_back(t2 - t1); }
      }
      m_alloc_live.push_back(stat(b, ta)); m_free_live.push_back(stat(b, tf));
    }
    for (auto q : small) CK(cudaFree(q));
    CK(cudaFree(big));
  }
  char* dev; CK(cudaMalloc(&dev, maxb));
  CK(cudaMemset(dev, 1, maxb));
  char* pag = (char*)malloc(maxb);
  if (!pag) { fprintf(stderr, "malloc(%zu) failed\n", maxb); return 1; }
  memset(pag, 1, maxb);
  char* pin; CK(cudaMallocHost(&pin, maxb)); memset(pin, 1, maxb);
  auto copy = [&](std::vector<Pt>& out, size_t b, void* dst, const void* src, cudaMemcpyKind k) {
    std::vector<double> t;
    int n = reps_for(b) + 2;
    for (int r = 0; r < n; r++) {
      CK(cudaDeviceSynchronize());
      double t0 = now(); CK(cudaMemcpy(dst, src, b, k)); double t1 = now();
      if (r >= 2) t.push_back(t1 - t0);
    }
    out.push_back(stat(b, t));
  };
  for (size_t b : sizes) {
    copy(h2d_pag, b, dev, pag, cudaMemcpyHostToDevice);
    copy(h2d_pin, b, dev, pin, cudaMemcpyHostToDevice);
    copy(d2h_pag, b, pag, dev, cudaMemcpyDeviceToHost);
    copy(d2h_pin, b, pin, dev, cudaMemcpyDeviceToHost);
  }
  // d2h into never-touched pageable memory: fresh pages per repetition
  for (size_t b : sizes) {
    std::vector<double> t;
    int n = std::min(reps_for(b), 9);
    for (int r = 0; r < n; r++) {
      char* fresh = fresh_pages(b);
      CK(cudaDeviceSynchronize());
      double t0 = now(); CK(cudaMemcpy(fresh, dev, b, cudaMemcpyDeviceToHost)); double t1 = now();
      t.push_back(t1 - t0);
      munmap(fresh, b);
    }
    d2h_fresh.push_back(stat(b, t));
  }
  // one copy of a host buffer that was just allocated (fresh pages) and written once with a non-zero byte
  for (size_t b : sizes) {
    std::vector<double> th, td;
    int n = std::min(reps_for(b), 9);
    for (int r = 0; r < n; r++) {
      char* h = fresh_pages(b); memset(h, r + 1, b);
      CK(cudaDeviceSynchronize());
      double t0 = now(); CK(cudaMemcpy(dev, h, b, cudaMemcpyHostToDevice)); double t1 = now();
      th.push_back(t1 - t0);
      munmap(h, b);
      h = fresh_pages(b); memset(h, 0x5a, b);
      CK(cudaDeviceSynchronize());
      t0 = now(); CK(cudaMemcpy(h, dev, b, cudaMemcpyDeviceToHost)); t1 = now();
      td.push_back(t1 - t0);
      munmap(h, b);
    }
    h2d_first.push_back(stat(b, th)); d2h_first.push_back(stat(b, td));
  }
  printf("{\n  \"schema\": \"hpcperf-model-copy-alloc-2\",\n  \"device\": \"%s\",\n", prop.name);
  emit("cudaMalloc", m_alloc, false); emit("cudaFree", m_free, false);
  emit("h2d_pageable", h2d_pag, false); emit("h2d_pinned", h2d_pin, false);
  emit("d2h_pageable", d2h_pag, false); emit("d2h_pinned", d2h_pin, false);
  emit("d2h_pageable_untouched", d2h_fresh, false);
  emit("h2d_pageable_first", h2d_first, false); emit("d2h_pageable_first", d2h_first, false);
  emit("cudaMalloc_live", m_alloc_live, false); emit("cudaFree_live", m_free_live, true);
  printf("}\n");
  CK(cudaFreeHost(pin)); free(pag); CK(cudaFree(dev));
  return 0;
}
