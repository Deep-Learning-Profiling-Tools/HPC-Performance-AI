// Cost of a Level 1 result copy-back (synchronous pageable cudaMemcpy D2H) as a function of the state of the
// host destination buffer. The profiled Level 1 copy-backs split into two groups: ~3.4 GB/s (needleman_wunsch,
// burgers, black_scholes, bezier_surface: a result buffer the host never wrote) and 12-14 GB/s (daxpy, lud,
// bitonic_sort: the buffer the input was uploaded from; and the second copy into a buffer already copied into,
// bilateral_filter, channel_shuffle). Until 2026-11-24 first_call.cu and copy_alloc.cu measured only the first
// group by accident: their "written" destination was `malloc(b); memset(p, 0, b)`, which GCC -O2 folds into calloc,
// whose large blocks are lazily zero-filled pages that the copy itself has to fault in (both now write a non-zero
// byte, and first_call.cu measures the untouched case on purpose with mode untouched).
// One configuration per fresh process (a Level 1 ROI runs right after its process created the context):
//
//     CUDA_MODULE_LOADING=EAGER d2h_dest <bytes> <mode>      one JSON line (hpcperf-model-d2h-dest-1)
//
// Sequence (as a benchmark's ROI): input buffer src malloc'd + written by the host, cudaMalloc, upload src,
// one kernel writes the device buffer, then two copy-backs of it into dst (both timed, host seconds).
// Modes (what dst is):
//   uploaded       dst = src: the buffer the input was uploaded from
//   uploaded_far   dst = src, but 1 GiB of other host memory is uploaded between
//   written        a separate buffer, malloc'd and written by the host (non-zero value: cannot become calloc)
//   zeroed         a separate buffer, `malloc` + `memset(0)` as many benchmarks write it (may be folded to calloc)
//   calloc         a separate buffer from calloc (lazily zero-filled, untouched)
//   untouched      a separate buffer, malloc'd and never written (first touch inside the copy)
//   read_by_host   a separate buffer, written by the host (non-zero) and read back just before the copy
// Without arguments: 1 MiB, mode written. "check" is 1 when the sampled bytes copied back are right (exit code 0),
// else 0 (exit code 1); readers drop records with check 0.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <time.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
// malloc + memset(0) unconditionally in one function, as the benchmarks write it: the pattern GCC may fold into
// calloc (whether it did is visible in the binary: `nm -D d2h_dest | grep calloc` and the measured time)
__attribute__((noinline)) static char* alloc_zeroed(size_t b) {
  char* p = (char*)malloc(b);
  if (p) memset(p, 0, b);
  return p;
}
__global__ void touch(char* p, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) p[i] += 1;
}

int main(int argc, char** argv) {
  size_t b = argc > 1 ? strtoull(argv[1], nullptr, 10) : (1u << 20);
  std::string mode = argc > 2 ? argv[2] : "written";
  if (mode != "uploaded" && mode != "uploaded_far" && mode != "written" && mode != "zeroed" && mode != "calloc" &&
      mode != "untouched" && mode != "read_by_host") {
    fprintf(stderr, "unknown mode '%s'\n", mode.c_str());
    return 2;
  }
  const size_t far = 1ull << 30;
  if (b == 0) { fprintf(stderr, "usage: d2h_dest <bytes > 0> [mode]\n"); return 2; }
  char* src = (char*)malloc(b);
  if (!src) { fprintf(stderr, "malloc(%zu) failed\n", b); return 1; }
  memset(src, 1, b);                                         // the input, generated before the ROI
  char* dst = nullptr;
  char* other = nullptr;
  if (mode == "uploaded" || mode == "uploaded_far") {
    dst = src;
  } else if (mode == "calloc") {
    dst = (char*)calloc(b, 1);
  } else if (mode == "zeroed") {
    dst = alloc_zeroed(b);
  } else {
    dst = (char*)malloc(b);
    if (dst && (mode == "written" || mode == "read_by_host")) memset(dst, 0x5a, b);
  }
  if (!dst) { fprintf(stderr, "allocation of %zu bytes failed\n", b); return 1; }
  if (mode == "uploaded_far") {
    other = (char*)malloc(far);
    if (!other) { fprintf(stderr, "malloc(%zu) failed\n", far); return 1; }
    memset(other, 3, far);
  }
  CK(cudaFree(0));

  char* a; char* o = nullptr;
  CK(cudaMalloc(&a, b));
  if (other) CK(cudaMalloc(&o, far));
  double t0 = now(); CK(cudaMemcpy(a, src, b, cudaMemcpyHostToDevice)); double t1 = now();
  if (other) CK(cudaMemcpy(o, other, far, cudaMemcpyHostToDevice));
  unsigned g = (unsigned)((b + 255) / 256);
  touch<<<g, 256>>>(a, b); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  long host_sum = 0;
  if (mode == "read_by_host") for (size_t i = 0; i < b; i += 64) host_sum += dst[i];
  double t2 = now(); CK(cudaMemcpy(dst, a, b, cudaMemcpyDeviceToHost)); double t3 = now();
  CK(cudaMemcpy(dst, a, b, cudaMemcpyDeviceToHost)); double t4 = now();
  // src was 1 everywhere, the kernel added 1: every byte copied back is 2
  int ok = dst[0] == 2 && dst[b - 1] == 2 && dst[b / 2] == 2;
  printf("{\"schema\": \"hpcperf-model-d2h-dest-1\", \"bytes\": %zu, \"mode\": \"%s\", "
         "\"h2d\": %.9g, \"d2h\": [%.9g, %.9g], \"check\": %d, \"host_sum\": %ld}\n",
         b, mode.c_str(), t1 - t0, t3 - t2, t4 - t3, ok, host_sum);
  CK(cudaFree(a));
  if (o) CK(cudaFree(o));
  if (dst != src) free(dst);
  free(src); free(other);
  return ok ? 0 : 1;
}
