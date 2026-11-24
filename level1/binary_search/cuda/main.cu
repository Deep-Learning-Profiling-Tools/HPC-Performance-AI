// binary_search: the frozen DRIVER (HeCBench bsearch-cuda). It generates upstream's sorted array and queries in host
// memory (with the query-range correction, README "Input n134217728"), creates the device context and times one
// call of the linked implementation (cuda/impl/<version>.cu, interface cuda/impl/impl.h) as the region of interest;
// then the device-error check, the golden capture, upstream's property check verify() and the prints. One
// executable per version (binary_search_<version>_cuda): upstream ran the four search kernels bs1..bs4 one after the
// other in one process, each with its own chrono timer; here each version is its own process and its ROI is the only
// measured time.
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <cuda_runtime.h>
#include "impl/impl.h"

// HPC-Performance-AI correctness switch. verify() is upstream's own check of every search result: the
// property a[r] <= z < a[r+1] (r+1 < aSize), which determines r uniquely for the non-decreasing a[] (also
// where float rounding makes a[] repeat values); a host-side pass over the GPU output (~0.1 s per variant
// at the default input), not a CPU recomputation -- a property check like lud's and graph_coloring's.
// Upstream compiled it (and the copy-back of the results) only with -DDEBUG (Makefile VERIFY=yes), so the
// default build checked nothing. It now runs BY DEFAULT, after the ROI, next to the comparison of the captured
// result of the version (r.bs1 .. r.bs4; hpcperf_golden_output, HPCPERF_GOLDEN_DUMP) with the frozen B200 golden
// reference (tools/golden), and a failure ends the run with exit code 1.
// HPCPERF_SKIP_VERIFY=1 (tools/timing/measure_level1.sh sets it) turns it off for timing; a -DDEBUG build
// runs it regardless, as upstream. No kernel, tolerance or algorithm is touched; the data initialization only by
// the query-range correction in main() (the queries no r brackets, README "Input n134217728").
static bool hpcperf_skip_verify() {
#ifdef DEBUG
  return false;
#else
  const char* e = getenv("HPCPERF_SKIP_VERIFY");
  return e != nullptr && *e != '\0' && *e != '0';
#endif
}

// returns whether every result satisfied the property (upstream: void, `break` at the first failure)
bool verify(Real_t *a, Real_t *z, size_t *r, size_t aSize, size_t zSize, std::string msg)
{
  for (size_t i = 0; i < zSize; ++i)
  {
    // check result
    // [HPC-Performance-AI] r[i] < aSize - 1 instead of upstream's r[i]+1 < aSize: the same for every r except
    // SIZE_MAX -- the poison the driver writes into the result buffer before the ROI -- for which r+1 wraps to
    // 0 and upstream then read a[SIZE_MAX], i.e. before the allocation (ASan: heap-buffer-overflow)
    if (!(r[i] < aSize - 1 && a[r[i]] <= z[i] && z[i] < a[r[i] + 1]))
    {
      std::cout << msg << ": incorrect result:" << std::endl;
      std::cout << "index = " << i << " r[index] = " << r[i] << std::endl;
      // [HPC-Performance-AI] upstream printed a[r[i]], a[r[i]+1] also out of range, and with cout's 6 significant
      // digits, which above 10^6 shows a violated bracket as satisfied (1.34218e+08 <= 1.34218e+08 < 1.34218e+08)
      char vals[192];
      if (r[i] < aSize - 1)
        snprintf(vals, sizeof vals, "%.1f <= %.1f < %.1f", (double)a[r[i]], (double)z[i], (double)a[r[i] + 1]);
      else
        snprintf(vals, sizeof vals, "r[index] is not below aSize - 1 = %zu (z[index] = %.1f)", aSize - 1, (double)z[i]);
      std::cout << vals << std::endl;
      // [HPC-Performance-AI] diagnostic only: such a query has no valid r at all (the query generator in main()
      // excludes it since 2026-10-28; upstream's generator produced 6 of them at 2^27 elements)
      if (!(z[i] < a[aSize - 1])) {
        char why[256];
        snprintf(why, sizeof why, "z[index] = %.1f is not below a[aSize-1] = %.1f: no r with r+1 < aSize satisfies "
                 "a[r] <= z < a[r+1] (README \"Input n134217728\")", (double)z[i], (double)a[aSize - 1]);
        std::cout << why << std::endl;
      }
      return false;
    }
    // clear result
    r[i] = 0xFFFFFFFF;
  }
  return true;
}

// [HPC-Performance-AI fix] a failed run must not exit 0: the device calls of an implementation need not be checked
// (upstream's are not); called after the ROI (before the golden capture), it fails the run on a pending allocation,
// launch or copy error
static void hpcperf_check_device(const char *where) {
  cudaError_t err = cudaDeviceSynchronize();
  if (err == cudaSuccess) err = cudaGetLastError();
  if (err != cudaSuccess) { fprintf(stderr, "CUDA error after %s: %s\n", where, cudaGetErrorString(err)); exit(1); }
}

int main(int argc, char* argv[])
{
  if (argc != 3) {
    std::cout << "Usage ./main <number of elements> <repeat>\n";
    return 1;
  }

  size_t numElem = atol(argv[1]);
  uint repeat = atoi(argv[2]);
  // [HPC-Performance-AI] at least 2 elements: N = numElem-1 is the modulus of the query generator (rand() % 0, a
  // SIGFPE, for 1) and the kernels' n; 0 wrapped N to SIZE_MAX with zSize = 0 queries and a vacuous verify() PASS
  if (numElem < 2) {
    std::cout << "number of elements must be at least 2\n";
    return 1;
  }
  // [HPC-Performance-AI fix] kernel_BS4 returns for i >= zSize before its __syncthreads(): with a partial last block
  // (zSize = 2 * numElem not a multiple of the block size 256) the barrier is undefined behaviour, so such sizes are
  // refused (every registered input is a power of two >= 2^23)
  if (numElem % 128 != 0) {
    fprintf(stderr, "error: number of elements %zu refused: must be a multiple of 128 (2 * n queries in full blocks of 256)\n",
            numElem);
    exit(2);
  }

  srand(2);
  size_t aSize = numElem;
  size_t zSize = 2*aSize;
  Real_t *a = NULL;
  Real_t *z = NULL;
  size_t *r = NULL;
  posix_memalign((void**)&a, 1024, aSize * sizeof(Real_t));
  posix_memalign((void**)&z, 1024, zSize * sizeof(Real_t));
  posix_memalign((void**)&r, 1024, zSize * sizeof(size_t));

  size_t N = aSize-1;

  // strictly ascending
  for (size_t i = 0; i < aSize; i++) a[i] = i;

  // lower = 0, upper = n-1
  for (size_t i = 0; i < zSize; i++) z[i] = rand() % N;

  // [HPC-Performance-AI] query-range correction (README "Input n134217728"). Upstream's intent above -- every query
  // integer at most n-1, i.e. strictly below a[N] = a[aSize-1], so that verify()'s a[r] <= z < a[r+1], r+1 < aSize
  // has exactly one solution -- holds only in exact arithmetic. With Real_t = float, a[i] = i and the query integer
  // are rounded to float above 2^24, and when aSize-2 and aSize-1 round to the same float a query integer can round
  // to a[N] itself, which no r brackets: at 2^27 elements the integers 2^27-4 .. 2^27-2 round to 2^27 = a[N], 6 of
  // the 268435456 queries for this rand() stream. Such a query (and only such a query) is moved to the largest
  // Real_t below a[N] -- the smallest change that gives it its one valid answer (2^27-8 at 2^27 elements, the value
  // these integers round down to; r = N-4). The rand() stream, a[] and every other query are unchanged: at 2^23
  // and 2^25 elements no query reaches a[N] and the input is byte-identical to upstream's; with -DReal_t=double a
  // no-op. A pure insertion after upstream's generator; outside every timed region / ROI.
  for (size_t i = 0; i < zSize; i++)
    if (!(z[i] < a[N])) z[i] = std::nextafter(a[N], (Real_t)0);

  // tools/golden: the result buffer is poisoned (all-ones bytes, SIZE_MAX in every size_t: never a valid index)
  // before the ROI, so an implementation that does not write a result leaves SIZE_MAX there and fails verify()
  // and the golden check instead of passing on stale memory
  memset(r, 0xFF, sizeof(size_t)*zSize);
  static_assert(sizeof(size_t) == 8, "the results are captured as u64");
  Input in = {a, z, aSize, zSize, N, (int)repeat};
  Output out = {r};

  cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the linked implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the results r are in host memory
  hpcperf_check_device(impl_version);  // [HPC-Performance-AI fix] fail the run on a device error
  impl_release();

  char hpcperf_name[32];  // tools/golden: the checked output of this version (r.bs1 .. r.bs4)
  snprintf(hpcperf_name, sizeof(hpcperf_name), "r.%s", impl_version);
  hpcperf_golden_output(hpcperf_name, r, zSize, "u64");

  const bool verify_results = !hpcperf_skip_verify();
  bool verify_ok = true;
  if (verify_results) verify_ok = verify(a, z, r, aSize, zSize, impl_version);

  std::cout << impl_version << ": " << zSize << " queries over " << aSize << " elements, " << repeat << " repetitions" << std::endl;
  if (!verify_results)
    // HPCPERF_SKIP_VERIFY=1 (timing): no host-side check; correctness = the captured result against the frozen
    // golden reference (tools/golden), a separate step
    std::cout << "SKIP_VERIFY" << std::endl;
  else if (verify_ok)
    std::cout << "PASS: verify: a[r] <= z < a[r+1] for all " << zSize << " queries of " << impl_version << std::endl;
  else
    std::cout << "FAIL: verify: incorrect result (see above)" << std::endl;

  free(a);
  free(z);
  free(r);
  // [HPC-Performance-AI] a verify() failure fails the run (upstream: exit 0 either way)
  return (verify_results && !verify_ok) ? 1 : 0;
}
