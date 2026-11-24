// binary_search: the interface between the frozen driver (cuda/main.cu) and one implementation
// (cuda/impl/<version>.cu). One executable per version, binary_search_<version>_cuda = main.cu + impl/<version>.cu;
// the version is chosen by which implementation is linked (versions: inputs.yaml).
//
// The driver generates the sorted array and the queries in host memory, creates the device context, and then times
// exactly one call impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); verify(),
// the golden capture and the prints come afterwards. An implementation does the whole task in between: device
// allocation, the uploads, every one of the `repeat` searches and the copy of the results into out.r.
#ifndef HPCPERF_BINARY_SEARCH_IMPL_H
#define HPCPERF_BINARY_SEARCH_IMPL_H

#include <cstddef>

#ifndef Real_t
#define Real_t float
#endif

struct Input {
  const Real_t *a;      // aSize keys, non-decreasing (a[i] = i rounded to Real_t)
  const Real_t *z;      // zSize queries, each in [a[0], a[n]) (verify(): exactly one r with a[r] <= z < a[r+1])
  size_t aSize;         // number of keys
  size_t zSize;         // number of queries (2 * aSize)
  size_t n;             // aSize - 1, the search range of upstream's kernels
  int repeat;           // how often all zSize searches are run (registered input parameter; the result is the last)
};

struct Output {
  size_t *r;            // zSize results, host memory: r[i] = the index with a[r] <= z[i] < a[r+1]
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();
// the version id (bs1 .. bs4): the driver captures out.r as r.<impl_version>
extern const char impl_version[];

#endif
