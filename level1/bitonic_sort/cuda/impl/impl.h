// bitonic_sort: the interface between the frozen driver (cuda/main.cu) and the implementation
// (cuda/impl/default.cu); bitonic_sort_cuda = main.cu + impl/default.cu.
//
// The driver generates upstream's random sequence in host memory, creates the device context, and then times exactly
// one call impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); the golden capture,
// the optional CPU reference check and the prints come afterwards. The implementation does the whole task in between:
// device allocation, the upload, every step and stage of the sort and the copy of the sorted sequence into out.a.
#ifndef HPCPERF_BITONIC_SORT_IMPL_H
#define HPCPERF_BITONIC_SORT_IMPL_H

struct Input {
  const int *a;         // 2^n values (upstream: rand() % 1000 after srand(seed))
  int n;                // the exponent: 2^n values (registered input parameter)
};

struct Output {
  int *a;               // the 2^n values in ascending order, host memory
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
