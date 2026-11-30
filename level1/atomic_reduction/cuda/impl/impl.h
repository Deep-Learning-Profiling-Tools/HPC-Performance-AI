// atomic_reduction: the interface between the frozen driver (cuda/main.cu) and one implementation
// (cuda/impl/<version>.cu). One executable per version, atomic_reduction_<version>_cuda = main.cu +
// impl/<version>.cu; the version is chosen by which implementation is linked (versions: inputs.yaml).
//
// The driver generates the input array in host memory, creates the device context, and then times exactly one call
// impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); the golden capture, the
// optional check against the host checksum and the prints come afterwards. An implementation does the whole task in
// between: device allocation, the upload, every one of the N reductions and the copy of the sum into *out.sum.
#ifndef HPCPERF_ATOMIC_REDUCTION_IMPL_H
#define HPCPERF_ATOMIC_REDUCTION_IMPL_H

struct Input {
  const int *array;     // arrayLength values (0 or 1 for the registered input)
  int arrayLength;      // a multiple of 16 in [16384, INT_MAX - 2^21] (the driver refuses other lengths)
  int N;                // how often the sum is computed (registered input parameter; each repetition starts from a
                        // cleared sum, the result is the last one)
};

struct Output {
  int *sum;             // the sum of all arrayLength values, host memory (one int)
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();
// the version id (v1, v2, v4, v8, v16): the driver captures *out.sum as sum.atomic_reduction.b128 (v1) or
// sum.atomic_reduction_<impl_version>.b128 -- upstream's kernel name and its first block size
extern const char impl_version[];

#endif
