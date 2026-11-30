// burrows_wheeler_transform: the interface between the frozen driver (common/main.cpp with its device helpers
// cuda/device.cu) and the implementation (cuda/impl/default.cu, the only one; executable
// burrows_wheeler_transform_cuda). Plain C++: the driver is built by the host compiler.
//
// The task of one run (HeCBench bwt): the Burrows-Wheeler transform of a string of n characters -- the n cyclic
// rotations of the string sorted lexicographically (characters compared as char), then the last character of each
// sorted rotation, in sorted order (common/main.cpp bwt_cpu). The driver generates the string in host memory, creates
// the device context, and then times exactly one call impl_run(in, out) as the region of interest
// (tools/timing/roi/README.md, Level 1 rule); the device-error check, the golden capture, the optional host
// transform and the prints come afterwards. An implementation does the whole task in between: device allocation, the
// upload, the sort and the copy of the transform into out.bwt.
#ifndef HPCPERF_BWT_IMPL_H
#define HPCPERF_BWT_IMPL_H

struct Input {
  const char *sequence;  // n characters of "ATCG", host memory. The generated C string ends with the ETX terminator
                         // ('\0'), which is not part of the transformed string (upstream's std::string conversion
                         // stopped at it)
  int n;                 // number of characters (registered input parameter string_length)
};

struct Output {
  char *bwt;             // n characters, host memory: bwt[i] = sequence[(n + r_i - 1) % n] for the i-th rotation r_i
                         // in sorted order
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
