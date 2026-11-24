// pagerank: the interface between the frozen driver (cuda/main.cc + common/pr_benchmark.cc) and the implementation
// (cuda/impl/default.cu); pagerank_cuda = the driver + impl/default.cu.
//
// The driver reads the CSR matrix file into host memory, creates the device context, and then times exactly one call
// impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); the golden capture, the
// optional CPU reference check (upstream Verify) and the clean-up come afterwards. The implementation does the whole
// task in between: max_iteration power-iteration steps x <- M x from x = 1 / num_nodes (no damping, no
// normalisation; the CPU reference CpuPageRankUpdate in common/pr_benchmark.cc defines them), M the CSR matrix with
// row i holding the links into node i -- device allocation, the uploads, the iterations and the copy of the last
// vector into out.page_rank.
#ifndef HPCPERF_PAGERANK_IMPL_H
#define HPCPERF_PAGERANK_IMPL_H

#include <cstdint>

struct Input {
  const uint32_t *row_offsets;     // num_nodes + 1 offsets into column_numbers / values, host memory
  const uint32_t *column_numbers;  // num_connections source nodes, host memory
  const float *values;             // num_connections link weights, host memory
  uint32_t num_nodes;              // a non-zero multiple of 64 (the driver's size guard)
  uint32_t num_connections;
  uint32_t max_iteration;          // -m (upstream default 500)
};

struct Output {
  float *page_rank;                // num_nodes values, host memory: x after max_iteration steps
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif  // HPCPERF_PAGERANK_IMPL_H
