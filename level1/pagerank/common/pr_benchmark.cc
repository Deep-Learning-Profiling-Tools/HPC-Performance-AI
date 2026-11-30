/*
 * Hetero-mark
 *
 * Copyright (c) 2015 Northeastern University
 * All rights reserved.
 *
 * Developed by:
 *   Northeastern University Computer Architecture Research (NUCAR) Group
 *   Northeastern University
 *   http://www.ece.neu.edu/groups/nucar/
 *
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal with the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 *   Redistributions of source code must retain the above copyright notice,
 *   this list of conditions and the following disclaimers.
 *
 *   Redistributions in binary form must reproduce the above copyright
 *   notice, this list of conditions and the following disclaimers in the
 *   documentation and/or other materials provided with the distribution.
 *
 *   Neither the names of NUCAR, Northeastern University, nor the names of
 *   its contributors may be used to endorse or promote products derived
 *   from this Software without specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS WITH THE SOFTWARE.
 */

#include "pr_benchmark.h"
#include "hpcperf_golden.h"
#include "hpcperf_pyrandom.h"  // HPC-Performance-AI (Level 1 size tiers): --gen
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>  // std::cerr (upstream got it through benchmark.h -> cpu_gpu_activity_logger.h)

void PrBenchmark::Initialize() {
  if (gen_nodes_ > 0) {
    GenerateInput();  // HPC-Performance-AI (Level 1 size tiers): --gen, in memory instead of the -i file
  } else {
    LoadInputFile();
  }

  // [HPC-Performance-AI fix] size guard, before the ROI: the backends launch num_nodes_ / 64 blocks of 64 threads
  // (truncating) and the kernel has no bound, one node per thread: a node count that is not a non-zero multiple of
  // 64 would leave the last nodes' ranks uncomputed without any error -- refuse it
  if (num_nodes_ == 0 || num_nodes_ % 64 != 0) {
    fprintf(stderr, "error: the graph has %u nodes; it must be a non-zero multiple of 64 (the kernel's thread "
                    "block)\n", num_nodes_);
    exit(2);
  }

  // HPC-Performance-AI (driver / implementation split): the result buffer, allocated before the ROI (upstream: right
  // after it opened) and poisoned (all-ones bytes, NaN; tools/golden) so that an implementation that does not write
  // it fails the golden check instead of passing on stale memory
  page_rank_ = new float[num_nodes_];
  memset(page_rank_, 0xFF, num_nodes_ * sizeof(float));
}

void PrBenchmark::LoadInputFile() {
  std::ifstream matrix_file;
  matrix_file.open(input_file_name_);

  // Check if the file is opened
  if (!matrix_file.good()) {
    std::cerr << "Cannot open input file\n";
    exit(-1);
  }

  // Load size information
  matrix_file >> num_connections_ >> num_nodes_;

  // Load row offsets
  row_offsets_ = new uint32_t[num_nodes_ + 1];
  for (uint32_t i = 0; i < num_nodes_ + 1; i++) {
    matrix_file >> row_offsets_[i];
  }

  // Load column numbers
  column_numbers_ = new uint32_t[num_connections_];
  for (uint32_t i = 0; i < num_connections_; i++) {
    matrix_file >> column_numbers_[i];
  }

  // Load values
  values_ = new float[num_connections_];
  for (uint32_t i = 0; i < num_connections_; i++) {
    matrix_file >> values_[i];
  }
}

// HPC-Performance-AI (Level 1 size tiers, 2026-11-24): the CSR matrix generated in host memory (before the device
// context and the ROI) by data/gen_input.py's generate(n, seed), the configure-time generator of the N.data files,
// ported with CPython's random.Random (common/hpcperf_pyrandom.h): per node j in order an out-degree
// randint(8, 24) and that many distinct targets randrange(n) (a duplicate draw is drawn again, as the Python set
// does); M[i][j] = 1 / outdegree(j) for every link j -> i, row i holding its sources j in ascending order, and each
// value the float the matrix file's "%.9g" text of the double 1 / outdegree(j) parses to. The arrays are those
// LoadInputFile reads from the file gen_input.py writes for the same n and seed (16384.data = --gen 16384 20260831,
// 4096.data = --gen 4096 20264927, 1024.data = --gen 1024 20261855), without the text round trip.
void PrBenchmark::GenerateInput() {
  const uint32_t n = gen_nodes_;
  const uint32_t kMinOut = 8, kMaxOut = 24;  // gen_input.py: avg_out = 16, randint(avg_out // 2, 2 * avg_out - avg_out // 2)
  float value_of[kMaxOut + 1];
  for (uint32_t d = kMinOut; d <= kMaxOut; d++) {
    char text[64];
    snprintf(text, sizeof(text), "%.9g", 1.0 / d);  // gen_input.py: f"{v:.9g}"
    value_of[d] = strtof(text, nullptr);           // LoadInputFile: matrix_file >> values_[i]
  }
  HpcperfPyRandom rng(gen_seed_);
  std::vector<uint8_t> out_degree(n);
  std::vector<uint32_t> targets;  // the sorted targets of every node, node after node
  std::vector<uint32_t> in_degree(n, 0);
  uint64_t links = 0;
  for (uint32_t j = 0; j < n; j++) {
    const uint32_t deg = kMinOut + rng.randbelow(kMaxOut - kMinOut + 1);  // rng.randint(8, 24)
    const size_t first = targets.size();
    while (targets.size() - first < deg) {  // while len(targets) < deg: targets.add(rng.randrange(n))
      const uint32_t t = rng.randbelow(n);
      if (std::find(targets.begin() + first, targets.end(), t) == targets.end()) targets.push_back(t);
    }
    std::sort(targets.begin() + first, targets.end());
    out_degree[j] = static_cast<uint8_t>(deg);
    for (size_t k = first; k < targets.size(); k++) in_degree[targets[k]]++;
    links += deg;
  }
  if (links > UINT32_MAX) {
    fprintf(stderr, "error: the generated graph has %llu links, more than the uint32 link count holds\n",
            static_cast<unsigned long long>(links));
    exit(2);
  }
  num_nodes_ = n;
  num_connections_ = static_cast<uint32_t>(links);
  row_offsets_ = new uint32_t[num_nodes_ + 1];
  column_numbers_ = new uint32_t[num_connections_];
  values_ = new float[num_connections_];
  row_offsets_[0] = 0;
  for (uint32_t i = 0; i < n; i++) row_offsets_[i + 1] = row_offsets_[i] + in_degree[i];
  std::vector<uint32_t> cursor(row_offsets_, row_offsets_ + n);
  size_t k = 0;
  for (uint32_t j = 0; j < n; j++) {  // sources in ascending order: row i lists its j ascending
    const float v = value_of[out_degree[j]];
    for (uint32_t e = 0; e < out_degree[j]; e++, k++) {
      const uint32_t pos = cursor[targets[k]]++;
      column_numbers_[pos] = j;
      values_[pos] = v;
    }
  }
}

// tools/golden: the PageRank vector Verify() compares with the CPU implementation
// (the result of the implementation, captured by the driver after the ROI; a no-op unless HPCPERF_GOLDEN_DUMP is set)
void PrBenchmark::CaptureGoldenOutputs() {
  hpcperf_golden_output("page_rank", page_rank_, num_nodes_, "f32");
}

void PrBenchmark::Verify() {
  uint32_t i;
  float *cpu_page_rank = new float[num_nodes_];
  float *cpu_page_rank_old = new float[num_nodes_];

  // Initialize CPU data
  for (i = 0; i < num_nodes_; i++) {
    cpu_page_rank[i] = 1.0 / num_nodes_;
    cpu_page_rank_old[i] = 0.0;
  }

  // Calculate On CPU
  for (i = 0; i < max_iteration_; i++) {
    if (i % 2 == 0) {
      CpuPageRankUpdate(cpu_page_rank, cpu_page_rank_old);
    } else {
      CpuPageRankUpdate(cpu_page_rank_old, cpu_page_rank);
    }
  }
  if (i % 2 != 0) {
    memcpy(cpu_page_rank, cpu_page_rank_old, num_nodes_ * sizeof(float));
  }
  hpcperf_golden_output("page_rank.cpu", cpu_page_rank, num_nodes_, "f32");  // the CPU reference (golden make only)

  // Compare with GPU result
  bool has_error = false;
  for (i = 0; i < num_nodes_; i++) {
    if (std::isnan(page_rank_[i]) ||
        fabs(page_rank_[i] - cpu_page_rank[i]) > cpu_page_rank[i] / 1000) {
      printf("Error with node %i, expected to be %e, but was %e\n", i,
             cpu_page_rank[i], page_rank_[i]);
      has_error = true;
      exit(-1);
    }
  }
  if (!has_error) {
    printf("Passed.\n");
  }

  // Cleanup
  delete[] cpu_page_rank;
  delete[] cpu_page_rank_old;
}

void PrBenchmark::CpuPageRankUpdate(float *input, float *output) {
  for (uint32_t i = 0; i < num_nodes_; i++) {
    float new_value = 0;
    for (uint32_t j = row_offsets_[i]; j < row_offsets_[i + 1]; j++) {
      new_value += values_[j] * input[column_numbers_[j]];
    }
    output[i] = new_value;
  }
}

void PrBenchmark::Cleanup() {
  delete row_offsets_;
  delete column_numbers_;
  delete values_;
  delete page_rank_;
}
