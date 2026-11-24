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

#ifndef SRC_PR_PR_BENCHMARK_H_
#define SRC_PR_PR_BENCHMARK_H_

#include <cstdint>
#include <string>

// HPC-Performance-AI (driver / implementation split, 2026-11-24): the DRIVER's part of upstream's PrBenchmark --
// the input (Initialize: the CSR matrix file), the CPU reference (Verify, CpuPageRankUpdate), the golden capture and
// the clean-up. The GPU part (upstream PrCudaBenchmark / PrHipBenchmark) is the implementation, <backend>/impl/; the
// upstream Benchmark / BenchmarkRunner framework with its timers and CPU/GPU activity logger is gone, and so is the
// data dump Summarize() with DumpConnections / DumpPageRanks (never called: the driver always ran in quiet mode).
class PrBenchmark {
 protected:
  uint32_t max_iteration_;

  uint32_t num_connections_;
  uint32_t num_nodes_;

  // The following three arrays represent a sparse matrix
  uint32_t *row_offsets_;
  uint32_t *column_numbers_;
  float *values_;

  float *page_rank_;

  std::string input_file_name_;
  // HPC-Performance-AI (Level 1 size tiers, 2026-11-24): > 0 generates the CSR matrix in host memory (--gen <nodes>
  // [seed], GenerateInput) instead of reading the -i file
  uint32_t gen_nodes_ = 0;
  uint32_t gen_seed_ = 0;

  void LoadInputFile();
  void GenerateInput();  // HPC-Performance-AI: data/gen_input.py's generate(), in memory

  void CpuPageRankUpdate(float *input, float *output);

 public:
  PrBenchmark() {}
  void Initialize();  // the input in host memory and the poisoned result buffer (before the ROI)
  void Verify();
  void Cleanup();
  void CaptureGoldenOutputs();  // tools/golden

  // Setters
  void SetMaxIteration(uint32_t max_iteration) {
    max_iteration_ = max_iteration;
  }

  void SetInputFileName(const char *input_file_name) {
    input_file_name_ = input_file_name;
  }

  // HPC-Performance-AI (Level 1 size tiers): the CSR matrix generated in memory, nodes nodes from random.Random(seed)
  void SetGenerator(uint32_t nodes, uint32_t seed) {
    gen_nodes_ = nodes;
    gen_seed_ = seed;
  }

  // HPC-Performance-AI: what the driver hands to the implementation (impl/impl.h Input / Output)
  const uint32_t *row_offsets() const { return row_offsets_; }
  const uint32_t *column_numbers() const { return column_numbers_; }
  const float *values() const { return values_; }
  uint32_t num_nodes() const { return num_nodes_; }
  uint32_t num_connections() const { return num_connections_; }
  uint32_t max_iteration() const { return max_iteration_; }
  float *page_rank() { return page_rank_; }
};

#endif  // SRC_PR_PR_BENCHMARK_H_
