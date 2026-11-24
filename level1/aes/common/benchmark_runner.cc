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
 * Author: Yifan Sun (yifansun@coe.neu.edu)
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
 *   its contributors may be used to Endorse or promote products derived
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

#include "hpcperf_roi.h"
#include "benchmark_runner.h"

void BenchmarkRunner::Run() {
  time_measurement_->Start();
  benchmark_->Initialize();
  time_measurement_->End({"Initialize"});

  // tools/timing (Level 1 ROI rule): no in-process warm-up -- upstream's warm_up_time_ Run() calls are removed (the
  // measurement's whole-process warm-up run replaces them). The ROI opened inside Initialize(), right after the input
  // was loaded / generated (common/*_benchmark.cc): output buffers, the backend's device set-up, the timed Run()s.
  time_measurement_->Start();
  time_measurement_->End({"WarmUp"});

  time_measurement_->Start();
  for (uint32_t i = 0; i < repeat_time_; i++) {
    benchmark_->Run();
  }
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the result of the last repetition is in host memory (Run() copies it back)
  time_measurement_->End({"Run"});

  // [HPC-Performance-AI fix] after the ROI, before the golden capture: a device error left pending by the timed
  // repetitions (upstream checks none) exits 1 instead of capturing a wrong result and exiting 0
  benchmark_->CheckDeviceErrors();

  // tools/golden: the outputs of the last timed repetition, captured after the ROI and
  // before Verify/Cleanup (a no-op unless HPCPERF_GOLDEN_DUMP is set)
  benchmark_->CaptureGoldenOutputs();

  if (verification_mode_) {
    time_measurement_->Start();
    benchmark_->Verify();
    time_measurement_->End({"Verify"});
  }

  if (!quiet_mode_) {
    time_measurement_->Start();
    benchmark_->Summarize();
    time_measurement_->End({"Summarize"});
  }

  time_measurement_->Start();
  benchmark_->Cleanup();
  time_measurement_->End({"Cleanup"});

  if (timing_mode_) {
    Summarize(&std::cerr);
  }
}

void BenchmarkRunner::Summarize(std::ostream *ostream) {
  time_measurement_->Summarize(ostream);
}
