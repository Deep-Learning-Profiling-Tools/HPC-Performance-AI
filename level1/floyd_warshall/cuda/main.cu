//
// POLYBENCH_FLOYD_WARSHALL benchmark, extracted standalone from the RAJA
// Performance Suite (src/polybench/POLYBENCH_FLOYD_WARSHALL.*, BSD-3-Clause).
// GPU kernel is the upstream Base_CUDA variant; the CPU reference is the
// upstream Base_Seq variant, with upstream default problem size, reps, and
// data initialization. Validation: element-wise comparison of pout.
//
// floyd_warshall: the frozen DRIVER. It generates the edge weights in host memory, creates the device context and
// times one call of the implementation (cuda/impl/default.cu, interface cuda/impl/impl.h) as the region of interest;
// then the device-error check, the golden capture, the optional CPU reference check and the prints.
//
// Task redefined 2026-11-29 (the user's decision, class E): upstream relaxed the same pin N times into pout (pout was
// the single relaxation of step N-1; the first N-1 launches were dead work) -- now the N steps are the Floyd-Warshall
// recurrence, each reading the previous step's matrix, and the result is the all-pairs shortest-path matrix. The
// weights are RAJAPerf's initDataRandValue (uniform in [0, 1], non-negative) instead of initDataRandSign, whose
// negative values form negative cycles: the recurrence would then diverge towards -inf. The CPU reference below is
// the same recurrence (upstream's Base_Seq loop, the matrices used in turn).
//
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include "rp_common.hpp"
#include <cstring>
#include "impl/impl.h"

// upstream POLYBENCH_FLOYD_WARSHALL.hpp: one step k from pin (D_{k-1}) into pout (D_k) (the CPU reference below; the
// GPU kernel is in impl/default.cu)
#define POLYBENCH_FLOYD_WARSHALL_BODY \
  pout[j + i*N] = pin[j + i*N] < pin[k + i*N] + pin[j + k*N] ? \
                  pin[j + i*N] : pin[k + i*N] + pin[j + k*N];

int main(int argc, char** argv)
{
  Index_type N = 1000;       // upstream N_default
  Index_type run_reps = 8;   // upstream default reps
  if (argc > 1) N = atol(argv[1]);
  if (argc > 2) run_reps = atol(argv[2]);
  if (N < 1 || run_reps < 1) { printf("size and reps must be >= 1\n"); return 1; }
  const Index_type len = N * N;

  // ------------------------- GPU (upstream Base_CUDA) ----------------------
  resetDataInitCount();
  Real_ptr pin;
  allocAndInitDataRandValue(pin, len);   // non-negative edge weights (task redefinition 2026-11-29)

  // the result buffer: poisoned (all-ones bytes, NaN) before the ROI (tools/golden), so an implementation that does
  // not write it fails the check instead of passing
  Real_ptr pout_out;
  allocData(pout_out, len);
  memset(pout_out, 0xFF, len * sizeof(Real_type));
  Input in = {pin, N, run_reps};
  Output out = {pout_out};

  GPU_CHECK(cudaFree(0));  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result is in host memory
  // [HPC-Performance-AI fix] a failed run must not exit 0: an error the implementation left pending fails it here
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaGetLastError());
  impl_release();
  hpcperf_golden_output("pout", pout_out, len, "f64");   // tools/golden: the checked output

  bool ok = true;
  if (hpcperf_skip_verify()) {
    // default (hpcperf_skip_verify() = !hpcperf_cpu_reference_enabled(), rp_common.hpp): the
    // CPU reference below (upstream Base_Seq) is skipped; correctness = the captured outputs
    // against the frozen golden reference (tools/golden).
    printf("SKIP_VERIFY\n");
  } else {
    // ------------- CPU (upstream Base_Seq loop, Floyd-Warshall recurrence) --------------
    resetDataInitCount();
    Real_ptr pin_ref; Real_ptr buf_a; Real_ptr buf_b;
    allocAndInitDataRandValue(pin_ref, len);
    allocData(buf_a, len);
    allocData(buf_b, len);
    Real_ptr pout_ref = buf_a;
    for (Index_type irep = 0; irep < run_reps; ++irep) {
      memcpy(buf_a, pin_ref, len * sizeof(Real_type));
      Real_ptr src = buf_a, dst = buf_b;
      for (Index_type k = 0; k < N; ++k) {
        Real_ptr pin = src; Real_ptr pout = dst;   // step k: D_{k-1} -> D_k
        for (Index_type i = 0; i < N; ++i) {
          for (Index_type j = 0; j < N; ++j) {
            POLYBENCH_FLOYD_WARSHALL_BODY;
          }
        }
        src = dst; dst = pin;
      }
      pout_ref = src;
    }
    hpcperf_golden_output("pout.cpu", pout_ref, len, "f64");   // the CPU reference (golden make only)

    // ------------------------------ validate ---------------------------------
    ok = compareArrays("pout", pout_ref, pout_out, len, 1.0e-10);
    printf("%s\n", ok ? "PASS" : "FAIL");
  }
  deallocData(pout_out);
  return ok ? 0 : 1;
}
