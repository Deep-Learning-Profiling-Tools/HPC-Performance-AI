//
// POLYBENCH_JACOBI_2D benchmark, extracted standalone from the RAJA
// Performance Suite (src/polybench/POLYBENCH_JACOBI_2D.*, BSD-3-Clause).
// GPU kernels are the upstream Base_CUDA variant; the CPU reference is the
// upstream Base_Seq variant, with upstream default problem size, reps, and
// data initialization. Validation: element-wise comparison of A and B.
//
// jacobi_2d: the frozen DRIVER. It generates RAJAPerf's input in host memory, creates the device context and times
// one call of the implementation (cuda/impl/default.cu, interface cuda/impl/impl.h) as the region of interest; then
// the device-error check, the golden capture, the optional CPU reference check and the prints.
//
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include "rp_common.hpp"
#include <cstring>
#include "impl/impl.h"

// upstream POLYBENCH_JACOBI_2D.hpp (the CPU reference below; the GPU kernels are in impl/default.cu)
#define POLYBENCH_JACOBI_2D_BODY1 \
  B[j + i*N] = 0.2 * (A[j + i*N] + A[j-1 + i*N] + A[j+1 + i*N] + A[j + (i+1)*N] + A[j + (i-1)*N]);

#define POLYBENCH_JACOBI_2D_BODY2 \
  A[j + i*N] = 0.2 * (B[j + i*N] + B[j-1 + i*N] + B[j+1 + i*N] + B[j + (i+1)*N] + B[j + (i-1)*N]);

int main(int argc, char** argv)
{
  Index_type N = 1002;          // upstream N_default
  Index_type run_reps = 2000;   // upstream default reps
  if (argc > 1) N = atol(argv[1]);
  if (argc > 2) run_reps = atol(argv[2]);
  const Index_type len = N * N;

  // ------------------------- GPU (upstream Base_CUDA) ----------------------
  resetDataInitCount();
  Real_ptr A; Real_ptr B;
  allocAndInitData(A, len);     // upstream setUp order
  allocAndInitData(B, len);

  // the result buffers, separate from the inputs (upstream updated A and B in place): poisoned (all-ones bytes, NaN)
  // before the ROI (tools/golden), so an implementation that does not write them fails the check instead of passing
  Real_ptr A_out, B_out;
  allocData(A_out, len); allocData(B_out, len);
  memset(A_out, 0xFF, len * sizeof(Real_type));
  memset(B_out, 0xFF, len * sizeof(Real_type));
  Input in = {A, B, N, run_reps};
  Output out = {A_out, B_out};

  GPU_CHECK(cudaFree(0));  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result is in host memory
  // [HPC-Performance-AI fix] a failed run must not exit 0: an error the implementation left pending fails it here
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaGetLastError());
  impl_release();
  hpcperf_golden_output("A", A_out, len, "f64");   // tools/golden: the checked outputs
  hpcperf_golden_output("B", B_out, len, "f64");

  bool ok = true;
  if (hpcperf_skip_verify()) {
    // default (hpcperf_skip_verify() = !hpcperf_cpu_reference_enabled(), rp_common.hpp): the
    // CPU reference below (upstream Base_Seq) is skipped; correctness = the captured outputs
    // against the frozen golden reference (tools/golden).
    printf("SKIP_VERIFY\n");
  } else {
    // ------------------------ CPU (upstream Base_Seq) ------------------------
    resetDataInitCount();
    Real_ptr A_ref; Real_ptr B_ref;
    allocAndInitData(A_ref, len);
    allocAndInitData(B_ref, len);
    {
      Real_ptr A = A_ref; Real_ptr B = B_ref;
      for (Index_type irep = 0; irep < run_reps; ++irep) {
        for (Index_type i = 1; i < N-1; ++i ) {
          for (Index_type j = 1; j < N-1; ++j ) {
            POLYBENCH_JACOBI_2D_BODY1;
          }
        }
        for (Index_type i = 1; i < N-1; ++i ) {
          for (Index_type j = 1; j < N-1; ++j ) {
            POLYBENCH_JACOBI_2D_BODY2;
          }
        }
      }
    }
    hpcperf_golden_output("A.cpu", A_ref, len, "f64");   // the CPU reference (golden make only)
    hpcperf_golden_output("B.cpu", B_ref, len, "f64");

    // ------------------------------ validate ---------------------------------
    ok = compareArrays("A", A_ref, A_out, len, 1.0e-10)
            & compareArrays("B", B_ref, B_out, len, 1.0e-10);
    printf("%s\n", ok ? "PASS" : "FAIL");
  }
  deallocData(A_out); deallocData(B_out);
  return ok ? 0 : 1;
}
