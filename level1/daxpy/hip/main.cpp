//
// DAXPY benchmark, extracted standalone from the RAJA Performance Suite
// (src/basic/DAXPY.*, BSD-3-Clause). The GPU kernel is the upstream
// Base_CUDA variant and the CPU reference is the upstream Base_Seq variant,
// run with the upstream default problem size, rep count, and data
// initialization. Validation: element-wise comparison of GPU vs CPU result.
//
// daxpy: the frozen DRIVER. It generates RAJAPerf's input in host memory, creates the device context and times one
// call of the implementation (hip/impl/default.cpp, interface hip/impl/impl.h) as the region of interest; then the
// device-error check, the golden capture, the optional CPU reference check and the prints.
//
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include "rp_common.hpp"
#include <cstring>
#include "impl/impl.h"

// upstream DAXPY.hpp (the CPU reference below; the GPU kernel is in impl/default.cpp)
#define DAXPY_BODY  \
  y[i] += a * x[i] ;

int main(int argc, char** argv)
{
  Index_type size = 1000000;    // upstream default problem size
  Index_type run_reps = 500;    // upstream default reps
  if (argc > 1) size = atol(argv[1]);
  if (argc > 2) run_reps = atol(argv[2]);
  const Index_type ibegin = 0;
  const Index_type iend = size;

  // ------------------------- GPU (upstream Base_CUDA) ----------------------
  resetDataInitCount();
  Real_ptr y; Real_ptr x; Real_type a;
  allocAndInitDataConst(y, size, 0.0);   // upstream setUp order
  allocAndInitData(x, size);
  initData(a);

  // the result buffer, separate from the input y (upstream updated y in place): poisoned (all-ones bytes, NaN) before
  // the ROI (tools/golden), so an implementation that does not write it fails the check instead of passing
  Real_ptr y_out;
  allocData(y_out, size);
  memset(y_out, 0xFF, size * sizeof(Real_type));
  Input in = {y, x, a, size, run_reps};
  Output out = {y_out};

  GPU_CHECK(cudaFree(0));  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result is in host memory
  // [HPC-Performance-AI fix] a failed run must not exit 0: an error the implementation left pending fails it here
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaGetLastError());
  impl_release();
  hpcperf_golden_output("y", y_out, size, "f64");   // tools/golden: the checked output

  bool ok = true;
  if (hpcperf_skip_verify()) {
    // default (hpcperf_skip_verify() = !hpcperf_cpu_reference_enabled(), rp_common.hpp): the
    // CPU reference below (upstream Base_Seq) is skipped; correctness = the captured outputs
    // against the frozen golden reference (tools/golden).
    printf("SKIP_VERIFY\n");
  } else {
  // ------------------------ CPU (upstream Base_Seq) ------------------------
  resetDataInitCount();
  Real_ptr y_ref; Real_ptr x_ref; Real_type a_ref;
  allocAndInitDataConst(y_ref, size, 0.0);
  allocAndInitData(x_ref, size);
  initData(a_ref);
  {
    Real_ptr y = y_ref; Real_ptr x = x_ref; Real_type a = a_ref;
    for (Index_type irep = 0; irep < run_reps; ++irep) {
      for (Index_type i = ibegin; i < iend; ++i ) {
        DAXPY_BODY;
      }
    }
  }
  hpcperf_golden_output("y.cpu", y_ref, size, "f64");   // the CPU reference (golden make only)

  // ------------------------------ validate ---------------------------------
  ok = compareArrays("y", y_ref, y_out, size, 1.0e-10);
  printf("%s\n", ok ? "PASS" : "FAIL");

  deallocData(y_ref); deallocData(x_ref);
  }

  deallocData(y); deallocData(x); deallocData(y_out);
  return ok ? 0 : 1;
}
