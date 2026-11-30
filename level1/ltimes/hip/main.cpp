//
// LTIMES benchmark, extracted standalone from the RAJA Performance Suite
// (src/apps/LTIMES.*, BSD-3-Clause). Discrete-ordinates moment update:
// phi(z,g,m) += ell(m,d) * psi(z,g,d).
//
// The upstream body is written with RAJA TypedViews (Perm<0,1,2> row-major
// layouts, stride-1 rightmost index); here the identical computation and
// memory layout are expressed with raw indexing so no RAJA dependency
// remains:
//   psi(z,g,d) -> psidat[d + num_d*(g + num_g*z)]
//   ell(m,d)   -> elldat[d + num_d*m]
//   phi(z,g,m) -> phidat[m + num_m*(g + num_g*z)]
// GPU kernel/launch shape are the upstream Base_CUDA variant; CPU reference
// is the upstream Base_Seq loop nest, with upstream default sizes, reps, and
// data initialization. Validation: element-wise comparison of phi.
//
// ltimes: the frozen DRIVER. It generates RAJAPerf's input in host memory, creates the device context and times one
// call of the implementation (hip/impl/default.cpp, interface hip/impl/impl.h) as the region of interest; then the
// device-error check, the golden capture, the optional CPU reference check and the prints.
//
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include "rp_common.hpp"
#include <cstring>
#include "impl/impl.h"

// the CPU reference below; the GPU kernel is in impl/default.cpp
#define LTIMES_BODY \
  phidat[m + num_m*(g + num_g*z)] += \
      elldat[d + num_d*m] * psidat[d + num_d*(g + num_g*z)];

int main(int argc, char** argv)
{
  // upstream defaults (RunParams ltimes_num_* and LTIMES ctor)
  const Index_type num_d = 6;
  const Index_type num_g = 32;
  const Index_type num_m = 25;
  Index_type target_size = 1000000;
  Index_type run_reps = 50;
  if (argc > 1) target_size = atol(argv[1]);
  if (argc > 2) run_reps = atol(argv[2]);
  const Index_type num_z =
      std::max((target_size + (num_d * num_g)/2) / (num_d * num_g), (Index_type)1);
  const Index_type philen = num_m * num_g * num_z;
  const Index_type elllen = num_d * num_m;
  const Index_type psilen = num_d * num_g * num_z;

  // ------------------------- GPU (upstream Base_CUDA) ----------------------
  resetDataInitCount();
  Real_ptr phidat; Real_ptr elldat; Real_ptr psidat;
  allocAndInitDataConst(phidat, philen, Real_type(0.0));  // upstream setUp order
  allocAndInitData(elldat, elllen);
  allocAndInitData(psidat, psilen);

  // the result buffer, separate from the input phi (upstream updated phi in place): poisoned (all-ones bytes, NaN)
  // before the ROI (tools/golden), so an implementation that does not write it fails the check instead of passing
  Real_ptr phi_out;
  allocData(phi_out, philen);
  memset(phi_out, 0xFF, philen * sizeof(Real_type));
  Input in = {phidat, elldat, psidat, num_d, num_g, num_m, num_z, run_reps};
  Output out = {phi_out};

  GPU_CHECK(cudaFree(0));  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result is in host memory
  // [HPC-Performance-AI fix] a failed run must not exit 0: an error the implementation left pending fails it here
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaGetLastError());
  impl_release();
  hpcperf_golden_output("phi", phi_out, philen, "f64");   // tools/golden: the checked output

  bool ok = true;
  if (hpcperf_skip_verify()) {
    // default (hpcperf_skip_verify() = !hpcperf_cpu_reference_enabled(), rp_common.hpp): the
    // CPU reference below (upstream Base_Seq) is skipped; correctness = the captured outputs
    // against the frozen golden reference (tools/golden).
    printf("SKIP_VERIFY\n");
  } else {
    // ------------------------ CPU (upstream Base_Seq) ------------------------
    resetDataInitCount();
    Real_ptr phi_r; Real_ptr ell_r; Real_ptr psi_r;
    allocAndInitDataConst(phi_r, philen, Real_type(0.0));
    allocAndInitData(ell_r, elllen);
    allocAndInitData(psi_r, psilen);
    {
      Real_ptr phidat = phi_r; Real_ptr elldat = ell_r; Real_ptr psidat = psi_r;
      for (Index_type irep = 0; irep < run_reps; ++irep) {
        for (Index_type z = 0; z < num_z; ++z ) {
          for (Index_type g = 0; g < num_g; ++g ) {
            for (Index_type m = 0; m < num_m; ++m ) {
              for (Index_type d = 0; d < num_d; ++d ) {
                LTIMES_BODY;
              }
            }
          }
        }
      }
    }
    hpcperf_golden_output("phi.cpu", phi_r, philen, "f64");   // the CPU reference (golden make only)

    // ------------------------------ validate ---------------------------------
    ok = compareArrays("phi", phi_r, phi_out, philen, 1.0e-10);
    printf("%s\n", ok ? "PASS" : "FAIL");
  }
  deallocData(phi_out);
  return ok ? 0 : 1;
}
