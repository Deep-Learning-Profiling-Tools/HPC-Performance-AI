//
// POLYBENCH_FDTD_2D benchmark, extracted standalone from the RAJA Performance
// Suite (src/polybench/POLYBENCH_FDTD_2D.*, BSD-3-Clause). GPU kernels are the
// upstream Base_CUDA variant; the CPU reference is the upstream Base_Seq
// variant, with upstream default problem size, reps, and data initialization.
// Validation: element-wise comparison of hz (and ex, ey).
//
// fdtd_2d: the frozen DRIVER. It generates RAJAPerf's input in host memory, creates the device context and times one
// call of the implementation (hip/impl/default.cpp, interface hip/impl/impl.h) as the region of interest; then the
// device-error check, the golden capture, the optional CPU reference check and the prints.
//
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include "rp_common.hpp"
#include <cstring>
#include "impl/impl.h"

// upstream POLYBENCH_FDTD_2D.hpp (the CPU reference below; the GPU kernels are in impl/default.cpp)
#define POLYBENCH_FDTD_2D_BODY1 \
  ey[j + 0*ny] = fict[t];

#define POLYBENCH_FDTD_2D_BODY2 \
  ey[j + i*ny] = ey[j + i*ny] - 0.5*(hz[j + i*ny] - hz[j + (i-1)*ny]);

#define POLYBENCH_FDTD_2D_BODY3 \
  ex[j + i*ny] = ex[j + i*ny] - 0.5*(hz[j + i*ny] - hz[j-1 + i*ny]);

#define POLYBENCH_FDTD_2D_BODY4 \
  hz[j + i*ny] = hz[j + i*ny] - 0.7*(ex[j+1 + i*ny] - ex[j + i*ny] + \
                                     ey[j + (i+1)*ny] - ey[j + i*ny]);

int main(int argc, char** argv)
{
  const Index_type m_tsteps = 40;         // upstream m_tsteps
  Index_type nx = 1000;                   // upstream nx_default
  Index_type ny = 1000;                   // upstream ny_default
  Index_type run_reps = 8 * m_tsteps;     // upstream default reps (320)
  if (argc > 1) { nx = atol(argv[1]); ny = nx; }
  if (argc > 2) run_reps = atol(argv[2]);
  const Index_type len = nx * ny;

  // ------------------------- GPU (upstream Base_CUDA) ----------------------
  resetDataInitCount();
  Real_ptr hz; Real_ptr ex; Real_ptr ey; Real_ptr fict;
  allocAndInitDataConst(hz, len, 0.0);   // upstream setUp order
  allocAndInitData(ex, len);
  allocAndInitData(ey, len);
  allocAndInitData(fict, m_tsteps);

  // the result buffers, separate from the inputs (upstream updated hz, ex, ey in place): poisoned (all-ones bytes,
  // NaN) before the ROI (tools/golden), so an implementation that does not write them fails the check instead of
  // passing
  Real_ptr hz_out, ex_out, ey_out;
  allocData(hz_out, len); allocData(ex_out, len); allocData(ey_out, len);
  memset(hz_out, 0xFF, len * sizeof(Real_type));
  memset(ex_out, 0xFF, len * sizeof(Real_type));
  memset(ey_out, 0xFF, len * sizeof(Real_type));
  Input in = {hz, ex, ey, fict, nx, ny, m_tsteps, run_reps};
  Output out = {hz_out, ex_out, ey_out};

  GPU_CHECK(cudaFree(0));  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result is in host memory
  // [HPC-Performance-AI fix] a failed run must not exit 0: an error the implementation left pending fails it here
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaGetLastError());
  impl_release();
  hpcperf_golden_output("hz", hz_out, len, "f64");   // tools/golden: the checked outputs
  hpcperf_golden_output("ex", ex_out, len, "f64");
  hpcperf_golden_output("ey", ey_out, len, "f64");

  bool ok = true;
  if (hpcperf_skip_verify()) {
    // default (hpcperf_skip_verify() = !hpcperf_cpu_reference_enabled(), rp_common.hpp): the
    // CPU reference below (upstream Base_Seq) is skipped; correctness = the captured outputs
    // against the frozen golden reference (tools/golden).
    printf("SKIP_VERIFY\n");
  } else {
    // ------------------------ CPU (upstream Base_Seq) ------------------------
    resetDataInitCount();
    Real_ptr hz_r; Real_ptr ex_r; Real_ptr ey_r; Real_ptr fict_r;
    allocAndInitDataConst(hz_r, len, 0.0);
    allocAndInitData(ex_r, len);
    allocAndInitData(ey_r, len);
    allocAndInitData(fict_r, m_tsteps);
    {
      Real_ptr hz = hz_r; Real_ptr ex = ex_r; Real_ptr ey = ey_r; Real_ptr fict = fict_r;
      Index_type t = 0;
      for (Index_type irep = 0; irep < run_reps; ++irep) {
        for (Index_type j = 0; j < ny; j++) { POLYBENCH_FDTD_2D_BODY1; }
        for (Index_type i = 1; i < nx; i++) {
          for (Index_type j = 0; j < ny; j++) { POLYBENCH_FDTD_2D_BODY2; }
        }
        for (Index_type i = 0; i < nx; i++) {
          for (Index_type j = 1; j < ny; j++) { POLYBENCH_FDTD_2D_BODY3; }
        }
        for (Index_type i = 0; i < nx - 1; i++) {
          for (Index_type j = 0; j < ny - 1; j++) { POLYBENCH_FDTD_2D_BODY4; }
        }
        t = (t+1) % m_tsteps;
      }
    }
    hpcperf_golden_output("hz.cpu", hz_r, len, "f64");   // the CPU reference (golden make only)
    hpcperf_golden_output("ex.cpu", ex_r, len, "f64");
    hpcperf_golden_output("ey.cpu", ey_r, len, "f64");

    // ------------------------------ validate ---------------------------------
    ok = compareArrays("hz", hz_r, hz_out, len, 1.0e-10)
            & compareArrays("ex", ex_r, ex_out, len, 1.0e-10)
            & compareArrays("ey", ey_r, ey_out, len, 1.0e-10);
    printf("%s\n", ok ? "PASS" : "FAIL");
  }
  deallocData(hz_out); deallocData(ex_out); deallocData(ey_out);
  return ok ? 0 : 1;
}
