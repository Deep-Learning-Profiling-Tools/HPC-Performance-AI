//
// PRESSURE benchmark, extracted standalone from the RAJA Performance Suite
// (src/apps/PRESSURE.*, BSD-3-Clause). GPU kernels are the upstream Base_CUDA
// variant; the CPU reference is the upstream Base_Seq variant, with upstream
// default problem size, reps, and data initialization.
// Validation: element-wise comparison of GPU vs CPU p_new (and bvc).
//
// pressure: the frozen DRIVER. It generates RAJAPerf's input (or the correctness-probe data) in host memory, creates
// the device context and times one call of the implementation (cuda/impl/default.cu, interface cuda/impl/impl.h) as
// the region of interest; then the device-error check, the golden capture, the optional CPU reference check and the
// prints.
//
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include "rp_common.hpp"
#include <cstring>
#include "impl/impl.h"

// upstream PRESSURE.hpp (the CPU reference below; the GPU kernels are in impl/default.cu)
#define PRESSURE_BODY1 \
  bvc[i] = cls * (compression[i] + 1.0);

#define PRESSURE_BODY2 \
  p_new[i] = bvc[i] * e_old[i] ; \
  if ( fabs(p_new[i]) < p_cut ) p_new[i] = 0.0 ; \
  if ( vnewc[i] >= eosvmax ) p_new[i] = 0.0 ; \
  if ( p_new[i] < pmin ) p_new[i] = pmin ;

struct Data {
  Real_ptr compression, bvc, p_new, e_old, vnewc;
  Real_type cls, p_cut, pmin, eosvmax;
};

// upstream PRESSURE.cpp setUp (init order preserved)
// probe 1 (correctness-probe input probe-randvalue, `--probe`; set-up only, the kernels are unchanged): upstream's
// data gives p_new = bvc * e_old ~ 0.0117 < p_cut and vnewc >= eosvmax everywhere, so every p_new is clamped to
// pmin -- a constant fill reproduces the output. The probe initializes vnewc with upstream's own random-value
// helper (DataUtils initDataRandValue, values in [0, 1], same init count) and scales the cut-offs p_cut and pmin
// by 1e-2, so about a fifth of the elements (vnewc < eosvmax) keep p_new = bvc * e_old.
// probe 2 (probe-cutoffs, `--probe-cutoffs`; set-up only): probe 1 plus e_old from initDataRandValue, so
// p_new = bvc * e_old spreads over [0, 0.1175] and the p_cut test alone decides the elements with
// pmin <= p_new < p_cut (no other input has one). The helper reseeds srand(4793): e_old == vnewc element-wise.
static void setUp(Data& d, Index_type size, int probe)
{
  resetDataInitCount();
  allocAndInitData(d.compression, size);
  allocAndInitData(d.bvc, size);
  allocAndInitDataConst(d.p_new, size, 0.0);
  if (probe == 2) allocAndInitDataRandValue(d.e_old, size);
  else            allocAndInitData(d.e_old, size);
  if (probe) allocAndInitDataRandValue(d.vnewc, size);
  else       allocAndInitData(d.vnewc, size);
  initData(d.cls);
  initData(d.p_cut);
  initData(d.pmin);
  initData(d.eosvmax);
  if (probe) { d.p_cut *= 1.0e-2; d.pmin *= 1.0e-2; }
}

int main(int argc, char** argv)
{
  Index_type size = 1000000;   // upstream default problem size
  Index_type run_reps = 700;   // upstream default reps
  if (argc > 1) size = atol(argv[1]);
  if (argc > 2) run_reps = atol(argv[2]);
  int probe = 0;               // correctness-probe set-up data (see setUp); never a performance input
  if (argc > 3) {
    if (argc == 4 && strcmp(argv[3], "--probe") == 0)              probe = 1;
    else if (argc == 4 && strcmp(argv[3], "--probe-cutoffs") == 0) probe = 2;
    else {
      fprintf(stderr, "usage: %s [size [reps [--probe|--probe-cutoffs]]]\n", argv[0]);
      return 2;
    }
  }
  const Index_type ibegin = 0;
  const Index_type iend = size;

  // ------------------------- GPU (upstream Base_CUDA) ----------------------
  Data g; setUp(g, size, probe);
  // the result buffers, separate from the inputs p_new and bvc (upstream updated them in place): poisoned (all-ones
  // bytes, NaN) before the ROI (tools/golden), so an implementation that does not write them fails the check instead
  // of passing
  Real_ptr p_new_out, bvc_out;
  allocData(p_new_out, size);
  allocData(bvc_out, size);
  memset(p_new_out, 0xFF, size * sizeof(Real_type));
  memset(bvc_out, 0xFF, size * sizeof(Real_type));
  Input in = {g.compression, g.bvc, g.p_new, g.e_old, g.vnewc,
              g.cls, g.p_cut, g.pmin, g.eosvmax, size, run_reps};
  Output out = {p_new_out, bvc_out};

  GPU_CHECK(cudaFree(0));  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result is in host memory
  // [HPC-Performance-AI fix] a failed run must not exit 0: an error the implementation left pending fails it here
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaGetLastError());
  impl_release();
  hpcperf_golden_output("bvc", bvc_out, size, "f64");   // tools/golden: the checked outputs
  hpcperf_golden_output("p_new", p_new_out, size, "f64");

  bool ok = true;
  if (hpcperf_skip_verify()) {
    // default (hpcperf_skip_verify() = !hpcperf_cpu_reference_enabled(), rp_common.hpp): the
    // CPU reference below (upstream Base_Seq) is skipped; correctness = the captured outputs
    // against the frozen golden reference (tools/golden).
    printf("SKIP_VERIFY\n");
  } else {
    // ------------------------ CPU (upstream Base_Seq) ------------------------
    Data c; setUp(c, size, probe);
    {
      Real_ptr compression = c.compression; Real_ptr bvc = c.bvc;
      Real_ptr p_new = c.p_new; Real_ptr e_old = c.e_old; Real_ptr vnewc = c.vnewc;
      const Real_type cls = c.cls; const Real_type p_cut = c.p_cut;
      const Real_type pmin = c.pmin; const Real_type eosvmax = c.eosvmax;
      for (Index_type irep = 0; irep < run_reps; ++irep) {
        for (Index_type i = ibegin; i < iend; ++i ) {
          PRESSURE_BODY1;
        }
        for (Index_type i = ibegin; i < iend; ++i ) {
          PRESSURE_BODY2;
        }
      }
    }
    hpcperf_golden_output("bvc.cpu", c.bvc, size, "f64");   // the CPU reference (golden make only)
    hpcperf_golden_output("p_new.cpu", c.p_new, size, "f64");

    // ------------------------------ validate ---------------------------------
    ok = compareArrays("bvc", c.bvc, bvc_out, size, 1.0e-10)
            & compareArrays("p_new", c.p_new, p_new_out, size, 1.0e-10);
    printf("%s\n", ok ? "PASS" : "FAIL");
  }
  deallocData(p_new_out); deallocData(bvc_out);
  return ok ? 0 : 1;
}
