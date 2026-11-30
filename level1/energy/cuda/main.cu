//
// ENERGY benchmark, extracted standalone from the RAJA Performance Suite
// (src/apps/ENERGY.*, BSD-3-Clause). GPU kernels are the upstream Base_CUDA
// variant; the CPU reference is the upstream Base_Seq variant, with upstream
// default problem size, reps, and data initialization.
// Validation: element-wise comparison of GPU vs CPU e_new and q_new.
//
// energy: the frozen DRIVER. It generates RAJAPerf's input (or the correctness-probe data) in host memory, creates
// the device context and times one call of the implementation (cuda/impl/default.cu, interface cuda/impl/impl.h) as
// the region of interest; then the device-error check, the golden capture, the optional CPU reference check and the
// prints.
//
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include "rp_common.hpp"
#include <cstring>
#include "impl/impl.h"

// upstream ENERGY.hpp (the CPU reference below; the GPU kernels are in impl/default.cu)
#define ENERGY_BODY1 \
  e_new[i] = e_old[i] - 0.5 * delvc[i] * \
             (p_old[i] + q_old[i]) + 0.5 * work[i];

#define ENERGY_BODY2 \
  if ( delvc[i] > 0.0 ) { \
     q_new[i] = 0.0 ; \
  } \
  else { \
     Real_type vhalf = 1.0 / (1.0 + compHalfStep[i]) ; \
     Real_type ssc = ( pbvc[i] * e_new[i] \
        + vhalf * vhalf * bvc[i] * pHalfStep[i] ) / rho0 ; \
     if ( ssc <= 0.1111111e-36 ) { \
        ssc = 0.3333333e-18 ; \
     } else { \
        ssc = sqrt(ssc) ; \
     } \
     q_new[i] = (ssc*ql_old[i] + qq_old[i]) ; \
  }

#define ENERGY_BODY3 \
  e_new[i] = e_new[i] + 0.5 * delvc[i] \
             * ( 3.0*(p_old[i] + q_old[i]) \
                 - 4.0*(pHalfStep[i] + q_new[i])) ;

#define ENERGY_BODY4 \
  e_new[i] += 0.5 * work[i]; \
  if ( fabs(e_new[i]) < e_cut ) { e_new[i] = 0.0  ; } \
  if ( e_new[i]  < emin ) { e_new[i] = emin ; }

#define ENERGY_BODY5 \
  Real_type q_tilde ; \
  if (delvc[i] > 0.0) { \
     q_tilde = 0. ; \
  } \
  else { \
     Real_type ssc = ( pbvc[i] * e_new[i] \
         + vnewc[i] * vnewc[i] * bvc[i] * p_new[i] ) / rho0 ; \
     if ( ssc <= 0.1111111e-36 ) { \
        ssc = 0.3333333e-18 ; \
     } else { \
        ssc = sqrt(ssc) ; \
     } \
     q_tilde = (ssc*ql_old[i] + qq_old[i]) ; \
  } \
  e_new[i] = e_new[i] - ( 7.0*(p_old[i] + q_old[i]) \
                         - 8.0*(pHalfStep[i] + q_new[i]) \
                         + (p_new[i] + q_tilde)) * delvc[i] / 6.0 ; \
  if ( fabs(e_new[i]) < e_cut ) { \
     e_new[i] = 0.0  ; \
  } \
  if ( e_new[i]  < emin ) { \
     e_new[i] = emin ; \
  }

#define ENERGY_BODY6 \
  if ( delvc[i] <= 0.0 ) { \
     Real_type ssc = ( pbvc[i] * e_new[i] \
             + vnewc[i] * vnewc[i] * bvc[i] * p_new[i] ) / rho0 ; \
     if ( ssc <= 0.1111111e-36 ) { \
        ssc = 0.3333333e-18 ; \
     } else { \
        ssc = sqrt(ssc) ; \
     } \
     q_new[i] = (ssc*ql_old[i] + qq_old[i]) ; \
     if (fabs(q_new[i]) < q_cut) q_new[i] = 0.0 ; \
  }

#define ENERGY_ARRAYS(OP) \
  OP(e_new) OP(e_old) OP(delvc) OP(p_new) OP(p_old) OP(q_new) OP(q_old) \
  OP(work) OP(compHalfStep) OP(pHalfStep) OP(bvc) OP(pbvc) OP(ql_old) \
  OP(qq_old) OP(vnewc)

struct Data {
#define DECL(n) Real_ptr n;
  ENERGY_ARRAYS(DECL)
#undef DECL
  Real_type rho0, e_cut, emin, q_cut;
};

// upstream ENERGY.cpp setUp (init order preserved)
// probe 1 (correctness-probe input probe-randsign, `--probe`; set-up only, the kernels are unchanged): upstream's
// data gives delvc > 0 everywhere, so the delvc <= 0 branches of ENERGY_BODY2/5/6 never run, q_new stays 0 and
// every e_new (0.167-0.170) falls below e_cut and is clamped to emin -- a constant fill reproduces the output.
// The probe initializes delvc with upstream's own random-sign helper (DataUtils initDataRandSign, same
// factor, same init count) and scales the cut-offs e_cut and emin by 1e-2, so both branches run and no
// e_new is clamped.
// probe 2 (probe-cutoffs, `--probe-cutoffs`; set-up only): the branches no other input decides -- body 4's e_cut
// / emin clamps, body 6's q_cut and delvc <= 0 guard, the ssc floor of bodies 2, 5, 6. delvc and pbvc from
// initDataRandSign (both helpers reseed srand(4793): pbvc < 0 exactly where delvc < 0, so ssc can be <= 0),
// pHalfStep and qq_old from initDataRandValue (values in [0, 1]); upstream's cut-offs, unscaled.
static void setUp(Data& d, Index_type size, int probe)
{
  resetDataInitCount();
  allocAndInitDataConst(d.e_new, size, 0.0);
  allocAndInitData(d.e_old, size);
  if (probe) allocAndInitDataRandSign(d.delvc, size);
  else       allocAndInitData(d.delvc, size);
  allocAndInitData(d.p_new, size);
  allocAndInitData(d.p_old, size);
  allocAndInitDataConst(d.q_new, size, 0.0);
  allocAndInitData(d.q_old, size);
  allocAndInitData(d.work, size);
  allocAndInitData(d.compHalfStep, size);
  if (probe == 2) allocAndInitDataRandValue(d.pHalfStep, size);
  else            allocAndInitData(d.pHalfStep, size);
  allocAndInitData(d.bvc, size);
  if (probe == 2) allocAndInitDataRandSign(d.pbvc, size);
  else            allocAndInitData(d.pbvc, size);
  allocAndInitData(d.ql_old, size);
  if (probe == 2) allocAndInitDataRandValue(d.qq_old, size);
  else            allocAndInitData(d.qq_old, size);
  allocAndInitData(d.vnewc, size);
  initData(d.rho0);
  initData(d.e_cut);
  initData(d.emin);
  initData(d.q_cut);
  if (probe == 1) { d.e_cut *= 1.0e-2; d.emin *= 1.0e-2; }
}

int main(int argc, char** argv)
{
  Index_type size = 1000000;   // upstream default problem size
  Index_type run_reps = 130;   // upstream default reps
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
  // the result buffers, separate from the inputs e_new and q_new (upstream updated them in place): poisoned (all-ones
  // bytes, NaN) before the ROI (tools/golden), so an implementation that does not write them fails the check instead
  // of passing
  Real_ptr e_new_out, q_new_out;
  allocData(e_new_out, size);
  allocData(q_new_out, size);
  memset(e_new_out, 0xFF, size * sizeof(Real_type));
  memset(q_new_out, 0xFF, size * sizeof(Real_type));
  Input in;
#define IN_SET(n) in.n = g.n;
  ENERGY_ARRAYS(IN_SET)
#undef IN_SET
  in.rho0 = g.rho0; in.e_cut = g.e_cut; in.emin = g.emin; in.q_cut = g.q_cut;
  in.size = size; in.reps = run_reps;
  Output out = {e_new_out, q_new_out};

  GPU_CHECK(cudaFree(0));  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result is in host memory
  // [HPC-Performance-AI fix] a failed run must not exit 0: an error the implementation left pending fails it here
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaGetLastError());
  impl_release();
  hpcperf_golden_output("e_new", e_new_out, size, "f64");   // tools/golden: the checked outputs
  hpcperf_golden_output("q_new", q_new_out, size, "f64");

  bool ok = true;
  if (hpcperf_skip_verify()) {
    // default (hpcperf_skip_verify() = !hpcperf_cpu_reference_enabled(), rp_common.hpp): the
    // CPU reference below (upstream Base_Seq) is skipped; correctness = the captured outputs
    // against the frozen golden reference (tools/golden).
    printf("SKIP_VERIFY\n");
  } else {
    // ------------------------ CPU (upstream Base_Seq) ------------------------
    Data cd; setUp(cd, size, probe);
    {
      Real_ptr e_new = cd.e_new; Real_ptr e_old = cd.e_old; Real_ptr delvc = cd.delvc;
      Real_ptr p_new = cd.p_new; Real_ptr p_old = cd.p_old; Real_ptr q_new = cd.q_new;
      Real_ptr q_old = cd.q_old; Real_ptr work = cd.work;
      Real_ptr compHalfStep = cd.compHalfStep; Real_ptr pHalfStep = cd.pHalfStep;
      Real_ptr bvc = cd.bvc; Real_ptr pbvc = cd.pbvc; Real_ptr ql_old = cd.ql_old;
      Real_ptr qq_old = cd.qq_old; Real_ptr vnewc = cd.vnewc;
      const Real_type rho0 = cd.rho0; const Real_type e_cut = cd.e_cut;
      const Real_type emin = cd.emin; const Real_type q_cut = cd.q_cut;
      for (Index_type irep = 0; irep < run_reps; ++irep) {
        for (Index_type i = ibegin; i < iend; ++i ) { ENERGY_BODY1; }
        for (Index_type i = ibegin; i < iend; ++i ) { ENERGY_BODY2; }
        for (Index_type i = ibegin; i < iend; ++i ) { ENERGY_BODY3; }
        for (Index_type i = ibegin; i < iend; ++i ) { ENERGY_BODY4; }
        for (Index_type i = ibegin; i < iend; ++i ) { ENERGY_BODY5; }
        for (Index_type i = ibegin; i < iend; ++i ) { ENERGY_BODY6; }
      }
    }
    hpcperf_golden_output("e_new.cpu", cd.e_new, size, "f64");   // the CPU reference (golden make only)
    hpcperf_golden_output("q_new.cpu", cd.q_new, size, "f64");

    // ------------------------------ validate ---------------------------------
    ok = compareArrays("e_new", cd.e_new, e_new_out, size, 1.0e-10)
            & compareArrays("q_new", cd.q_new, q_new_out, size, 1.0e-10);
    printf("%s\n", ok ? "PASS" : "FAIL");
  }
  deallocData(e_new_out); deallocData(q_new_out);
  return ok ? 0 : 1;
}
