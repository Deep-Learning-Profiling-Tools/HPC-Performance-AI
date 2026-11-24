//
// MAT_MAT_SHARED benchmark, extracted standalone from the RAJA Performance
// Suite (src/basic/MAT_MAT_SHARED.*, BSD-3-Clause). Shared-memory-tiled
// matrix multiply. GPU kernel is the upstream Base_CUDA variant; the CPU
// reference is the upstream Base_Seq variant, with upstream default problem
// size, reps, and data initialization.
// Validation: element-wise comparison of C.
//
// mat_mat_shared: the frozen DRIVER. It generates RAJAPerf's input (or the correctness-probe data) in host memory,
// creates the device context and times one call of the implementation (cuda/impl/default.cu, interface
// cuda/impl/impl.h) as the region of interest; then the device-error check, the golden capture, the optional CPU
// reference check and the prints.
//
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include "rp_common.hpp"
#include <cstring>
#include "impl/impl.h"

constexpr Index_type TL_SZ = 16;  // upstream tile size

// upstream MAT_MAT_SHARED.hpp (the CPU reference below; the GPU kernel is in impl/default.cu)
#define MAT_MAT_SHARED_BODY_0_CPU(tile_size)                                   \
  Real_type As[tile_size][tile_size];                                          \
  Real_type Bs[tile_size][tile_size];                                          \
  Real_type Cs[tile_size][tile_size];

#define MAT_MAT_SHARED_BODY_1(tile_size)                                       \
  Cs[ty][tx] = 0;

#define MAT_MAT_SHARED_BODY_2(tile_size)                                       \
  const Index_type Row = by * tile_size + ty;                                  \
  const Index_type Col = bx * tile_size + tx;                                  \
  if (k * tile_size + tx < N && Row < N)                                       \
    As[ty][tx] = A[Row * N + k * tile_size + tx];                              \
  else                                                                         \
    As[ty][tx] = 0.0;                                                          \
  if (k * tile_size + ty < N && Col < N)                                       \
    Bs[ty][tx] = B[(k * tile_size + ty) * N + Col];                            \
  else                                                                         \
    Bs[ty][tx] = 0.0;

#define MAT_MAT_SHARED_BODY_3(tile_size)                                       \
  for (Index_type n = 0; n < tile_size; ++n)                                   \
    Cs[ty][tx] += As[ty][n] * Bs[n][tx];

#define MAT_MAT_SHARED_BODY_4(tile_size)                                       \
  const Index_type Row = by * tile_size + ty;                                  \
  const Index_type Col = bx * tile_size + tx;                                  \
  if (Row < N && Col < N)                                                      \
    C[Col + N * Row] = Cs[ty][tx];

int main(int argc, char** argv)
{
  Index_type N = 1000;      // upstream m_N_default
  Index_type run_reps = 5;  // upstream default reps
  if (argc > 1) N = atol(argv[1]);
  if (argc > 2) run_reps = atol(argv[2]);
  // probe (correctness-probe input, `--probe`; set-up only, the kernel is unchanged): upstream's set-up
  // A = B = 1 makes every C element equal to N -- a constant fill reproduces the output, and so does any
  // tiling / indexing / operand-order error that preserves the sum of N ones. The probe initializes A and
  // B with upstream's own random helpers (DataUtils initDataRandValue for A, values in [0, 1];
  // initDataRandSign for B, +-0.1-ish with random sign), so A != B and B != A^T.
  bool probe = false;          // never a performance input
  if (argc > 3) {
    if (argc > 4 || strcmp(argv[3], "--probe") != 0) {
      fprintf(stderr, "usage: %s [N [reps [--probe]]]\n", argv[0]);
      return 2;
    }
    probe = true;
  }
  const Index_type len = N * N;

  // ------------------------- GPU (upstream Base_CUDA) ----------------------
  resetDataInitCount();
  Real_ptr A; Real_ptr B; Real_ptr C;
  if (probe) {                          // upstream setUp order
    allocAndInitDataRandValue(A, len);
    allocAndInitDataRandSign(B, len);
  } else {
    allocAndInitDataConst(A, len, 1.0);
    allocAndInitDataConst(B, len, 1.0);
  }
  allocAndInitDataConst(C, len, 0.0);

  // the result buffer, separate from the input C (upstream updated C in place): poisoned (all-ones bytes, NaN) before
  // the ROI (tools/golden), so an implementation that does not write it fails the check instead of passing
  Real_ptr C_out;
  allocData(C_out, len);
  memset(C_out, 0xFF, len * sizeof(Real_type));
  Input in = {A, B, C, N, run_reps};
  Output out = {C_out};

  GPU_CHECK(cudaFree(0));  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result is in host memory
  // [HPC-Performance-AI fix] a failed run must not exit 0: an error the implementation left pending fails it here
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaGetLastError());
  impl_release();
  hpcperf_golden_output("C", C_out, len, "f64");   // tools/golden: the checked output

  bool ok = true;
  if (hpcperf_skip_verify()) {
    // default (hpcperf_skip_verify() = !hpcperf_cpu_reference_enabled(), rp_common.hpp): the
    // CPU reference below (upstream Base_Seq) is skipped; correctness = the captured outputs
    // against the frozen golden reference (tools/golden).
    printf("SKIP_VERIFY\n");
  } else {
    // ------------------------ CPU (upstream Base_Seq) ------------------------
    resetDataInitCount();
    Real_ptr A_r; Real_ptr B_r; Real_ptr C_r;
    if (probe) {
      allocAndInitDataRandValue(A_r, len);
      allocAndInitDataRandSign(B_r, len);
    } else {
      allocAndInitDataConst(A_r, len, 1.0);
      allocAndInitDataConst(B_r, len, 1.0);
    }
    allocAndInitDataConst(C_r, len, 0.0);
    {
      Real_ptr A = A_r; Real_ptr B = B_r; Real_ptr C = C_r;
      const Index_type Nx = RP_DIVIDE_CEILING_INT(N, TL_SZ);
      const Index_type Ny = RP_DIVIDE_CEILING_INT(N, TL_SZ);
      for (Index_type irep = 0; irep < run_reps; ++irep) {
        for (Index_type by = 0; by < Ny; ++by) {
          for (Index_type bx = 0; bx < Nx; ++bx) {
            MAT_MAT_SHARED_BODY_0_CPU(TL_SZ)
            for (Index_type ty = 0; ty < TL_SZ; ++ty) {
              for (Index_type tx = 0; tx < TL_SZ; ++tx) {
                MAT_MAT_SHARED_BODY_1(TL_SZ)
              }
            }
            for (Index_type k = 0; k < (TL_SZ + N - 1) / TL_SZ; ++k) {
              for (Index_type ty = 0; ty < TL_SZ; ++ty) {
                for (Index_type tx = 0; tx < TL_SZ; ++tx) {
                  MAT_MAT_SHARED_BODY_2(TL_SZ)
                }
              }
              for (Index_type ty = 0; ty < TL_SZ; ++ty) {
                for (Index_type tx = 0; tx < TL_SZ; ++tx) {
                  MAT_MAT_SHARED_BODY_3(TL_SZ)
                }
              }
            }
            for (Index_type ty = 0; ty < TL_SZ; ++ty) {
              for (Index_type tx = 0; tx < TL_SZ; ++tx) {
                MAT_MAT_SHARED_BODY_4(TL_SZ)
              }
            }
          }
        }
      }
    }
    hpcperf_golden_output("C.cpu", C_r, len, "f64");   // the CPU reference (golden make only)

    // ------------------------------ validate ---------------------------------
    ok = compareArrays("C", C_r, C_out, len, 1.0e-10);
    printf("%s\n", ok ? "PASS" : "FAIL");
  }
  deallocData(C_out);
  return ok ? 0 : 1;
}
