/*
 * =====================================================================================
 *
 *       Filename:  lud.cu
 *
 *    Description:  The main wrapper for the suite
 *
 *        Version:  1.0
 *        Created:  10/22/2009 08:40:34 PM
 *       Revision:  none
 *       Compiler:  gcc
 *
 *         Author:  Liang Wang (lw2aw), lw2aw@virginia.edu
 *        Company:  CS@UVa
 *
 * =====================================================================================
 */
// lud: the frozen DRIVER (Rodinia cuda/lud). It creates the matrix in host memory (create_matrix for -s, or the -i
// file), creates the device context and times one call of the implementation (cuda/impl/default.cu, interface
// cuda/impl/impl.h) as the region of interest; then the device-error check, the capture of the factors and, offline
// only, upstream's lud_verify.

#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <cuda.h>
#include <stdio.h>
#include <unistd.h>
#include <getopt.h>
#include <stdlib.h>
#include <assert.h>
#include <string.h>

#include "common.h"
#include "impl/impl.h"

static int do_verify = 0;

/* HPC-Performance-AI correctness switches. -v requests upstream's verification; by default it is
   deferred: the factor matrix is captured after the timed region (hpcperf_golden_output "lu", a
   no-op unless HPCPERF_GOLDEN_DUMP is set) and level1/lud/lud_residual_check.py applies upstream's
   criterion (every |A - L*U| element <= 1e-4) to it after the run. Upstream's own host check
   (lud_verify: a single-thread float32 O(n^3) recomposition, ~15 min at -s 8192) runs only on an
   explicit offline request, HPCPERF_CPU_REFERENCE=1 (hpcperf_cpu_reference_enabled, tools/golden).
   HPCPERF_SKIP_VERIFY=1 (tools/timing) still forces it off. Kernels and matrix unchanged; upstream's stopwatch
   (Time consumed) is removed: the measured time is the tools/timing ROI. */
static int hpcperf_skip_verify(void) {
  const char* e = getenv("HPCPERF_SKIP_VERIFY");
  return e != NULL && *e != '\0' && *e != '0';
}

static struct option long_options[] = {
  /* name, has_arg, flag, val */
  {"input", 1, NULL, 'i'},
  {"size", 1, NULL, 's'},
  {"verify", 0, NULL, 'v'},
  {0,0,0,0}
};

int
main ( int argc, char *argv[] )
{

  int matrix_dim = 32; /* default matrix_dim */
  int opt, option_index=0;
  func_ret_t ret;
  const char *input_file = NULL;
  float *m, *lu, *mm;

  while ((opt = getopt_long(argc, argv, "::vs:i:", 
                            long_options, &option_index)) != -1 ) {
    switch(opt){
    case 'i':
      input_file = optarg;
      break;
    case 'v':
      do_verify = 1;
      break;
    case 's':
      matrix_dim = atoi(optarg);
      printf("Generate input matrix internally, size =%d\n", matrix_dim);
      // fprintf(stderr, "Currently not supported, use -i instead\n");
      // fprintf(stderr, "Usage: %s [-v] [-s matrix_size|-i input_file]\n", argv[0]);
      // exit(EXIT_FAILURE);
      break;
    case '?':
      fprintf(stderr, "invalid option\n");
      break;
    case ':':
      fprintf(stderr, "missing argument\n");
      break;
    default:
      fprintf(stderr, "Usage: %s [-v] [-s matrix_size|-i input_file]\n",
	      argv[0]);
      exit(EXIT_FAILURE);
    }
  }
  
  if ( (optind < argc) || (optind == 1)) {
    fprintf(stderr, "Usage: %s [-v] [-s matrix_size|-i input_file]\n", argv[0]);
    exit(EXIT_FAILURE);
  }

  /* measurement mode: drop the host-side L*U verification, keep everything else */
  if (hpcperf_skip_verify()) { do_verify = 0; printf("SKIP_VERIFY\n"); }
  /* -v: upstream's host recomposition only offline (HPCPERF_CPU_REFERENCE=1); by default the check is
     deferred to the post-run residual check of the captured factors (see the switch comment above) */
  if (do_verify && !hpcperf_cpu_reference_enabled()) {
    do_verify = 0;
    printf("VERIFY_DEFERRED: the L*U residual of the captured factors is checked after the run "
           "(level1/lud/lud_residual_check.py); HPCPERF_CPU_REFERENCE=1 runs upstream's host check\n");
  }

  if (input_file) {
    printf("Reading matrix from file %s\n", input_file);
    ret = create_matrix_from_file(&m, input_file, &matrix_dim);
    if (ret != RET_SUCCESS) {
      m = NULL;
      fprintf(stderr, "error create matrix from file %s\n", input_file);
      exit(EXIT_FAILURE);
    }
  } 
  else if (matrix_dim) {
    printf("Creating matrix internally size=%d\n", matrix_dim);
    ret = create_matrix(&m, matrix_dim);
    if (ret != RET_SUCCESS) {
      m = NULL;
      fprintf(stderr, "error create matrix internally size=%d\n", matrix_dim);
      exit(EXIT_FAILURE);
    }
  }


  else {
    printf("No input file specified!\n");
    exit(EXIT_FAILURE);
  }

  if (do_verify){
    printf("Before LUD\n");
    // print_matrix(m, matrix_dim);
    matrix_duplicate(m, &mm, matrix_dim);
  }


  // the result buffer, separate from the input matrix (upstream factored m in place): poisoned (all-ones bytes, NaN)
  // before the ROI (tools/golden), so an implementation that does not write it fails the check instead of passing
  lu = (float *) malloc(sizeof(float)*matrix_dim*matrix_dim);
  if (lu == NULL) {
    fprintf(stderr, "error: cannot allocate the result matrix, size=%d\n", matrix_dim);
    exit(EXIT_FAILURE);
  }
  memset(lu, 0xFF, sizeof(float)*matrix_dim*matrix_dim);
  Input in = {m, matrix_dim};
  Output out = {lu};

  cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result (the packed L/U factors) is in host memory
  // [HPC-Performance-AI fix] a failed run must not exit 0: the device calls of the implementation need not be checked
  // (upstream's are not), so an allocation, launch or copy error may still be pending here
  { cudaError_t hpcperf_err = cudaDeviceSynchronize();
    if (hpcperf_err == cudaSuccess) hpcperf_err = cudaGetLastError();
    if (hpcperf_err != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(hpcperf_err)); exit(1); } }
  impl_release();

  /* tools/golden capture of the result: the packed factor matrix (unit-lower L strictly below the
     diagonal, U on and above it), after the timed region and the final device-to-host copy; a no-op
     unless HPCPERF_GOLDEN_DUMP is set. Checked by lud_residual_check.py (A - L*U), not by a golden. */
  hpcperf_golden_output("lu", lu, (size_t)matrix_dim * (size_t)matrix_dim, "f32");

  if (do_verify){
    printf("After LUD\n");
    // print_matrix(m, matrix_dim);
    printf(">>>Verify<<<<\n");
    lud_verify(mm, lu, matrix_dim); 
    free(mm);
  }

  free(m);
  free(lu);

  return EXIT_SUCCESS;
}				/* ----------  end of function main  ---------- */
