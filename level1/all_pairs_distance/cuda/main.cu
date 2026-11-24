/* This code is provided as supplementary material for the book
   chapter "Exploiting graphics processing units for computational
   biology and bioinformatics," by Payne, Sinnott-Armstrong, and
   Moore, to appear in "The Handbook of Research on Computational and
   Systems Biology: Interdisciplinary applications," by IGI Global.
 */

// all_pairs_distance: the frozen DRIVER. It generates upstream's input in host memory, creates the device context
// and times one call of the linked implementation (cuda/impl/<version>.cu, interface cuda/impl/impl.h) as the region
// of interest; then the device-error check, the golden capture, the optional CPU reference check and the prints.
// One executable per version (all_pairs_distance_<version>_cuda): upstream ran the three kernels k1, k2, k3 one
// after the other in one process, each with its own chrono timer; here each version is its own process and its ROI
// is the only measured time.

#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include "impl/impl.h"

// HPC-Performance-AI correctness switch. The host-side CPU reference below runs ONLY on an
// explicit offline request (HPCPERF_CPU_REFERENCE=1; tools/golden/hpcperf_golden.py make uses it
// once to validate the frozen golden reference); by default it is skipped and correctness is
// judged by comparing the captured output (hpcperf_golden_output, HPCPERF_GOLDEN_DUMP) with the
// frozen B200 golden reference (tools/golden). No kernel, data initialization, tolerance or
// algorithm is touched.
static bool hpcperf_skip_verify() {
  return !hpcperf_cpu_reference_enabled();
}


/* CPU implementation */
void CPU(int * data, int * distance) {
  /* compare all pairs of instances, accessing the attributes in
     row-major order */
#pragma omp parallel for collapse(2)
  for (int i = 0; i < INSTANCES; i++) {
    for (int j = 0; j < INSTANCES; j++) {
      for (int k = 0; k < ATTRIBUTES; k++) {
        distance[i + INSTANCES * j] +=
          (data[i * ATTRIBUTES + k] != data[j * ATTRIBUTES + k]);
      }
    }
  }
}

// [HPC-Performance-AI fix] a failed run must not exit 0: the device calls of an implementation need not be checked
// (upstream's are not), so an allocation, launch or copy error may still be pending after the ROI; checked there
static void hpcperf_check_device(const char *where) {
  cudaError_t hpcperf_err = cudaDeviceSynchronize();
  if (hpcperf_err == cudaSuccess) hpcperf_err = cudaGetLastError();
  if (hpcperf_err != cudaSuccess) {
    fprintf(stderr, "CUDA error after %s: %s\n", where, cudaGetErrorString(hpcperf_err));
    exit(1);
  }
}

int main(int argc, char **argv) {

  if (argc != 2) {
    printf("Usage: %s <iterations>\n", argv[0]);
    return 1;
  }

  const int iterations = atoi(argv[1]);

  /* host data */
  int *data;
  char *data_char;
  int *cpu_distance;
  int *gpu_distance;

  /* verification result */
  int status = 0;

  /* seed RNG */
  srand(2);

  /* allocate host memory */
  data = (int *)malloc(INSTANCES * ATTRIBUTES * sizeof(int));
  data_char = (char *)malloc(INSTANCES * ATTRIBUTES * sizeof(char));
  cpu_distance = (int *)malloc(INSTANCES * INSTANCES * sizeof(int));
  gpu_distance = (int *)malloc(INSTANCES * INSTANCES * sizeof(int));

  /* randomly initialize host data */
#pragma omp parallel for collapse(2)
  for (int i = 0; i < ATTRIBUTES; i++) {
    for (int j = 0; j < INSTANCES; j++) {
      data[i + ATTRIBUTES * j] = data_char[i + ATTRIBUTES * j] = random() % 3;
    }
  }

  // tools/golden: the output buffer is poisoned (all-ones bytes, -1 in every int) before the ROI, so an
  // implementation that does not write it fails the check instead of passing on stale memory
  memset(gpu_distance, 0xFF, INSTANCES * INSTANCES * sizeof(int));
  Input in = {data_char, iterations};
  Output out = {gpu_distance};

  cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the linked implementation
  impl_run(in, out);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the distance matrix is in host memory
  hpcperf_check_device(impl_version);  // [HPC-Performance-AI fix] a failed run must not exit 0
  impl_release();

  char hpcperf_name[64];  // tools/golden: the checked output of this version (distance.k1 / .k2 / .k3)
  snprintf(hpcperf_name, sizeof(hpcperf_name), "distance.%s", impl_version);
  hpcperf_golden_output(hpcperf_name, gpu_distance, INSTANCES * INSTANCES, "i32");

  printf("%s: %d x %d distance matrix, %d iterations\n", impl_version, INSTANCES, INSTANCES, iterations);
  if (hpcperf_skip_verify()) {
    printf("SKIP_VERIFY\n");
  } else {
    /* CPU reference (HPCPERF_CPU_REFERENCE=1 only: golden make) */
    bzero(cpu_distance,INSTANCES*INSTANCES*sizeof(int));
    CPU(data, cpu_distance);
    status = memcmp(cpu_distance, gpu_distance, INSTANCES * INSTANCES * sizeof(int));
    printf("%s\n", status ? "FAIL" : "PASS");
  }

  free(cpu_distance);
  free(gpu_distance);
  free(data);
  free(data_char);

  return status ? 1 : 0;  /* exit code is the verify result (always 0 without the CPU reference) */
}
