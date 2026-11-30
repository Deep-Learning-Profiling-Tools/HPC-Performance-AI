// burrows_wheeler_transform: the device helpers of the frozen driver (common/main.cpp, which the host compiler builds
// without the device runtime headers). Part of the driver, not of the implementation (hip/impl/).
#include <cstdio>
#include <cstdlib>
#include <hip/hip_runtime.h>

// tools/timing: creates the device context before the ROI (common/main.cpp calls it right before
// HPCPERF_ROI_BEGIN_SYNC; the one impl_run call, from the generated sequence to the transform in host memory, is the
// ROI)
void hpcperf_device_init() { hipFree(0); }

// [HPC-Performance-AI fix] a failed run must not exit 0: the implementation's device calls are unchecked (as
// upstream's); common/main.cpp calls this after the ROI (before the golden capture): a pending allocation, launch or
// copy error fails the run
void hpcperf_device_check() {
  hipError_t err = hipDeviceSynchronize();
  if (err == hipSuccess) err = hipGetLastError();
  if (err != hipSuccess) { fprintf(stderr, "HIP error: %s\n", hipGetErrorString(err)); exit(1); }
}
