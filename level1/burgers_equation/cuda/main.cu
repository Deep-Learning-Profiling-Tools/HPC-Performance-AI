#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include <cuda.h>
#include "kernels.h"

// HPC-Performance-AI correctness switch. The host-side CPU reference below runs ONLY on an
// explicit offline request (HPCPERF_CPU_REFERENCE=1; tools/golden/hpcperf_golden.py make uses it
// once to validate the frozen golden reference); by default it is skipped and correctness is
// judged by comparing the captured output (hpcperf_golden_output, HPCPERF_GOLDEN_DUMP) with the
// frozen B200 golden reference (tools/golden). No kernel, data initialization, tolerance or
// algorithm is touched.
static bool hpcperf_skip_verify() {
  return !hpcperf_cpu_reference_enabled();
}


// HPC-Performance-AI correctness probe (`--probe` as a 4th argument; set-up only, the kernels are unchanged).
// Upstream's initial condition gives u and v the same hat (2 on 0.5 < x, y < 1, 1 elsewhere); the two
// equations are identical when u == v, so du == dv bit for bit and computing u and copying it to v (or any
// u/v mix-up in the cross terms) reproduces the output. The probe moves v's hat by +0.25 in x
// (2 on 0.75 < x < 1.25, 0.5 < y < 1) after upstream's initialisation, so u != v and each equation's
// cross-advection term carries the other field. Never a performance input.
static void probe_initial_v(double *v, double *v_new, const double *x, const double *y,
                            const int x_points, const int y_points)
{
  for(int i = 0; i < y_points; i++){
    for(int j = 0; j < x_points; j++){
      v[idx(i,j)] = 1.0;
      v_new[idx(i,j)] = 1.0;
      if(x[j] > 0.75 && x[j] < 1.25 && y[i] > 0.5 && y[i] < 1.0){
        v[idx(i,j)] = 2.0;
        v_new[idx(i,j)] = 2.0;
      }
    }
  }
}

int main(int argc, char* argv[])
{
  const bool probe = (argc == 5 && strcmp(argv[4], "--probe") == 0);   // correctness probe (see probe_initial_v)
  if (argc != 4 && !probe) {
    printf("Usage: %s <dim_x> <dim_y> <nt> [--probe]\n", argv[0]);
    printf("dim_x: number of grid points in the x axis\n");
    printf("dim_y: number of grid points in the y axis\n");
    printf("nt: number of time steps\n");
    printf("--probe: correctness-probe initial condition (v's hat moved; never a performance input)\n");
    exit(-1);
  }

  // Define the domain
  const int x_points = atoi(argv[1]);
  const int y_points = atoi(argv[2]);
  const int num_itrs = atoi(argv[3]);
  const double x_len = 2.0;
  const double y_len = 2.0;
  const double del_x = x_len/(x_points-1);
  const double del_y = y_len/(y_points-1);

  // [HPC-Performance-AI fix] the element count and the byte size were int products (16400 x 16200 already needs
  // 2125440000 bytes, 99% of INT_MAX): compute them in 64 bits and refuse grids the int kernels cannot index
  // (idx(i,j), the update kernel's (grid_elems+255)/256 blocks) or whose launch grids would be empty (dim < 3) or
  // taller than 65535 blocks; every registered input passes unchanged
  const long long hpcperf_elems = (long long)x_points * (long long)y_points;
  if (x_points < 3 || y_points < 3 || hpcperf_elems > (long long)INT_MAX - 255 || (y_points - 2 + 15) / 16 > 65535) {
    fprintf(stderr, "error: grid %d x %d refused: need dim_x >= 3, 3 <= dim_y <= 1048562 and dim_x * dim_y <= %d\n",
            x_points, y_points, INT_MAX - 255);
    exit(2);
  }
  const int grid_elems = (int)hpcperf_elems;
  const size_t grid_size = sizeof(double) * (size_t)grid_elems;

  double *x = (double*) malloc (sizeof(double) * x_points);
  double *y = (double*) malloc (sizeof(double) * y_points);
  double *u = (double*) malloc (grid_size);
  double *v = (double*) malloc (grid_size);
  double *u_new = (double*) malloc (grid_size);
  double *v_new = (double*) malloc (grid_size);

  // store device results
  double *du = (double*) malloc (grid_size);
  double *dv = (double*) malloc (grid_size);

  // Define the parameters
  const double nu = 0.01;
  const double sigma = 0.0009;
  const double del_t = sigma * del_x * del_y / nu;      // CFL criteria

  printf("2D Burger's equation\n");
  printf("Grid dimension: x = %d y = %d\n", x_points, y_points);
  printf("Number of time steps: %d\n", num_itrs);

  for(int i = 0; i < x_points; i++) x[i] = i * del_x;
  for(int i = 0; i < y_points; i++) y[i] = i * del_y;

  for(int i = 0; i < y_points; i++){
    for(int j = 0; j < x_points; j++){
      u[idx(i,j)] = 1.0;
      v[idx(i,j)] = 1.0;
      u_new[idx(i,j)] = 1.0;
      v_new[idx(i,j)] = 1.0;

      if(x[j] > 0.5 && x[j] < 1.0 && y[i] > 0.5 && y[i] < 1.0){
        u[idx(i,j)] = 2.0;
        v[idx(i,j)] = 2.0;
        u_new[idx(i,j)] = 2.0;
        v_new[idx(i,j)] = 2.0;
      }
    }
  }

  if (probe) probe_initial_v(v, v_new, x, y, x_points, y_points);

  cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
  HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): from the initial fields in host memory: allocation, uploads, the time steps, u and v copied back
  double *d_u_new;
  cudaMalloc((void**)&d_u_new, grid_size);

  double *d_v_new;
  cudaMalloc((void**)&d_v_new, grid_size);

  double *d_u;
  cudaMalloc((void**)&d_u, grid_size);

  double *d_v;
  cudaMalloc((void**)&d_v, grid_size);

  cudaMemcpy(d_u_new, u_new, grid_size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_v_new, v_new, grid_size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_u, u, grid_size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_v, v, grid_size, cudaMemcpyHostToDevice);

  // ranges of the four kernels
  dim3 grid ((x_points-2+15)/16, (y_points-2+15)/16);
  dim3 block (16, 16);
  dim3 grid2 ((x_points+255)/256);
  dim3 block2 (256);
  dim3 grid3 ((y_points+255)/256);
  dim3 block3 (256);
  dim3 grid4 ((grid_elems+255)/256);
  dim3 block4 (256);

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for(int itr = 0; itr < num_itrs; itr++){

    core<<<grid, block>>>(d_u_new, d_v_new, d_u, d_v, x_points, y_points, nu, del_t, del_x, del_y);

    // Boundary conditions
    bound_h<<<grid2, block2>>>(d_u_new, d_v_new, x_points, y_points);

    bound_v<<<grid3, block3>>>(d_u_new, d_v_new, x_points, y_points);

    // Updating older values to newer ones
    update<<<grid4, block4>>>(d_u, d_v, d_u_new, d_v_new, grid_elems);
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Total kernel execution time %f (s)\n", time * 1e-9f);

  cudaMemcpy(du, d_u, grid_size, cudaMemcpyDeviceToHost);
  cudaMemcpy(dv, d_v, grid_size, cudaMemcpyDeviceToHost);
  HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result (u, v) is in host memory
  // [HPC-Performance-AI fix] a failed run must not exit 0: the device calls inside the ROI are unchecked (as upstream),
  // so an allocation, launch or copy error is still pending here
  { cudaError_t hpcperf_err = cudaDeviceSynchronize();
    if (hpcperf_err == cudaSuccess) hpcperf_err = cudaGetLastError();
    if (hpcperf_err != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(hpcperf_err)); exit(1); } }
  hpcperf_golden_output("du", du, (size_t)grid_elems, "f64");   // tools/golden: the checked outputs
  hpcperf_golden_output("dv", dv, (size_t)grid_elems, "f64");

  if (hpcperf_skip_verify()) {
    // default: the CPU reference (a serial re-run of all time steps on the host) is skipped;
    // correctness = the captured outputs against the frozen golden reference (tools/golden)
    printf("SKIP_VERIFY\n");
  } else {
    printf("Serial computing for verification...\n");

    // Reset velocities
    for(int i = 0; i < y_points; i++){
      for(int j = 0; j < x_points; j++){
        u[idx(i,j)] = 1.0;
        v[idx(i,j)] = 1.0;
        u_new[idx(i,j)] = 1.0;
        v_new[idx(i,j)] = 1.0;

        if(x[j] > 0.5 && x[j] < 1.0 && y[i] > 0.5 && y[i] < 1.0){
          u[idx(i,j)] = 2.0;
          v[idx(i,j)] = 2.0;
          u_new[idx(i,j)] = 2.0;
          v_new[idx(i,j)] = 2.0;
        }
      }
    }

    if (probe) probe_initial_v(v, v_new, x, y, x_points, y_points);

    for(int itr = 0; itr < num_itrs; itr++){

      for(int i = 1; i < y_points-1; i++){
        for(int j = 1; j < x_points-1; j++){
          u_new[idx(i,j)] = u[idx(i,j)] + (nu*del_t/(del_x*del_x)) * (u[idx(i,j+1)] + u[idx(i,j-1)] - 2 * u[idx(i,j)]) + 
            (nu*del_t/(del_y*del_y)) * (u[idx(i+1,j)] + u[idx(i-1,j)] - 2 * u[idx(i,j)]) - 
            (del_t/del_x)*u[idx(i,j)] * (u[idx(i,j)] - u[idx(i,j-1)]) - 
            (del_t/del_y)*v[idx(i,j)] * (u[idx(i,j)] - u[idx(i-1,j)]);

          v_new[idx(i,j)] = v[idx(i,j)] + (nu*del_t/(del_x*del_x)) * (v[idx(i,j+1)] + v[idx(i,j-1)] - 2 * v[idx(i,j)]) + 
            (nu*del_t/(del_y*del_y)) * (v[idx(i+1,j)] + v[idx(i-1,j)] - 2 * v[idx(i,j)]) -
            (del_t/del_x)*u[idx(i,j)] * (v[idx(i,j)] - v[idx(i,j-1)]) - 
            (del_t/del_y)*v[idx(i,j)] * (v[idx(i,j)] - v[idx(i-1,j)]);
        }
      }

      // Boundary conditions
      for(int i = 0; i < x_points; i++){
        u_new[idx(0,i)] = 1.0;
        v_new[idx(0,i)] = 1.0;
        u_new[idx(y_points-1,i)] = 1.0;
        v_new[idx(y_points-1,i)] = 1.0;
      }

      for(int j = 0; j < y_points; j++){
        u_new[idx(j,0)] = 1.0;
        v_new[idx(j,0)] = 1.0;
        u_new[idx(j,x_points-1)] = 1.0;
        v_new[idx(j,x_points-1)] = 1.0;
      }

      // Updating older values to newer ones
      for(int i = 0; i < y_points; i++){
        for(int j = 0; j < x_points; j++){
          u[idx(i,j)] = u_new[idx(i,j)];
          v[idx(i,j)] = v_new[idx(i,j)];
        }
      }
    }

    hpcperf_golden_output("du.cpu", u, (size_t)grid_elems, "f64");   // the CPU reference (golden make only)
    hpcperf_golden_output("dv.cpu", v, (size_t)grid_elems, "f64");

    bool ok = true;
    for(int i = 0; i < y_points; i++){
      for(int j = 0; j < x_points; j++){
        if (fabs(du[idx(i,j)] - u[idx(i,j)]) > 1e-6 || 
            fabs(dv[idx(i,j)] - v[idx(i,j)]) > 1e-6) ok = false;
      }
    }
    printf("%s\n", ok ? "PASS" : "FAIL");
  }

  free(x);
  free(y);
  free(u);
  free(v);
  free(du);
  free(dv);
  free(u_new);
  free(v_new);
  cudaFree(d_u);
  cudaFree(d_v);
  cudaFree(d_u_new);
  cudaFree(d_v_new);

  return 0;
}
