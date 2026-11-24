// burgers_equation, the implementation (HeCBench burger-hip): the whole task between the driver's ROI markers
// (hip/main.cu) -- device allocation, the uploads of u_new, v_new, u and v, the num_itrs time steps (four kernel
// launches each: core, bound_h, bound_v, update) and the copy of u and v back to the host. The kernels (formerly
// common/kernels.h, removed), their launch configurations (16 x 16 threads for core, 256 for the others; upstream's
// only ones) and the order of the device calls are upstream's; upstream's chrono timer, the two hipDeviceSynchronize
// that only served it and its "Total kernel execution time" print are gone (the driver's ROI is the measured time).
#include "impl.h"
#include <stddef.h>
#include <hip/hip_runtime.h>

#define idx(i,j)   (i)*x_points+(j)

__global__ 
void core (
    double *__restrict__ u_new,
    double *__restrict__ v_new,
    const double *__restrict__ u,
    const double *__restrict__ v,
    const int x_points,
    const int y_points,
    const double nu,
    const double del_t,
    const double del_x,
    const double del_y)
{
  int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
  int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
  if (j < x_points - 1 && i < y_points - 1) {
    u_new[idx(i,j)] = u[idx(i,j)] + 
      (nu*del_t/(del_x*del_x)) * (u[idx(i,j+1)] + u[idx(i,j-1)] - 2 * u[idx(i,j)]) + 
      (nu*del_t/(del_y*del_y)) * (u[idx(i+1,j)] + u[idx(i-1,j)] - 2 * u[idx(i,j)]) - 
      (del_t/del_x)*u[idx(i,j)] * (u[idx(i,j)] - u[idx(i,j-1)]) - 
      (del_t/del_y)*v[idx(i,j)] * (u[idx(i,j)] - u[idx(i-1,j)]);

    v_new[idx(i,j)] = v[idx(i,j)] +
      (nu*del_t/(del_x*del_x)) * (v[idx(i,j+1)] + v[idx(i,j-1)] - 2 * v[idx(i,j)]) + 
      (nu*del_t/(del_y*del_y)) * (v[idx(i+1,j)] + v[idx(i-1,j)] - 2 * v[idx(i,j)]) -
      (del_t/del_x)*u[idx(i,j)] * (v[idx(i,j)] - v[idx(i,j-1)]) - 
      (del_t/del_y)*v[idx(i,j)] * (v[idx(i,j)] - v[idx(i-1,j)]);
  }
}

__global__ 
void bound_h (
    double *__restrict__ u_new,
    double *__restrict__ v_new,
    const int x_points,
    const int y_points)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < x_points) {
    u_new[idx(0,i)] = 1.0;
    v_new[idx(0,i)] = 1.0;
    u_new[idx(y_points-1,i)] = 1.0;
    v_new[idx(y_points-1,i)] = 1.0;
  }
}

__global__ 
void bound_v (
    double *__restrict__ u_new,
    double *__restrict__ v_new,
    const int x_points,
    const int y_points)
{
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < y_points) {
    u_new[idx(j,0)] = 1.0;
    v_new[idx(j,0)] = 1.0;
    u_new[idx(j,x_points-1)] = 1.0;
    v_new[idx(j,x_points-1)] = 1.0;
  }
}

__global__ 
void update (
    double *__restrict__ u,
    double *__restrict__ v,
    const double *__restrict__ u_new,
    const double *__restrict__ v_new,
    const int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    u[i] = u_new[i];
    v[i] = v_new[i];
  }
}

static double *d_u_new, *d_v_new, *d_u, *d_v;

void impl_run(const Input &in, Output &out)
{
  const int x_points = in.x_points;
  const int y_points = in.y_points;
  const int grid_elems = x_points * y_points;   // the driver refuses grids with more than INT_MAX - 255 points
  const size_t grid_size = sizeof(double) * (size_t)grid_elems;
  const double nu = in.nu;
  const double del_t = in.del_t;
  const double del_x = in.del_x;
  const double del_y = in.del_y;

  hipMalloc((void**)&d_u_new, grid_size);

  hipMalloc((void**)&d_v_new, grid_size);

  hipMalloc((void**)&d_u, grid_size);

  hipMalloc((void**)&d_v, grid_size);

  hipMemcpy(d_u_new, in.u_new, grid_size, hipMemcpyHostToDevice);
  hipMemcpy(d_v_new, in.v_new, grid_size, hipMemcpyHostToDevice);
  hipMemcpy(d_u, in.u, grid_size, hipMemcpyHostToDevice);
  hipMemcpy(d_v, in.v, grid_size, hipMemcpyHostToDevice);

  // ranges of the four kernels
  dim3 grid ((x_points-2+15)/16, (y_points-2+15)/16);
  dim3 block (16, 16);
  dim3 grid2 ((x_points+255)/256);
  dim3 block2 (256);
  dim3 grid3 ((y_points+255)/256);
  dim3 block3 (256);
  dim3 grid4 ((grid_elems+255)/256);
  dim3 block4 (256);

  for(int itr = 0; itr < in.num_itrs; itr++){

    hipLaunchKernelGGL(core, dim3(grid), dim3(block), 0, 0, d_u_new, d_v_new, d_u, d_v, x_points, y_points, nu, del_t, del_x, del_y);

    // Boundary conditions
    hipLaunchKernelGGL(bound_h, dim3(grid2), dim3(block2), 0, 0, d_u_new, d_v_new, x_points, y_points);

    hipLaunchKernelGGL(bound_v, dim3(grid3), dim3(block3), 0, 0, d_u_new, d_v_new, x_points, y_points);

    // Updating older values to newer ones
    hipLaunchKernelGGL(update, dim3(grid4), dim3(block4), 0, 0, d_u, d_v, d_u_new, d_v_new, grid_elems);
  }

  hipMemcpy(out.u, d_u, grid_size, hipMemcpyDeviceToHost);
  hipMemcpy(out.v, d_v, grid_size, hipMemcpyDeviceToHost);
}

void impl_release()
{
  hipFree(d_u);
  hipFree(d_v);
  hipFree(d_u_new);
  hipFree(d_v_new);
}
