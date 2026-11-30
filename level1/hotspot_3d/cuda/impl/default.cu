// hotspot_3d, the implementation (Rodinia cuda/hotspot3D, formerly cuda/opt1.cu): the whole task between the driver's
// ROI markers (cuda/3D.cu) -- the stencil coefficients, device allocation, the uploads, the numiter time steps (one
// launch of hotspotOpt1 per step, the two temperature buffers swapped after each) and the copy of the final iterate
// back to the host. Kernel, launch configuration (64 x 4 threads per block, one thread per (x, y) column marching
// through the layers) and the order of the device calls are upstream's.
#include "impl.h"
#include <stdio.h>

__global__ void hotspotOpt1(float *p, float* tIn, float *tOut, float sdc,
        int nx, int ny, int nz,
        float ce, float cw, 
        float cn, float cs,
        float ct, float cb, 
        float cc) 
{
    float amb_temp = 80.0;

    int i = blockDim.x * blockIdx.x + threadIdx.x;  
    int j = blockDim.y * blockIdx.y + threadIdx.y;

    int c = i + j * nx;
    int xy = nx * ny;

    int W = (i == 0)        ? c : c - 1;
    int E = (i == nx-1)     ? c : c + 1;
    int N = (j == 0)        ? c : c - nx;
    int S = (j == ny-1)     ? c : c + nx;

    float temp1, temp2, temp3;
    temp1 = temp2 = tIn[c];
    temp3 = tIn[c+xy];
    tOut[c] = cc * temp2 + cw * tIn[W] + ce * tIn[E] + cs * tIn[S]
        + cn * tIn[N] + cb * temp1 + ct * temp3 + sdc * p[c] + ct * amb_temp;
    c += xy;
    W += xy;
    E += xy;
    N += xy;
    S += xy;

    for (int k = 1; k < nz-1; ++k) {
        temp1 = temp2;
        temp2 = temp3;
        temp3 = tIn[c+xy];
        tOut[c] = cc * temp2 + cw * tIn[W] + ce * tIn[E] + cs * tIn[S]
            + cn * tIn[N] + cb * temp1 + ct * temp3 + sdc * p[c] + ct * amb_temp;
        c += xy;
        W += xy;
        E += xy;
        N += xy;
        S += xy;
    }
    temp1 = temp2;
    temp2 = temp3;
    tOut[c] = cc * temp2 + cw * tIn[W] + ce * tIn[E] + cs * tIn[S]
        + cn * tIn[N] + cb * temp1 + ct * temp3 + sdc * p[c] + ct * amb_temp;
    return;
}

static float  *tIn_d, *tOut_d, *p_d;

void impl_run(const Input &in, Output &out)
{
    int nx = in.nx, ny = in.ny, nz = in.nz;
    float Cap = in.Cap, Rx = in.Rx, Ry = in.Ry, Rz = in.Rz, dt = in.dt;
    int numiter = in.numiter;
    const float *p = in.power, *tIn = in.temp;
    float ce, cw, cn, cs, ct, cb, cc;
    float stepDivCap = dt / Cap;
    ce = cw =stepDivCap/ Rx;
    cn = cs =stepDivCap/ Ry;
    ct = cb =stepDivCap/ Rz;

    cc = 1.0 - (2.0*ce + 2.0*cn + 3.0*ct);

    size_t s = sizeof(float) * nx * ny * nz;  
    cudaMalloc((void**)&p_d,s);
    cudaMalloc((void**)&tIn_d,s);
    cudaMalloc((void**)&tOut_d,s);
    cudaMemcpy(tIn_d, tIn, s, cudaMemcpyHostToDevice);
    cudaMemcpy(p_d, p, s, cudaMemcpyHostToDevice);

    cudaFuncSetCacheConfig(hotspotOpt1, cudaFuncCachePreferL1);

    dim3 block_dim(64, 4, 1);
    dim3 grid_dim(nx / 64, ny / 4, 1);

    for (int i = 0; i < numiter; ++i) {
        hotspotOpt1<<<grid_dim, block_dim>>>
            (p_d, tIn_d, tOut_d, stepDivCap, nx, ny, nz, ce, cw, cn, cs, ct, cb, cc);
        float *t = tIn_d;
        tIn_d = tOut_d;
        tOut_d = t;
    }
    /* [HPC-Performance-AI] return the final iterate numiter: after the last pointer swap above it is in tIn_d.
       Upstream copied back tOut_d, i.e. iterate numiter-1 (for numiter = 1 the unchanged input), so the result of the
       final launch was never returned. The copy-back is the last step of the tools/timing ROI; same buffer size.
       README "Fix: final iterate". */
    cudaMemcpy(out.temp, tIn_d, s, cudaMemcpyDeviceToHost);
}

void impl_release()
{
    cudaFree(p_d);
    cudaFree(tIn_d);
    cudaFree(tOut_d);
}
