//
// MATVEC_3D_STENCIL benchmark, extracted standalone from the RAJA Performance
// Suite (src/apps/MATVEC_3D_STENCIL.*, BSD-3-Clause). 27-point stencil
// matrix-vector product over an indirection (real-zone) list on a 3D mesh.
// The GPU kernel is the upstream Base_CUDA variant (pointer-alias structure
// preserved).
//
// matvec_3d_stencil, the implementation: the whole task between the driver's ROI markers (hip/main.cpp) -- device
// allocation and upload of b, x, the 14 stored coefficient arrays and the real-zone list, the host-side set-up of the
// 27 coefficient and 27 x neighbour pointers, the `reps` launches of the upstream Base_CUDA kernel and the copy of b
// back to the host. Kernel, launch configuration (blocks of 256 threads) and the order of the device calls are
// upstream's.
#include "impl.h"
using Index_ptr = Index_type*;

// The 27 stencil position names (upstream naming), and the 14 base matrix
// arrays that upstream allocates (the other 13 are pointer aliases into them).
#define MV3D_POS(OP) \
  OP(dbl) OP(dbc) OP(dbr) OP(dcl) OP(dcc) OP(dcr) OP(dfl) OP(dfc) OP(dfr) \
  OP(cbl) OP(cbc) OP(cbr) OP(ccl) OP(ccc) OP(ccr) OP(cfl) OP(cfc) OP(cfr) \
  OP(ubl) OP(ubc) OP(ubr) OP(ucl) OP(ucc) OP(ucr) OP(ufl) OP(ufc) OP(ufr)
#define MV3D_ALLOC(OP) \
  OP(dbl) OP(dbc) OP(dbr) OP(dcl) OP(dcc) OP(dcr) OP(dfl) OP(dfc) OP(dfr) \
  OP(cbl) OP(cbc) OP(cbr) OP(ccl) OP(ccc)

// upstream MATVEC_3D_STENCIL.hpp
#define MATVEC_3D_STENCIL_BODY_INDEX \
  Index_type i = real_zones[ii];

#define MATVEC_3D_STENCIL_BODY \
  b[i] = dbl[i] * xdbl[i] + dbc[i] * xdbc[i] + dbr[i] * xdbr[i] + \
         dcl[i] * xdcl[i] + dcc[i] * xdcc[i] + dcr[i] * xdcr[i] + \
         dfl[i] * xdfl[i] + dfc[i] * xdfc[i] + dfr[i] * xdfr[i] + \
                                                                  \
         cbl[i] * xcbl[i] + cbc[i] * xcbc[i] + cbr[i] * xcbr[i] + \
         ccl[i] * xccl[i] + ccc[i] * xccc[i] + ccr[i] * xccr[i] + \
         cfl[i] * xcfl[i] + cfc[i] * xcfc[i] + cfr[i] * xcfr[i] + \
                                                                  \
         ubl[i] * xubl[i] + ubc[i] * xubc[i] + ubr[i] * xubr[i] + \
         ucl[i] * xucl[i] + ucc[i] * xucc[i] + ucr[i] * xucr[i] + \
         ufl[i] * xufl[i] + ufc[i] * xufc[i] + ufr[i] * xufr[i] ;

constexpr size_t block_size = 256;  // upstream default_gpu_block_size

// upstream MATVEC_3D_STENCIL-Cuda.cpp (Base_CUDA kernel; same 55-pointer
// argument structure, expressed via the stencil-name macro list)
#define ARG_X(n) Real_ptr x##n,
#define ARG_M(n) Real_ptr n,
__launch_bounds__(block_size)
__global__ void matvec_3d(Real_ptr b,
                          MV3D_POS(ARG_X)
                          MV3D_POS(ARG_M)
                          Index_ptr real_zones,
                          Index_type iend)
{
  Index_type ii = blockIdx.x * block_size + threadIdx.x;
  if (ii < iend) {
    MATVEC_3D_STENCIL_BODY_INDEX;
    MATVEC_3D_STENCIL_BODY;
  }
}
#undef ARG_X
#undef ARG_M

struct Ptrs {  // 27 stencil pointers for x and for the matrix
#define DECL(n) Real_ptr x##n; Real_ptr n;
  MV3D_POS(DECL)
#undef DECL
};

// upstream MATVEC_3D_STENCIL_DATA_SETUP pointer offsets
static void set_x_aliases(Ptrs& p, Real_ptr x, Index_type jp, Index_type kp)
{
  p.xdbl = x - kp - jp - 1; p.xdbc = x - kp - jp; p.xdbr = x - kp - jp + 1;
  p.xdcl = x - kp - 1;      p.xdcc = x - kp;      p.xdcr = x - kp + 1;
  p.xdfl = x - kp + jp - 1; p.xdfc = x - kp + jp; p.xdfr = x - kp + jp + 1;
  p.xcbl = x - jp - 1;      p.xcbc = x - jp;      p.xcbr = x - jp + 1;
  p.xccl = x - 1;           p.xccc = x;           p.xccr = x + 1;
  p.xcfl = x + jp - 1;      p.xcfc = x + jp;      p.xcfr = x + jp + 1;
  p.xubl = x + kp - jp - 1; p.xubc = x + kp - jp; p.xubr = x + kp - jp + 1;
  p.xucl = x + kp - 1;      p.xucc = x + kp;      p.xucr = x + kp + 1;
  p.xufl = x + kp + jp - 1; p.xufc = x + kp + jp; p.xufr = x + kp + jp + 1;
}

// upstream MATVEC_3D_STENCIL.cpp setUp matrix aliasing
static void set_matrix_aliases(Ptrs& p, Index_type jp, Index_type kp)
{
  p.ccr = p.ccl + 1;
  p.cfl = p.cbr - 1 + jp;
  p.cfc = p.cbc     + jp;
  p.cfr = p.cbl + 1 + jp;
  p.ubl = p.dfr - 1 - jp + kp;
  p.ubc = p.dfc     - jp + kp;
  p.ubr = p.dfl + 1 - jp + kp;
  p.ucl = p.dcr - 1      + kp;
  p.ucc = p.dcc          + kp;
  p.ucr = p.dcl + 1      + kp;
  p.ufl = p.dbr - 1 + jp + kp;
  p.ufc = p.dbc     + jp + kp;
  p.ufr = p.dbl + 1 + jp + kp;
}

static Real_ptr d_b, d_x;
static Ptrs dm;
static Index_ptr d_rz;

void impl_run(const Input &in, Output &out)
{
  const Index_type iend = in.n_real_zones;
  const Index_type run_reps = in.reps;
  const size_t bytes = in.len * sizeof(Real_type);
  const size_t zbytes = iend * sizeof(Index_type);

  GPU_CHECK(cudaMalloc(&d_b, bytes));
  GPU_CHECK(cudaMalloc(&d_x, bytes));
  GPU_CHECK(cudaMemcpy(d_b, in.b, bytes, cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_x, in.x, bytes, cudaMemcpyHostToDevice));
#define DALLOC(n) GPU_CHECK(cudaMalloc(&dm.n, bytes)); \
  GPU_CHECK(cudaMemcpy(dm.n, in.n, bytes, cudaMemcpyHostToDevice));
  MV3D_ALLOC(DALLOC)
#undef DALLOC
  set_matrix_aliases(dm, in.jp, in.kp);
  set_x_aliases(dm, d_x, in.jp, in.kp);
  GPU_CHECK(cudaMalloc(&d_rz, zbytes));
  GPU_CHECK(cudaMemcpy(d_rz, in.real_zones, zbytes, cudaMemcpyHostToDevice));

#define PASS_X(n) dm.x##n,
#define PASS_M(n) dm.n,
  for (Index_type irep = 0; irep < run_reps; ++irep) {
    const size_t grid_size = RP_DIVIDE_CEILING_INT(iend, (Index_type)block_size);
    matvec_3d<<<grid_size, block_size>>>(d_b,
        MV3D_POS(PASS_X)
        MV3D_POS(PASS_M)
        d_rz, iend);
  }
#undef PASS_X
#undef PASS_M
  GPU_CHECK(cudaGetLastError());
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaMemcpy(out.b, d_b, bytes, cudaMemcpyDeviceToHost));
}

void impl_release()
{
  cudaFree(d_b); cudaFree(d_x); cudaFree(d_rz);
#define DFREE(n) cudaFree(dm.n);
  MV3D_ALLOC(DFREE)
#undef DFREE
}
