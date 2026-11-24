/* 
 * ------------------------------------------------------------------------------
 *
 * MIT License
 *
 * Copyright (c) 2021 Parallel Applications Modelling Group - GMAP
 *      GMAP website: https://gmap.pucrs.br
 *
 * Pontifical Catholic University of Rio Grande do Sul (PUCRS)
 * Av. Ipiranga, 6681, Porto Alegre - Brazil, 90619-900
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 * ------------------------------------------------------------------------------
 *
 * The original NPB 3.4 version was written in Fortran and belongs to:
 *      http://www.nas.nasa.gov/Software/NPB/
 *
 * Authors of the Fortran code:
 *      E. Barszcz
 *      P. Frederickson
 *      A. Woo
 *      M. Yarrow
 *
 * ------------------------------------------------------------------------------
 *
 * The serial C++ version is a translation of the original NPB 3.4
 * Serial C++ version: https://github.com/GMAP/NPB-CPP/tree/master/NPB-SER
 *
 * Authors of the C++ code:
 *      Dalvan Griebler <dalvangriebler@gmail.com>
 *      Gabriell Araujo <hexenoften@gmail.com>
 *      Júnior Löff <loffjh@gmail.com>
 *
 * ------------------------------------------------------------------------------
 *
 * The CUDA version is a parallel implementation of the serial C++ version
 * CUDA version: https://github.com/GMAP/NPB-GPU/tree/master/CUDA
 *
 * Authors of the CUDA code:
 *      Gabriell Araujo <hexenoften@gmail.com>
 *
 * ------------------------------------------------------------------------------
 */

/*
 * mg, the implementation: the whole task between the driver's ROI markers (cuda/main.cu) -- the GPU set-up
 * (setup_gpu: launch configuration, allocation, the uploads of a, c, u, v and r), the residual r = v - A u on the
 * finest level and its norm, the nit V-cycles (mg3P_gpu: restriction down to the coarsest level, smoothing, then
 * prolongation, residual and smoothing up to the finest; then the residual of the finest level) and the L2 norm of
 * the final residual (norm2u3_gpu: per-block partial sums and maxima copied to and reduced on the host) into the
 * output. Kernels, launch configuration (npbparams.hpp MG_THREADS_PER_BLOCK_ON_*) and the order of the device and
 * host steps are upstream's; NPB's timer and upstream's PROFILING table are gone.
 */

#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include "npb-CPP.hpp"
#include "impl.h"

#define M (NM+1) /* set at m=1024, can handle cases up to 1024^3 case */

/* the multilevel grid from the driver (Input; NPB's setup) */
static const int *nx;
static const int *ny;
static const int *nz;
static const int *m1;
static const int *m2;
static const int *m3;
static const int *ir;
static int lt, lb;
/* the initial approximation u and the right-hand side v from the driver (Input), uploaded by setup_gpu */
static const double *u;
static const double *v;
/* the host residual array that setup_gpu uploads as upstream does: nothing writes it on the host (the device r is
 * written by resid_gpu and rprj3_gpu before it is read) */
#if defined(DO_NOT_ALLOCATE_ARRAYS_WITH_DYNAMIC_MEMORY_AND_AS_SINGLE_DIMENSION)
static double r[NR];
#else
static double (*r)=(double*)malloc(sizeof(double)*(NR));
#endif
/* the two device limits upstream's setup_gpu reads from cudaDeviceProp, filled from the Input (the driver queried
 * them before the ROI) */
static struct { int maxThreadsPerBlock; int warpSize; } gpu_device_properties;
/* gpu variables */
size_t size_a_device;
size_t size_c_device;
size_t size_u_device;
size_t size_v_device;
size_t size_r_device;
double* a_device;
double* c_device;
double* u_device;
double* v_device;
double* r_device;
int threads_per_block_on_comm3;
int threads_per_block_on_interp;
int threads_per_block_on_norm2u3;
int threads_per_block_on_psinv;
int threads_per_block_on_resid;
int threads_per_block_on_rprj3;
int threads_per_block_on_zero3;
size_t size_shared_data_on_interp;
size_t size_shared_data_on_norm2u3;
size_t size_shared_data_on_psinv;
size_t size_shared_data_on_resid;
size_t size_shared_data_on_rprj3;
extern __shared__ double extern_share_data[];

/* function prototypes */
static void comm3_gpu(double* u_device, 
		int n1, 
		int n2, 
		int n3, 
		int kk);
__global__ void comm3_gpu_kernel_1(double* u, 
		int n1, 
		int n2, 
		int n3, 
		int amount_of_work);
__global__ void comm3_gpu_kernel_2(double* u,
		int n1,
		int n2,
		int n3,
		int amount_of_work);
__global__ void comm3_gpu_kernel_3(double* u,
		int n1, 
		int n2, 
		int n3, 
		int amount_of_work);
static void interp_gpu(double* z_device, 
		int mm1, 
		int mm2, 
		int mm3, 
		double* u_device, 
		int n1, 
		int n2, 
		int n3, 
		int k);
__global__ void interp_gpu_kernel(double* z_device,
		double* u_device,
		int mm1, 
		int mm2, 
		int mm3,
		int n1, 
		int n2, 
		int n3,
		int amount_of_work);
static void mg3P_gpu(double* u_device, 
		double* v_device, 
		double* r_device, 
		double a[4], 
		double c[4], 
		int n1, 
		int n2, 
		int n3, 
		int k);
static void norm2u3_gpu(double* r_device, 
		int n1, 
		int n2, 
		int n3, 
		double* rnm2, 
		double* rnmu, 
		int nx, 
		int ny, 
		int nz);
__global__ void norm2u3_gpu_kernel(double* r,
		const int n1, 
		const int n2, 
		const int n3,
		double* res_sum,
		double* res_max,
		int number_of_blocks,
		int amount_of_work);
static void psinv_gpu(double* r_device, 
		double* u_device, 
		int n1, 
		int n2, 
		int n3, 
		double* c_device, 
		int k);
__global__ void psinv_gpu_kernel(double* r,
		double* u,
		double* c,
		int n1,
		int n2,
		int n3,
		int amount_of_work);
static void release_gpu();
static void resid_gpu(double* u_device,
		double* v_device,
		double* r_device,
		int n1,
		int n2,
		int n3,
		double* a_device,
		int k);
__global__ void resid_gpu_kernel(double* r,
		double* u,
		double* v,
		double* a,
		int n1,
		int n2,
		int n3,
		int amount_of_work);
static void rprj3_gpu(double* r_device, 
		int m1k, 
		int m2k, 
		int m3k, 
		double* s_device, 
		int m1j, 
		int m2j, 
		int m3j, 
		int k);
__global__ void rprj3_gpu_kernel(double* r_device,
		double* s_device,
		int m1k,
		int m2k,
		int m3k,
		int m1j,
		int m2j,
		int m3j,
		int d1, 
		int d2, 
		int d3,
		int amount_of_work);
static void setup_gpu(double* a, 
		double* c);
static void zero3_gpu(double* z_device, 
		int n1, 
		int n2, 
		int n3);
__global__ void zero3_gpu_kernel(double* z, 
		int n1, 
		int n2, 
		int n3, 
		int amount_of_work);

void impl_run(const Input &in, Output &out){
	int i, k, it;
	double a[4], c[4];
	double rnm2, rnmu;
	int n1, n2, n3, nit;

	u = in.u;
	v = in.v;
	nx = in.nx;
	ny = in.ny;
	nz = in.nz;
	m1 = in.m1;
	m2 = in.m2;
	m3 = in.m3;
	ir = in.ir;
	lt = in.lt;
	lb = in.lb;
	n1 = in.n1;
	n2 = in.n2;
	n3 = in.n3;
	nit = in.nit;
	gpu_device_properties.maxThreadsPerBlock = in.max_threads_per_block;
	gpu_device_properties.warpSize = in.warp_size;
	/* the coefficients in local arrays, as upstream's main passes them to setup_gpu */
	for(i = 0; i < 4; i++){
		a[i] = in.a[i];
		c[i] = in.c[i];
	}
	k = lt;

	setup_gpu(a,c);

	resid_gpu(u_device,v_device,r_device,n1,n2,n3,a_device,k);	
	norm2u3_gpu(r_device,n1,n2,n3,&rnm2,&rnmu,nx[lt],ny[lt],nz[lt]);
	for(it = 1; it <= nit; it++){
		mg3P_gpu(u_device,v_device,r_device,a_device,c_device,n1,n2,n3,k);
		resid_gpu(u_device,v_device,r_device,n1,n2,n3,a_device,k);
	}
	norm2u3_gpu(r_device,n1,n2,n3,&rnm2,&rnmu,nx[lt],ny[lt],nz[lt]);

	out.rnm2 = rnm2;
}

void impl_release(){
	release_gpu();
}

static void comm3_gpu(double* u_device, 
		int n1, 
		int n2, 
		int n3, 
		int kk){

	/* axis = 1 */
	int threads_per_block_x=threads_per_block_on_comm3;
	int threads_per_block_y=1;
	int amount_of_work_x=(ceil(double(n2-2)/double(threads_per_block_x)))*threads_per_block_x;
	int amount_of_work_y=n3-2;
	dim3 threadsPerBlock(threads_per_block_x,
			threads_per_block_y,
			1);
	dim3 blocksPerGrid(ceil(double(amount_of_work_x)/double(threadsPerBlock.x)),
			ceil(double(amount_of_work_y)/double(threadsPerBlock.y)),
			1);
	comm3_gpu_kernel_1<<<blocksPerGrid,
		threadsPerBlock>>>(u_device,
				n1,
				n2,
				n3,
				amount_of_work_x);

	/* axis = 2 */
	threads_per_block_x=threads_per_block_on_comm3;
	threads_per_block_y=1;
	amount_of_work_x=(ceil(double(n1)/double(threads_per_block_x)))*threads_per_block_x;
	amount_of_work_y=n3-2;
	threadsPerBlock.x=threads_per_block_x;
	threadsPerBlock.y=threads_per_block_y;
	blocksPerGrid.x=ceil(double(amount_of_work_x)/double(threadsPerBlock.x));
	blocksPerGrid.y=ceil(double(amount_of_work_y)/double(threadsPerBlock.y));
	comm3_gpu_kernel_2<<<blocksPerGrid,	
		threadsPerBlock>>>(u_device,
				n1,
				n2,
				n3,
				amount_of_work_x);

	/* axis = 3 */
	threads_per_block_x=threads_per_block_on_comm3;
	threads_per_block_y=1;
	amount_of_work_x=(ceil(double(n1)/double(threads_per_block_x)))*threads_per_block_x;
	amount_of_work_y=n2;
	threadsPerBlock.x=threads_per_block_x;
	threadsPerBlock.y=threads_per_block_y;
	blocksPerGrid.x=ceil(double(amount_of_work_x) / double(threadsPerBlock.x));
	blocksPerGrid.y=ceil(double(amount_of_work_y) / double(threadsPerBlock.y));
	comm3_gpu_kernel_3<<<blocksPerGrid,
		threadsPerBlock>>>(u_device,
				n1,
				n2,
				n3,
				amount_of_work_x);

}

__global__ void comm3_gpu_kernel_1(double* u, 
		int n1, 
		int n2, 
		int n3, 
		int amount_of_work){
	int i3=blockIdx.y*blockDim.y+threadIdx.y+1;
	int i2=blockIdx.x*blockDim.x+threadIdx.x+1;

	if(i2>=n2-1){return;}

	u[i3*n2*n1+i2*n1+0]=u[i3*n2*n1+i2*n1+n1-2];
	u[i3*n2*n1+i2*n1+n1-1]=u[i3*n2*n1+i2*n1+1];
}

__global__ void comm3_gpu_kernel_2(double* u,
		int n1,
		int n2,
		int n3,
		int amount_of_work){
	int i3=blockIdx.y*blockDim.y+threadIdx.y+1;
	int i1=blockIdx.x*blockDim.x+threadIdx.x;

	if(i1>=n1){return;}

	u[i3*n2*n1+0*n1+i1]=u[i3*n2*n1+(n2-2)*n1+i1];
	u[i3*n2*n1+(n2-1)*n1+i1]=u[i3*n2*n1+1*n1+i1];
}

__global__ void comm3_gpu_kernel_3(double* u,
		int n1, 
		int n2, 
		int n3, 
		int amount_of_work){
	int i2=blockIdx.y*blockDim.y+threadIdx.y;
	int i1=blockIdx.x*blockDim.x+threadIdx.x;

	if(i1>=n1){return;}

	u[0*n2*n1+i2*n1+i1]=u[(n3-2)*n2*n1+i2*n1+i1];
	u[(n3-1)*n2*n1+i2*n1+i1]=u[1*n2*n1+i2*n1+i1];
}

static void interp_gpu(double* z_device, 
		int mm1, 
		int mm2, 
		int mm3, 
		double* u_device, 
		int n1, 
		int n2, 
		int n3, 
		int k){

	if(n1 != 3 && n2 != 3 && n3 != 3){
		int amount_of_work_x=(mm2-1)*mm1;
		int amount_of_work_y=mm3-1;
		int threads_per_block_x;
		int threads_per_block_y=1;
		if(threads_per_block_on_interp != mm1){
			threads_per_block_x = mm1;
		}
		else{
			threads_per_block_x = threads_per_block_on_interp;
		}
		dim3 threadsPerBlock(threads_per_block_x,
				threads_per_block_y,
				1);
		dim3 blocksPerGrid(ceil(double(amount_of_work_x)/double(threadsPerBlock.x)),
				ceil(double(amount_of_work_y)/double(threadsPerBlock.y)),
				1);
		interp_gpu_kernel<<<blocksPerGrid, 
			threadsPerBlock,
			size_shared_data_on_interp>>>(
					z_device,
					u_device,
					mm1,
					mm2,
					mm3,
					n1,
					n2,
					n3,
					amount_of_work_x);		
	}

}

__global__ void interp_gpu_kernel(double* z_device,
		double* u_device,
		int mm1, 
		int mm2, 
		int mm3,
		int n1, 
		int n2, 
		int n3,
		int amount_of_work){
	int check=blockIdx.x*blockDim.x+threadIdx.x;
	if(check>=amount_of_work){return;}

	double* z1 = (double*)(extern_share_data);
	double* z2 = (double*)(z1+M);
	double* z3 = (double*)(z2+M);

	int i3=blockIdx.y*blockDim.y+threadIdx.y;
	int i2=blockIdx.x;
	int i1=threadIdx.x;

	z1[i1]=z_device[i3*mm2*mm1+(i2+1)*mm1+i1]+z_device[i3*mm2*mm1+i2*mm1+i1];
	z2[i1]=z_device[(i3+1)*mm2*mm1+i2*mm1+i1]+z_device[i3*mm2*mm1+i2*mm1+i1];
	z3[i1]=z_device[(i3+1)*mm2*mm1+(i2+1)*mm1+i1]+z_device[(i3+1)*mm2*mm1+i2*mm1+i1]+z1[i1];

	__syncthreads();
	if(i1<mm1-1){
		double z321=z_device[i3*mm2*mm1+i2*mm1+i1];
		u_device[2*i3*n2*n1+2*i2*n1+2*i1]+=z321;
		u_device[2*i3*n2*n1+2*i2*n1+2*i1+1]+=0.5*(z_device[i3*mm2*mm1+i2*mm1+i1+1]+z321);
		u_device[2*i3*n2*n1+(2*i2+1)*n1+2*i1]+=0.5*z1[i1];
		u_device[2*i3*n2*n1+(2*i2+1)*n1+2*i1+1]+=0.25*(z1[i1]+z1[i1+1]);
		u_device[(2*i3+1)*n2*n1+2*i2*n1+2*i1]+=0.5*z2[i1];
		u_device[(2*i3+1)*n2*n1+2*i2*n1+2*i1+1]+=0.25*(z2[i1]+z2[i1+1]);
		u_device[(2*i3+1)*n2*n1+(2*i2+1)*n1+2*i1]+=0.25*z3[i1];
		u_device[(2*i3+1)*n2*n1+(2*i2+1)*n1+2*i1+1]+=0.125*(z3[i1]+z3[i1+1]);
	}
}

static void mg3P_gpu(double* u_device, 
		double* v_device, 
		double* r_device, 
		double* a_device, 
		double* c_device, 
		int n1, 
		int n2, 
		int n3, 
		int k){
	int j;
	/*
	 * --------------------------------------------------------------------
	 * down cycle.
	 * restrict the residual from the find grid to the coarse
	 * -------------------------------------------------------------------
	 */
	for(k = lt; k >= lb+1; k--){
		j = k-1;
		rprj3_gpu(r_device+ir[k], m1[k], m2[k], m3[k], r_device+ir[j], m1[j], m2[j], m3[j],	k);
	}
	k = lb;
	/*
	 * --------------------------------------------------------------------
	 * compute an approximate solution on the coarsest grid
	 * --------------------------------------------------------------------
	 */
	zero3_gpu(u_device+ir[k], m1[k], m2[k], m3[k]);
	psinv_gpu(r_device+ir[k], u_device+ir[k], m1[k], m2[k], m3[k], c_device, k);
	for(k = lb+1; k <= lt-1; k++){
		j = k-1;
		/*
		 * --------------------------------------------------------------------
		 * prolongate from level k-1  to k
		 * -------------------------------------------------------------------
		 */
		zero3_gpu(u_device+ir[k], m1[k], m2[k], m3[k]);
		interp_gpu(u_device+ir[j], m1[j], m2[j], m3[j], u_device+ir[k], m1[k], m2[k], m3[k], k);
		/*
		 * --------------------------------------------------------------------
		 * compute residual for level k
		 * --------------------------------------------------------------------
		 */
		resid_gpu(u_device+ir[k], r_device+ir[k], r_device+ir[k], m1[k], m2[k], m3[k], a_device, k);
		/*
		 * --------------------------------------------------------------------
		 * apply smoother
		 * --------------------------------------------------------------------
		 */
		psinv_gpu(r_device+ir[k], u_device+ir[k], m1[k], m2[k], m3[k], c_device, k);
	}
	j = lt - 1; 
	k = lt;
	interp_gpu(u_device+ir[j], m1[j], m2[j], m3[j], u_device, n1, n2, n3, k);	
	resid_gpu(u_device, v_device, r_device, n1, n2, n3, a_device, k);
	psinv_gpu(r_device, u_device, n1, n2, n3, c_device, k);
}

static void norm2u3_gpu(double* r_device, 
		int n1, 
		int n2, 
		int n3, 
		double* rnm2, 
		double* rnmu, 
		int nx, 
		int ny, 
		int nz){

	int temp_size;
	double* data_host;
	double* data_device;
	double* sum_host;
	double* sum_device;
	double* max_host;
	double* max_device;	

	double dn=1.0*nx*ny*nz;
	double s=0.0;
	double max_rnmu=0.0;

	int threads_per_block_x=threads_per_block_on_norm2u3;
	int threads_per_block_y=1;
	int amount_of_work_x=(n2-2)*threads_per_block_x;
	int amount_of_work_y=n3-2;	
	dim3 threadsPerBlock(threads_per_block_x,
			threads_per_block_y,
			1);
	dim3 blocksPerGrid(ceil(double(amount_of_work_x)/double(threadsPerBlock.x)),
			ceil(double(amount_of_work_y)/double(threadsPerBlock.y)),
			1);

	temp_size=(amount_of_work_x*amount_of_work_y)/(threads_per_block_x*threads_per_block_y);	
	cudaMalloc(&data_device,2*temp_size*sizeof(double));
	sum_device=data_device;
	max_device=data_device+temp_size;

	norm2u3_gpu_kernel<<<blocksPerGrid, 
		threadsPerBlock,
		size_shared_data_on_norm2u3>>>(
				r_device,
				n1,
				n2,
				n3,
				sum_device,
				max_device,
				blocksPerGrid.x,
				amount_of_work_x);

	data_host=(double*)malloc(2*temp_size*sizeof(double));
	cudaMemcpy(data_host, data_device, 2*temp_size*sizeof(double), cudaMemcpyDeviceToHost);
	sum_host=data_host;
	max_host=(data_host+temp_size);

	for(int j=0; j<temp_size; j++){
		s=s+sum_host[j];
		if(max_rnmu<max_host[j]){max_rnmu=max_host[j];}
	}

	cudaFree(data_device);
	free(data_host);

	*rnmu=max_rnmu;
	*rnm2=sqrt(s/dn);

}

__global__ void norm2u3_gpu_kernel(double* r,
		const int n1, 
		const int n2, 
		const int n3,
		double* res_sum,
		double* res_max,
		int number_of_blocks_on_x_axis,
		int amount_of_work){
	int check=blockIdx.x*blockDim.x+threadIdx.x;
	if(check>=amount_of_work){return;}

	double* scratch_sum = (double*)(extern_share_data);
	double* scratch_max = (double*)(scratch_sum+blockDim.x);

	int i3=blockIdx.y*blockDim.y+threadIdx.y+1;
	int i2=blockIdx.x+1;
	int i1=threadIdx.x+1;

	double s=0.0;
	double my_rnmu=0.0;
	double a;

	while(i1<n1-1){
		double r321=r[i3*n2*n1+i2*n1+i1];
		s=s+r321*r321;
		a=fabs(r321);
		my_rnmu=(a>my_rnmu)?a:my_rnmu;
		i1+=blockDim.x;
	}

	int lid=threadIdx.x;
	scratch_sum[lid]=s;
	scratch_max[lid]=my_rnmu;

	__syncthreads();
	for(int i=blockDim.x/2; i>0; i>>=1){
		if(lid<i){
			scratch_sum[lid]+=scratch_sum[lid+i];
			scratch_max[lid]=(scratch_max[lid]>scratch_max[lid+i])?scratch_max[lid]:scratch_max[lid+i];
		}
		__syncthreads();
	}
	if(lid == 0){
		int idx=blockIdx.y*number_of_blocks_on_x_axis+blockIdx.x;
		res_sum[idx]=scratch_sum[0];
		res_max[idx]=scratch_max[0];
	}
}

static void psinv_gpu(double* r_device, 
		double* u_device, 
		int n1, 
		int n2, 
		int n3, 
		double* c_device, 
		int k){

	int threads_per_block = n1 > threads_per_block_on_psinv ? threads_per_block_on_psinv : n1;
	int amount_of_work_x=(n2-2)*threads_per_block;
	int amount_of_work_y=n3-2;
	int threads_per_block_x=threads_per_block;
	int threads_per_block_y=1;
	dim3 threadsPerBlock(threads_per_block_x,
			threads_per_block_y,
			1);
	dim3 blocksPerGrid(ceil(double(amount_of_work_x) / double(threadsPerBlock.x)),
			ceil(double(amount_of_work_y) / double(threadsPerBlock.y)),
			1);

	psinv_gpu_kernel<<<blocksPerGrid, 
		threadsPerBlock,
		size_shared_data_on_psinv>>>(
				r_device,
				u_device,
				c_device,
				n1,
				n2,
				n3,
				amount_of_work_x);


	/*
	 * --------------------------------------------------------------------
	 * exchange boundary points
	 * --------------------------------------------------------------------
	 */
	comm3_gpu(u_device,n1,n2,n3,k);
}

__global__ void psinv_gpu_kernel(double* r,
		double* u,
		double* c,
		int n1,
		int n2,
		int n3,
		int amount_of_work){
	int check=blockIdx.x*blockDim.x+threadIdx.x;
	if(check>=amount_of_work){return;}

	double* r1 = (double*)(extern_share_data);
	double* r2 = (double*)(r1+M);

	int i3=blockIdx.y*blockDim.y+threadIdx.y+1;
	int i2=blockIdx.x+1;
	int lid=threadIdx.x;
	int i1;	

	for(i1=lid; i1<n1; i1+=blockDim.x){
		r1[i1]=r[i3*n2*n1+(i2-1)*n2+i1]
			+r[i3*n2*n1+(i2+1)*n1+i1]
			+r[(i3-1)*n2*n1+i2*n1+i1]
			+r[(i3+1)*n2*n1+i2*n1+i1];
		r2[i1]=r[(i3-1)*n2*n1+(i2-1)*n1+i1]
			+r[(i3-1)*n2*n1+(i2+1)*n1+i1]
			+r[(i3+1)*n2*n1+(i2-1)*n1+i1]
			+r[(i3+1)*n2*n1+(i2+1)*n1+i1];
	} __syncthreads();
	for(i1=lid+1; i1<n1-1; i1+=blockDim.x){
		u[i3*n2*n1+i2*n1+i1]=u[i3*n2*n1+i2*n1+i1]
			+c[0]*r[i3*n2*n1+i2*n1+i1]
			+c[1]*(r[i3*n2*n1+i2*n1+i1-1]
					+r[i3*n2*n1+i2*n1+i1+1]
					+r1[i1])
			+c[2]*(r2[i1]+r1[i1-1]+r1[i1+1] );
	}
}

static void release_gpu(){
	cudaFree(a_device);
	cudaFree(c_device);
	cudaFree(u_device);
	cudaFree(v_device);
	cudaFree(r_device);
}

static void resid_gpu(double* u_device,
		double* v_device,
		double* r_device,
		int n1,
		int n2,
		int n3,
		double* a_device,
		int k){

	int threads_per_block = n1 > threads_per_block_on_resid ? threads_per_block_on_resid : n1;
	int amount_of_work_x=(n2-2)*threads_per_block;
	int amount_of_work_y=n3-2;
	int threads_per_block_x=threads_per_block;
	int threads_per_block_y=1;
	dim3 threadsPerBlock(threads_per_block_x,
			threads_per_block_y,
			1);
	dim3 blocksPerGrid(ceil(double(amount_of_work_x) / double(threadsPerBlock.x)),
			ceil(double(amount_of_work_y) / double(threadsPerBlock.y)),
			1);

	resid_gpu_kernel<<<blocksPerGrid, 
		threadsPerBlock,
		size_shared_data_on_resid>>>(
				u_device,
				v_device,
				r_device,
				a_device,
				n1,
				n2,
				n3,
				amount_of_work_x);


	/*
	 * --------------------------------------------------------------------
	 * exchange boundary data
	 * --------------------------------------------------------------------
	 */
	comm3_gpu(r_device,n1,n2,n3,k);
}

__global__ void resid_gpu_kernel(double* u,
		double* v,
		double* r,
		double* a,
		int n1,
		int n2,
		int n3,
		int amount_of_work){
	int check=blockIdx.x*blockDim.x+threadIdx.x;
	if(check>=amount_of_work){return;}

	double* u1=(double*)(extern_share_data);
	double* u2=(double*)(u1+M);

	int i3=blockIdx.y*blockDim.y+threadIdx.y+1;
	int i2=blockIdx.x+1;
	int lid=threadIdx.x;
	int i1;	

	for(i1=lid; i1<n1; i1+=blockDim.x){
		u1[i1]=u[i3*n2*n1+(i2-1)*n1+i1]
			+u[i3*n2*n1+(i2+1)*n1+i1]
			+u[(i3-1)*n2*n1+i2*n1+i1]
			+u[(i3+1)*n2*n1+i2*n1+i1];
		u2[i1]=u[(i3-1)*n2*n1+(i2-1)*n1+i1]
			+u[(i3-1)*n2*n1+(i2+1)*n1+i1]
			+u[(i3+1)*n2*n1+(i2-1)*n1+i1]
			+u[(i3+1)*n2*n1+(i2+1)*n1+i1];
	} __syncthreads();
	for(i1=lid+1; i1<n1-1; i1+=blockDim.x){
		r[i3*n2*n1+i2*n1+i1]=v[i3*n2*n1+i2*n1+i1]
			-a[0]*u[i3*n2*n1+i2*n1+i1]
			-a[2]*(u2[i1]+u1[i1-1]+u1[i1+1])
			-a[3]*(u2[i1-1]+u2[i1+1] );
	}
}

static void rprj3_gpu(double* r_device, 
		int m1k, 
		int m2k, 
		int m3k, 
		double* s_device, 
		int m1j, 
		int m2j, 
		int m3j, 
		int k){

	int d1,d2,d3,j;

	if(m1k==3){
		d1=2;
	}else{
		d1=1;
	}
	if(m2k==3){
		d2=2;
	}else{
		d2=1;
	}
	if(m3k==3){
		d3=2;
	}else{
		d3=1;
	}

	int amount_of_work_x=(m2j-2)*(m1j-1);
	int amount_of_work_y=m3j-2;
	int threads_per_block_x;
	int threads_per_block_y=1;
	if(threads_per_block_on_rprj3 != m1j-1){
		threads_per_block_x = m1j-1;
	}
	else{
		threads_per_block_x = threads_per_block_on_interp;
	}
	dim3 threadsPerBlock(threads_per_block_x,
			threads_per_block_y,
			1);
	dim3 blocksPerGrid(ceil(double(amount_of_work_x) / double(threadsPerBlock.x)),
			ceil(double(amount_of_work_y) / double(threadsPerBlock.y)),
			1);

	rprj3_gpu_kernel<<<blocksPerGrid, 
		threadsPerBlock,
		size_shared_data_on_rprj3>>>(
				r_device,
				s_device,
				m1k,
				m2k,
				m3k,
				m1j,
				m2j,
				m3j,
				d1,
				d2,
				d3,
				amount_of_work_x);


	j=k-1;
	comm3_gpu(s_device,m1j,m2j,m3j,j);
}

__global__ void rprj3_gpu_kernel(double* r_device,
		double* s_device,
		int m1k,
		int m2k,
		int m3k,
		int m1j,
		int m2j,
		int m3j,
		int d1, 
		int d2, 
		int d3,
		int amount_of_work){
	int check=blockIdx.x*blockDim.x+threadIdx.x;
	if(check>=amount_of_work){return;}

	int j3,j2,j1,i3,i2,i1;
	double x2,y2;

	double* x1 = (double*)(extern_share_data);
	double* y1 = (double*)(x1+M);

	j3=blockIdx.y*blockDim.y+threadIdx.y+1;
	j2=blockIdx.x+1;
	j1=threadIdx.x+1;

	i3=2*j3-d3;
	i2=2*j2-d2;
	i1=2*j1-d1;
	x1[i1]=r_device[(i3+1)*m2k*m1k+i2*m1k+i1]
		+r_device[(i3+1)*m2k*m1k+(i2+2)*m1k+i1]
		+r_device[i3*m2k*m1k+(i2+1)*m1k+i1]
		+r_device[(i3+2)*m2k*m1k+(i2+1)*m1k+i1];
	y1[i1]=r_device[i3*m2k*m1k+i2*m1k+i1]
		+r_device[(i3+2)*m2k*m1k+i2*m1k+i1]
		+r_device[i3*m2k*m1k+(i2+2)*m1k+i1]
		+r_device[(i3+2)*m2k*m1k+(i2+2)*m1k+i1];		
	__syncthreads();
	if(j1<m1j-1){
		i1=2*j1-d1;
		y2=r_device[i3*m2k*m1k+i2*m1k+i1+1]
			+r_device[(i3+2)*m2k*m1k+i2*m1k+i1+1]
			+r_device[i3*m2k*m1k+(i2+2)*m1k+i1+1]
			+r_device[(i3+2)*m2k*m1k+(i2+2)*m1k+i1+1];
		x2=r_device[(i3+1)*m2k*m1k+i2*m1k+i1+1]
			+r_device[(i3+1)*m2k*m1k+(i2+2)*m1k+i1+1]
			+r_device[i3*m2k*m1k+(i2+1)*m1k+i1+1]
			+r_device[(i3+2)*m2k*m1k+(i2+1)*m1k+i1+1];
		s_device[j3*m2j*m1j+j2*m1j+j1]=
			0.5*r_device[(i3+1)*m2k*m1k+(i2+1)*m1k+i1+1]
			+0.25*(r_device[(i3+1)*m2k*m1k+(i2+1)*m1k+i1]
					+r_device[(i3+1)*m2k*m1k+(i2+1)*m1k+i1+2]+x2)
			+0.125*(x1[i1]+x1[i1+2]+y2)
			+0.0625*(y1[i1]+y1[i1+2]);
	}
}

static void setup_gpu(double* a, 
		double* c){
	/*
	 * struct cudaDeviceProp{
	 *  char name[256];
	 *  size_t totalGlobalMem;
	 *  size_t sharedMemPerBlock;
	 *  int regsPerBlock;
	 *  int warpSize;
	 *  size_t memPitch;
	 *  int maxThreadsPerBlock;
	 *  int maxThreadsDim[3];
	 *  int maxGridSize[3];
	 *  size_t totalConstMem;
	 *  int major;
	 *  int minor;
	 *  int clockRate;
	 *  size_t textureAlignment;
	 *  int deviceOverlap;
	 *  int multiProcessorCount;
	 *  int kernelExecTimeoutEnabled;
	 *  int integrated;
	 *  int canMapHostMemory;
	 *  int computeMode;
	 *  int concurrentKernels;
	 *  int ECCEnabled;
	 *  int pciBusID;
	 *  int pciDeviceID;
	 *  int tccDriver;
	 * }
	 */
	/* the device query/selection (upstream's first part of setup_gpu) is the driver's setup_gpu_device(), run before
	 * the context creation and the ROI; impl_run copies the two limits used below into gpu_device_properties */

	/* define threads_per_block */
	if((MG_THREADS_PER_BLOCK_ON_COMM3>=1)&&
			(MG_THREADS_PER_BLOCK_ON_COMM3<=gpu_device_properties.maxThreadsPerBlock)){
		threads_per_block_on_comm3 = MG_THREADS_PER_BLOCK_ON_COMM3;
	}else{
		threads_per_block_on_comm3 = gpu_device_properties.warpSize;
	}	

	if((MG_THREADS_PER_BLOCK_ON_INTERP>=1)&&
			(MG_THREADS_PER_BLOCK_ON_INTERP<=gpu_device_properties.maxThreadsPerBlock)){
		threads_per_block_on_interp = MG_THREADS_PER_BLOCK_ON_INTERP;
	}else{
		threads_per_block_on_interp = gpu_device_properties.warpSize;
	}	

	if((MG_THREADS_PER_BLOCK_ON_NORM2U3>=1)&&
			(MG_THREADS_PER_BLOCK_ON_NORM2U3<=gpu_device_properties.maxThreadsPerBlock)){
		threads_per_block_on_norm2u3 = MG_THREADS_PER_BLOCK_ON_NORM2U3;
	}else{
		threads_per_block_on_norm2u3 = gpu_device_properties.warpSize;
	}
	if((MG_THREADS_PER_BLOCK_ON_PSINV>=1)&&
			(MG_THREADS_PER_BLOCK_ON_PSINV<=gpu_device_properties.maxThreadsPerBlock)){
		threads_per_block_on_psinv = MG_THREADS_PER_BLOCK_ON_PSINV;
	}else{
		threads_per_block_on_psinv = gpu_device_properties.warpSize;
	}	
	if((MG_THREADS_PER_BLOCK_ON_RESID>=1)&&
			(MG_THREADS_PER_BLOCK_ON_RESID<=gpu_device_properties.maxThreadsPerBlock)){
		threads_per_block_on_resid = MG_THREADS_PER_BLOCK_ON_RESID;
	}else{
		threads_per_block_on_resid = gpu_device_properties.warpSize;
	}
	if((MG_THREADS_PER_BLOCK_ON_RPRJ3>=1)&&
			(MG_THREADS_PER_BLOCK_ON_RPRJ3<=gpu_device_properties.maxThreadsPerBlock)){
		threads_per_block_on_rprj3 = MG_THREADS_PER_BLOCK_ON_RPRJ3;
	}else{
		threads_per_block_on_rprj3 = gpu_device_properties.warpSize;
	}
	if((MG_THREADS_PER_BLOCK_ON_ZERO3>=1)&&
			(MG_THREADS_PER_BLOCK_ON_ZERO3<=gpu_device_properties.maxThreadsPerBlock)){
		threads_per_block_on_zero3 = MG_THREADS_PER_BLOCK_ON_ZERO3;
	}else{
		threads_per_block_on_zero3 = gpu_device_properties.warpSize;
	}	

	size_a_device=sizeof(double)*(4);
	size_c_device=sizeof(double)*(4);
	size_u_device=sizeof(double)*(NR);
	size_v_device=sizeof(double)*(NV);
	size_r_device=sizeof(double)*(NR);
	size_shared_data_on_interp=3*M*sizeof(double);
	size_shared_data_on_norm2u3=2*threads_per_block_on_norm2u3*sizeof(double);
	size_shared_data_on_psinv=2*M*sizeof(double);
	size_shared_data_on_resid=2*M*sizeof(double);
	size_shared_data_on_rprj3=2*M*sizeof(double);

	cudaMalloc(&a_device, size_a_device);
	cudaMalloc(&c_device, size_c_device);
	cudaMalloc(&u_device, size_u_device);
	cudaMalloc(&v_device, size_v_device);
	cudaMalloc(&r_device, size_r_device);
	cudaMemcpy(a_device, a, size_a_device, cudaMemcpyHostToDevice);
	cudaMemcpy(c_device, c, size_c_device, cudaMemcpyHostToDevice);
	cudaMemcpy(u_device, u, size_u_device, cudaMemcpyHostToDevice);
	cudaMemcpy(v_device, v, size_v_device, cudaMemcpyHostToDevice);
	cudaMemcpy(r_device, r, size_r_device, cudaMemcpyHostToDevice);		
}

static void zero3_gpu(double* z_device, 
		int n1, 
		int n2, 
		int n3){

	int threads_per_block = threads_per_block_on_zero3;
	int amount_of_work = n1*n2*n3;	
	int blocks_per_grid = (ceil((double)(amount_of_work)/(double)(threads_per_block)));

	zero3_gpu_kernel<<<blocks_per_grid, threads_per_block>>>(z_device,
			n1,
			n2,
			n3,
			amount_of_work);

}

__global__ void zero3_gpu_kernel(double* z, 
		int n1, 
		int n2, 
		int n3, 
		int amount_of_work){
	int thread_id=blockIdx.x*blockDim.x+threadIdx.x;
	if(thread_id>=(n1*n2*n3)){return;}
	z[thread_id]=0.0;
}
