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
 *      M. Yarrow
 *      C. Kuszmaul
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
 * cg, the implementation: the whole task between the driver's ROI markers (cuda/main.cu) -- the start vectors, the
 * GPU set-up (setup_gpu: launch configuration, allocation, uploads), the NITER outer iterations (conj_grad_gpu: one
 * conjugate gradient solve of 25 steps with its host-side reductions of the per-block partial sums; then x.z and z.z,
 * zeta and the normalization of z into x) and the per-iteration ||r|| and zeta into the output. Kernels, launch
 * configuration (npbparams.hpp CG_THREADS_PER_BLOCK_ON_KERNEL_*) and the order of the device and host steps are
 * upstream's; upstream's per-kernel PROFILING timers and the iteration printout (now the driver's, after the ROI) are
 * gone.
 */

#include "impl.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>

/* host vectors of the CG iteration (the start vectors are uploaded by setup_gpu) */
#if defined(DO_NOT_ALLOCATE_ARRAYS_WITH_DYNAMIC_MEMORY_AND_AS_SINGLE_DIMENSION)
static double x[NA+2];
static double z[NA+2];
static double p[NA+2];
static double q[NA+2];
static double r[NA+2];
#else
static double (*x)=(double*)malloc(sizeof(double)*(NA+2));
static double (*z)=(double*)malloc(sizeof(double)*(NA+2));
static double (*p)=(double*)malloc(sizeof(double)*(NA+2));
static double (*q)=(double*)malloc(sizeof(double)*(NA+2));
static double (*r)=(double*)malloc(sizeof(double)*(NA+2));
#endif
/* the whole matrix: NPB's column range, as the driver's firstcol / lastcol */
static const int firstcol = 0;
static const int lastcol = NA-1;
/* the matrix from the driver (Input), uploaded by setup_gpu */
static const int *colidx;
static const int *rowstr;
static const double *a;
/* the two device limits upstream's setup_gpu reads from cudaDeviceProp, filled from the Input (the driver queried
 * them before the ROI) */
static struct { int maxThreadsPerBlock; int warpSize; } gpu_device_properties;
/* gpu variables */
int* colidx_device;
int* rowstr_device;
double* a_device;
double* p_device;
double* q_device;
double* r_device;
double* x_device;
double* z_device;
double* rho_device;
double* d_device;
double* alpha_device;
double* beta_device;
double* sum_device;
double* norm_temp1_device;
double* norm_temp2_device;
double* global_data;
double* global_data_two;
double* global_data_device;
double* global_data_two_device;
double global_data_reduce;
double global_data_two_reduce;
size_t global_data_elements;
size_t size_global_data;
size_t size_colidx_device;
size_t size_rowstr_device;
size_t size_iv_device;
size_t size_arow_device;
size_t size_acol_device;
size_t size_aelt_device;
size_t size_a_device;
size_t size_x_device;
size_t size_z_device;
size_t size_p_device;
size_t size_q_device;
size_t size_r_device;
size_t size_rho_device;
size_t size_d_device;
size_t size_alpha_device;
size_t size_beta_device;
size_t size_sum_device;
size_t size_norm_temp1_device;
size_t size_norm_temp2_device;
int blocks_per_grid_on_kernel_one;
int blocks_per_grid_on_kernel_two;
int blocks_per_grid_on_kernel_three;
int blocks_per_grid_on_kernel_four;
int blocks_per_grid_on_kernel_five;
int blocks_per_grid_on_kernel_six;
int blocks_per_grid_on_kernel_seven;
int blocks_per_grid_on_kernel_eight;
int blocks_per_grid_on_kernel_nine;
int blocks_per_grid_on_kernel_ten;
int blocks_per_grid_on_kernel_eleven;
int threads_per_block_on_kernel_one;
int threads_per_block_on_kernel_two;
int threads_per_block_on_kernel_three;
int threads_per_block_on_kernel_four;
int threads_per_block_on_kernel_five;
int threads_per_block_on_kernel_six;
int threads_per_block_on_kernel_seven;
int threads_per_block_on_kernel_eight;
int threads_per_block_on_kernel_nine;
int threads_per_block_on_kernel_ten;
int threads_per_block_on_kernel_eleven;
size_t size_shared_data_on_kernel_one;
size_t size_shared_data_on_kernel_two;
size_t size_shared_data_on_kernel_three;
size_t size_shared_data_on_kernel_four;
size_t size_shared_data_on_kernel_five;
size_t size_shared_data_on_kernel_six;
size_t size_shared_data_on_kernel_seven;
size_t size_shared_data_on_kernel_eight;
size_t size_shared_data_on_kernel_nine;
size_t size_shared_data_on_kernel_ten;
size_t size_shared_data_on_kernel_eleven;
size_t size_reduce_memory_on_kernel_one;
size_t size_reduce_memory_on_kernel_two;
size_t size_reduce_memory_on_kernel_three;
size_t size_reduce_memory_on_kernel_four;
size_t size_reduce_memory_on_kernel_five;
size_t size_reduce_memory_on_kernel_six;
size_t size_reduce_memory_on_kernel_seven;
size_t size_reduce_memory_on_kernel_eight;
size_t size_reduce_memory_on_kernel_nine;
size_t size_reduce_memory_on_kernel_ten;
size_t size_reduce_memory_on_kernel_eleven;
extern __shared__ double extern_share_data[];

/* function prototypes */
static void conj_grad_gpu(double* rnorm);
static void gpu_kernel_one();
__global__ void gpu_kernel_one(double p[], 
		double q[], 
		double r[], 
		double x[], 
		double z[]);
static void gpu_kernel_two(double* rho_host);
__global__ void gpu_kernel_two(double r[],
		double* rho, 
		double global_data[]);
static void gpu_kernel_three();
__global__ void gpu_kernel_three(int colidx[], 
		int rowstr[], 
		double a[], 
		double p[], 
		double q[]);
static void gpu_kernel_four(double* d_host);
__global__ void gpu_kernel_four(double* d, 
		double* p, 
		double* q, 
		double global_data[]);
static void gpu_kernel_five(double alpha_host);
__global__ void gpu_kernel_five_1(double alpha, 
		double* p, 
		double* z);
__global__ void gpu_kernel_five_2(double alpha, 
		double* q, 
		double* r);
static void gpu_kernel_six(double* rho_host);
__global__ void gpu_kernel_six(double r[],
		double global_data[]);
static void gpu_kernel_seven(double beta_host);
__global__ void gpu_kernel_seven(double beta, 
		double* p, 
		double* r);
static void gpu_kernel_eight();
__global__ void gpu_kernel_eight(int colidx[], 
		int rowstr[], 
		double a[], 
		double r[], 
		double* z);
static void gpu_kernel_nine(double* sum_host);
__global__ void gpu_kernel_nine(double r[],
		double x[], 
		double* sum, 
		double global_data[]);
static void gpu_kernel_ten(double* norm_temp1, 
		double* norm_temp2);
__global__ void gpu_kernel_ten_1(double* norm_temp, 
		double x[], 
		double z[]);
__global__ void gpu_kernel_ten_2(double* norm_temp, 
		double x[], 
		double z[]);
static void gpu_kernel_eleven(double norm_temp2);
__global__ void gpu_kernel_eleven(double norm_temp2, 
		double x[], 
		double z[]);
static void release_gpu();
static void setup_gpu();

void impl_run(const Input &in, Output &out){
	int i, j, it;
	double zeta;
	double rnorm;
	double norm_temp1, norm_temp2;

	colidx = in.colidx;
	rowstr = in.rowstr;
	a = in.a;
	gpu_device_properties.maxThreadsPerBlock = in.max_threads_per_block;
	gpu_device_properties.warpSize = in.warp_size;

	/* set starting vector to (1, 1, .... 1) */
	for(i = 0; i < NA+1; i++){
		x[i] = 1.0;
	}
	for(j = 0; j<lastcol-firstcol+1; j++){
		q[j] = 0.0;
		z[j] = 0.0;
		r[j] = 0.0;
		p[j] = 0.0;
	}
	zeta = 0.0;

	setup_gpu();

	/*
	 * --------------------------------------------------------------------
	 * ---->
	 * main iteration for inverse power method
	 * ---->
	 * --------------------------------------------------------------------
	 */
	for(it = 1; it <= NITER; it++){
		/* the call to the conjugate gradient routine */
		conj_grad_gpu(&rnorm);

		/*
		 * --------------------------------------------------------------------
		 * zeta = shift + 1/(x.z)
		 * so, first: (x.z)
		 * also, find norm of z
		 * so, first: (z.z)
		 * --------------------------------------------------------------------
		 */
		gpu_kernel_ten(&norm_temp1, &norm_temp2);
		norm_temp2 = 1.0 / sqrt(norm_temp2);
		zeta = SHIFT + 1.0 / norm_temp1;
		/* upstream printed ||r|| and zeta here; the driver prints them from the output after the ROI */
		out.rnorm[it-1] = rnorm;
		out.zeta[it-1] = zeta;

		/* normalize z to obtain x */
		gpu_kernel_eleven(norm_temp2);
	} /* end of main iter inv pow meth */
}

void impl_release(){
	release_gpu();
}

static void conj_grad_gpu(double* rnorm){
	double d, sum, rho, rho0, alpha, beta;
	int cgit, cgitmax = 25;

	/* initialize the CG algorithm */
	gpu_kernel_one();

	/* rho = r.r - now, obtain the norm of r: first, sum squares of r elements locally */
	gpu_kernel_two(&rho);

	/* the conj grad iteration loop */
	for(cgit = 1; cgit <= cgitmax; cgit++){
		/* q = A.p */
		gpu_kernel_three();

		/* obtain p.q */
		gpu_kernel_four(&d);

		alpha = rho / d;

		/* save a temporary of rho */
		rho0 = rho;

		/* obtain (z = z + alpha*p) and (r = r - alpha*q) */
		gpu_kernel_five(alpha);

		/* rho = r.r - now, obtain the norm of r: first, sum squares of r elements locally */
		gpu_kernel_six(&rho);

		/* obtain beta */
		beta = rho / rho0;

		/* p = r + beta*p */
		gpu_kernel_seven(beta);
	} /* end of do cgit=1, cgitmax */

	/* compute residual norm explicitly:  ||r|| = ||x - A.z|| */
	gpu_kernel_eight();

	/* at this point, r contains A.z */
	gpu_kernel_nine(&sum);

	*rnorm = sqrt(sum);
}

static void gpu_kernel_one(){   
	gpu_kernel_one<<<blocks_per_grid_on_kernel_one,
		threads_per_block_on_kernel_one>>>(
				p_device, 
				q_device, 
				r_device, 
				x_device, 
				z_device);
}

__global__ void gpu_kernel_one(double p[], 
		double q[], 
		double r[], 
		double x[], 
		double z[]){
	int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
	if(thread_id >= NA){return;}
	q[thread_id] = 0.0;
	z[thread_id] = 0.0;
	double x_value = x[thread_id];
	r[thread_id] = x_value;
	p[thread_id] = x_value;
}

static void gpu_kernel_two(double* rho_host){  
	gpu_kernel_two<<<blocks_per_grid_on_kernel_two,
		threads_per_block_on_kernel_two,
		size_shared_data_on_kernel_two>>>(
				r_device, 
				rho_device, 
				global_data_device);
	global_data_reduce=0.0; 
	cudaMemcpy(global_data, global_data_device, size_reduce_memory_on_kernel_two, cudaMemcpyDeviceToHost);	
	for(int i=0; i<blocks_per_grid_on_kernel_two; i++){global_data_reduce+=global_data[i];}
	*rho_host=global_data_reduce;
}

__global__ void gpu_kernel_two(double r[],
		double* rho, 
		double global_data[]){
	double* share_data = (double*)extern_share_data;

	int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
	int local_id = threadIdx.x;

	share_data[local_id] = 0.0;

	if(thread_id >= NA){return;}

	double r_value = r[thread_id];
	share_data[local_id] = r_value * r_value;

	__syncthreads();
	for(int i=blockDim.x/2; i>0; i>>=1){
		if(local_id<i){share_data[local_id]+=share_data[local_id+i];}
		__syncthreads();
	}
	if(local_id==0){global_data[blockIdx.x]=share_data[0];}
}

static void gpu_kernel_three(){
	gpu_kernel_three<<<blocks_per_grid_on_kernel_three,
		threads_per_block_on_kernel_three,
		size_shared_data_on_kernel_three>>>(
				colidx_device,
				rowstr_device,
				a_device,
				p_device,
				q_device);
}

__global__ void gpu_kernel_three(int colidx[], 
		int rowstr[], 
		double a[], 
		double p[], 
		double q[]){
	double* share_data = (double*)extern_share_data;

	int j = (int) ((blockIdx.x*blockDim.x+threadIdx.x) / blockDim.x);
	int local_id = threadIdx.x;

	int begin = rowstr[j];
	int end = rowstr[j+1];
	double sum = 0.0;
	for(int k=begin+local_id; k<end; k+=blockDim.x){
		sum = sum + a[k]*p[colidx[k]];
	}
	share_data[local_id] = sum;

	__syncthreads();
	for(int i=blockDim.x/2; i>0; i>>=1){
		if(local_id<i){share_data[local_id]+=share_data[local_id+i];}
		__syncthreads();
	}
	if(local_id==0){q[j]=share_data[0];}
}

static void gpu_kernel_four(double* d_host){   
	gpu_kernel_four<<<blocks_per_grid_on_kernel_four,
		threads_per_block_on_kernel_four,
		size_shared_data_on_kernel_four>>>(
				d_device, 
				p_device,
				q_device,
				global_data_device);
	global_data_reduce=0.0; 
	cudaMemcpy(global_data, global_data_device, size_reduce_memory_on_kernel_four, cudaMemcpyDeviceToHost);
	for(int i=0; i<blocks_per_grid_on_kernel_four; i++){global_data_reduce+=global_data[i];}
	*d_host=global_data_reduce;
}

__global__ void gpu_kernel_four(double* d, 
		double* p, 
		double* q, 
		double global_data[]){
	double* share_data = (double*)extern_share_data; 

	int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
	int local_id = threadIdx.x;

	share_data[local_id] = 0.0;

	if(thread_id >= NA){return;}

	share_data[threadIdx.x] = p[thread_id] * q[thread_id];

	__syncthreads();
	for(int i=blockDim.x/2; i>0; i>>=1){
		if(local_id<i){share_data[local_id]+=share_data[local_id+i];}
		__syncthreads();
	}
	if(local_id==0){global_data[blockIdx.x]=share_data[0];}
}

static void gpu_kernel_five(double alpha_host){
	gpu_kernel_five_1<<<blocks_per_grid_on_kernel_five,
		threads_per_block_on_kernel_five>>>(
				alpha_host,
				p_device,
				z_device);
	gpu_kernel_five_2<<<blocks_per_grid_on_kernel_five,
		threads_per_block_on_kernel_five>>>(
				alpha_host,
				q_device,
				r_device);
} 

__global__ void gpu_kernel_five_1(double alpha, 
		double* p, 
		double* z){
	int j = blockIdx.x * blockDim.x + threadIdx.x;
	if(j >= NA){return;}
	z[j] += alpha * p[j];
}

__global__ void gpu_kernel_five_2(double alpha, 
		double* q, 
		double* r){
	int j = blockIdx.x * blockDim.x + threadIdx.x;
	if(j >= NA){return;}
	r[j] -= alpha * q[j];
}

static void gpu_kernel_six(double* rho_host){
	gpu_kernel_six<<<blocks_per_grid_on_kernel_six,
		threads_per_block_on_kernel_six,
		size_shared_data_on_kernel_six>>>(
				r_device, 
				global_data_device);
	global_data_reduce=0.0;
	cudaMemcpy(global_data, global_data_device, size_reduce_memory_on_kernel_six, cudaMemcpyDeviceToHost);
	for(int i=0; i<blocks_per_grid_on_kernel_six; i++){global_data_reduce+=global_data[i];}
	*rho_host=global_data_reduce;
} 

__global__ void gpu_kernel_six(double r[], 
		double global_data[]){
	double* share_data = (double*)extern_share_data;
	int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
	int local_id = threadIdx.x;
	share_data[local_id] = 0.0;
	if(thread_id >= NA){return;}
	double r_value = r[thread_id];
	share_data[local_id] = r_value * r_value;
	__syncthreads();
	for(int i=blockDim.x/2; i>0; i>>=1){
		if(local_id<i){share_data[local_id]+=share_data[local_id+i];}
		__syncthreads();
	}
	if(local_id==0){global_data[blockIdx.x]=share_data[0];}
}

static void gpu_kernel_seven(double beta_host){
	gpu_kernel_seven<<<blocks_per_grid_on_kernel_seven,
		threads_per_block_on_kernel_seven>>>(
				beta_host,
				p_device,
				r_device);
}

__global__ void gpu_kernel_seven(double beta, 
		double* p, 
		double* r){
	int j = blockIdx.x * blockDim.x + threadIdx.x;
	if(j >= NA){return;}
	p[j] = r[j] + beta*p[j];
}

static void gpu_kernel_eight(){
	gpu_kernel_eight<<<blocks_per_grid_on_kernel_eight,
		threads_per_block_on_kernel_eight,
		size_shared_data_on_kernel_eight>>>(
				colidx_device, 
				rowstr_device, 
				a_device, 
				r_device, 
				z_device);
}

__global__ void gpu_kernel_eight(int colidx[], 
		int rowstr[], 
		double a[], 
		double r[], 
		double* z){
	double* share_data = (double*)extern_share_data;

	int j = (int) ((blockIdx.x*blockDim.x+threadIdx.x) / blockDim.x);
	int local_id = threadIdx.x;

	int begin = rowstr[j];
	int end = rowstr[j+1];
	double sum = 0.0;
	for(int k=begin+local_id; k<end; k+=blockDim.x){
		sum = sum + a[k]*z[colidx[k]];
	}
	share_data[local_id] = sum;

	__syncthreads();
	for(int i=blockDim.x/2; i>0; i>>=1){
		if(local_id<i){share_data[local_id]+=share_data[local_id+i];}
		__syncthreads();
	}
	if(local_id==0){r[j]=share_data[0];}
}

static void gpu_kernel_nine(double* sum_host){ 
	gpu_kernel_nine<<<blocks_per_grid_on_kernel_nine,
		threads_per_block_on_kernel_nine,
		size_shared_data_on_kernel_nine>>>(
				r_device, 
				x_device, 
				sum_device,
				global_data_device);
	global_data_reduce=0.0;
	cudaMemcpy(global_data, global_data_device, size_reduce_memory_on_kernel_nine, cudaMemcpyDeviceToHost);
	for(int i=0; i<blocks_per_grid_on_kernel_nine; i++){global_data_reduce+=global_data[i];}
	*sum_host=global_data_reduce;
}

__global__ void gpu_kernel_nine(double r[], double x[], double* sum, double global_data[]){
	double* share_data = (double*)extern_share_data;

	int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
	int local_id = threadIdx.x;

	share_data[local_id] = 0.0;

	if(thread_id >= NA){return;}

	share_data[local_id] = x[thread_id] - r[thread_id];
	share_data[local_id] = share_data[local_id] * share_data[local_id];

	__syncthreads();
	for(int i=blockDim.x/2; i>0; i>>=1) {
		if(local_id<i){share_data[local_id]+=share_data[local_id+i];}
		__syncthreads();
	}
	if(local_id==0){global_data[blockIdx.x]=share_data[0];}
}

static void gpu_kernel_ten(double* norm_temp1, 
		double* norm_temp2){
	gpu_kernel_ten_1<<<blocks_per_grid_on_kernel_ten,threads_per_block_on_kernel_ten,size_shared_data_on_kernel_ten>>>(global_data_device,x_device,z_device);
	gpu_kernel_ten_2<<<blocks_per_grid_on_kernel_ten,threads_per_block_on_kernel_ten,size_shared_data_on_kernel_ten>>>(global_data_two_device,x_device,z_device);

	global_data_reduce=0.0; 
	global_data_two_reduce=0.0; 
	cudaMemcpy(global_data, global_data_device, size_reduce_memory_on_kernel_ten, cudaMemcpyDeviceToHost);
	cudaMemcpy(global_data_two, global_data_two_device, size_reduce_memory_on_kernel_ten, cudaMemcpyDeviceToHost);

	for(int i=0; i<blocks_per_grid_on_kernel_ten; i++){global_data_reduce+=global_data[i];global_data_two_reduce+=global_data_two[i];}
	*norm_temp1=global_data_reduce;
	*norm_temp2=global_data_two_reduce;
}

__global__ void gpu_kernel_ten_1(double* norm_temp, 
		double x[], 
		double z[]){
	double* share_data = (double*)extern_share_data;	  

	int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
	int local_id = threadIdx.x;	  

	share_data[threadIdx.x] = 0.0;

	if(thread_id >= NA){return;}	 

	share_data[threadIdx.x] = x[thread_id]*z[thread_id];

	__syncthreads();
	for(int i=blockDim.x/2; i>0; i>>=1){
		if(local_id<i){share_data[local_id]+=share_data[local_id+i];}
		__syncthreads();
	}
	if(local_id==0){norm_temp[blockIdx.x]=share_data[0];}
}

__global__ void gpu_kernel_ten_2(double* norm_temp, 
		double x[], 
		double z[]){
	double* share_data = (double*)extern_share_data;

	int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
	int local_id = threadIdx.x;

	share_data[threadIdx.x] = 0.0;

	if(thread_id >= NA){return;}

	share_data[threadIdx.x] = z[thread_id]*z[thread_id];

	__syncthreads();
	for(int i=blockDim.x/2; i>0; i>>=1){
		if(local_id<i){share_data[local_id]+=share_data[local_id+i];}
		__syncthreads();
	}
	if(local_id==0){norm_temp[blockIdx.x]=share_data[0];}
}

static void gpu_kernel_eleven(double norm_temp2){   
	gpu_kernel_eleven<<<blocks_per_grid_on_kernel_eleven,
		threads_per_block_on_kernel_eleven>>>(
				norm_temp2,
				x_device,
				z_device);
}

__global__ void gpu_kernel_eleven(double norm_temp2, double x[], double z[]){
	int j = blockIdx.x * blockDim.x + threadIdx.x;
	if(j >= NA){return;}
	x[j]=norm_temp2*z[j];
}


static void release_gpu(){
	cudaFree(colidx_device);
	cudaFree(rowstr_device);
	cudaFree(a_device);
	cudaFree(p_device);
	cudaFree(q_device);
	cudaFree(r_device);
	cudaFree(x_device);
	cudaFree(z_device);
	cudaFree(rho_device);
	cudaFree(d_device);
	cudaFree(alpha_device);
	cudaFree(beta_device);
	cudaFree(sum_device);
	cudaFree(norm_temp1_device);
	cudaFree(norm_temp2_device);
	cudaFree(global_data_device);
	cudaFree(global_data_two_device);
}

static void setup_gpu(){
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
	if((CG_THREADS_PER_BLOCK_ON_KERNEL_ONE>=1)&&
			(CG_THREADS_PER_BLOCK_ON_KERNEL_ONE<=gpu_device_properties.maxThreadsPerBlock)){
		threads_per_block_on_kernel_one = CG_THREADS_PER_BLOCK_ON_KERNEL_ONE;
	}
	else{
		threads_per_block_on_kernel_one = gpu_device_properties.warpSize;
	}
	if((CG_THREADS_PER_BLOCK_ON_KERNEL_TWO>=1)&&
			(CG_THREADS_PER_BLOCK_ON_KERNEL_TWO<=gpu_device_properties.maxThreadsPerBlock)){
		threads_per_block_on_kernel_two = CG_THREADS_PER_BLOCK_ON_KERNEL_TWO;
	}
	else{
		threads_per_block_on_kernel_two = gpu_device_properties.warpSize;
	}
	if((CG_THREADS_PER_BLOCK_ON_KERNEL_THREE>=1)&&
			(CG_THREADS_PER_BLOCK_ON_KERNEL_THREE<=gpu_device_properties.maxThreadsPerBlock)){
		threads_per_block_on_kernel_three = CG_THREADS_PER_BLOCK_ON_KERNEL_THREE;
	}
	else{
		threads_per_block_on_kernel_three = gpu_device_properties.warpSize;
	}	
	if((CG_THREADS_PER_BLOCK_ON_KERNEL_FOUR>=1)&&
			(CG_THREADS_PER_BLOCK_ON_KERNEL_FOUR<=gpu_device_properties.maxThreadsPerBlock)){
		threads_per_block_on_kernel_four = CG_THREADS_PER_BLOCK_ON_KERNEL_FOUR;
	}
	else{
		threads_per_block_on_kernel_four = gpu_device_properties.warpSize;
	}
	if((CG_THREADS_PER_BLOCK_ON_KERNEL_FIVE>=1)&&
			(CG_THREADS_PER_BLOCK_ON_KERNEL_FIVE<=gpu_device_properties.maxThreadsPerBlock)){
		threads_per_block_on_kernel_five = CG_THREADS_PER_BLOCK_ON_KERNEL_FIVE;
	}
	else{
		threads_per_block_on_kernel_five = gpu_device_properties.warpSize;
	}
	if((CG_THREADS_PER_BLOCK_ON_KERNEL_SIX>=1)&&
			(CG_THREADS_PER_BLOCK_ON_KERNEL_SIX<=gpu_device_properties.maxThreadsPerBlock)){
		threads_per_block_on_kernel_six = CG_THREADS_PER_BLOCK_ON_KERNEL_SIX;
	}
	else{
		threads_per_block_on_kernel_six = gpu_device_properties.warpSize;
	}
	if((CG_THREADS_PER_BLOCK_ON_KERNEL_SEVEN>=1)&&
			(CG_THREADS_PER_BLOCK_ON_KERNEL_SEVEN<=gpu_device_properties.maxThreadsPerBlock)){
		threads_per_block_on_kernel_seven = CG_THREADS_PER_BLOCK_ON_KERNEL_SEVEN;
	}
	else{
		threads_per_block_on_kernel_seven = gpu_device_properties.warpSize;
	}
	if((CG_THREADS_PER_BLOCK_ON_KERNEL_EIGHT>=1)&&
			(CG_THREADS_PER_BLOCK_ON_KERNEL_EIGHT<=gpu_device_properties.maxThreadsPerBlock)){
		threads_per_block_on_kernel_eight = CG_THREADS_PER_BLOCK_ON_KERNEL_EIGHT;
	}
	else{
		threads_per_block_on_kernel_eight = gpu_device_properties.warpSize;
	}
	if((CG_THREADS_PER_BLOCK_ON_KERNEL_NINE>=1)&&
			(CG_THREADS_PER_BLOCK_ON_KERNEL_NINE<=gpu_device_properties.maxThreadsPerBlock)){
		threads_per_block_on_kernel_nine = CG_THREADS_PER_BLOCK_ON_KERNEL_NINE;
	}
	else{
		threads_per_block_on_kernel_nine=gpu_device_properties.warpSize;
	}
	if((CG_THREADS_PER_BLOCK_ON_KERNEL_TEN>=1)&&
			(CG_THREADS_PER_BLOCK_ON_KERNEL_TEN<=gpu_device_properties.maxThreadsPerBlock)){
		threads_per_block_on_kernel_ten = CG_THREADS_PER_BLOCK_ON_KERNEL_TEN;
	}
	else{
		threads_per_block_on_kernel_ten=gpu_device_properties.warpSize;
	}
	if((CG_THREADS_PER_BLOCK_ON_KERNEL_ELEVEN>=1)&&
			(CG_THREADS_PER_BLOCK_ON_KERNEL_ELEVEN<=gpu_device_properties.maxThreadsPerBlock)){
		threads_per_block_on_kernel_eleven = CG_THREADS_PER_BLOCK_ON_KERNEL_ELEVEN;
	}
	else{
		threads_per_block_on_kernel_eleven = gpu_device_properties.warpSize;
	}	

	blocks_per_grid_on_kernel_one=(ceil((double)NA/(double)threads_per_block_on_kernel_one));
	blocks_per_grid_on_kernel_two=(ceil((double)NA/(double)threads_per_block_on_kernel_two));   
	blocks_per_grid_on_kernel_three=NA;
	blocks_per_grid_on_kernel_four=(ceil((double)NA/(double)threads_per_block_on_kernel_four));
	blocks_per_grid_on_kernel_five=(ceil((double)NA/(double)threads_per_block_on_kernel_five));
	blocks_per_grid_on_kernel_six=(ceil((double)NA/(double)threads_per_block_on_kernel_six));
	blocks_per_grid_on_kernel_seven=(ceil((double)NA/threads_per_block_on_kernel_seven));
	blocks_per_grid_on_kernel_eight=NA;
	blocks_per_grid_on_kernel_nine=(ceil((double)NA/(double)threads_per_block_on_kernel_nine));
	blocks_per_grid_on_kernel_ten=(ceil((double)NA/(double)threads_per_block_on_kernel_ten));
	blocks_per_grid_on_kernel_eleven=(ceil((double)NA/(double)threads_per_block_on_kernel_eleven));

	global_data_elements=ceil(double(NA)/double(gpu_device_properties.warpSize));

	size_global_data=global_data_elements*sizeof(double);
	size_colidx_device=NZ*sizeof(int);
	size_rowstr_device=(NA+1)*sizeof(int);
	size_iv_device=NA*sizeof(int);
	size_arow_device=NA*sizeof(int);
	size_acol_device=NAZ*sizeof(int);
	size_aelt_device=NAZ*sizeof(double);
	size_a_device=NZ*sizeof(double);
	size_x_device=(NA+2)*sizeof(double);
	size_z_device=(NA+2)*sizeof(double);
	size_p_device=(NA+2)*sizeof(double);
	size_q_device=(NA+2)*sizeof(double);
	size_r_device=(NA+2)*sizeof(double);
	size_rho_device=sizeof(double);
	size_d_device=sizeof(double);
	size_alpha_device=sizeof(double);
	size_beta_device=sizeof(double);
	size_sum_device=sizeof(double);
	size_norm_temp1_device=sizeof(double);
	size_norm_temp2_device=sizeof(double);

	global_data=(double*)malloc(size_global_data);
	global_data_two=(double*)malloc(size_global_data);	

	cudaMalloc(&colidx_device, size_colidx_device);
	cudaMalloc(&rowstr_device, size_rowstr_device);
	cudaMalloc(&a_device, size_a_device);
	cudaMalloc(&p_device, size_p_device);
	cudaMalloc(&q_device, size_q_device);
	cudaMalloc(&r_device, size_r_device);
	cudaMalloc(&x_device, size_x_device);
	cudaMalloc(&z_device, size_z_device);
	cudaMalloc(&rho_device, size_rho_device);
	cudaMalloc(&d_device, size_d_device);
	cudaMalloc(&alpha_device, size_alpha_device);
	cudaMalloc(&beta_device, size_beta_device);
	cudaMalloc(&sum_device, size_sum_device);
	cudaMalloc(&norm_temp1_device, size_norm_temp1_device);
	cudaMalloc(&norm_temp2_device, size_norm_temp2_device);
	cudaMalloc(&global_data_device, size_global_data);
	cudaMalloc(&global_data_two_device, size_global_data);

	cudaMemcpy(colidx_device, colidx, size_colidx_device, cudaMemcpyHostToDevice);
	cudaMemcpy(rowstr_device, rowstr, size_rowstr_device, cudaMemcpyHostToDevice);
	cudaMemcpy(a_device, a, size_a_device, cudaMemcpyHostToDevice);
	cudaMemcpy(p_device, p, size_p_device, cudaMemcpyHostToDevice);
	cudaMemcpy(q_device, q, size_q_device, cudaMemcpyHostToDevice);
	cudaMemcpy(r_device, r, size_r_device, cudaMemcpyHostToDevice);
	cudaMemcpy(x_device, x, size_x_device, cudaMemcpyHostToDevice);
	cudaMemcpy(z_device, z, size_z_device, cudaMemcpyHostToDevice);	

	size_shared_data_on_kernel_one=threads_per_block_on_kernel_one*sizeof(double);
	size_shared_data_on_kernel_two=threads_per_block_on_kernel_two*sizeof(double);
	size_shared_data_on_kernel_three=threads_per_block_on_kernel_three*sizeof(double);
	size_shared_data_on_kernel_four=threads_per_block_on_kernel_four*sizeof(double);
	size_shared_data_on_kernel_five=threads_per_block_on_kernel_five*sizeof(double);
	size_shared_data_on_kernel_six=threads_per_block_on_kernel_six*sizeof(double);
	size_shared_data_on_kernel_seven=threads_per_block_on_kernel_seven*sizeof(double);
	size_shared_data_on_kernel_eight=threads_per_block_on_kernel_eight*sizeof(double);
	size_shared_data_on_kernel_nine=threads_per_block_on_kernel_nine*sizeof(double);
	size_shared_data_on_kernel_ten=threads_per_block_on_kernel_ten*sizeof(double);
	size_shared_data_on_kernel_eleven=threads_per_block_on_kernel_eleven*sizeof(double);

	size_reduce_memory_on_kernel_one=blocks_per_grid_on_kernel_one*sizeof(double);
	size_reduce_memory_on_kernel_two=blocks_per_grid_on_kernel_two*sizeof(double);
	size_reduce_memory_on_kernel_three=blocks_per_grid_on_kernel_three*sizeof(double);
	size_reduce_memory_on_kernel_four=blocks_per_grid_on_kernel_four*sizeof(double);
	size_reduce_memory_on_kernel_five=blocks_per_grid_on_kernel_five*sizeof(double);
	size_reduce_memory_on_kernel_six=blocks_per_grid_on_kernel_six*sizeof(double);
	size_reduce_memory_on_kernel_seven=blocks_per_grid_on_kernel_seven*sizeof(double);
	size_reduce_memory_on_kernel_eight=blocks_per_grid_on_kernel_eight*sizeof(double);
	size_reduce_memory_on_kernel_nine=blocks_per_grid_on_kernel_nine*sizeof(double);
	size_reduce_memory_on_kernel_ten=blocks_per_grid_on_kernel_ten*sizeof(double);
	size_reduce_memory_on_kernel_eleven=blocks_per_grid_on_kernel_eleven*sizeof(double);
}
