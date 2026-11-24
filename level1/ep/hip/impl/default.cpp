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
 *      P. O. Frederickson
 *      D. H. Bailey
 *      A. C. Woo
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
 * The hip version is a parallel implementation of the serial C++ version
 * hip version: https://github.com/GMAP/NPB-GPU/tree/master/hip
 *
 * Authors of the hip code:
 *      Gabriell Araujo <hexenoften@gmail.com>
 *
 * ------------------------------------------------------------------------------
 */

/*
 * ep, the implementation: the whole task between the driver's ROI markers (hip/main.cpp) -- the multiplier an of the
 * per-thread seeds (host randlc), the GPU set-up (setup_gpu: launch configuration, allocation), the one kernel (every
 * thread generates its NK = 2^MK pairs of uniform pseudorandom numbers from its own seed, in batches of
 * RECOMPUTATION, and tallies the gaussian deviates of the acceptance-rejection method into its block's counts and
 * sums), the copy of the per-block counts and sums to the host and their host reduction into q, sx, sy and gc.
 * Kernel, launch configuration (npbparams.hpp EP_THREADS_PER_BLOCK) and the order of the device and host steps are
 * upstream's; NPB's timer around the launch and upstream's PROFILING table are gone.
 */

#include "impl.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdlib>
/* the NPB definitions this implementation uses, as hip/npb.hpp has them (npb.hpp defines functions and
 * globals, so only the driver's translation unit includes it; randlc is linked from there) */
#if defined(USE_POW)
#define R23 pow(0.5, 23.0)
#define R46 (R23*R23)
#define T23 pow(2.0, 23.0)
#define T46 (T23*T23)
#else
#define R23 (0.5*0.5*0.5*0.5*0.5*0.5*0.5*0.5*0.5*0.5*0.5*0.5*0.5*0.5*0.5*0.5*0.5*0.5*0.5*0.5*0.5*0.5*0.5)
#define R46 (R23*R23)
#define T23 (2.0*2.0*2.0*2.0*2.0*2.0*2.0*2.0*2.0*2.0*2.0*2.0*2.0*2.0*2.0*2.0*2.0*2.0*2.0*2.0*2.0*2.0*2.0)
#define T46 (T23*T23)
#endif
#define max(a,b) (((a) > (b)) ? (a) : (b))
extern double randlc(double*, double);

#define	MK (16)
#define	MM (M - MK)
#define	NN (1 << MM)
#define	NK (1 << MK)
#define	A (1220703125.0)
#define	S (271828183.0)
#define NK_PLUS ((2*NK)+1)
#define RECOMPUTATION (128)

/* the two device limits upstream's setup_gpu reads from hipDeviceProp_t, filled from the Input (the driver queried
 * them before the ROI) */
static struct { int maxThreadsPerBlock; int warpSize; } gpu_device_properties;
/* gpu variables */
double* q_host;
double* q_device;
double* sx_host;
double* sx_device;
double* sy_host;
double* sy_device;
int threads_per_block;
int blocks_per_grid;
size_t size_q;
size_t size_sx;
size_t size_sy;

/* function declarations */
__global__ void gpu_kernel(double* q_device, 
		double* sx_device, 
		double* sy_device,
		double an);
__device__ double randlc_device(double* x, 
		double a);
static void release_gpu();
static void setup_gpu();
__device__ void vranlc_device(int n, 
		double* x_seed, 
		double a, 
		double* y);

void impl_run(const Input &in, Output &out){
	double t1;
	double sx, sy, an, gc;
	double *q = out.q;   /* the counts are reduced in place in the output */
	int i, block;

	gpu_device_properties.maxThreadsPerBlock = in.max_threads_per_block;
	gpu_device_properties.warpSize = in.warp_size;

	t1 = A;

	for(i=0; i<MK+1; i++){
		randlc(&t1, t1);
	}

	an = t1;
	gc = 0.0;
	sx = 0.0;
	sy = 0.0;

	for(i=0; i<NQ; i++){
		q[i] = 0.0;
	}

	setup_gpu();

	gpu_kernel<<<blocks_per_grid, 
		threads_per_block>>>(q_device,
				sx_device,
				sy_device,
				an);

	hipMemcpy(q_host, q_device, size_q, hipMemcpyDeviceToHost);
	hipMemcpy(sx_host, sx_device, size_sx, hipMemcpyDeviceToHost);
	hipMemcpy(sy_host, sy_device, size_sy, hipMemcpyDeviceToHost);

	for(block=0; block<blocks_per_grid; block++){
		for(i=0; i<NQ; i++){
			q[i]+=q_host[block*NQ+i];
		}
		sx+=sx_host[block];
		sy+=sy_host[block];
	}
	for(i=0; i<NQ; i++){
		gc+=q[i];
	}				

	out.sx = sx;
	out.sy = sy;
	out.gc = gc;
}

void impl_release(){
	release_gpu();
}

__global__ void gpu_kernel(double* q_global, 
		double* sx_global, 
		double* sy_global,
		double an){	
	double x_local[2*RECOMPUTATION];
	double q_local[NQ]; 
	double sx_local, sy_local;
	double t1, t2, t3, t4, x1, x2, seed;
	int i, ii, ik, kk, l;

	q_local[0]=0.0;
	q_local[1]=0.0;
	q_local[2]=0.0;
	q_local[3]=0.0;
	q_local[4]=0.0;
	q_local[5]=0.0;
	q_local[6]=0.0;
	q_local[7]=0.0;
	q_local[8]=0.0;
	q_local[9]=0.0;
	sx_local=0.0;
	sy_local=0.0;	

	kk=blockIdx.x*blockDim.x+threadIdx.x;

	if(kk>=NN){return;}

	t1=S;
	t2=an;

	/* find starting seed t1 for this kk */
	for(i=1; i<=100; i++){
		ik=kk/2;
		if((2*ik)!=kk){t3=randlc_device(&t1, t2);}
		if(ik==0){break;}
		t3=randlc_device(&t2, t2);
		kk=ik;
	} 

	seed=t1;
	for(ii=0; ii<NK; ii=ii+RECOMPUTATION){
		/* compute uniform pseudorandom numbers */
		vranlc_device(2*RECOMPUTATION, &seed, A, x_local);

		/*
		 * compute gaussian deviates by acceptance-rejection method and
		 * tally counts in concentric square annuli. this loop is not
		 * vectorizable.
		 */
		for(i=0; i<RECOMPUTATION; i++){
			x1=2.0*x_local[2*i]-1.0;
			x2=2.0*x_local[2*i+1]-1.0;
			t1=x1*x1+x2*x2;
			if(t1<=1.0){
				t2=sqrt(-2.0*log(t1)/t1);
				t3=(x1*t2);
				t4=(x2*t2);
				l=max(fabs(t3), fabs(t4));
				q_local[l]+=1.0;
				sx_local+=t3;
				sy_local+=t4;
			}
		}
	}

	atomicAdd(q_global+blockIdx.x*NQ+0, q_local[0]); 
	atomicAdd(q_global+blockIdx.x*NQ+1, q_local[1]); 
	atomicAdd(q_global+blockIdx.x*NQ+2, q_local[2]); 
	atomicAdd(q_global+blockIdx.x*NQ+3, q_local[3]); 
	atomicAdd(q_global+blockIdx.x*NQ+4, q_local[4]); 
	atomicAdd(q_global+blockIdx.x*NQ+5, q_local[5]); 
	atomicAdd(q_global+blockIdx.x*NQ+6, q_local[6]); 
	atomicAdd(q_global+blockIdx.x*NQ+7, q_local[7]); 
	atomicAdd(q_global+blockIdx.x*NQ+8, q_local[8]);
	atomicAdd(q_global+blockIdx.x*NQ+9, q_local[9]); 
	atomicAdd(sx_global+blockIdx.x, sx_local); 
	atomicAdd(sy_global+blockIdx.x, sy_local);
}

__device__ double randlc_device(double* x, 
		double a){
	double t1,t2,t3,t4,a1,a2,x1,x2,z;
	t1 = R23 * a;
	a1 = (int)t1;
	a2 = a - T23 * a1;
	t1 = R23 * (*x);
	x1 = (int)t1;
	x2 = (*x) - T23 * x1;
	t1 = a1 * x2 + a2 * x1;
	t2 = (int)(R23 * t1);
	z = t1 - T23 * t2;
	t3 = T23 * z + a2 * x2;
	t4 = (int)(R46 * t3);
	(*x) = t3 - T46 * t4;
	return (R46 * (*x));
}

static void release_gpu(){
	hipFree(q_device);
	hipFree(sx_device);
	hipFree(sy_device);
}

static void setup_gpu(){
	/*
	 * struct hipDeviceProp{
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
	if((EP_THREADS_PER_BLOCK>=1)&&
			(EP_THREADS_PER_BLOCK<=gpu_device_properties.maxThreadsPerBlock)){
		threads_per_block = EP_THREADS_PER_BLOCK;
	}else{
		threads_per_block = gpu_device_properties.warpSize;
	}	

	blocks_per_grid = (ceil((double)NN/(double)threads_per_block));

	size_q = blocks_per_grid * NQ * sizeof(double);
	size_sx = blocks_per_grid * sizeof(double);
	size_sy = blocks_per_grid * sizeof(double);

	q_host=(double*)malloc(size_q);	
	sx_host=(double*)malloc(size_sx);
	sy_host=(double*)malloc(size_sy);

	hipMalloc(&q_device, size_q);
	hipMalloc(&sx_device, size_sx);
	hipMalloc(&sy_device, size_sy);
	/* [HPC-Performance-AI fix] the kernel atomicAdd-s its partial sums into q/sx/sy: zero them after the allocation
	 * (upstream relied on a fresh allocation reading 0, as ft did with sums_device) */
	hipMemset(q_device, 0, size_q);
	hipMemset(sx_device, 0, size_sx);
	hipMemset(sy_device, 0, size_sy);
}

__device__ void vranlc_device(int n, 
		double* x_seed, 
		double a, 
		double* y){
	int i;
	double x,t1,t2,t3,t4,a1,a2,x1,x2,z;
	t1 = R23 * a;
	a1 = (int)t1;
	a2 = a - T23 * a1;
	x = *x_seed;
	for(i=0; i<n; i++){
		t1 = R23 * x;
		x1 = (int)t1;
		x2 = x - T23 * x1;
		t1 = a1 * x2 + a2 * x1;
		t2 = (int)(R23 * t1);
		z = t1 - T23 * t2;
		t3 = T23 * z + a2 * x2;
		t4 = (int)(R46 * t3);
		x = t3 - T46 * t4;
		y[i] = R46 * x;
	}
	*x_seed = x;
}
