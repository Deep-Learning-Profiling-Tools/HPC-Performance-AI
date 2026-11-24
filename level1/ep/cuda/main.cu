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
 * The CUDA version is a parallel implementation of the serial C++ version
 * CUDA version: https://github.com/GMAP/NPB-GPU/tree/master/CUDA
 *
 * Authors of the CUDA code:
 *      Gabriell Araujo <hexenoften@gmail.com>
 *
 * ------------------------------------------------------------------------------
 */

/*
 * ep: the frozen DRIVER. EP has no input data (NPB generates its random numbers inside the timed computation): the
 * driver queries and selects the device and creates its context, and times one call of the implementation
 * (cuda/impl/default.cu, interface cuda/impl/impl.h) as the region of interest; then the device-error check, the
 * verification of the sums against the class values and NPB's result report (c_print_results).
 */

#include "hpcperf_roi.h"
#include <cuda.h>
#include <cstring>
#include "npb-CPP.hpp"
#include "npbparams.hpp"
#include "impl/impl.h"

#define EPSILON (1.0e-8)

/* global variables */
#if defined(DO_NOT_ALLOCATE_ARRAYS_WITH_DYNAMIC_MEMORY_AND_AS_SINGLE_DIMENSION)
static double q[NQ];
#else
static double (*q)=(double*)malloc(sizeof(double)*(NQ));
#endif
int gpu_device_id;
int total_devices;
cudaDeviceProp gpu_device_properties;

/* function declarations */
static void setup_gpu_device();

/* ep */
int main(int argc, char** argv){
#if defined(DO_NOT_ALLOCATE_ARRAYS_WITH_DYNAMIC_MEMORY_AND_AS_SINGLE_DIMENSION)
	printf(" DO_NOT_ALLOCATE_ARRAYS_WITH_DYNAMIC_MEMORY_AND_AS_SINGLE_DIMENSION mode on\n");
#endif
	double Mops;
	double sx, sy, tm, gc;
	double sx_verify_value, sy_verify_value, sx_err, sy_err;
	int i, j, nit;
	boolean verified;
	char size[16];

	/*
	 * --------------------------------------------------------------------
	 * because the size of the problem is too large to store in a 32-bit
	 * integer for some classes, we put it into a string (for printing).
	 * have to strip off the decimal point put in there by the floating
	 * point print statement (internal file)
	 * --------------------------------------------------------------------
	 */    
	sprintf(size, "%15.0f", pow(2.0, M+1));
	j = 14;
	if(size[j]=='.'){j--;}
	size[j+1] = '\0';
	printf("\n\n NAS Parallel Benchmarks 4.1 CUDA C++ version - EP Benchmark\n\n");
	printf(" Number of random numbers generated: %15s\n", size);

	verified = FALSE;

	setup_gpu_device();  // tools/timing: the input-independent device query/selection of NPB's setup_gpu, before the context and the ROI

	/* output: the counts q and the sums, poisoned (all-ones bytes, NaN) before the ROI so that an implementation
	 * that does not write them fails the verification instead of passing on stale memory */
	double poison;
	memset(&poison, 0xFF, sizeof(double));
	memset(q, 0xFF, sizeof(double)*NQ);
	Input in = {gpu_device_properties.maxThreadsPerBlock, gpu_device_properties.warpSize};
	Output out = {q, poison, poison, poison};

	cudaFree(0);  // tools/timing: create the device context (+ EAGER module load) before the ROI, input-independent
	HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation (EP has no input data: NPB generates its random numbers inside the computation)
	impl_run(in, out);
	HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the result (sx, sy, q, gc) is on the host
	/* [HPC-Performance-AI fix] a failed run must not exit 0 (main always returns 0): an error of the implementation's
	 * unchecked allocations, copies or launches (pending or sticky) fails the run here, after the ROI and before the
	 * verification */
	{
		cudaError_t hpcperf_err = cudaDeviceSynchronize();
		if(hpcperf_err == cudaSuccess){hpcperf_err = cudaGetLastError();}
		if(hpcperf_err != cudaSuccess){
			fprintf(stderr, "CUDA error after the computation: %s\n", cudaGetErrorString(hpcperf_err));
			exit(1);
		}
	}
	impl_release();
	sx = out.sx;
	sy = out.sy;
	gc = out.gc;

	/* NPB's own timer (it covered the kernel launch only) is gone -- the measured time is the ROI (tools/timing):
	 * the report's "CPU Time", "Time in seconds" and "Mop/s total" print 0 */
	tm = 0.0;

	nit = 0;
	verified = TRUE;
	if(M == 24){
		sx_verify_value = -3.247834652034740e+3;
		sy_verify_value = -6.958407078382297e+3;
	}else if(M == 25){
		sx_verify_value = -2.863319731645753e+3;
		sy_verify_value = -6.320053679109499e+3;
	}else if(M == 28){
		sx_verify_value = -4.295875165629892e+3;
		sy_verify_value = -1.580732573678431e+4;
	}else if(M == 30){
		sx_verify_value =  4.033815542441498e+4;
		sy_verify_value = -2.660669192809235e+4;
	}else if(M == 32){
		sx_verify_value =  4.764367927995374e+4;
		sy_verify_value = -8.084072988043731e+4;
	}else if(M == 36){
		sx_verify_value =  1.982481200946593e+5;
		sy_verify_value = -1.020596636361769e+5;
	}else if (M == 40){
		sx_verify_value = -5.319717441530e+05;
		sy_verify_value = -3.688834557731e+05;
	}else{
		verified = FALSE;
	}
	if(verified){
		sx_err = fabs((sx - sx_verify_value) / sx_verify_value);
		sy_err = fabs((sy - sy_verify_value) / sy_verify_value);
		verified = ((sx_err <= EPSILON) && (sy_err <= EPSILON));
	}
	if(tm != 0.0){
		Mops = pow(2.0, M+1)/tm/1000000.0;
	}else{
		Mops = 0.0;
	}

	printf("\n EP Benchmark Results:\n\n");
	printf(" CPU Time =%10.4f\n", tm);
	printf(" N = 2^%5d\n", M);
	printf(" No. Gaussian Pairs = %15.0f\n", gc);
	printf(" Sums = %25.15e %25.15e\n", sx, sy);
	printf(" Counts: \n");
	for(i=0; i<NQ; i++){
		printf("%3d%15.0f\n", i, q[i]);
	}

	/* NPB's parameter table: the threads per block the implementation's launch configuration starts from
	 * (npbparams.hpp EP_THREADS_PER_BLOCK; upstream's setup_gpu falls back to the warp size for a value above the
	 * device's maximum, never on a CUDA GPU of today) */
	char gpu_config[256];
	char gpu_config_string[2048];
	sprintf(gpu_config, "%5s\t%25s\n", "GPU Kernel", "Threads Per Block");
	strcpy(gpu_config_string, gpu_config);
	sprintf(gpu_config, "%29s\t%25d\n", " ep", EP_THREADS_PER_BLOCK);
	strcat(gpu_config_string, gpu_config);

	c_print_results((char*)"EP",
			CLASS,
			M+1,
			0,
			0,
			nit,
			tm,
			Mops,
			(char*)"Random numbers generated",
			verified,
			(char*)NPBVERSION,
			(char*)COMPILETIME,
			(char*)COMPILERVERSION,
			(char*)LIBVERSION,
			(char*)CPU_MODEL,
			(char*)gpu_device_properties.name,
			gpu_config_string,
			(char*)CS1,
			(char*)CS2,
			(char*)CS3,
			(char*)CS4,
			(char*)CS5,
			(char*)CS6,
			(char*)CS7);	

	return 0;
}

/* tools/timing (Level 1 ROI rule): the input-independent device part of upstream's setup_gpu (device count,
 * selection, properties), unchanged; main runs it before the context creation and the ROI */
static void setup_gpu_device(){
	/* amount of available devices */ 
	cudaGetDeviceCount(&total_devices);	

	/* define gpu_device */
	if(total_devices==0){
		printf("\n\n\nNo Nvidia GPU found!\n\n\n");
		exit(-1);
	}else if((GPU_DEVICE>=0)&&
			(GPU_DEVICE<total_devices)){
		gpu_device_id = GPU_DEVICE;
	}else{
		gpu_device_id = 0;
	}

	cudaSetDevice(gpu_device_id);	
	cudaGetDeviceProperties(&gpu_device_properties, gpu_device_id);
}
