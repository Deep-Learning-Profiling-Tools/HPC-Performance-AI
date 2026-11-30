//====================================================================================================100
//		UPDATE
//====================================================================================================100

//    2006.03   Rob Janiczek
//        --creation of prototype version
//    2006.03   Drew Gilliam
//        --rewriting of prototype version into current version
//        --got rid of multiple function calls, all code in a  
//         single function (for speed)
//        --code cleanup & commenting
//        --code optimization efforts   
//    2006.04   Drew Gilliam
//        --added diffusion coefficent saturation on [0,1]
//		2009.12 Lukasz G. Szafaryn
//		-- reading from image, command line inputs
//		2010.01 Lukasz G. Szafaryn
//		--comments
//		2026.11 HPC-Performance-AI
//		-- split into this frozen DRIVER (arguments, the image read and resized into host memory, the
//		   device context, one timed call of the implementation cuda/impl/default.cu -- interface
//		   cuda/impl/impl.h -- as the region of interest, the device-error check, the golden capture,
//		   image_out.pgm) and the implementation; upstream's stage timers removed

//====================================================================================================100
//	DEFINE / INCLUDE
//====================================================================================================100

#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <cuda.h>

#include "define.c"
#include "graphics.c"
#include "resize.c"
#include "impl/impl.h"

//====================================================================================================100
//	MAIN FUNCTION
//====================================================================================================100

int main(int argc, char *argv []){

	//================================================================================80
	// 	VARIABLES
	//================================================================================80

    // inputs image, input paramenters
    fp* image_ori;																// originalinput image
	int image_ori_rows;
	int image_ori_cols;
	long image_ori_elem;

    // inputs image, input paramenters
    fp* image;															// input image
    int Nr,Nc;													// IMAGE nbr of rows/cols/elements
	long Ne;
	fp* image_final;													// the filtered image (the result)

	// algorithm parameters
    int niter;																// nbr of iterations
    fp lambda;															// update step size


	//================================================================================80
	// 	GET INPUT PARAMETERS
	//================================================================================80

	// [HPC-Performance-AI packaging change] input image path is an optional
	// 5th argument (upstream hardcoded ../../../data/srad/image.pgm)
	static char default_image[] = "data/image.pgm";
	char *input_image = default_image;
	if(argc != 5 && argc != 6){
		printf("ERROR: wrong number of arguments\n");
		printf("Usage: srad <niter> <lambda> <rows> <cols> [input_image.pgm]\n");
		return 0;
	}
	else{
		niter = atoi(argv[1]);
		lambda = atof(argv[2]);
		Nr = atoi(argv[3]);						// it is 502 in the original image
		Nc = atoi(argv[4]);						// it is 458 in the original image
		if(argc == 6) input_image = argv[5];
	}


	//================================================================================80
	// 	READ IMAGE (SIZE OF IMAGE HAS TO BE KNOWN)
	//================================================================================80

    // read image
	image_ori_rows = 502;
	image_ori_cols = 458;
	image_ori_elem = image_ori_rows * image_ori_cols;

	image_ori = (fp*)malloc(sizeof(fp) * image_ori_elem);

	read_graphics(	input_image,
								image_ori,
								image_ori_rows,
								image_ori_cols,
								1);


	//================================================================================80
	// 	RESIZE IMAGE (ASSUMING COLUMN MAJOR STORAGE OF image_orig)
	//================================================================================80

	Ne = Nr*Nc;

	image = (fp*)malloc(sizeof(fp) * Ne);

	resize(	image_ori,
				image_ori_rows,
				image_ori_cols,
				image,
				Nr,
				Nc,
				1);


	//================================================================================80
	// 	SRAD (the implementation; one call, the region of interest)
	//================================================================================80

	// the result image, separate from the input image (upstream filtered `image` in place): poisoned (all-ones bytes,
	// NaN) before the ROI (tools/golden), so an implementation that does not write it fails the check instead of passing
	image_final = (fp*)malloc(sizeof(fp) * Ne);
	memset(image_final, 0xFF, sizeof(fp) * Ne);
	Input in = {image, Nr, Nc, niter, lambda};
	Output out = {image_final};

	cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
	HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
	impl_run(in, out);
	HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result (the filtered image) is in host memory
	// [HPC-Performance-AI fix] a failed run must not exit 0: the device calls of the implementation need not be checked
	// (upstream's checkCUDAError calls are), so an allocation, launch or copy error may still be pending here
	{ cudaError_t hpcperf_err = cudaDeviceSynchronize();
	  if (hpcperf_err == cudaSuccess) hpcperf_err = cudaGetLastError();
	  if (hpcperf_err != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(hpcperf_err)); exit(1); } }
	impl_release();
	hpcperf_golden_output("image", image_final, Ne, "f32");   // tools/golden: the checked output (the float image before write_graphics truncates it; column-major Nr x Nc)


	//================================================================================80
	// 	WRITE IMAGE AFTER PROCESSING
	//================================================================================80

	// [HPC-Performance-AI] tools/timing: a measurement run (HPCPERF_SKIP_OUTPUT=1) skips the image file -- after the ROI,
	// it only lengthens the run (tools/timing/roi/hpcperf_roi.h, hpcperf_skip_output)
	if (!hpcperf_skip_output())
	write_graphics(	"image_out.pgm",
					image_final,
					Nr,
					Nc,
					1,
					255);
	else printf("image_out.pgm not written (HPCPERF_SKIP_OUTPUT: a measurement run)\n");


	//================================================================================80
	//	DEALLOCATE
	//================================================================================80

	free(image_ori);
	free(image);
	free(image_final);
}

//====================================================================================================100
//	END OF FILE
//====================================================================================================100
