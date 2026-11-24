// needleman_wunsch: the frozen DRIVER (Rodinia cuda/nw). It generates the two sequences (srand(7), rand() % 10 + 1)
// into row 0 and column 0 of the score matrix in host memory, creates the device context and times one call of the
// implementation (cuda/impl/default.cu, interface cuda/impl/impl.h) as the region of interest; then the device-error
// check, the golden capture of the score and the traceback, and result.txt.
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <cuda.h>
#include <sys/time.h>

#include "impl/impl.h"

////////////////////////////////////////////////////////////////////////////////
// declaration, forward
void runTest( int argc, char** argv);


////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int
main( int argc, char** argv) 
{


    runTest( argc, argv);

    return EXIT_SUCCESS;
}

void usage(int argc, char **argv)
{
	fprintf(stderr, "Usage: %s <max_rows/max_cols> <penalty> \n", argv[0]);
	fprintf(stderr, "\t<dimension>  - x and y dimensions\n");
	fprintf(stderr, "\t<penalty> - penalty(positive integer)\n");
	exit(1);
}

void runTest( int argc, char** argv) 
{
    int max_rows, max_cols, penalty;
	    int *input_itemsets;
	
    
    // the lengths of the two sequences should be able to divided by 16.
	// And at current stage  max_rows needs to equal max_cols
	if (argc == 3)
	{
		max_rows = atoi(argv[1]);
		max_cols = atoi(argv[1]);
		penalty = atoi(argv[2]);
	}
    else{
	usage(argc, argv);
    }
	
	if(atoi(argv[1])%16!=0){
	fprintf(stderr,"The dimension values must be a multiple of 16\n");
	exit(1);
	}
	

	max_rows = max_rows + 1;
	max_cols = max_cols + 1;
    input_itemsets = (int *)malloc( max_rows * max_cols * sizeof(int) );
	

	if (!input_itemsets)
		fprintf(stderr, "error: can not allocate memory");

    srand ( 7 );
	
	
    for (int i = 0 ; i < max_cols; i++){
		for (int j = 0 ; j < max_rows; j++){
			input_itemsets[i*max_cols+j] = 0;
		}
	}
	
	printf("Start Needleman-Wunsch\n");
	
	for( int i=1; i< max_rows ; i++){    //please define your own sequence. 
       input_itemsets[i*max_cols] = rand() % 10 + 1;
	}
    for( int j=1; j< max_cols ; j++){    //please define your own sequence.
       input_itemsets[j] = rand() % 10 + 1;
	}

	// the result buffers: the traceback (the path from (max_rows-2, max_rows-2) to (0, 0) moves i, j or both by one per
	// step, so at most 2*max_rows-3 values) and the score, poisoned (all-ones bytes, -1) before the ROI (tools/golden), so
	// an implementation that does not write them fails the check instead of passing on stale memory
	int *traceback = (int *)malloc(sizeof(int) * 2 * max_rows);
	if (traceback == NULL) { fprintf(stderr, "error: cannot allocate the traceback buffer\n"); exit(1); }
	memset(traceback, 0xFF, sizeof(int) * 2 * max_rows);
	Input in = {input_itemsets, max_rows, max_cols, penalty};
	Output out;
	memset(&out.score, 0xFF, sizeof(int));
	out.traceback = traceback;
	out.traceback_cap = 2 * max_rows;
	out.traceback_n = 0;

	printf("Processing top-left matrix\n");
	printf("Processing bottom-right matrix\n");
	cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
	HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
	impl_run(in, out);
	HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result (the score and the traceback) is in host memory
	// [HPC-Performance-AI fix] a failed run must not exit 0: the device calls of the implementation need not be checked
	// (upstream's are not), so an allocation, launch or copy error may still be pending here
	{ cudaError_t hpcperf_err = cudaDeviceSynchronize();
	  if (hpcperf_err == cudaSuccess) hpcperf_err = cudaGetLastError();
	  if (hpcperf_err != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(hpcperf_err)); exit(1); } }
	impl_release();
	// tools/golden: the global alignment score of the two sequences, the DP cell (max_rows - 1, max_cols - 1). The
	// upstream traceback starts one row and one column earlier (max_rows - 2), so without this value the last DP
	// row and column -- computed by the kernels -- would not be observed by any checked output (i32, one value)
	hpcperf_golden_output("score", &out.score, 1, "i32");
// tools/build: the traceback (and its result.txt) is the checked output of this benchmark; upstream enabled it
// with -DTRACEBACK, Level 1 builds every benchmark with one uniform flag set (level1/hpcperf_level1_flags.cmake),
// so the switch is set here in the source.
#define TRACEBACK
#ifdef TRACEBACK
	// result.txt exactly as upstream wrote it (the header line, then "%d " per traceback value), from the buffer;
	// tools/golden: the checked output = the traceback values written to result.txt (i32, in file order)
	// [HPC-Performance-AI] tools/timing: a measurement run (HPCPERF_SKIP_OUTPUT=1) skips the file -- after the ROI, it
	// only lengthens the run (tools/timing/roi/hpcperf_roi.h, hpcperf_skip_output); the capture below is unaffected
	if (!hpcperf_skip_output()) {
	FILE *fpo = fopen("result.txt","w");
	fprintf(fpo, "print traceback value GPU:\n");
	for (int t = 0; t < out.traceback_n; t++)
		fprintf(fpo, "%d ", out.traceback[t]);
	fclose(fpo);
	} else {
	printf("result.txt not written (HPCPERF_SKIP_OUTPUT: a measurement run)\n");
	}
	hpcperf_golden_output("traceback", out.traceback, out.traceback_n, "i32");
#endif
	free(traceback);
	free(input_itemsets);
	
}

