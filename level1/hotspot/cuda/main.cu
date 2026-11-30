// hotspot: the frozen DRIVER (Rodinia cuda/hotspot). It reads the initial temperature and the power map into host
// memory, creates the device context and times one call of the implementation (cuda/impl/default.cu, interface
// cuda/impl/impl.h) as the region of interest; then the device-error check, the golden capture and output.out.
// [HPC-Performance-AI, Level 1 size tiers 2026-11-24] optional `--expand <multiplier>` after the six upstream arguments:
// the files hold a (grid / multiplier)^2 grid, expanded in host memory before the ROI (expandinput, Rodinia's hotspotex).
#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <assert.h>
#include <string.h>
#include <errno.h>
#include <limits.h>
#include "impl/impl.h"

#define STR_SIZE 256

void run(int argc, char** argv);


void 
fatal(char *s)
{
	fprintf(stderr, "error: %s\n", s);

}

void writeoutput(float *vect, int grid_rows, int grid_cols, char *file){

	int i,j, index=0;
	FILE *fp;
	char str[STR_SIZE];

	if( (fp = fopen(file, "w" )) == 0 )
          printf( "The file was not opened\n" );


	for (i=0; i < grid_rows; i++) 
	 for (j=0; j < grid_cols; j++)
	 {

		 sprintf(str, "%d\t%g\n", index, vect[i*grid_cols+j]);
		 fputs(str,fp);
		 index++;
	 }
		
      fclose(fp);	
}


void readinput(float *vect, int grid_rows, int grid_cols, char *file){

  	int i,j;
	FILE *fp;
	char str[STR_SIZE];
	float val;

	if( (fp  = fopen(file, "r" )) ==0 )
            printf( "The file was not opened\n" );


	for (i=0; i <= grid_rows-1; i++) 
	 for (j=0; j <= grid_cols-1; j++)
	 {
		fgets(str, STR_SIZE, fp);
		if (feof(fp))
			fatal("not enough lines in file");
		//if ((sscanf(str, "%d%f", &index, &val) != 2) || (index != ((i-1)*(grid_cols-2)+j-1)))
		if ((sscanf(str, "%f", &val) != 1))
			fatal("invalid file format");
		vect[i*grid_cols+j] = val;
	}

	fclose(fp);	

}

// [HPC-Performance-AI, Level 1 size tiers 2026-11-24] Rodinia's input generator for larger hotspot grids, ported:
// data/hotspot/inputGen/hotspotex.cpp (HPC-FAIR/rodinia_3.1@366b283, expand()) writes every value of an in_rows x
// in_cols file multiplier x multiplier times -- out[x * row + rowOff][x * col + colOff] = in[row][col] -- as "%.6f" text;
// here the same expansion of the values readinput parsed from the file. The vendored files are "%.6f" text already, so
// the result is exactly what readinput would read from hotspotex's output files.
void expandinput(float *out, const float *in, int in_rows, int in_cols, int multiplier){

	const int x = multiplier;
	const int out_cols = in_cols * x;
	for ( int row = 0; row < in_rows; row++ )
		for ( int col = 0; col < in_cols; col++ )
		{
			float val = in[row * in_cols + col];
			for ( int rowOff = 0; rowOff < x; rowOff++ )
				for ( int colOff = 0; colOff < x; colOff++ )
					out[(size_t)(x * row + rowOff) * out_cols + (x * col + colOff)] = val;
		}
}

void usage(int argc, char **argv)
{
	fprintf(stderr, "Usage: %s <grid_rows/grid_cols> <pyramid_height> <sim_time> <temp_file> <power_file> <output_file> [--expand <multiplier>]\n", argv[0]);
	fprintf(stderr, "\t<grid_rows/grid_cols>  - number of rows/cols in the grid (positive integer)\n");
	fprintf(stderr, "\t<pyramid_height> - pyramid heigh(positive integer)\n");
	fprintf(stderr, "\t<sim_time>   - number of iterations\n");
	fprintf(stderr, "\t<temp_file>  - name of the file containing the initial temperature values of each cell\n");
	fprintf(stderr, "\t<power_file> - name of the file containing the dissipated power values of each cell\n");
	fprintf(stderr, "\t<output_file> - name of the output file\n");
	fprintf(stderr, "\t--expand <multiplier> - the two files hold a (grid/multiplier) x (grid/multiplier) grid, expanded to\n"
	                "\t\tgrid x grid by repeating every cell multiplier x multiplier times (Rodinia data/hotspot/inputGen hotspotex)\n");
	exit(1);
}

int main(int argc, char** argv)
{
    run(argc,argv);

    return EXIT_SUCCESS;
}

void run(int argc, char** argv)
{
    int size;
    int grid_rows,grid_cols;
    float *FilesavingTemp,*FilesavingPower,*MatrixOut; 
    char *tfile, *pfile, *ofile;
    
    int total_iterations = 60;
    int pyramid_height = 1; // number of iterations
    int expand = 1;         // [HPC-Performance-AI] --expand <multiplier> (1: the files hold the whole grid, upstream)
	
	if (argc == 8 && strcmp(argv[7], "--expand") == 0) {
		fprintf(stderr, "error: --expand needs a positive integer multiplier\n");
		exit(2);
	}
	if (argc != 7 && argc != 9)
		usage(argc, argv);
	if((grid_rows = atoi(argv[1]))<=0||
	   (grid_cols = atoi(argv[1]))<=0||
       (pyramid_height = atoi(argv[2]))<=0||
       (total_iterations = atoi(argv[3]))<=0)
		usage(argc, argv);
	// [HPC-Performance-AI, Level 1 size tiers 2026-11-24] the optional generator form; an invalid one is exit 2
	if (argc == 9) {
		char *end;
		long v;
		if (strcmp(argv[7], "--expand") != 0) {
			fprintf(stderr, "error: unexpected argument '%s' (the only option is --expand <multiplier>)\n", argv[7]);
			exit(2);
		}
		errno = 0;
		v = strtol(argv[8], &end, 10);
		if (end == argv[8] || *end != '\0' || errno == ERANGE || v < 1 || v > INT_MAX) {
			fprintf(stderr, "error: --expand needs a positive integer multiplier, got '%s'\n", argv[8]);
			exit(2);
		}
		expand = (int)v;
		if (grid_rows % expand != 0) {
			fprintf(stderr, "error: --expand %d: the grid size %d is not a multiple of the multiplier\n", expand, grid_rows);
			exit(2);
		}
	}
		
	tfile=argv[4];
    pfile=argv[5];
    ofile=argv[6];
	
    size=grid_rows*grid_cols;

    FilesavingTemp = (float *) malloc(size*sizeof(float));
    FilesavingPower = (float *) malloc(size*sizeof(float));
    MatrixOut = (float *) calloc (size, sizeof(float));

    if( !FilesavingPower || !FilesavingTemp || !MatrixOut)
        fatal("unable to allocate memory");

    // the input description; upstream also printed the kernel's work-group size and the pyramid geometry derived from
    // it (border, blockGrid, targetBlock), which belong to the implementation now
    printf("pyramidHeight: %d\ngridSize: [%d, %d]\n", pyramid_height, grid_cols, grid_rows);
	
    if (expand == 1) {
    readinput(FilesavingTemp, grid_rows, grid_cols, tfile);
    readinput(FilesavingPower, grid_rows, grid_cols, pfile);
    } else {
        // [HPC-Performance-AI] --expand: read the (grid / multiplier)^2 files, expand them (hotspotex) -- before the ROI
        int in_rows = grid_rows / expand, in_cols = grid_cols / expand;
        float *base = (float *) malloc(sizeof(float) * in_rows * in_cols);
        if (!base) {
            fprintf(stderr, "error: unable to allocate memory\n");
            exit(1);
        }
        printf("input: %s / %s (%d x %d) expanded %dx to %d x %d (hotspotex)\n", tfile, pfile, in_rows, in_cols, expand,
               grid_rows, grid_cols);
        readinput(base, in_rows, in_cols, tfile);
        expandinput(FilesavingTemp, base, in_rows, in_cols, expand);
        readinput(base, in_rows, in_cols, pfile);
        expandinput(FilesavingPower, base, in_rows, in_cols, expand);
        free(base);
    }

    // tools/golden: the result field is poisoned (all-ones bytes, NaN) before the ROI, so an implementation that does
    // not write it fails the check instead of passing on stale memory
    memset(MatrixOut, 0xFF, sizeof(float)*size);
    Input in = {FilesavingTemp, FilesavingPower, grid_rows, grid_cols, pyramid_height, total_iterations};
    Output out = {MatrixOut};

    printf("Start computing the transient temperature\n");
    cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
    HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
    impl_run(in, out);
    HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result (the temperature field) is in host memory
    // [HPC-Performance-AI fix] a failed run must not exit 0: the device calls of the implementation need not be checked
    // (upstream's are not), so an allocation, launch or copy error may still be pending here
    { cudaError_t hpcperf_err = cudaDeviceSynchronize();
      if (hpcperf_err == cudaSuccess) hpcperf_err = cudaGetLastError();
      if (hpcperf_err != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(hpcperf_err)); exit(1); } }
    impl_release();
	printf("Ending simulation\n");
    hpcperf_golden_output("temperature", MatrixOut, size, "f32");   // tools/golden: the checked output (the field written to output.out)

    // [HPC-Performance-AI] tools/timing: a measurement run (HPCPERF_SKIP_OUTPUT=1) skips the field file -- after the ROI,
    // it only lengthens the run (tools/timing/roi/hpcperf_roi.h, hpcperf_skip_output)
    if (!hpcperf_skip_output()) writeoutput(MatrixOut,grid_rows, grid_cols, ofile);
    else printf("%s not written (HPCPERF_SKIP_OUTPUT: a measurement run)\n", ofile);

    free(MatrixOut);
    free(FilesavingTemp);
    free(FilesavingPower);
}
