#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <stdio.h>
#include <time.h>
#include <assert.h>
#include <stdlib.h> 
#include <math.h> 
#include <sys/time.h>

#define BLOCK_SIZE 16
#define STR_SIZE 256

#define block_x_ 128 
#define block_y_ 2
#define block_z_ 1
#define MAX_PD	(3.0e6)
/* required precision in degrees	*/
#define PRECISION	0.001
#define SPEC_HEAT_SI 1.75e6
#define K_SI 100
/* capacitance fitting factor	*/
#define FACTOR_CHIP	0.5

#include "impl/impl.h"   // the implementation: cuda/impl/default.cu (formerly cuda/opt1.cu, #included here)

/* HPC-Performance-AI correctness switch. The host-side CPU reference below runs ONLY on an
   explicit offline request (HPCPERF_CPU_REFERENCE=1; tools/golden/hpcperf_golden.py make uses it
   once, through verify.py, to validate the frozen golden reference); by default it is skipped and
   correctness is judged by comparing the captured output (hpcperf_golden_output,
   HPCPERF_GOLDEN_DUMP) with the frozen B200 golden reference (tools/golden). No kernel, data
   initialization, tolerance or algorithm is touched. */
static int hpcperf_skip_verify(void) {
  return !hpcperf_cpu_reference_enabled();
}


/* chip parameters	*/
float t_chip = 0.0005;
float chip_height = 0.016; float chip_width = 0.016; /* ambient temperature, assuming no package at all	*/
float amb_temp = 80.0;

void fatal(const char *s)
{
    fprintf(stderr, "Error: %s\n", s);
}

void readinput(float *vect, int grid_rows, int grid_cols, int layers, char *file) {
    int i,j,k;
    FILE *fp;
    char str[STR_SIZE];
    float val;

    if( (fp  = fopen(file, "r" )) ==0 )
      fatal( "The file was not opened" );


    for (i=0; i <= grid_rows-1; i++) 
      for (j=0; j <= grid_cols-1; j++)
        for (k=0; k <= layers-1; k++)
          {
            if (fgets(str, STR_SIZE, fp) == NULL) fatal("Error reading file\n");
            if (feof(fp))
              fatal("not enough lines in file");
            if ((sscanf(str, "%f", &val) != 1))
              fatal("invalid file format");
            vect[i*grid_cols+j+k*grid_rows*grid_cols] = val;
          }

    fclose(fp);	

}


void writeoutput(float *vect, int grid_rows, int grid_cols, int layers, char *file) {

    int i,j,k, index=0;
    FILE *fp;
    char str[STR_SIZE];

    if( (fp = fopen(file, "w" )) == 0 )
      printf( "The file was not opened\n" );

    for (i=0; i < grid_rows; i++) 
      for (j=0; j < grid_cols; j++)
        for (k=0; k < layers; k++)
          {
            sprintf(str, "%d\t%g\n", index, vect[i*grid_cols+j+k*grid_rows*grid_cols]);
            fputs(str,fp);
            index++;
          }

    fclose(fp);	
}

void computeTempCPU(float *pIn, float* tIn, float *tOut, 
        int nx, int ny, int nz, float Cap, 
        float Rx, float Ry, float Rz, 
        float dt, int numiter) 
{   float ce, cw, cn, cs, ct, cb, cc;
    float *tResult = tOut;   /* [HPC-Performance-AI] the caller's result buffer (see the end of this function) */
    float stepDivCap = dt / Cap;
    ce = cw =stepDivCap/ Rx;
    cn = cs =stepDivCap/ Ry;
    ct = cb =stepDivCap/ Rz;

    cc = 1.0 - (2.0*ce + 2.0*cn + 3.0*ct);

    int c,w,e,n,s,b,t;
    int x,y,z;
    int i = 0;
    do{
        for(z = 0; z < nz; z++)
            for(y = 0; y < ny; y++)
                for(x = 0; x < nx; x++)
                {
                    c = x + y * nx + z * nx * ny;

                    w = (x == 0) ? c      : c - 1;
                    e = (x == nx - 1) ? c : c + 1;
                    n = (y == 0) ? c      : c - nx;
                    s = (y == ny - 1) ? c : c + nx;
                    b = (z == 0) ? c      : c - nx * ny;
                    t = (z == nz - 1) ? c : c + nx * ny;

                    tOut[c] = tIn[c]*cc + tIn[n]*cn + tIn[s]*cs + tIn[e]*ce + tIn[w]*cw + tIn[t]*ct + tIn[b]*cb + (dt/Cap) * pIn[c] + ct*amb_temp;
                }
        float *temp = tIn;
        tIn = tOut;
        tOut = temp; 
        i++;
    }
    while(i < numiter);
    /* [HPC-Performance-AI] the final iterate is in tIn after the last swap; upstream swapped only these local
       pointers, so the caller's tOut held iterate numiter for odd numiter and numiter-1 for even numiter. Return the
       final iterate in the caller's tOut for every numiter. README "Fix: final iterate". */
    if (tIn != tResult) memcpy(tResult, tIn, sizeof(float) * nx * ny * nz);

}

float accuracy(float *arr1, float *arr2, int len)
{
    float err = 0.0; 
    int i;
    for(i = 0; i < len; i++)
    {
        err += (arr1[i]-arr2[i]) * (arr1[i]-arr2[i]);
    }

    return (float)sqrt(err/len);
}
 

void usage(int argc, char **argv)
{
    fprintf(stderr, "Usage: %s <rows/cols> <layers> <iterations> <powerFile> <tempFile> <outputFile>\n", argv[0]);
    fprintf(stderr, "\t<rows/cols>  - number of rows/cols in the grid (positive integer)\n");
    fprintf(stderr, "\t<layers>  - number of layers in the grid (positive integer)\n");

    fprintf(stderr, "\t<iteration> - number of iterations\n");
    fprintf(stderr, "\t<powerFile>  - name of the file containing the initial power values of each cell\n");
    fprintf(stderr, "\t<tempFile>  - name of the file containing the initial temperature values of each cell\n");
    fprintf(stderr, "\t<outputFile - output file\n");
    fprintf(stderr, "   or: %s <rows/cols> <layers> <iterations> --gen <seed> <outputFile>\n", argv[0]);
    fprintf(stderr, "\t--gen <seed> - generate the power (uniform [0, 1)) and the initial temperature (uniform [320, 340))\n"
                    "\t\tof every cell instead of reading them (seed 0..4294967295; rows/cols a multiple of 64, layers >= 2)\n");
    exit(1);
}

int main(int argc, char** argv)
{
    if (argc != 7)
    {
        usage(argc,argv);
    }

    char *pfile, *tfile, *ofile;
    int iterations = atoi(argv[3]);

    pfile = argv[4];
    tfile = argv[5];
    ofile = argv[6];
    int numCols = atoi(argv[1]);
    int numRows = atoi(argv[1]);
    int layers = atoi(argv[2]);
    // [HPC-Performance-AI, Level 1 size tiers 2026-11-24] `--gen <seed>` in place of <powerFile> <tempFile>: the power
    // map and the initial temperature are generated in host memory before the ROI (both defined after main, so the
    // line numbers above stay those of the citations in inputs.yaml and the README)
    int hs3d_gen_args(int argc, char **argv, unsigned int *seed);   // 1 = the --gen form (checked; invalid: exit 2)
    void hs3d_generate(float *power, float *temp, int size, unsigned int seed);
    unsigned int gen_seed = 0;
    int gen = hs3d_gen_args(argc, argv, &gen_seed);

    /* calculating parameters*/

    float dx = chip_height/numRows;
    float dy = chip_width/numCols;
    float dz = t_chip/layers;

    float Cap = FACTOR_CHIP * SPEC_HEAT_SI * t_chip * dx * dy;
    float Rx = dy / (2.0 * K_SI * t_chip * dx);
    float Ry = dx / (2.0 * K_SI * t_chip * dy);
    float Rz = dz / (K_SI * dx * dy);

    float max_slope = MAX_PD / (FACTOR_CHIP * t_chip * SPEC_HEAT_SI);
    float dt = PRECISION / max_slope;


    float *powerIn, *tempOut, *tempIn, *tempCopy;
    int size = numCols * numRows * layers;

    powerIn = (float*)calloc(size, sizeof(float));
    tempCopy = (float*)malloc(size * sizeof(float));
    tempIn = (float*)calloc(size,sizeof(float));
    tempOut = (float*)calloc(size, sizeof(float));
    float* answer = (float*)calloc(size, sizeof(float));

    if (gen) {
      printf("input: power and temperature generated, seed %u (%d x %d x %d)\n", gen_seed, numRows, numCols, layers);
      hs3d_generate(powerIn, tempIn, size, gen_seed);
    } else {
    readinput(powerIn,numRows, numCols, layers,pfile);
    readinput(tempIn, numRows, numCols, layers, tfile);
    }

    memcpy(tempCopy,tempIn, size * sizeof(float));

    // tools/golden: the result field is poisoned (all-ones bytes, NaN) before the ROI, so an implementation that does
    // not write it fails the check instead of passing on stale memory
    memset(tempOut, 0xFF, size * sizeof(float));
    Input in = {powerIn, tempIn, numCols, numRows, layers, Cap, Rx, Ry, Rz, dt, iterations};
    Output out = {tempOut};

    cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
    HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
    impl_run(in, out);
    HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result (the final temperature field) is in host memory
    // [HPC-Performance-AI fix] a failed run must not exit 0: the device calls of the implementation need not be checked
    // (upstream's are not), so an allocation, launch or copy error may still be pending here
    { cudaError_t hpcperf_err = cudaDeviceSynchronize();
      if (hpcperf_err == cudaSuccess) hpcperf_err = cudaGetLastError();
      if (hpcperf_err != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(hpcperf_err)); exit(1); } }
    impl_release();
    hpcperf_golden_output("tempOut", tempOut, (size_t)size, "f32");   /* tools/golden: the checked output */

    if (hpcperf_skip_verify()) {
      printf("SKIP_VERIFY\n");   /* default: no host re-simulation; correctness = the golden check */
    } else {
    computeTempCPU(powerIn, tempCopy, answer, numCols, numRows, layers, Cap, Rx, Ry, Rz, dt,iterations);
    hpcperf_golden_output("tempOut.cpu", answer, (size_t)size, "f32");   /* the CPU reference (golden make only) */

    float acc = accuracy(tempOut,answer,numRows*numCols*layers);
    printf("Accuracy: %e\n",acc);
    }
    /* [HPC-Performance-AI] tools/timing: a measurement run (HPCPERF_SKIP_OUTPUT=1) skips the field file -- after the ROI,
     * it only lengthens the run (tools/timing/roi/hpcperf_roi.h, hpcperf_skip_output) */
    if (!hpcperf_skip_output()) writeoutput(tempOut,numRows, numCols, layers, ofile);
    else printf("%s not written (HPCPERF_SKIP_OUTPUT: a measurement run)\n", ofile);
    free(tempIn);
    free(tempOut); free(powerIn);
    return 0;
}	

/* [HPC-Performance-AI, Level 1 size tiers 2026-11-24] the generated input of `--gen <seed>`. Rodinia ships no generator
   for hotspot3D; its data/hotspot3D files (power_64x8, power_512x2/4/8, temp_*) hold an independent uniform value per
   cell: the power in [0, 1) W, the temperature in [320, 340) K (the vendored 64x8 files: power min / max / mean / stdev
   1.5e-5 / 0.999998 / 0.5007 / 0.2897, temperature 320.0008 / 339.9998 / 329.99 / 5.758; uniform: 0.5 / 0.2887 and
   330 / 5.774; upstream's 512x8 files start with values of the same kind, not with an expansion of the 64x8 ones). This
   generator reproduces that content model for any grid: cell c (the layout index x + y * nx + z * nx * ny) gets
   u = the top 24 bits of the c-th output of SplitMix64 started at seed * 2^32 + stream (stream 0: power, 1:
   temperature) / 2^24, exact in float, and power = u, temperature = (float)(320 + 20 u) (exact in double, one
   rounding). Integer arithmetic plus one rounding: the same bytes on every platform. */
#include <stdint.h>
#include <string.h>
#include <errno.h>
#include <limits.h>

static inline float hs3d_uniform(uint64_t state, uint64_t k)
{
    uint64_t z = state + (k + 1) * 0x9E3779B97F4A7C15ull;   // SplitMix64 (Steele, Lea, Flood 2014): output k
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (float)(z >> 40) * (1.0f / 16777216.0f);
}

void hs3d_generate(float *power, float *temp, int size, unsigned int seed)
{
    const uint64_t s_power = ((uint64_t)seed << 32) | 0u, s_temp = ((uint64_t)seed << 32) | 1u;
    for (int c = 0; c < size; c++) {
        power[c] = hs3d_uniform(s_power, (uint64_t)c);
        temp[c] = (float)(320.0 + 20.0 * (double)hs3d_uniform(s_temp, (uint64_t)c));
    }
}

static long hs3d_parse_long(const char *what, const char *s, long lo, long hi)
{
    char *end;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || errno == ERANGE || v < lo || v > hi) {
        fprintf(stderr, "error: --gen form: %s must be an integer in [%ld, %ld], got '%s'\n", what, lo, hi, s);
        exit(2);
    }
    return v;
}

// 0: the upstream file form (argv[4] is not --gen; nothing is checked, as upstream); 1: the --gen form, every value
// checked (an invalid one: a message and exit 2)
int hs3d_gen_args(int argc, char **argv, unsigned int *seed)
{
    if (argc != 7 || strcmp(argv[4], "--gen") != 0)
        return 0;
    // rows/cols: the implementation's thread blocks are 64 x 4 cells and cover whole blocks only (impl/impl.h: a
    // multiple of 64); layers: upstream's kernel reads the layer above the first and below the last (>= 2 layers)
    long n = hs3d_parse_long("<rows/cols>", argv[1], 64, INT_MAX);
    long l = hs3d_parse_long("<layers>", argv[2], 2, INT_MAX);
    hs3d_parse_long("<iterations>", argv[3], 1, INT_MAX);
    if (n % 64 != 0) {
        fprintf(stderr, "error: --gen form: <rows/cols> must be a multiple of 64, got %ld\n", n);
        exit(2);
    }
    if ((long long)n * n * l > INT_MAX) {
        fprintf(stderr, "error: --gen form: %ld x %ld x %ld cells exceed the int index of the program\n", n, n, l);
        exit(2);
    }
    *seed = (unsigned int)hs3d_parse_long("<seed>", argv[5], 0, (long)UINT_MAX);
    return 1;
}
