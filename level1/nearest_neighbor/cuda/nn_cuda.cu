/*
 * nn.cu
 * Nearest Neighbor
 *
 * The frozen DRIVER (HPC-Performance-AI, 2026-11-24): the command line, the records loaded from the file list into
 * host memory, the device queries, the device context, one timed call of the implementation (cuda/impl/default.cu,
 * interface cuda/impl/impl.h) as the region of interest, the device-error check, the golden capture and the printed
 * records.
 */

#include "hpcperf_roi.h"
#include "hpcperf_golden.h"
#include <stdio.h>
#include <ctype.h>     // isspace: the bounded file-list read in loadData()
#include <errno.h>     // [HPC-Performance-AI fix] strerror(errno) / ERANGE of the checked input handling below
#include <limits.h>    // INT_MIN / INT_MAX: the checked integer options
#include <math.h>      // isfinite: the checked -lat / -lng values
#include <stdlib.h>    // strtol / strtod
#include <string.h>    // strlen / strerror
#include <sys/time.h>
#include <float.h>
#include <vector>
#include <algorithm>   // std::sort of the captured top-k copy (tools/golden)
#include "cuda.h"
#include "impl/impl.h"

#define MAX_ARGS 10
#define LATITUDE_POS 28	// character position of the latitude value in each record
#define OPEN 10000	// initial value of nearest neighbors
// [HPC-Performance-AI fix] the longest path accepted: Linux PATH_MAX (4096 bytes including the NUL) - 1, i.e. the
// longest path open(2) accepts at all. Paths are read with this field width; a longer one is an error (exit 1).
#define NN_PATH_CHARS 4095
#define NN_STR_(x) #x
#define NN_STR(x) NN_STR_(x)
// [HPC-Performance-AI fix] upstream ignores every CUDA return code, so a failed allocation or copy went unnoticed
#define NN_CUDA_CHECK(call) do { cudaError_t nn_err_ = (call); if (nn_err_ != cudaSuccess) {                      \
    fprintf(stderr, "error: %s failed: %s\n", #call, cudaGetErrorString(nn_err_)); exit(1); } } while (0)


int loadData(char *filename,std::vector<Record> &records,std::vector<LatLong> &locations);
// [HPC-Performance-AI, Level 1 size tiers 2026-11-24] the record set generated in the driver instead of read from a file
// list: `--gen <records> [seed]` in place of the file list (see genData)
int genData(int numRecords, unsigned int seed, std::vector<Record> &records, std::vector<LatLong> &locations);
static int nn_gen_records = 0;        // > 0: --gen mode, the number of records to generate
static unsigned int nn_gen_seed = 1;  // --gen seed (default 1: glibc's initial seed, i.e. rand() without srand)
void printUsage();
int parseCommandline(int argc, char *argv[], char* filename,int *r,float *lat,float *lng,
                     int *q, int *t, int *p, int *d);

/**
* This program finds the k-nearest neighbors
**/

int main(int argc, char* argv[])
{
	int    i=0;
	float lat = 0, lng = 0;   // [HPC-Performance-AI fix] the defaults printUsage() documents; upstream left them uninitialized
	int quiet=0,timing=0,platform=0,device=0;

    std::vector<Record> records;
	std::vector<LatLong> locations;
	char filename[NN_PATH_CHARS + 1];   // [HPC-Performance-AI fix] was [100]: see parseCommandline()
	int resultsCount=10;

    // parse command line
    // [HPC-Performance-AI fix] 1 = -h (usage, exit 0 as upstream); 2 = an invalid command line, reported on stderr
    // (upstream: usage and exit 0, or a crash on a missing option value)
    int parsed = parseCommandline(argc, argv, filename,&resultsCount,&lat,&lng,
                     &quiet, &timing, &platform, &device);
    if (parsed) {
      printUsage();
      return parsed == 1 ? 0 : (parsed == 3 ? 2 : 1);   // 3: an invalid --gen argument (exit 2)
    }

    int numRecords = nn_gen_records > 0 ? genData(nn_gen_records, nn_gen_seed, records, locations)
                                        : loadData(filename,records,locations);
    if (resultsCount > numRecords) resultsCount = numRecords;
    // tools/timing: the input-independent device queries of upstream's scaling calculations (device properties, free
    // device memory) before the context and the ROI; their uses (the input-size check, the launch geometry) stay inside
	// Scaling calculations - added by Sam Kauffman
	cudaDeviceProp deviceProp;
	NN_CUDA_CHECK(cudaGetDeviceProperties( &deviceProp, 0 ));
	cudaDeviceSynchronize();
	unsigned long maxGridX = deviceProp.maxGridSize[0];
	size_t totalDeviceMemory;
	size_t freeDeviceMemory;
	NN_CUDA_CHECK(cudaMemGetInfo(  &freeDeviceMemory, &totalDeviceMemory ));
	cudaDeviceSynchronize();

    // tools/golden: the distance of every record is poisoned (NaN; loadData leaves it unset) before the ROI, so an
    // implementation that does not report a record's distance fails the check instead of passing on stale memory
    for (int g = 0; g < numRecords; g++) records[g].distance = NAN;
    Input in = {locations.data(), numRecords, lat, lng, resultsCount, maxGridX, deviceProp.maxThreadsPerBlock,
                freeDeviceMemory};
    Output out = {records.data()};

    cudaFree(0);  // tools/timing: CUDA context (+ EAGER module load) before the ROI, input-independent
    HPCPERF_ROI_BEGIN_SYNC();  // tools/timing ROI (Level 1 rule): one entry, the whole task of the implementation
    impl_run(in, out);
    HPCPERF_ROI_END_SYNC();  // tools/timing ROI: the checked result (the k nearest records and their distances) is in host memory
    // [HPC-Performance-AI fix] a failed run must not exit 0: the device calls of the implementation need not be checked
    // (upstream's kernel launch, synchronization and copy back are not), so an error may still be pending here and
    // fails the run instead of printing garbage
    { cudaError_t hpcperf_err = cudaDeviceSynchronize();
      if (hpcperf_err == cudaSuccess) hpcperf_err = cudaGetLastError();
      if (hpcperf_err != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(hpcperf_err)); exit(1); } }
    impl_release();
    if (hpcperf_golden_active()) {
      // tools/golden: the checked outputs: the k reported distances (records[i].distance, printed below),
      // sorted ascending exactly as verify.py compares them (findLowest already leaves them ascending)
      std::vector<float> hpcperf_topk(resultsCount);
      for (int g = 0; g < resultsCount; g++) hpcperf_topk[g] = records[g].distance;
      std::sort(hpcperf_topk.begin(), hpcperf_topk.end());
      hpcperf_golden_output("topk_distances", hpcperf_topk.data(), resultsCount, "f32");
      // the identities of the k reported records (their 48-character db lines, as printed below) as a set: sorted
      // bytewise, so neither the report order nor the order of (near-)equal distances matters; and the distance
      // reported with each of them, in that order (the pairing record <-> distance)
      std::vector<int> hpcperf_ord(resultsCount);
      for (int g = 0; g < resultsCount; g++) hpcperf_ord[g] = g;
      std::sort(hpcperf_ord.begin(), hpcperf_ord.end(), [&](int a, int b) {
        return memcmp(records[a].recString, records[b].recString, 48) < 0; });
      std::vector<unsigned char> hpcperf_recs((size_t)resultsCount * 48);
      std::vector<float> hpcperf_rdist(resultsCount);
      for (int g = 0; g < resultsCount; g++) {
        memcpy(&hpcperf_recs[(size_t)g * 48], records[hpcperf_ord[g]].recString, 48);   // loadData: exactly 48 chars
        hpcperf_rdist[g] = records[hpcperf_ord[g]].distance;
      }
      hpcperf_golden_output("topk_records", hpcperf_recs.data(), hpcperf_recs.size(), "u8");
      hpcperf_golden_output("topk_record_distances", hpcperf_rdist.data(), resultsCount, "f32");
    }

    // print out results
    if (!quiet)
    for(i=0;i<resultsCount;i++) {
      printf("%s --> Distance=%f\n",records[i].recString,records[i].distance);
    }

}

int loadData(char *filename,std::vector<Record> &records,std::vector<LatLong> &locations){
    FILE   *flist,*fp;
	int    i=0;
	char dbname[NN_PATH_CHARS + 1];   // [HPC-Performance-AI fix] was [64], read with an unbounded fscanf("%s"): the
	                                  // configured absolute .db paths (90 chars here) overflowed it (see README)
	int recNum=0;

    /**Main processing **/

    flist = fopen(filename, "r");
    if (flist == NULL) {   // [HPC-Performance-AI fix] unchecked upstream: feof(NULL) crashed
        fprintf(stderr, "error: cannot open the filelist %s: %s\n", filename, strerror(errno));
        exit(1);
    }
	while(!feof(flist)) {
		/**
		* Read in all records of length REC_LENGTH
		* If this is the last file in the filelist, then done
		* else open next file to be read next iteration
		*/
		// [HPC-Performance-AI fix] bounded read (upstream: "%s\n" without a field width)
		if(fscanf(flist, "%" NN_STR(NN_PATH_CHARS) "s", dbname) != 1) {
            // [HPC-Performance-AI fix] upstream printed "error reading filelist" and exited 0. After a path the
            // whitespace is skipped up to the next path or EOF (below), so this read fails only for a list that
            // names no .db file at all (empty or blank) or on a read error (e.g. a directory)
            if (ferror(flist))
                fprintf(stderr, "error: cannot read the filelist %s: %s\n", filename, strerror(errno));
            else
                fprintf(stderr, "error: the filelist %s names no .db file\n", filename);
            exit(1);
        }
        int next = fgetc(flist);   // a path that fills the field and goes on does not fit: fail, never truncate
        if (next != EOF && !isspace(next)) {
            fprintf(stderr, "error: a .db path in the filelist %s is longer than %d characters\n", filename, NN_PATH_CHARS);
            exit(1);
        }
        while (next != EOF && isspace(next)) next = fgetc(flist);   // the rest of upstream's "\n" directive: skip
        if (next != EOF) ungetc(next, flist);                       // the whitespace (EOF after the last path)
        fp = fopen(dbname, "r");
        if(!fp) {
            // [HPC-Performance-AI fix] upstream: "error opening a db" on stdout (exit 1), without the name
            fprintf(stderr, "error: cannot open the .db file %s (listed in %s): %s\n", dbname, filename, strerror(errno));
            exit(1);
        }
        // read each record
        // [HPC-Performance-AI fix] upstream never checked a record: fgets(49) + one fgetc assume lines of exactly 48
        // characters + newline (the hurricane_gen format "%4d %2d %2d %2d %2d %-9s %5.1f %5.1f %4d %4d\n"); any other
        // line shifted every later record (garbage lat/lng), a last record without newline was dropped silently and a
        // read error (e.g. a directory) looped forever. Now such a file is an error (exit 1); valid files read as before.
        int line = 0;
        while(!feof(fp)){
            Record record;
            LatLong latLong;
            if (fgets(record.recString,49,fp) == NULL) {   // end of the file (upstream: the same break below)
                if (ferror(fp)) {
                    fprintf(stderr, "error: cannot read the .db file %s: %s\n", dbname, strerror(errno));
                    exit(1);
                }
                break;
            }
            int nl = fgetc(fp); // newline
            line++;
            if (feof(fp)) {
                if (record.recString[strspn(record.recString, " \t\r\n")] != '\0') {
                    fprintf(stderr, "error: line %d of the .db file %s has no terminating newline\n", line, dbname);
                    exit(1);
                }
                break;   // only trailing whitespace after the last record
            }
            if (strlen(record.recString) != 48 || nl != '\n') {
                fprintf(stderr, "error: line %d of the .db file %s is not a record of 48 characters followed by a "
                                "newline\n", line, dbname);
                exit(1);
            }

            // parse for lat and long
            char substr[6];

            for(i=0;i<5;i++) substr[i] = *(record.recString+i+28);
            substr[5] = '\0';
            latLong.lat = atof(substr);

            for(i=0;i<5;i++) substr[i] = *(record.recString+i+33);
            substr[5] = '\0';
            latLong.lng = atof(substr);

            locations.push_back(latLong);
            records.push_back(record);
            recNum++;
        }
        fclose(fp);
    }
    fclose(flist);
    if (recNum == 0) {   // [HPC-Performance-AI fix] upstream went on with 0 records: a zero-sized grid, SIGFPE
        fprintf(stderr, "error: the .db files listed in %s contain no records\n", filename);
        exit(1);
    }
//    for(i=0;i<rec_count*REC_LENGTH;i++) printf("%c",sandbox[i]);
    return recNum;
}

// [HPC-Performance-AI, Level 1 size tiers 2026-11-24] the record set generated in host memory (before the device context
// and the ROI) by Rodinia's own generator, data/nn/inputGen/hurricanegen.c (HPC-FAIR/rodinia_3.1@366b283), ported here:
// per record the same rand() draws in the same order with the same arithmetic, written with the same format into the
// 48-character record string, and lat / lng parsed from that string exactly as loadData does -- so the records and the
// locations are those loadData would read from the file `hurricanegen numRecords 1` writes on glibc, with two
// differences: the seed is srand(seed) instead of upstream's srand(time(NULL)) (deterministic), and the count is exactly
// numRecords (upstream rounds it up to a multiple of 1024). Upstream's lat / lon expressions call rand() twice with an
// unspecified evaluation order; here the two draws are sequenced left to right. rand() is glibc's, reimplemented
// below (NnRand), so the records do not depend on the host's C library: srandom_r / random_r of TYPE_3 (the default
// state of rand()), the additive feedback generator r[i] = r[i-3] + r[i-31] seeded by Schrage's 16807 LCG with 310
// draws discarded -- equal to glibc's srand(seed) / rand() (checked on dgx003, glibc 2.39: 9 seeds incl. 0, 2^31 and
// 2^32-1, 2e7 draws each, no difference).
struct NnRand { int r[31]; int f, b; };
static int nn_rand_step(NnRand &g) {
    unsigned int v = (unsigned int)g.r[g.f] + (unsigned int)g.r[g.b];   // modulo 2^32, as glibc's uint32_t sum
    g.r[g.f] = (int)v;
    g.f = (g.f + 1) % 31;
    g.b = (g.b + 1) % 31;
    return (int)(v >> 1);
}
static void nn_srand(NnRand &g, unsigned int seed) {
    int word = (int)(seed == 0 ? 1u : seed);   // glibc: seed 0 is 1; the state words are int32_t
    g.r[0] = word;
    for (int i = 1; i < 31; i++) {             // Schrage: 16807 * word % 2147483647 without overflow
        int hi = word / 127773, lo = word % 127773;
        word = 16807 * lo - 2836 * hi;
        if (word < 0) word += 2147483647;
        g.r[i] = word;
    }
    g.f = 3;
    g.b = 0;
    for (int i = 0; i < 310; i++) nn_rand_step(g);
}

int genData(int numRecords, unsigned int seed, std::vector<Record> &records, std::vector<LatLong> &locations){
    int i, k;
    int year, month, date, hour, num, speed, press;
    float lat, lon;
    int hours[4] = { 0, 6, 12, 18 };
    const char *name;
    static const char names[21][10] =
    { "ALBERTO", "BERYL", "CHRIS", "DEBBY", "ERNESTO", "FLORENCE", "GORDON",
            "HELENE", "ISAAC", "JOYCE", "KIRK", "LESLIE", "MICHAEL", "NADINE",
            "OSCAR", "PATTY", "RAFAEL", "SANDY", "TONY", "VALERIE", "WILLIAM" };

    records.reserve(numRecords);
    locations.reserve(numRecords);
    NnRand rng;
    nn_srand(rng, seed);
    for (i = 0; i < numRecords; i++) {
        Record record;
        LatLong latLong;
        year = 1950 + nn_rand_step(rng) % 55;
        month = 1 + nn_rand_step(rng) % 12;
        date = 1 + nn_rand_step(rng) % 28;
        hour = hours[nn_rand_step(rng) % 4];
        num = 1 + nn_rand_step(rng) % 28;
        name = names[nn_rand_step(rng) % 21];
        int lat_deg = 7 + nn_rand_step(rng) % 63;
        int lat_frac = nn_rand_step(rng);
        lat = ((float) lat_deg) + ((float) lat_frac / (float) 0x7fffffff);
        int lon_deg = nn_rand_step(rng) % 358;
        int lon_frac = nn_rand_step(rng);
        lon = ((float) lon_deg) + ((float) lon_frac / (float) 0x7fffffff);
        speed = 10 + nn_rand_step(rng) % 155;
        press = nn_rand_step(rng) % 900;

        // upstream: fprintf(fp, "%4d %2d %2d %2d %2d %-9s %5.1f %5.1f %4d %4d\n", ...); loadData keeps the 48 characters
        // before the newline (fgets(49) + the newline read by fgetc)
        int len = snprintf(record.recString, sizeof(record.recString), "%4d %2d %2d %2d %2d %-9s %5.1f %5.1f %4d %4d",
                           year, month, date, hour, num, name, lat, lon, speed, press);
        if (len != 48) {   // cannot happen for the value ranges above; never a silently different record
            fprintf(stderr, "error: generated record %d has %d characters instead of 48\n", i, len);
            exit(1);
        }

        // parse for lat and long (exactly as loadData)
        char substr[6];

        for(k=0;k<5;k++) substr[k] = *(record.recString+k+28);
        substr[5] = '\0';
        latLong.lat = atof(substr);

        for(k=0;k<5;k++) substr[k] = *(record.recString+k+33);
        substr[5] = '\0';
        latLong.lng = atof(substr);

        locations.push_back(latLong);
        records.push_back(record);
    }
    return numRecords;
}


// [HPC-Performance-AI fix] option values are parsed completely: upstream's atoi / atof turned a missing value into
// a NULL dereference (SIGSEGV) and a malformed one ("abc", "5x", an out-of-range number) silently into 0 or a
// truncated value. strtol / strtod give the same value as atoi / atof for every well-formed number (atoi(s) is
// (int)strtol(s, NULL, 10), atof(s) is strtod(s, NULL)), so a valid command line runs exactly as before.
static const char *nn_option_value(int argc, char *argv[], int i) {
    if (i + 1 >= argc) {
      fprintf(stderr, "error: option %s needs a value\n", argv[i]);
      return NULL;
    }
    return argv[i + 1];
}

static int nn_parse_int(const char *opt, const char *s, int *out) {
    char *end;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || errno == ERANGE || v < INT_MIN || v > INT_MAX) {
      fprintf(stderr, "error: option %s needs an integer value, got '%s'\n", opt, s);
      return 1;
    }
    *out = (int)v;
    return 0;
}

static int nn_parse_float(const char *opt, const char *s, float *out) {
    char *end;
    errno = 0;
    double v = strtod(s, &end);
    if (end == s || *end != '\0' || errno == ERANGE || !isfinite(v) || !isfinite((float)v)) {
      fprintf(stderr, "error: option %s needs a finite number, got '%s'\n", opt, s);
      return 1;
    }
    *out = v;   // the double -> float conversion of upstream's `*lat = atof(...)`
    return 0;
}

// returns 0 = run, 1 = help requested (-h / --help: usage, exit 0 as upstream), 2 = invalid command line
// (an error message on stderr; [HPC-Performance-AI fix] upstream printed the usage and exited 0, or crashed)
int parseCommandline(int argc, char *argv[], char* filename,int *r,float *lat,float *lng,
                     int *q, int *t, int *p, int *d){
    int i;
    if (argc < 2) {
      fprintf(stderr, "error: the filelist (first argument) is missing\n");
      return 2;
    }
    if (strcmp(argv[1], "--help") == 0 ||                                         // upstream: --help crashed
        (argv[1][0] == '-' && strchr(argv[1], 'h') && strspn(argv[1] + 1, "hqt") == strlen(argv[1] + 1)))
      return 1;
    int first_option = 2;   // the index of the first option after the record source
    if (strcmp(argv[1], "--gen") == 0) {
      // [HPC-Performance-AI, Level 1 size tiers 2026-11-24] `--gen <records> [seed]` in place of the file list: the
      // records are generated in the driver (genData, Rodinia's hurricanegen). An invalid value is exit 2 (return 3).
      // The seed is the next argument unless that is an option (options start with '-'; a seed is never negative).
      int n;
      if (argc < 3 || argv[2][0] == '-') {
        fprintf(stderr, "error: --gen needs the number of records\n");
        return 3;
      }
      if (nn_parse_int("--gen", argv[2], &n)) return 3;
      if (n < 1) {
        fprintf(stderr, "error: --gen needs a positive number of records, got '%s'\n", argv[2]);
        return 3;
      }
      nn_gen_records = n;
      first_option = 3;
      if (argc > 3 && argv[3][0] != '-') {
        char *end;
        errno = 0;
        unsigned long s = strtoul(argv[3], &end, 10);
        if (end == argv[3] || *end != '\0' || errno == ERANGE || s > UINT_MAX || !isdigit((unsigned char)argv[3][0])) {
          fprintf(stderr, "error: the --gen seed must be an integer 0..%u, got '%s'\n", UINT_MAX, argv[3]);
          return 3;
        }
        nn_gen_seed = (unsigned int)s;
        first_option = 4;
      }
      filename[0] = '\0';
    } else {
    if (argv[1][0] == '-') {   // upstream took the option as the file name and ignored the real one
      fprintf(stderr, "error: the first argument must be the filelist, got the option %s\n", argv[1]);
      return 2;
    }
    // [HPC-Performance-AI fix] was strncpy(filename,argv[1],100), which leaves filename without a NUL terminator
    // for a path of >= 100 characters (e.g. an agent workspace's build directory); now a path that does not fit
    // is an error (exit 1), never truncated or read past the buffer
    if (strlen(argv[1]) > NN_PATH_CHARS) {
      fprintf(stderr, "error: the filelist path is longer than %d characters\n", NN_PATH_CHARS);
      exit(1);
    }
    strcpy(filename, argv[1]);   // fits: strlen(argv[1]) <= NN_PATH_CHARS, filename has NN_PATH_CHARS + 1 bytes
    }

    // [HPC-Performance-AI fix] every argument after the filelist is one of the documented options, matched
    // exactly (upstream looked at the second character only, so "-long" was -lng, "-r5" took the NEXT argument
    // as the count, and an unknown option or a stray positional value -- e.g. "filelist 5 30 90" -- was ignored
    // silently, running another query with the defaults)
    for(i=first_option;i<argc;i++) {
      const char *a = argv[i], *v;
      if (strcmp(a, "-r") == 0) {             // number of results
        if (!(v = nn_option_value(argc, argv, i)) || nn_parse_int(a, v, r)) return 2;
        if (*r < 1) {                         // upstream: <= 0 printed nothing, exit 0
          fprintf(stderr, "error: option -r needs a positive number of results, got '%s'\n", v);
          return 2;
        }
        i++;
      } else if (strcmp(a, "-lat") == 0 || strcmp(a, "-lng") == 0) {
        if (!(v = nn_option_value(argc, argv, i)) || nn_parse_float(a, v, a[2] == 'a' ? lat : lng)) return 2;
        i++;
      } else if (strcmp(a, "-p") == 0 || strcmp(a, "-d") == 0) {   // platform / device (OpenCL leftovers, unused)
        if (!(v = nn_option_value(argc, argv, i)) || nn_parse_int(a, v, a[1] == 'p' ? p : d)) return 2;
        i++;
      } else if (strcmp(a, "--help") == 0) {
        return 1;
      } else if (a[0] == '-' && a[1] != '\0' && strspn(a + 1, "hqt") == strlen(a + 1)) {   // -h -q -t, combinable
        if (strchr(a, 'h')) return 1;
        if (strchr(a, 'q')) *q = 1;
        if (strchr(a, 't')) *t = 1;
      } else {
        fprintf(stderr, "error: unexpected argument '%s'\n", a);
        return 2;
      }
    }
    if ((*d >= 0 && *p<0) || (*p>=0 && *d<0)) { // both p and d must be specified if either are specified
      fprintf(stderr, "error: -p %d and -d %d must both be >= 0 or both < 0\n", *p, *d);
      return 2;
    }
    return 0;
}

void printUsage(){
  printf("Nearest Neighbor Usage\n");
  printf("\n");
  printf("nearestNeighbor [filename] -r [int] -lat [float] -lng [float] [-hqt] [-p [int] -d [int]]\n");
  printf("\n");
  printf("example:\n");
  printf("$ ./nearestNeighbor filelist.txt -r 5 -lat 30 -lng 90\n");
  printf("\n");
  printf("filename     the filename that lists the data input files\n");
  printf("--gen [int] [seed]  instead of filename: generate that many records (Rodinia's hurricanegen,\n");
  printf("             glibc srand(seed) / rand(), default seed 1)\n");
  printf("-r [int]     the number of records to return (default: 10)\n");
  printf("-lat [float] the latitude for nearest neighbors (default: 0)\n");
  printf("-lng [float] the longitude for nearest neighbors (default: 0)\n");
  printf("\n");
  printf("-h, --help   Display the help file\n");
  printf("-q           Quiet mode. Suppress all text output.\n");
  printf("-t           Print timing information.\n");
  printf("\n");
  printf("-p [int]     Choose the platform (must choose both platform and device)\n");
  printf("-d [int]     Choose the device (must choose both platform and device)\n");
  printf("\n");
  printf("\n");
  printf("Notes: 1. The filename is required as the first parameter.\n");
  printf("       2. If you declare either the device or the platform,\n");
  printf("          you must declare both.\n\n");
}
