// nearest_neighbor, the implementation (Rodinia cuda/nn): the whole task between the driver's ROI markers
// (cuda/nn_cuda.cu) -- the input-size check and the launch geometry from the device limits the driver queried, the
// host and device allocations, the upload of the locations, the euclid kernel (one thread per record), the copy-back
// of all distances and the host k-nearest selection (findLowest) on the caller's records. Kernel, launch
// configuration (DEFAULT_THREADS_PER_BLOCK = 256 threads per block, a 2D grid within maxGridX) and the order of the
// device calls are upstream's.
#include "impl.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "cuda.h"

#define min( a, b )			a > b ? b : a
#define ceilDiv( a, b )		( a + b - 1 ) / b

#define DEFAULT_THREADS_PER_BLOCK 256

// [HPC-Performance-AI fix] upstream ignores every CUDA return code, so a failed allocation or copy went unnoticed
#define NN_CUDA_CHECK(call) do { cudaError_t nn_err_ = (call); if (nn_err_ != cudaSuccess) {                      \
    fprintf(stderr, "error: %s failed: %s\n", #call, cudaGetErrorString(nn_err_)); exit(1); } } while (0)

/**
* Kernel
* Executed on GPU
* Calculates the Euclidean distance from each record in the database to the target position
*/
__global__ void euclid(LatLong *d_locations, float *d_distances, int numRecords,float lat, float lng)
{
	//int globalId = gridDim.x * blockDim.x * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
	int globalId = blockDim.x * ( gridDim.x * blockIdx.y + blockIdx.x ) + threadIdx.x; // more efficient
    LatLong *latLong = d_locations+globalId;
    if (globalId < numRecords) {
        float *dist=d_distances+globalId;
        *dist = (float)sqrt((lat-latLong->lat)*(lat-latLong->lat)+(lng-latLong->lng)*(lng-latLong->lng));
	}
}

void findLowest(Record *records,float *distances,int numRecords,int topN);

static float *distances;
static LatLong *d_locations;
static float *d_distances;

void impl_run(const Input &in, Output &out)
{
	int numRecords = in.numRecords;
	float lat = in.lat, lng = in.lng;

	// Scaling calculations - added by Sam Kauffman (the device queries themselves: by the driver, before the ROI)
	unsigned long maxGridX = in.maxGridX;
	unsigned long threadsPerBlock = min( in.maxThreadsPerBlock, DEFAULT_THREADS_PER_BLOCK );
	unsigned long usableDeviceMemory = in.freeDeviceMemory * 85 / 100; // 85% arbitrary throttle to compensate for known CUDA bug
	unsigned long maxThreads = usableDeviceMemory / 12; // 4 bytes in 3 vectors per thread

	if ( numRecords > maxThreads )
	{
		fprintf( stderr, "Error: Input too large.\n" );
		exit( 1 );
	}
	unsigned long blocks = ceilDiv( numRecords, threadsPerBlock ); // extra threads will do nothing
	unsigned long gridY = ceilDiv( blocks, maxGridX );
	unsigned long gridX = ceilDiv( blocks, gridY );
	// There will be no more than (gridY - 1) extra blocks
	dim3 gridDim( gridX, gridY );

	/**
	* Allocate memory on host and device
	*/
	distances = (float *)malloc(sizeof(float) * numRecords);
	if (distances == NULL) {   // [HPC-Performance-AI fix] unchecked upstream
		fprintf(stderr, "error: cannot allocate the host distances of %d records\n", numRecords);
		exit(1);
	}
	NN_CUDA_CHECK(cudaMalloc((void **) &d_locations,sizeof(LatLong) * numRecords));
	NN_CUDA_CHECK(cudaMalloc((void **) &d_distances,sizeof(float) * numRecords));

   /**
    * Transfer data from host to device
    */
    NN_CUDA_CHECK(cudaMemcpy( d_locations, in.locations, sizeof(LatLong) * numRecords, cudaMemcpyHostToDevice));

    /**
    * Execute kernel
    */
    euclid<<< gridDim, threadsPerBlock >>>(d_locations,d_distances,numRecords,lat,lng);
    cudaDeviceSynchronize();

    //Copy data from device memory to host memory
    cudaMemcpy( distances, d_distances, sizeof(float)*numRecords, cudaMemcpyDeviceToHost );

	// find the resultsCount least distances
    findLowest(out.records,distances,numRecords,in.resultsCount);
}

void findLowest(Record *records,float *distances,int numRecords,int topN){
  int i,j;
  float val;
  int minLoc;
  Record tempRec;   // [HPC-Performance-AI fix] was `Record *tempRec` (see the swap below)
  float tempDist;

  for(i=0;i<topN;i++) {
    minLoc = i;
    for(j=i;j<numRecords;j++) {
      val = distances[j];
      if (val < distances[minLoc]) minLoc = j;
    }
    // swap locations and distances
    // [HPC-Performance-AI fix] upstream swapped through a pointer to records[i] taken before records[i] was
    // overwritten (`tempRec = &records[i]; records[i] = records[minLoc]; records[minLoc] = *tempRec;`), so
    // records[minLoc] got its own value back and the record that sat at position i was lost while its distance
    // moved to minLoc: once a lost record is among the topN it is reported as a duplicate of an earlier record
    // with the lost record's distance (cane4, -lat 30 -lng 90: correct up to -r 363; at -r 364 one duplicate, at
    // -r 42764 only 21447 distinct records). The distances were always right. Swap by value; the k <= 363
    // queries (the registered cane4-k5 included) print and capture byte-identical output.
    tempRec = records[i];
    records[i] = records[minLoc];
    records[minLoc] = tempRec;

    tempDist = distances[i];
    distances[i] = distances[minLoc];
    distances[minLoc] = tempDist;

    // add distance to the min we just found
    records[i].distance = distances[i];
  }
}

void impl_release()
{
    free(distances);
    //Free memory
	cudaFree(d_locations);
	cudaFree(d_distances);
}
