// nearest_neighbor: the interface between the frozen driver (cuda/nn_cuda.cu) and the implementation
// (cuda/impl/default.cu); nearest_neighbor_cuda = nn_cuda.cu + impl/default.cu.
//
// The driver loads the records of the .db files named in the file list into host memory, queries the device (the
// limits of upstream's scaling calculation), creates the device context, and then times exactly one call
// impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); the golden capture and the
// printed records come afterwards. The implementation does the whole task in between: the Euclidean distance of every
// record's (lat, lng) to the query point and the selection of the resultsCount nearest records, which it moves to the
// front of out.records with their distances.
#ifndef HPCPERF_NEAREST_NEIGHBOR_IMPL_H
#define HPCPERF_NEAREST_NEIGHBOR_IMPL_H

#include <stddef.h>

#define REC_LENGTH 53 // size of a record in db

typedef struct latLong
{
  float lat;
  float lng;
} LatLong;

typedef struct record
{
  char recString[REC_LENGTH];
  float distance;
} Record;

struct Input {
  const LatLong *locations;   // numRecords (lat, lng) pairs, in record order (parsed from each record's line)
  int numRecords;
  float lat;                  // the query point (registered input parameters -lat / -lng)
  float lng;
  int resultsCount;           // k, the number of nearest records to report (-r, at most numRecords)
  // device limits the driver queried before the ROI (upstream's scaling calculation, "added by Sam Kauffman"):
  unsigned long maxGridX;     // cudaDeviceProp::maxGridSize[0]
  int maxThreadsPerBlock;     // cudaDeviceProp::maxThreadsPerBlock
  size_t freeDeviceMemory;    // the free device memory (cudaMemGetInfo)
};

struct Output {
  // in and out, host memory: numRecords records, on entry as loaded (recString; distance poisoned, NaN). On return
  // records[0 .. resultsCount-1] are the resultsCount nearest records in ascending distance, each with its distance;
  // the order and the distance fields of the others are unspecified
  Record *records;
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
