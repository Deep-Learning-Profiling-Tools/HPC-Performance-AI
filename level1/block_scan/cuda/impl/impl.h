// block_scan: the interface between the frozen driver (cuda/main.cu) and one implementation (cuda/impl/<version>.cu).
// One executable per version, block_scan_<version>_cuda = main.cu + impl/<version>.cu; the version is chosen by which
// implementation is linked (versions: inputs.yaml).
//
// The task: the exclusive prefix sum of one tile of TILE_SIZE ints and its aggregate (the total), computed by each of
// grid_size thread blocks, `repeat` times. The driver generates the tile in host memory, creates the device context,
// and then times exactly one call impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1
// rule); the golden capture, the optional check against the host prefix sums and the prints come afterwards. An
// implementation does the whole task in between: device allocation, the upload, the `repeat` launches over grid_size
// blocks and the copy of the TILE_SIZE + 1 results into out.h_out.
#ifndef HPCPERF_BLOCK_SCAN_IMPL_H
#define HPCPERF_BLOCK_SCAN_IMPL_H

// items per tile: upstream's TILE_SIZE = BLOCK_THREADS * ITEMS_PER_THREAD of the registered launch configuration,
// 1024 threads x 1 item (the golden outputs are named scan.<version>.t1024.i1)
constexpr int TILE_SIZE = 1024;

struct Input {
  const int *h_in;      // TILE_SIZE input items
  int grid_size;        // number of thread blocks that each scan the tile (registered input parameter)
  int repeat;           // how often the grid is launched (registered input parameter; every launch writes the same
                        // TILE_SIZE + 1 results)
};

struct Output {
  int *h_out;           // TILE_SIZE exclusive prefix sums of h_in, then the aggregate (TILE_SIZE + 1 ints), host memory
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();
// the version id: raking | raking_memoize | warp_scans (upstream's BlockScanAlgorithm). The driver captures out.h_out
// as scan.<impl_version>.t1024.i1 and derives the correctness-probe tile's seed from it
extern const char impl_version[];

#endif
