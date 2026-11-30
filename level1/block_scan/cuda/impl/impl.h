// block_scan: the interface between the frozen driver (cuda/main.cu) and one implementation (cuda/impl/<version>.cu).
// One executable per version, block_scan_<version>_cuda = main.cu + impl/<version>.cu; the version is chosen by which
// implementation is linked (versions: inputs.yaml).
//
// The task (redefined 2026-11-29, the user's decision): the exclusive prefix sum of each of grid_size tiles of TILE_SIZE
// ints and each tile's aggregate (the total); upstream's thread blocks all scanned the same tile. The driver generates
// the tiles in host memory, creates the device context, and then times exactly one call impl_run(in, out) as the region
// of interest (tools/timing/roi/README.md, Level 1 rule); the golden capture, the optional check against the host
// prefix sums and the prints come afterwards. An implementation does the whole task in between: device allocation, the
// upload, the `repeat` launches (one thread block per tile) and the copy of the grid_size x (TILE_SIZE + 1) results
// into out.h_out.
#ifndef HPCPERF_BLOCK_SCAN_IMPL_H
#define HPCPERF_BLOCK_SCAN_IMPL_H

// items per tile: upstream's TILE_SIZE = BLOCK_THREADS * ITEMS_PER_THREAD of the registered launch configuration,
// 1024 threads x 1 item (the golden outputs are named scan.<version>.t1024.i1)
constexpr int TILE_SIZE = 1024;

struct Input {
  const int *h_in;      // grid_size x TILE_SIZE input items, tile t at h_in[t * TILE_SIZE]
  int grid_size;        // number of tiles (registered input parameter; one thread block per tile)
  int repeat;           // how often the task is computed (registered input parameter, 1: a pure repetition, every
                        // pass writes the same results)
};

struct Output {
  int *h_out;           // host memory, grid_size x TILE_SIZE + grid_size ints: the exclusive prefix sums of each tile
                        // (tile t at h_out[t * TILE_SIZE]), then the aggregate of each tile (tile t at
                        // h_out[grid_size * TILE_SIZE + t])
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();
// the version id: raking | raking_memoize | warp_scans (upstream's BlockScanAlgorithm). The driver captures out.h_out
// as scan.<impl_version>.t1024.i1 and derives the correctness-probe data's seed from it
extern const char impl_version[];

#endif
