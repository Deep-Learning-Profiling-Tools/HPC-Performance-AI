// pathfinder: the interface between the frozen driver (cuda/pathfinder.cu) and the implementation
// (cuda/impl/default.cu); pathfinder_cuda = pathfinder.cu + impl/default.cu.
//
// The driver generates the wall (srand(9), rand() % 10) in host memory, creates the device context, and then times
// exactly one call impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); the golden
// capture and the BENCH_PRINT rows come afterwards. The implementation does the whole task in between: device
// allocation, the uploads, the dynamic programming over the rows - 1 steps (each cell of the next row = its wall value
// + the minimum of the three cells above it) and the copy of the last row's path sums into out.result.
#ifndef HPCPERF_PATHFINDER_IMPL_H
#define HPCPERF_PATHFINDER_IMPL_H

struct Input {
  const int *wall;      // rows x cols values 0..9, row-major: row 0 the start row, rows 1 .. rows-1 the wall
  int rows;             // registered input parameter
  int cols;             // registered input parameter
  int pyramid_height;   // rows per kernel launch (registered input parameter, upstream's pyramid height)
};

struct Output {
  int *result;          // cols values: the minimum path sum from row 0 to each cell of row rows-1, host memory
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
