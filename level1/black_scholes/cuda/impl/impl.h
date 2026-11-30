// black_scholes: the interface between the frozen driver (cuda/main.cc + common/bs_benchmark.cc) and the
// implementation (cuda/impl/default.cu); black_scholes_cuda = the driver + impl/default.cu.
//
// The driver generates the options (one random number in [0, 1] each, padded to whole tiles) in host memory, creates
// the device context, and then times exactly one call impl_run(in, out) as the region of interest
// (tools/timing/roi/README.md, Level 1 rule); the golden capture, the optional CPU reference check (upstream Verify)
// and the clean-up come afterwards. The implementation does the whole task in between: the Black-Scholes call and
// put price of every option (spot, strike, time, rate and volatility interpolated from its random number; the CPU
// reference BlackScholesCPU in common/bs_benchmark.cc defines them) -- device allocation, the uploads, the pricing and
// the copy of both price arrays into out.
#ifndef HPCPERF_BLACK_SCHOLES_IMPL_H
#define HPCPERF_BLACK_SCHOLES_IMPL_H

#include <cstdint>

struct Input {
  const float *rand_array;  // num_tiles * tile_size values in [0, 1], host memory (the padded option count)
  uint32_t num_tiles;       // ceil(options / tile_size)
  uint32_t tile_size;       // 256 (upstream's work-group size; the padding unit of the input)
};

struct Output {
  float *call_price;        // num_tiles * tile_size call prices, host memory
  float *put_price;         // num_tiles * tile_size put prices, host memory
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif  // HPCPERF_BLACK_SCHOLES_IMPL_H
