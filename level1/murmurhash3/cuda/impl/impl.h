// murmurhash3: the interface between the frozen driver (cuda/main.cu) and the implementation (cuda/impl/default.cu);
// murmurhash3_cuda = main.cu + impl/default.cu.
//
// The driver generates upstream's keys in host memory, creates the device context, and then times exactly one call
// impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); the golden capture, the
// optional CPU reference check and the prints come afterwards. The implementation does the whole task in between:
// the packing of the keys into device-friendly arrays, device allocation, the uploads, every one of the `repeat`
// hashings of all keys and the copy of the hashes into out.hash.
#ifndef HPCPERF_MURMURHASH3_IMPL_H
#define HPCPERF_MURMURHASH3_IMPL_H

#include <cstdint>

struct Input {
  const uint8_t *const *keys;   // numKeys keys, key i of length[i] bytes (upstream: byte c of every key is c % 256)
  const uint32_t *length;       // numKeys key lengths in bytes (upstream: rand() % 10000 after srand(3))
  uint32_t numKeys;             // number of keys (registered input parameter)
  uint32_t repeat;              // how often all keys are hashed (registered input parameter; the result is the last)
};

struct Output {
  uint64_t *hash;               // 2 * numKeys values, host memory: MurmurHash3_x64_128 of key i with seed i is
                                // {hash[2*i], hash[2*i+1]}
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif
