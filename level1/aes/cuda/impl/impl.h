// aes: the interface between the frozen driver (cuda/main.cc + common/aes_benchmark.cc) and the implementation
// (cuda/impl/default.cu); aes_cuda = the driver + impl/default.cu.
//
// The driver reads the plaintext and the key into host memory, creates the device context, and then times exactly
// one call impl_run(in, out) as the region of interest (tools/timing/roi/README.md, Level 1 rule); the golden
// capture, the optional CPU reference check (upstream Verify) and the clean-up come afterwards. The implementation
// does the whole task in between: AES-256 ECB encryption of the plaintext with the key, in Hetero-Mark's byte order
// (the CPU reference in common/aes_benchmark.cc defines the expected ciphertext) -- key expansion, device
// allocation, the uploads, the encryption and the copy of the ciphertext into out.ciphertext.
#ifndef HPCPERF_AES_IMPL_H
#define HPCPERF_AES_IMPL_H

#include <cstdint>

struct Input {
  const uint8_t *plaintext;   // text_length bytes, host memory
  uint64_t text_length;       // a non-zero multiple of 1024 bytes, at most 4 GiB (the driver's size guard)
  const uint8_t *key;         // the 32-byte AES-256 key, host memory
};

struct Output {
  uint8_t *ciphertext;        // text_length bytes, host memory: the plaintext encrypted block by block (16 bytes, ECB)
};

// the task for one run, from in (host memory) to out (host memory); called once, inside the ROI
void impl_run(const Input &in, Output &out);
// frees what impl_run left allocated; called after the ROI and its device-error check
void impl_release();

#endif  // HPCPERF_AES_IMPL_H
