/* Copyright (c) 2015 Northeastern University
 * All rights reserved.
 *
 * Developed by:Northeastern University Computer Architecture Research (NUCAR)
 * Group, Northeastern University, http://www.ece.neu.edu/groups/nucar/
 *
 * Author: Carter McCardwell (carter@mccardwell.net, cmccardw@ece.neu.edu)
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 *  with the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense, and/
 * or sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 *   Redistributions of source code must retain the above copyright notice, this
 *   list of conditions and the following disclaimers. Redistributions in binary
 *   form must reproduce the above copyright notice, this list of conditions and
 *   the following disclaimers in the documentation and/or other materials
 *   provided with the distribution. Neither the names of NUCAR, Northeastern
 *   University, nor the names of its contributors may be used to endorse or
 *   promote products derived from this Software without specific prior written
 *   permission.
 *
 *   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *   CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 *   FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 *   DEALINGS WITH THE SOFTWARE.
 */

// aes, the implementation: the whole task between the driver's ROI markers (hip/main.cc) -- the host key expansion
// (upstream AesBenchmark::ExpandKey with its S-box and round-constant tables, common/aes_benchmark.*), the three
// device allocations (upstream AesHipBenchmark::Initialize), the uploads of the plaintext, the expanded key and the
// S-box, the one launch of upstream's kernel and the copy of the ciphertext back to the host (upstream
// AesHipBenchmark::Run). Kernel, launch configuration (blocks of 64 threads, one 16-byte AES block per thread) and
// the order of the device calls are upstream's; upstream's CPU/GPU activity logger (its CPUOn/CPUOff/GPUOn/GPUOff
// timers and the per-Run summary line on stderr) is gone.
#include "impl.h"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

// upstream AesBenchmark (common/aes_benchmark.h): key and expanded-key sizes, the S-box and the round constants
static const int kKeyLengthInWords = 8;
static const int kExpandedKeyLengthInWords = 60;
static const int kExpandedKeyLengthInBytes = kExpandedKeyLengthInWords * 4;

static const uint8_t s[256] = {
    0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5, 0x30, 0x01, 0x67, 0x2B,
    0xFE, 0xD7, 0xAB, 0x76, 0xCA, 0x82, 0xC9, 0x7D, 0xFA, 0x59, 0x47, 0xF0,
    0xAD, 0xD4, 0xA2, 0xAF, 0x9C, 0xA4, 0x72, 0xC0, 0xB7, 0xFD, 0x93, 0x26,
    0x36, 0x3F, 0xF7, 0xCC, 0x34, 0xA5, 0xE5, 0xF1, 0x71, 0xD8, 0x31, 0x15,
    0x04, 0xC7, 0x23, 0xC3, 0x18, 0x96, 0x05, 0x9A, 0x07, 0x12, 0x80, 0xE2,
    0xEB, 0x27, 0xB2, 0x75, 0x09, 0x83, 0x2C, 0x1A, 0x1B, 0x6E, 0x5A, 0xA0,
    0x52, 0x3B, 0xD6, 0xB3, 0x29, 0xE3, 0x2F, 0x84, 0x53, 0xD1, 0x00, 0xED,
    0x20, 0xFC, 0xB1, 0x5B, 0x6A, 0xCB, 0xBE, 0x39, 0x4A, 0x4C, 0x58, 0xCF,
    0xD0, 0xEF, 0xAA, 0xFB, 0x43, 0x4D, 0x33, 0x85, 0x45, 0xF9, 0x02, 0x7F,
    0x50, 0x3C, 0x9F, 0xA8, 0x51, 0xA3, 0x40, 0x8F, 0x92, 0x9D, 0x38, 0xF5,
    0xBC, 0xB6, 0xDA, 0x21, 0x10, 0xFF, 0xF3, 0xD2, 0xCD, 0x0C, 0x13, 0xEC,
    0x5F, 0x97, 0x44, 0x17, 0xC4, 0xA7, 0x7E, 0x3D, 0x64, 0x5D, 0x19, 0x73,
    0x60, 0x81, 0x4F, 0xDC, 0x22, 0x2A, 0x90, 0x88, 0x46, 0xEE, 0xB8, 0x14,
    0xDE, 0x5E, 0x0B, 0xDB, 0xE0, 0x32, 0x3A, 0x0A, 0x49, 0x06, 0x24, 0x5C,
    0xC2, 0xD3, 0xAC, 0x62, 0x91, 0x95, 0xE4, 0x79, 0xE7, 0xC8, 0x37, 0x6D,
    0x8D, 0xD5, 0x4E, 0xA9, 0x6C, 0x56, 0xF4, 0xEA, 0x65, 0x7A, 0xAE, 0x08,
    0xBA, 0x78, 0x25, 0x2E, 0x1C, 0xA6, 0xB4, 0xC6, 0xE8, 0xDD, 0x74, 0x1F,
    0x4B, 0xBD, 0x8B, 0x8A, 0x70, 0x3E, 0xB5, 0x66, 0x48, 0x03, 0xF6, 0x0E,
    0x61, 0x35, 0x57, 0xB9, 0x86, 0xC1, 0x1D, 0x9E, 0xE1, 0xF8, 0x98, 0x11,
    0x69, 0xD9, 0x8E, 0x94, 0x9B, 0x1E, 0x87, 0xE9, 0xCE, 0x55, 0x28, 0xDF,
    0x8C, 0xA1, 0x89, 0x0D, 0xBF, 0xE6, 0x42, 0x68, 0x41, 0x99, 0x2D, 0x0F,
    0xB0, 0x54, 0xBB, 0x16};

static const uint8_t Rcon[256] = {
    0x8d, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36, 0x6c,
    0xd8, 0xab, 0x4d, 0x9a, 0x2f, 0x5e, 0xbc, 0x63, 0xc6, 0x97, 0x35, 0x6a,
    0xd4, 0xb3, 0x7d, 0xfa, 0xef, 0xc5, 0x91, 0x39, 0x72, 0xe4, 0xd3, 0xbd,
    0x61, 0xc2, 0x9f, 0x25, 0x4a, 0x94, 0x33, 0x66, 0xcc, 0x83, 0x1d, 0x3a,
    0x74, 0xe8, 0xcb, 0x8d, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    0x1b, 0x36, 0x6c, 0xd8, 0xab, 0x4d, 0x9a, 0x2f, 0x5e, 0xbc, 0x63, 0xc6,
    0x97, 0x35, 0x6a, 0xd4, 0xb3, 0x7d, 0xfa, 0xef, 0xc5, 0x91, 0x39, 0x72,
    0xe4, 0xd3, 0xbd, 0x61, 0xc2, 0x9f, 0x25, 0x4a, 0x94, 0x33, 0x66, 0xcc,
    0x83, 0x1d, 0x3a, 0x74, 0xe8, 0xcb, 0x8d, 0x01, 0x02, 0x04, 0x08, 0x10,
    0x20, 0x40, 0x80, 0x1b, 0x36, 0x6c, 0xd8, 0xab, 0x4d, 0x9a, 0x2f, 0x5e,
    0xbc, 0x63, 0xc6, 0x97, 0x35, 0x6a, 0xd4, 0xb3, 0x7d, 0xfa, 0xef, 0xc5,
    0x91, 0x39, 0x72, 0xe4, 0xd3, 0xbd, 0x61, 0xc2, 0x9f, 0x25, 0x4a, 0x94,
    0x33, 0x66, 0xcc, 0x83, 0x1d, 0x3a, 0x74, 0xe8, 0xcb, 0x8d, 0x01, 0x02,
    0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36, 0x6c, 0xd8, 0xab, 0x4d,
    0x9a, 0x2f, 0x5e, 0xbc, 0x63, 0xc6, 0x97, 0x35, 0x6a, 0xd4, 0xb3, 0x7d,
    0xfa, 0xef, 0xc5, 0x91, 0x39, 0x72, 0xe4, 0xd3, 0xbd, 0x61, 0xc2, 0x9f,
    0x25, 0x4a, 0x94, 0x33, 0x66, 0xcc, 0x83, 0x1d, 0x3a, 0x74, 0xe8, 0xcb,
    0x8d, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36, 0x6c,
    0xd8, 0xab, 0x4d, 0x9a, 0x2f, 0x5e, 0xbc, 0x63, 0xc6, 0x97, 0x35, 0x6a,
    0xd4, 0xb3, 0x7d, 0xfa, 0xef, 0xc5, 0x91, 0x39, 0x72, 0xe4, 0xd3, 0xbd,
    0x61, 0xc2, 0x9f, 0x25, 0x4a, 0x94, 0x33, 0x66, 0xcc, 0x83, 0x1d, 0x3a,
    0x74, 0xe8, 0xcb, 0x8d};

// upstream AesBenchmark's key expansion (common/aes_benchmark.cc), as free functions of the key
static void WordToBytes(uint32_t word, uint8_t *bytes) {
  bytes[0] = (word & 0xff000000) >> 24;
  bytes[1] = (word & 0x00ff0000) >> 16;
  bytes[2] = (word & 0x0000ff00) >> 8;
  bytes[3] = (word & 0x000000ff) >> 0;
}

static uint32_t BytesToWord(const uint8_t *bytes) {
  return (bytes[0] << 24) + (bytes[1] << 16) + (bytes[2] << 8) + bytes[3];
}

static uint32_t RotateWord(uint32_t word) {
  uint32_t after_rotation;
  uint8_t bytes[5];
  WordToBytes(word, bytes);
  bytes[4] = bytes[0];

  after_rotation = BytesToWord(bytes + 1);
  return after_rotation;
}

static uint32_t SubWord(uint32_t word) {
  uint32_t after_subword;
  uint8_t bytes[4];

  WordToBytes(word, bytes);

  for (int i = 0; i < 4; i++) {
    bytes[i] = s[bytes[i]];
  }

  after_subword = BytesToWord(bytes);
  return after_subword;
}

static void ExpandKey(const uint8_t *key_, uint32_t *expanded_key_) {
  for (int i = 0; i < kKeyLengthInWords; i++) {
    expanded_key_[i] = BytesToWord(key_ + 4 * i);
  }

  uint32_t temp;
  for (int i = kKeyLengthInWords; i < kExpandedKeyLengthInWords; i++) {
    temp = expanded_key_[i - 1];

    if (i % kKeyLengthInWords == 0) {
      uint32_t after_rotate_word = RotateWord(temp);
      uint32_t after_sub_word = SubWord(after_rotate_word);
      uint32_t rcon_word = Rcon[i / kKeyLengthInWords] << 24;
      temp = after_sub_word ^ rcon_word;
    } else if (i % kKeyLengthInWords == 4) {
      temp = SubWord(temp);
    }
    expanded_key_[i] = expanded_key_[i - kKeyLengthInWords] ^ temp;
  }
}

__device__ void AddRoundKeyGpu(uint8_t *state, uint32_t *exp_key, int offset) {
  uint8_t *key_bytes = reinterpret_cast<uint8_t *>(exp_key) + 16 * offset;
  state[0] ^= key_bytes[3];
  state[1] ^= key_bytes[2];
  state[2] ^= key_bytes[1];
  state[3] ^= key_bytes[0];
  state[4] ^= key_bytes[7];
  state[5] ^= key_bytes[6];
  state[6] ^= key_bytes[5];
  state[7] ^= key_bytes[4];
  state[8] ^= key_bytes[11];
  state[9] ^= key_bytes[10];
  state[10] ^= key_bytes[9];
  state[11] ^= key_bytes[8];
  state[12] ^= key_bytes[15];
  state[13] ^= key_bytes[14];
  state[14] ^= key_bytes[13];
  state[15] ^= key_bytes[12];
}

__device__ void SubBytesGpu(uint8_t *state, uint8_t *s) {
  state[0] = s[state[0]];
  state[1] = s[state[1]];
  state[2] = s[state[2]];
  state[3] = s[state[3]];
  state[4] = s[state[4]];
  state[5] = s[state[5]];
  state[6] = s[state[6]];
  state[7] = s[state[7]];
  state[8] = s[state[8]];
  state[9] = s[state[9]];
  state[10] = s[state[10]];
  state[11] = s[state[11]];
  state[12] = s[state[12]];
  state[13] = s[state[13]];
  state[14] = s[state[14]];
  state[15] = s[state[15]];
}

__device__ void ShiftRowsGpu(uint8_t *state) {
  uint8_t new_state[16];
  new_state[0] = state[0];
  new_state[1] = state[5];
  new_state[2] = state[10];
  new_state[3] = state[15];
  new_state[4] = state[4];
  new_state[5] = state[9];
  new_state[6] = state[14];
  new_state[7] = state[3];
  new_state[8] = state[8];
  new_state[9] = state[13];
  new_state[10] = state[2];
  new_state[11] = state[7];
  new_state[12] = state[12];
  new_state[13] = state[1];
  new_state[14] = state[6];
  new_state[15] = state[11];

  state[0] = new_state[0];
  state[1] = new_state[1];
  state[2] = new_state[2];
  state[3] = new_state[3];
  state[4] = new_state[4];
  state[5] = new_state[5];
  state[6] = new_state[6];
  state[7] = new_state[7];
  state[8] = new_state[8];
  state[9] = new_state[9];
  state[10] = new_state[10];
  state[11] = new_state[11];
  state[12] = new_state[12];
  state[13] = new_state[13];
  state[14] = new_state[14];
  state[15] = new_state[15];
}

__device__ void MixColumnsGpu(uint8_t *state) {
  for (int i = 0; i < 4; i++) {
    uint8_t *word = state + 4 * i;
    uint8_t a[4];
    uint8_t b[4];
    uint8_t high_bit;
    for (int j = 0; j < 4; j++) {
      a[j] = word[j];
      high_bit = word[j] & 0x80;
      b[j] = word[j] << 1;
      if (high_bit == 0x80) {
        b[j] ^= 0x1b;
      }
    }
    word[0] = b[0] ^ a[3] ^ a[2] ^ b[1] ^ a[1];
    word[1] = b[1] ^ a[0] ^ a[3] ^ b[2] ^ a[2];
    word[2] = b[2] ^ a[1] ^ a[0] ^ b[3] ^ a[3];
    word[3] = b[3] ^ a[2] ^ a[1] ^ b[0] ^ a[0];
  }
}

__global__ void aes_hip(uint8_t *input,
                        uint32_t *expanded_key, uint8_t *s) {
  uint8_t state[16];

  uint tid = hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x;

  for (int i = 0; i < 16; i++) {
    state[i] = input[tid * 16 + i];
  }

  AddRoundKeyGpu(state, expanded_key, 0);

  for (int i = 1; i < 14; i++) {
    SubBytesGpu(state, s);
    ShiftRowsGpu(state);
    MixColumnsGpu(state);
    AddRoundKeyGpu(state, expanded_key, i);
  }

  SubBytesGpu(state, s);
  ShiftRowsGpu(state);
  AddRoundKeyGpu(state, expanded_key, 14);

  for (int i = 0; i < 16; i++) {
    input[tid * 16 + i] = state[i];
  }
}

static uint8_t *d_ciphertext_;
static uint32_t *d_key_;
static uint8_t *d_s_;

void impl_run(const Input &in, Output &out) {
  const uint64_t text_length_ = in.text_length;
  uint32_t expanded_key_[kExpandedKeyLengthInWords];

  // upstream AesHipBenchmark::Initialize (its device part)
  hipMalloc(&d_ciphertext_, text_length_ * sizeof(uint8_t));
  hipMalloc(&d_key_, kExpandedKeyLengthInBytes);
  hipMalloc(&d_s_, 256 * sizeof(uint8_t));

  // upstream AesHipBenchmark::Run
  ExpandKey(in.key, expanded_key_);

  hipMemcpy(d_ciphertext_, in.plaintext, text_length_, hipMemcpyHostToDevice);
  hipMemcpy(d_key_, expanded_key_, kExpandedKeyLengthInBytes,
            hipMemcpyHostToDevice);
  hipMemcpy(d_s_, s, 256 * sizeof(uint8_t), hipMemcpyHostToDevice);

  auto num_blocks = text_length_ / 16;

  dim3 grid_size(static_cast<size_t>(num_blocks / 64.00));
  dim3 block_size(64);

  hipLaunchKernelGGL(aes_hip, dim3(grid_size), dim3(block_size),
                  0, 0, d_ciphertext_, d_key_, d_s_);
  hipMemcpy(out.ciphertext, d_ciphertext_, text_length_, hipMemcpyDeviceToHost);
}

// upstream AesHipBenchmark::Cleanup (its device part)
void impl_release() {
  hipFree(d_ciphertext_);
  hipFree(d_key_);
  hipFree(d_s_);  // [HPC-Performance-AI] also the S-box buffer, which upstream never freed
}
