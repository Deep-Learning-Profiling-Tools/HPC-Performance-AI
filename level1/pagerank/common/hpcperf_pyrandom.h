#ifndef HPCPERF_PYRANDOM_H
#define HPCPERF_PYRANDOM_H
//
// HPC-Performance-AI (Level 1 size tiers, 2026-11-24): CPython's random.Random -- the generator of
// data/gen_input.py -- for the driver's in-process input generator (--gen), so that a generated input of the same
// size and seed is the same data as the configure-time file (the same header as level1/aes/common). MT19937 seeded like random.Random(seed) for an integer
// seed below 2**32 (init_by_array with the key [seed], CPython Modules/_randommodule.c random_seed / init_by_array /
// genrand_uint32), getrandbits(k) for k <= 32 (genrand_uint32() >> (32 - k), _random_Random_getrandbits_impl) and
// randbelow(n) = Lib/random.py _randbelow_with_getrandbits (k = n.bit_length(); draw k bits until r < n), which
// random.randrange(n) and random.randint(a, b) = a + randbelow(b - a + 1) use. Host code, before the ROI.
//
#include <cstdint>

class HpcperfPyRandom {
 public:
  explicit HpcperfPyRandom(uint32_t seed) {
    // init_genrand(19650218), then init_by_array(key = [seed], key_length = 1)
    mt_[0] = 19650218U;
    for (int i = 1; i < kN; i++) mt_[i] = 1812433253U * (mt_[i - 1] ^ (mt_[i - 1] >> 30)) + static_cast<uint32_t>(i);
    int i = 1;
    for (int k = kN; k; k--) {  // k = max(N, key_length) = N; j stays 0 (key_length 1)
      mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1664525U)) + seed;
      i++;
      if (i >= kN) { mt_[0] = mt_[kN - 1]; i = 1; }
    }
    for (int k = kN - 1; k; k--) {
      mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1566083941U)) - static_cast<uint32_t>(i);
      i++;
      if (i >= kN) { mt_[0] = mt_[kN - 1]; i = 1; }
    }
    mt_[0] = 0x80000000U;
    index_ = kN;
  }

  uint32_t genrand_uint32() {
    uint32_t y;
    if (index_ >= kN) {
      int kk;
      for (kk = 0; kk < kN - kM; kk++) {
        y = (mt_[kk] & kUpper) | (mt_[kk + 1] & kLower);
        mt_[kk] = mt_[kk + kM] ^ (y >> 1) ^ ((y & 1U) ? kMatrixA : 0U);
      }
      for (; kk < kN - 1; kk++) {
        y = (mt_[kk] & kUpper) | (mt_[kk + 1] & kLower);
        mt_[kk] = mt_[kk + (kM - kN)] ^ (y >> 1) ^ ((y & 1U) ? kMatrixA : 0U);
      }
      y = (mt_[kN - 1] & kUpper) | (mt_[0] & kLower);
      mt_[kN - 1] = mt_[kM - 1] ^ (y >> 1) ^ ((y & 1U) ? kMatrixA : 0U);
      index_ = 0;
    }
    y = mt_[index_++];
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680U;
    y ^= (y << 15) & 0xefc60000U;
    y ^= (y >> 18);
    return y;
  }

  // random.getrandbits(k), 1 <= k <= 32
  uint32_t getrandbits(int k) { return genrand_uint32() >> (32 - k); }

  // random.randrange(n) for 1 <= n < 2**32 (Lib/random.py _randbelow_with_getrandbits)
  uint32_t randbelow(uint32_t n) {
    int k = 0;
    for (uint32_t v = n; v; v >>= 1) k++;  // n.bit_length()
    uint32_t r = getrandbits(k);
    while (r >= n) r = getrandbits(k);
    return r;
  }

 private:
  static const int kN = 624;
  static const int kM = 397;
  static const uint32_t kMatrixA = 0x9908b0dfU;
  static const uint32_t kUpper = 0x80000000U;
  static const uint32_t kLower = 0x7fffffffU;
  uint32_t mt_[kN];
  int index_;
};

#endif  // HPCPERF_PYRANDOM_H
