constexpr int kRateBytes = 136;

__device__ __forceinline__ uint64_t rotl64(uint64_t x, int n) {
  return (x << n) | (x >> (64 - n));
}

__device__ void keccakf(uint64_t st[25]) {
  static const uint64_t RC[24] = {
      0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
      0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
      0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
      0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
      0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
      0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
      0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
      0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};

  static const int RHO[24] = {1,  3,  6,  10, 15, 21, 28, 36, 45, 55, 2,  14,
                              27, 41, 56, 8,  25, 43, 62, 18, 39, 61, 20, 44};

  static const int PI[24] = {10, 7,  11, 17, 18, 3, 5,  16, 8,  21, 24, 4,
                             15, 23, 19, 13, 12, 2, 20, 14, 22, 9,  6,  1};

  for (int round = 0; round < 24; ++round) {
    uint64_t bc[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
    }

#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const uint64_t t = bc[(i + 4) % 5] ^ rotl64(bc[(i + 1) % 5], 1);
      st[i] ^= t;
      st[i + 5] ^= t;
      st[i + 10] ^= t;
      st[i + 15] ^= t;
      st[i + 20] ^= t;
    }

    uint64_t t = st[1];
#pragma unroll
    for (int i = 0; i < 24; ++i) {
      const int j = PI[i];
      const uint64_t tmp = st[j];
      st[j] = rotl64(t, RHO[i]);
      t = tmp;
    }

#pragma unroll
    for (int j = 0; j < 25; j += 5) {
      const uint64_t a0 = st[j + 0];
      const uint64_t a1 = st[j + 1];
      const uint64_t a2 = st[j + 2];
      const uint64_t a3 = st[j + 3];
      const uint64_t a4 = st[j + 4];
      st[j + 0] = a0 ^ ((~a1) & a2);
      st[j + 1] = a1 ^ ((~a2) & a3);
      st[j + 2] = a2 ^ ((~a3) & a4);
      st[j + 3] = a3 ^ ((~a4) & a0);
      st[j + 4] = a4 ^ ((~a0) & a1);
    }

    st[0] ^= RC[round];
  }
}

__device__ __forceinline__ uint64_t readLe64(const unsigned char *p) {
  return ((uint64_t)p[0]) | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16) |
         ((uint64_t)p[3] << 24) | ((uint64_t)p[4] << 32) |
         ((uint64_t)p[5] << 40) | ((uint64_t)p[6] << 48) |
         ((uint64_t)p[7] << 56);
}

__device__ __forceinline__ void writeLe64(unsigned char *p, uint64_t v) {
  p[0] = static_cast<unsigned char>(v & 0xffULL);
  p[1] = static_cast<unsigned char>((v >> 8) & 0xffULL);
  p[2] = static_cast<unsigned char>((v >> 16) & 0xffULL);
  p[3] = static_cast<unsigned char>((v >> 24) & 0xffULL);
  p[4] = static_cast<unsigned char>((v >> 32) & 0xffULL);
  p[5] = static_cast<unsigned char>((v >> 40) & 0xffULL);
  p[6] = static_cast<unsigned char>((v >> 48) & 0xffULL);
  p[7] = static_cast<unsigned char>((v >> 56) & 0xffULL);
}

__device__ void sha3_256_once(const unsigned char *in, size_t len,
                              unsigned char out[32]) {
  uint64_t st[25];
  unsigned char block[kRateBytes];

#pragma unroll
  for (int i = 0; i < 25; ++i)
    st[i] = 0;
#pragma unroll
  for (int i = 0; i < kRateBytes; ++i)
    block[i] = 0;

  for (size_t i = 0; i < len; ++i) {
    block[i] = in[i];
  }

  block[len] ^= 0x06;
  block[kRateBytes - 1] ^= 0x80;

#pragma unroll
  for (int i = 0; i < (kRateBytes / 8); ++i) {
    st[i] ^= readLe64(block + i * 8);
  }

  keccakf(st);

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    writeLe64(out + i * 8, st[i]);
  }
}

__device__ void sha3_256t(const unsigned char header80[80],
                          unsigned char out[32]) {
  unsigned char h[32];
  sha3_256_once(header80, 80, h);
  sha3_256_once(h, 32, h);
  sha3_256_once(h, 32, out);
}
