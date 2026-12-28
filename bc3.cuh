// Fixed-length, domain-separated components of BC3Hash.
template <class T> F T rr(T x, int n) {
  return (x >> n) | (x << (sizeof(T) * 8 - n));
}
F void sponge(const Byte *p, int len, Byte *out, int size) {
  uint64_t state[25] = {};
  Byte *b = (Byte *)state;
  int rate = 200 - 2 * size;
  while (len >= rate) {
    for (int i = 0; i < rate; i++)
      b[i] ^= p[i];
    keccakf(state);
    p += rate;
    len -= rate;
  }
  for (int i = 0; i < len; i++)
    b[i] ^= p[i];
  b[len] ^= 6;
  b[rate - 1] ^= 128;
  keccakf(state);
  memcpy(out, b, size);
}
F void sha512(Byte *p, int len, Byte *out) {
  memset(p + len, 0, 256 - len);
  p[len] = 128;
  p[254] = len >> 5;
  p[255] = len << 3;
  Wide h[8];
  memcpy(h, iv, 64);
  for (int block = 0; block < 2; block++) {
    Wide w[16], a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5],
                g = h[6], z = h[7];
    for (int i = 0; i < 80; i++) {
      int t = i % 16;
      if (i < 16) {
        Wide x = 0;
        for (int j = 0; j < 8; j++)
          x = x * 256 + *p++;
        w[t] = x;
      } else {
        Wide x = w[(t + 1) % 16], y = w[(t + 14) % 16];
        w[t] += (rr(x, 1) ^ rr(x, 8) ^ (x >> 7)) + w[(t + 9) % 16] +
                (rr(y, 19) ^ rr(y, 61) ^ (y >> 6));
      }
      Wide u = z + (rr(e, 14) ^ rr(e, 18) ^ rr(e, 41)) + ((e & f) ^ (~e & g)) +
               keys[i] + w[t];
      Wide v =
          (rr(a, 28) ^ rr(a, 34) ^ rr(a, 39)) + ((a & b) ^ (a & c) ^ (b & c));
      z = g;
      g = f;
      f = e;
      e = d + u;
      d = c;
      c = b;
      b = a;
      a = u + v;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += z;
  }
  for (int i = 0; i < 64; i++)
    out[i] = h[i / 8] >> (56 - i % 8 * 8);
}
D Byte sigma[10][16] = {{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
                        {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
                        {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
                        {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
                        {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
                        {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
                        {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
                        {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
                        {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
                        {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0}};
template <class T>
F void blake(Byte *p, int len, Byte *out, const Byte *person) {
  constexpr bool big = sizeof(T) == 8;
  constexpr int size = 16 * sizeof(T);
  T h[8], v[16], m[16];
  for (int i = 0; i < 8; i++)
    h[i] = big ? iv[i] : iv[i] >> 32;
  h[0] ^= 0x1010000 + size / 2;
  for (int i = 0; i < 2 * sizeof(T); i++)
    ((Byte *)(h + 6))[i] ^= person[i];
  for (int off = 0; off < len; off += size) {
    bool last = off + size >= len;
    memset(m, 0, size);
    memcpy(m, p + off, last ? len - off : size);
    for (int i = 0; i < 8; i++) {
      v[i] = h[i];
      v[8 + i] = big ? iv[i] : iv[i] >> 32;
    }
    v[12] ^= last ? len : off + size;
    if (last)
      v[14] = ~v[14];
    for (int i = 0; i < (big ? 12 : 10); i++)
      for (int j = 0; j < 8; j++) {
        int t = j % 4, k = j / 4;
        T &a = v[t], &b = v[4 + (t + k) % 4], &c = v[8 + (t + 2 * k) % 4],
          &d = v[12 + (t + 3 * k) % 4];
        a += b + m[sigma[i % 10][j * 2]];
        d = rr(d ^ a, big ? 32 : 16);
        c += d;
        b = rr(b ^ c, big ? 24 : 12);
        a += b + m[sigma[i % 10][j * 2 + 1]];
        d = rr(d ^ a, big ? 16 : 8);
        c += d;
        b = rr(b ^ c, big ? 63 : 7);
      }
    for (int i = 0; i < 8; i++)
      h[i] ^= v[i] ^ v[i + 8];
  }
  memcpy(out, h, size / 2);
}
D Byte order[160] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 7,  4,
    13, 1,  10, 6,  15, 3,  12, 0,  9,  5,  2,  14, 11, 8,  3,  10, 14, 4,
    9,  15, 8,  1,  2,  7,  0,  6,  13, 11, 5,  12, 1,  9,  11, 10, 0,  8,
    12, 4,  13, 3,  7,  15, 14, 5,  6,  2,  4,  0,  5,  9,  7,  12, 2,  10,
    14, 1,  3,  8,  11, 6,  15, 13, 5,  14, 7,  0,  9,  2,  11, 4,  13, 6,
    15, 8,  1,  10, 3,  12, 6,  11, 3,  7,  0,  13, 5,  10, 14, 15, 8,  12,
    4,  9,  1,  2,  15, 5,  1,  3,  7,  14, 6,  9,  11, 8,  12, 2,  10, 0,
    4,  13, 8,  6,  4,  1,  3,  11, 15, 0,  5,  12, 2,  13, 9,  7,  10, 14,
    12, 15, 10, 4,  1,  5,  8,  7,  6,  2,  13, 14, 0,  3,  9,  11};
D Byte rot[160] = {
    11, 14, 15, 12, 5,  8,  7,  9,  11, 13, 14, 15, 6,  7,  9,  8,  7,  6,
    8,  13, 11, 9,  7,  15, 7,  12, 15, 9,  11, 7,  13, 12, 11, 13, 6,  7,
    14, 9,  13, 15, 14, 8,  13, 6,  5,  12, 7,  5,  11, 12, 14, 15, 14, 15,
    9,  8,  9,  14, 5,  6,  8,  6,  5,  12, 9,  15, 5,  11, 6,  8,  13, 12,
    5,  12, 13, 14, 11, 8,  5,  6,  8,  9,  9,  11, 13, 15, 15, 5,  7,  7,
    8,  11, 14, 14, 12, 6,  9,  13, 15, 7,  12, 8,  9,  11, 7,  7,  12, 7,
    6,  15, 13, 11, 9,  7,  15, 11, 8,  6,  6,  14, 12, 13, 5,  14, 13, 13,
    7,  5,  15, 5,  8,  11, 14, 14, 6,  14, 6,  9,  12, 9,  12, 5,  15, 8,
    8,  5,  12, 9,  12, 5,  14, 6,  8,  13, 6,  5,  15, 13, 11, 11};
D Word rk[] = {0,          0x5a827999, 0x6ed9eba1, 0x8f1bbcdc, 0xa953fd4e,
               0x50a28be6, 0x5c4dd124, 0x6d703ef3, 0x7a6d76e9, 0};
F void ripemd(Byte *p, int len, Byte *out) {
  memset(p + len, 0, 192 - len);
  p[len] = 128;
  p[184] = len << 3;
  p[185] = len >> 5;
  Word h[5] = {0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0};
  for (int i = 0; i < 3; i++) {
    Word m[16], s[5] = {};
    memcpy(m, p + 64 * i, 64);
    for (int k = 0; k < 2; k++) {
      Word a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
      for (int j = k * 80; j < (k + 1) * 80; j++) {
        int r = k ? 9 - j / 16 : j / 16;
        Word f = r == 0   ? b ^ c ^ d
                 : r == 1 ? (b & c) | (~b & d)
                 : r == 2 ? (b | ~c) ^ d
                 : r == 3 ? (b & d) | (c & ~d)
                          : b ^ (c | ~d);
        Word t = rr(a + f + m[order[j]] + rk[j / 16], 32 - rot[j]) + e;
        a = e;
        e = d;
        d = rr(c, 22);
        c = b;
        b = t;
      }
      Word v[] = {a, b, c, d, e};
      for (int j = 0; j < 5; j++)
        s[j] += v[(j + 2 + k) % 5];
    }
    for (int j = 0; j < 5; j++)
      s[j] += h[(j + 1) % 5];
    memcpy(h, s, 20);
  }
  memcpy(out, h, 20);
}
// Consensus domain separator: these exact ASCII bytes are part of BC3Hash.
#define TAG(s) "BC3Hash-BlockHash-Algorithm/BitcoinIII-PoW/2026/" s
template <int N>
F int tagged(Byte *p, const char (&tag)[N], const Byte *header) {
  memcpy(p, tag, N - 1);
  memcpy(p + N - 1, header, 80);
  return N - 1 + 80;
}
F __noinline__ State start_bc3(const Byte *header, B *schedule) {
  Byte buf[256], seed[64];
  sponge(buf, tagged(buf, TAG("SHA3-512"), header), seed, 64);
  return mix_head(seed, schedule);
}
F __noinline__ void end_bc3(const Byte *header, Byte *out, B v) {
  Byte buf[256], msg[340];
  constexpr int off = sizeof(TAG("SHA3-256")) - 1;
  memcpy(msg, TAG("SHA3-256"), off);
  Byte *q = msg + off;

  sponge(buf, tagged(buf, TAG("SHA3-384"), header), q, 48);
  for (int i = 0; i < 32; i++)
    q[48 + i] = ((Byte *)&v)[31 - i];
  sha512(buf, tagged(buf, TAG("SHA-512"), header), q + 80);
  ripemd(buf, tagged(buf, TAG("RIPEMD-160"), header), q + 144);
  blake<Word>(buf, tagged(buf, TAG("BLAKE2s"), header), q + 164, ps);
  blake<Wide>(buf, tagged(buf, TAG("BLAKE2b"), header), q + 196, pb);
  sponge(msg, off + 260, out, 32);
}
