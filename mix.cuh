// BC3Mix for the fixed 512-bit input of BC3Hash block headers.
// Little-endian limbs. All moduli are 2^(32*N) - c.
#define D __device__ __constant__
#define F __device__
using Byte = unsigned char;
using Word = unsigned;
using Wide = unsigned long long;
template <int N> struct U {
  Word v[N];
  F bool bit(int i) const { return (v[i / 32] >> (i % 32)) & 1; }
  F bool zero() const {
    Word a = 0;
    for (int i = 0; i < N; i++)
      a |= v[i];
    return !a;
  }
  F U operator~() const {
    U a;
    for (int i = 0; i < N; i++)
      a.v[i] = ~v[i];
    return a;
  }
  F U operator^(U b) const {
    for (int i = 0; i < N; i++)
      b.v[i] ^= v[i];
    return b;
  }
  F U operator&(U b) const {
    for (int i = 0; i < N; i++)
      b.v[i] &= v[i];
    return b;
  }
  F U add(U b, Word &carry) const {
    Wide t = 0;
    for (int i = 0; i < N; i++) {
      t = Wide(v[i]) + b.v[i] + (t >> 32);
      b.v[i] = Word(t);
    }
    carry = t >> 32;
    return b;
  }
  F U operator+(U b) const {
    Word c;
    return add(b, c);
  }
  F U r(int n) const {
    U a;
    int j = n / 32, s = n % 32;
    for (int i = 0; i < N; i++)
      a.v[i] = (v[(i + j) % N] >> s) | (s ? v[(i + j + 1) % N] << (32 - s) : 0);
    return a;
  }
  F U shift(int n) const {
    U a = r(n);
    for (int i = 0; i < N; i++)
      a.v[i] &=
          i + n / 32 >= N ? 0u : (i + n / 32 == N - 1 ? ~0u >> (n % 32) : ~0u);
    return a;
  }
};
#include "constants.cuh"
using B = U<8>;
template <int N> F U<N> small(Wide n) { return U<N>{{Word(n), Word(n >> 32)}}; }
template <int N> F U<N> norm(U<N> a, Wide c) {
  Word carry;
  auto b = a.add(small<N>(c), carry);
  return carry ? b : a;
}
constexpr Wide curve = 0x1000003d1ULL;
template <int N, Wide C> F __forceinline__ U<N> mul(U<N> a, U<N> b) {
  Word t[2 * N] = {};
  for (int i = 0; i < N; i++) {
    Wide z = 0;
    for (int j = 0; j < N; j++) {
      z = Wide(a.v[i]) * b.v[j] + t[i + j] + (z >> 32);
      t[i + j] = Word(z);
    }
    t[i + N] = z >> 32;
  }
  U<N> out;
  Wide z = 0;
  for (int i = 0; i < N; i++) {
    z = Wide(t[N + i]) * Word(C) + t[i] + (z >> 32);
    if (C == curve && i)
      z += t[N + i - 1];
    out.v[i] = Word(z);
  }
  Wide carry = (z >> 32) + (C == curve ? Wide(t[2 * N - 1]) : 0);
  while (carry) {
    Wide f = carry * Word(C);
    Word hi;
    out = out.add(small<N>(f), hi);
    if constexpr (C == curve) {
      U<N> y = {};
      y.v[1] = Word(carry);
      y.v[2] = Word(carry >> 32);
      Word extra;
      out = out.add(y, extra);
      hi += extra;
    }
    carry = hi;
  }
  return norm(out, C);
}
template <int N, Wide C> F __noinline__ U<N> power(U<N> a, U<N> e) {
  // Fixed four-bit windows keep all lanes on the same sequence of operations.
  U<N> table[16];
  table[0] = small<N>(1);
  table[1] = a;
#pragma unroll 1
  for (int i = 2; i < 16; ++i)
    table[i] = mul<N, C>(table[i - 1], a);
  U<N> x = table[e.v[N - 1] >> 28];
  for (int pos = N * 8 - 2; pos >= 0; --pos) {
#pragma unroll 1
    for (int j = 0; j < 4; ++j)
      x = mul<N, C>(x, x);
    x = mul<N, C>(x, table[(e.v[pos / 8] >> (4 * (pos % 8))) & 15]);
  }
  return x;
}
F B plusP(B a, B b) {
  Word h;
  a = a.add(b, h);
  return h ? a + small<8>(curve) : norm(a, curve);
}
F B sub(B a, B b) {
  return plusP(a,
               norm(~b + small<8>(1) + ~small<8>(curve) + small<8>(1), curve));
}
F __noinline__ B times(B a, B b) { return mul<8, curve>(a, b); }
F B twice(B a) { return plusP(a, a); }
struct Point {
  B x, y;
};
// Forward fixed-point multiplication for the four BC3 round constants.
F __noinline__ Point point_reference(B k, int index) {
  B a = points[2 * index], b = points[2 * index + 1], x = {}, y = {}, z = {};
  for (int i = 255; i >= 0; --i) {
    if (!z.zero()) {
      B yy = times(y, y), s = twice(twice(times(x, yy))), xx = times(x, x),
        m = plusP(twice(xx), xx);
      z = twice(times(y, z));
      x = sub(times(m, m), twice(s));
      y = sub(times(m, sub(s, x)), twice(twice(twice(times(yy, yy)))));
    }
    if (!k.bit(i))
      continue;
    if (z.zero()) {
      x = a;
      y = b;
      z = small<8>(1);
      continue;
    }
    B zz = times(z, z), h = sub(times(a, zz), x),
      r = sub(times(b, times(z, zz)), y);
    B hh = times(h, h), hhh = times(hh, h), v = times(x, hh);
    z = times(z, h);
    x = sub(sub(times(r, r), hhh), twice(v));
    y = sub(times(r, sub(v, x)), times(y, hhh));
  }
  if (z.zero())
    return {points[8], points[9]};
  B inv = power<8, curve>(z, ~small<8>(curve + 1)), ii = times(inv, inv);
  return {times(x, ii), times(y, times(ii, inv))};
}
// Fixed-base window table for the four public BC3 constants. Build once on
// each device using the original forward operation, outside the scan kernel.
__device__ Point windows[4][32][255];
// The last BC3 rounds use the same public base on every scan.
__device__ B fixed_powers[32][256];
F __noinline__ B fixed_power(B e) {
  B value = fixed_powers[0][e.v[0] & 255];
  for (int i = 1; i < 32; ++i) {
    Word digit = (e.v[i / 4] >> (8 * (i % 4))) & 255;
    value = mul<8, p256>(value, fixed_powers[i][digit]);
  }
  return value;
}

__global__ void prepare_windows() {
  int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id < 32 * 256) {
    int pos = id / 256;
    B exponent = {};
    exponent.v[pos / 4] = Word(id % 256) << (8 * (pos % 4));
    fixed_powers[pos][id % 256] = power<8, p256>(g256, exponent);
  }
  if (id >= 4 * 32 * 255)
    return;
  int base_id = id / (32 * 255), pos = id / 255 % 32, digit = id % 255 + 1;
  B k = {};
  k.v[pos / 4] = Word(digit) << (8 * (pos % 4));
  windows[base_id][pos][digit - 1] = point_reference(k, base_id);
}

F __noinline__ Point point(B k, int index) {
  B x = {}, y = {}, z = {};
  for (int pos = 31; pos >= 0; --pos) {
    Word digit = (k.v[pos / 4] >> (8 * (pos % 4))) & 255;
    if (!digit)
      continue;
    const Point &p = windows[index][pos][digit - 1];
    if (z.zero()) {
      x = p.x;
      y = p.y;
      z = small<8>(1);
      continue;
    }
    B zz = times(z, z), h = sub(times(p.x, zz), x);
    // Preserve the reference behavior for exceptional additions.
    if (h.zero())
      return point_reference(k, index);
    B r = sub(times(p.y, times(z, zz)), y);
    B hh = times(h, h), hhh = times(hh, h), v = times(x, hh);
    z = times(z, h);
    x = sub(sub(times(r, r), hhh), twice(v));
    y = sub(times(r, sub(v, x)), times(y, hhh));
  }
  if (z.zero())
    return {points[8], points[9]};
  B inv = power<8, curve>(z, ~small<8>(curve + 1)), ii = times(inv, inv);
  return {times(x, ii), times(y, times(ii, inv))};
}
template <int N> F U<N> ch(U<N> x, U<N> y, U<N> z) {
  return (x & y) ^ (~x & z);
}
template <int N> F U<N> maj(U<N> x, U<N> y, U<N> z) {
  return (x & y) ^ (x & z) ^ (y & z);
}
template <int N> F U<N * 2> join(U<N> x, U<N> y) {
  U<N * 2> v;
  for (int i = 0; i < N; i++) {
    v.v[i] = y.v[i];
    v.v[i + N] = x.v[i];
  }
  return v;
}
template <int N, int M> F U<N> cast(U<M> x) {
  U<N> v = {};
  for (int i = 0; i < N && i < M; i++)
    v.v[i] = x.v[i];
  return v;
}
F U<2> S0(U<2> x) { return x.r(28) ^ x.r(34) ^ x.r(39); }
F U<2> S1(U<2> x) { return x.r(14) ^ x.r(18) ^ x.r(41); }
F U<2> s0(U<2> x) { return x.r(1) ^ x.r(8) ^ x.shift(7); }
F U<2> s1(U<2> x) { return x.r(19) ^ x.r(61) ^ x.shift(6); }
F U<2> beta(U<2> x) { return x ^ S0(x) ^ S1(x) ^ s0(x) ^ s1(x) ^ x.r(13); }
F U<2> mixG(U<2> x, U<2> y) {
  return x ^ beta(y) ^ y.r(30) ^ s1(x).r(26) ^ y.shift(12);
}
F U<4> S0(U<4> x) { return x.r(57) ^ x.r(63) ^ x.r(92); }
F U<4> S1(U<4> x) { return x.r(35) ^ x.r(44) ^ x.r(51); }
F U<4> s0(U<4> x) { return x.r(42) ^ x.r(83) ^ x.shift(20); }
F U<4> s1(U<4> x) { return x.r(24) ^ x.r(119) ^ x.shift(18); }
F U<4> beta(U<4> x) { return x ^ S0(x) ^ S1(x) ^ s0(x) ^ s1(x) ^ x.r(74); }
F U<4> mixG(U<4> x, U<4> y) {
  return x ^ beta(y) ^ y.r(48) ^ s1(x).r(29) ^ y.shift(22);
}
F U<8> S0(U<8> x) { return x.r(113) ^ x.r(146) ^ x.r(171); }
F U<8> S1(U<8> x) { return x.r(88) ^ x.r(97) ^ x.r(201); }
F U<8> s0(U<8> x) { return x.r(131) ^ x.r(57) ^ x.shift(56); }
F U<8> s1(U<8> x) { return x.r(53) ^ x.r(247) ^ x.shift(26); }
F U<8> beta(U<8> x) { return x ^ S0(x) ^ S1(x) ^ s0(x) ^ s1(x) ^ x.r(175); }
F U<8> mixG(U<8> x, U<8> y) {
  return x ^ beta(y) ^ y.r(58) ^ s1(x).r(73) ^ y.shift(32);
}
F __noinline__ B mix(const Byte *data) {
  U<2> a[8], c[8];
  for (int i = 0; i < 8; i++) {
    Wide v = 0;
    for (int j = 0; j < 8; j++)
      v = v * 256 + data[i * 8 + j];
    a[i] = small<2>(v);
    c[i] = a[i] ^ base[i];
  }
  for (int i = 0; i < 32; i++) {
    int t = i % 8;
    if (i >= 8) {
      U<2> m = {};
      for (int j = 0; j < 4; j++)
        m = m + mixG(a[(t + j) % 8], a[(t + j + 4) % 8]);
      a[t] = m;
    }
    auto d1 = power<2, P64>(c[0] ^ s0(c[1]), E64) + c[5].r(7) + c[4].r(51);
    auto d2 = power<2, P64>(c[2] ^ s1(c[3]), E64) + ch(c[4], c[5], c[6]) +
              maj(c[0], c[3], c[7]);
    auto d3 = c[7] + S0(c[6]) + cast<2>(rc[i]);
    auto d4 = c[4] + S1(c[0]) + d1 + a[t] + power<2, p64>(g64, d3);
    c[7] = c[6];
    c[6] = c[5] + d1 + s0(mul<2, P64>(d1, d3));
    c[5] = c[4] + s1(d2 ^ d3);
    c[4] = c[3];
    c[3] = c[2] + d4;
    c[2] = c[1];
    c[1] = c[0] ^ d3;
    c[0] = mixG(d1, d2) + (d3 ^ d4) + beta(mul<2, P64>(d2, d4));
  }
  U<4> m[8];
  for (int i = 0; i < 8; i++)
    m[i] = cast<4>(a[i]);
  auto x = join(c[0], c[4]), y = join(c[1], c[5]), z = join(c[2], c[6]),
       w = join(c[3], c[7]);
  for (int i = 32; i < 48; i++) {
    int t = i % 8;
    m[t] = beta(m[t]) + beta(m[(t + 1) % 8]) + beta(m[(t + 4) % 8]) +
           beta(m[(t + 5) % 8]);
    auto u = power<4, P128>(x ^ beta(z), E128) + s0(y ^ w) + ch(y, z, w);
    auto v = power<4, P128>(y ^ beta(w), E128) + s1(x ^ z) + maj(x, y, z);
    auto r = (~x).r(99) + (~y).r(7) + z + ~w + m[t] + power<4, p128>(g128, z);
    auto s = (~z).r(99) + w.r(7) + y + ~x + cast<4>(rc[i]);
    w = z + u;
    z = y;
    y = x + r + beta(s);
    x = v + S0(u ^ r ^ s);
  }
  B n[8];
  for (int i = 0; i < 8; i++)
    n[i] = cast<8>(m[i]);
  B h = join(x, z), l = join(y, w);
  for (int i = 48; i < 64; i++) {
    int t = i % 8;
    n[t] = beta(n[(t + 1) % 8]) + beta(n[(t + 2) % 8]) + beta(n[(t + 6) % 8]) +
           beta(n[(t + 7) % 8]);
    B j = power<8, P256>(h.r(245) ^ l, E256) + beta(h ^ l);
    B k = power<8, P256>(h ^ beta(~l), E256) + mixG(h, l);
    B r = mixG(j, k) + power<8, P256>(j, E256) + rc[i];
    B s = mixG(r, beta(l)) + power<8, P256>(k, E256) + n[t] + ch(j, k, r);
    Point A = point(h, 0), C = point(l, 1), E = point(j, 2), G = point(r, 3);
    l = h + mixG(j, r) + maj(k, r, s) + A.x + C.y + ch(j, A.y, C.x) +
        beta(E.y) + G.x;
    h = beta(k) + mixG(r, s) + S1(mul<8, P256>(j, k)) + maj(C.x, A.y, A.x) +
        S0(E.x) + G.y;
  }
  for (int i = 0; i < 64; i++) {
    B j = fixed_power(h) + beta(l);
    B k = fixed_power(l) + mixG(h, l) + ch(j, l, h);
    B r =
        power<8, p256>(k, ~small<8>(p256 + 1)) + beta(h) + beta(l ^ j ^ fc[i]);
    l = (j ^ h) + maj(j, k, l) + beta(r);
    h = beta(j) + k;
  }
  return h + beta(l);
}
