// BC3Mix for the fixed 512-bit input of BC3Hash block headers.
// Little-endian limbs. All moduli are 2^(32*N) - c.
#define D __device__ __constant__
#define F __device__
using Byte = unsigned char;
using Word = unsigned;
using Wide = unsigned long long;
template <int N> struct alignas(N >= 4 ? 16 : 8) U {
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
    if constexpr (N == 8) {
      asm("add.cc.u32 %0, %9, %17; \n\t"
          "addc.cc.u32 %1, %10, %18; \n\t"
          "addc.cc.u32 %2, %11, %19; \n\t"
          "addc.cc.u32 %3, %12, %20; \n\t"
          "addc.cc.u32 %4, %13, %21; \n\t"
          "addc.cc.u32 %5, %14, %22; \n\t"
          "addc.cc.u32 %6, %15, %23; \n\t"
          "addc.cc.u32 %7, %16, %24; \n\t"
          "addc.u32 %8, 0, 0;"
          : "=r"(b.v[0]), "=r"(b.v[1]), "=r"(b.v[2]), "=r"(b.v[3]),
            "=r"(b.v[4]), "=r"(b.v[5]), "=r"(b.v[6]), "=r"(b.v[7]), "=r"(carry)
          : "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]),
            "r"(v[6]), "r"(v[7]), "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]),
            "r"(b.v[3]), "r"(b.v[4]), "r"(b.v[5]), "r"(b.v[6]), "r"(b.v[7]));
      return b;
    }
    if constexpr (N == 4) {
      asm("add.cc.u32 %0, %5, %9; \n\t"
          "addc.cc.u32 %1, %6, %10; \n\t"
          "addc.cc.u32 %2, %7, %11; \n\t"
          "addc.cc.u32 %3, %8, %12; \n\t"
          "addc.u32 %4, 0, 0;"
          : "=r"(b.v[0]), "=r"(b.v[1]), "=r"(b.v[2]), "=r"(b.v[3]), "=r"(carry)
          : "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(b.v[0]),
            "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]));
      return b;
    }
    if constexpr (N == 2) {
      asm("add.cc.u32 %0, %3, %5; \n\t"
          "addc.cc.u32 %1, %4, %6; \n\t"
          "addc.u32 %2, 0, 0;"
          : "=r"(b.v[0]), "=r"(b.v[1]), "=r"(carry)
          : "r"(v[0]), "r"(v[1]), "r"(b.v[0]), "r"(b.v[1]));
      return b;
    }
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
  if (a.v[N - 1] != ~0u && (N > 2 || c <= 0xffffffffULL))
    return a;
  Word carry;
  auto b = a.add(small<N>(c), carry);
  return carry ? b : a;
}
constexpr Wide curve = 0x1000003d1ULL;
template <int N, Wide C, bool canonical = true>
F __forceinline__ U<N> reduce_product(const Word *t) {
  // Fold independent product limbs, then propagate carries in 32-bit chains.
  U<N> lo, shifted = {};
  Wide carry = 0;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    Wide v = Wide(t[N + i]) * Word(C) + t[i];
    lo.v[i] = Word(v);
    if (i + 1 < N)
      shifted.v[i + 1] = v >> 32;
    else
      carry = v >> 32;
  }
  Word hi;
  U<N> out = lo.add(shifted, hi);
  carry += hi;
  if constexpr (C == curve) {
    for (int i = 1; i < N; ++i)
      shifted.v[i] = t[N + i - 1];
    out = out.add(shifted, hi);
    carry += Wide(t[2 * N - 1]) + hi;
  }
  // For a single small limb, carry <= C, so this product fits in a word.
  Wide f;
  if constexpr (C <= 65535)
    f = Word(carry) * Word(C);
  else
    f = carry * Word(C);
  U<N> fold = small<N>(f);
  if constexpr (C == curve) {
    Wide upper = (f >> 32) + carry;
    fold.v[1] = Word(upper);
    fold.v[2] = Word(upper >> 32);
  }
  out = out.add(fold, hi);
  if (hi)
    return out + small<N>(C);
  return canonical ? norm(out, C) : out;
}
template <int N, Wide C> F __forceinline__ U<N> mul(U<N> a, U<N> b) {
  Word t[2 * N] = {};
#pragma unroll
  for (int i = 0; i < N; i++) {
    if constexpr (N == 8) {
      Wide p[8];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        p[j] = Wide(a.v[i]) * b.v[j] + t[i + j];
      t[i] = Word(p[0]);
      asm("add.cc.u32  %0, %8,  %9;  \n\t"
          "addc.cc.u32 %1, %10, %11; \n\t"
          "addc.cc.u32 %2, %12, %13; \n\t"
          "addc.cc.u32 %3, %14, %15; \n\t"
          "addc.cc.u32 %4, %16, %17; \n\t"
          "addc.cc.u32 %5, %18, %19; \n\t"
          "addc.cc.u32 %6, %20, %21; \n\t"
          "addc.u32    %7, %22, 0;"
          : "=r"(t[i + 1]), "=r"(t[i + 2]), "=r"(t[i + 3]), "=r"(t[i + 4]),
            "=r"(t[i + 5]), "=r"(t[i + 6]), "=r"(t[i + 7]), "=r"(t[i + 8])
          : "r"(Word(p[0] >> 32)), "r"(Word(p[1])), "r"(Word(p[1] >> 32)),
            "r"(Word(p[2])), "r"(Word(p[2] >> 32)), "r"(Word(p[3])),
            "r"(Word(p[3] >> 32)), "r"(Word(p[4])), "r"(Word(p[4] >> 32)),
            "r"(Word(p[5])), "r"(Word(p[5] >> 32)), "r"(Word(p[6])),
            "r"(Word(p[6] >> 32)), "r"(Word(p[7])), "r"(Word(p[7] >> 32)));
    } else if constexpr (N == 4) {
      Wide p[4];
#pragma unroll
      for (int j = 0; j < 4; j++)
        p[j] = Wide(a.v[i]) * b.v[j] + t[i + j];
      t[i] = Word(p[0]);
      asm("add.cc.u32 %0,%4,%5; addc.cc.u32 %1,%6,%7; addc.cc.u32 %2,%8,%9; "
          "addc.u32 %3,%10,0;"
          : "=r"(t[i + 1]), "=r"(t[i + 2]), "=r"(t[i + 3]), "=r"(t[i + 4])
          : "r"(Word(p[0] >> 32)), "r"(Word(p[1])), "r"(Word(p[1] >> 32)),
            "r"(Word(p[2])), "r"(Word(p[2] >> 32)), "r"(Word(p[3])),
            "r"(Word(p[3] >> 32)));
    } else {
      Wide z = 0;
      for (int j = 0; j < N; j++) {
        z = Wide(a.v[i]) * b.v[j] + t[i + j] + (z >> 32);
        t[i + j] = Word(z);
      }
      t[i + N] = z >> 32;
    }
  }
  return reduce_product<N, C>(t);
}
template <Wide C> F __forceinline__ B square(B a) {
  Word t[16] = {};
  {
    Wide p[7];
#pragma unroll
    for (int j = 0; j < 7; ++j)
      p[j] = Wide(a.v[0]) * a.v[1 + j] + t[1 + j];
    t[1] = Word(p[0]);
    asm("add.cc.u32 %0, %7, %8; \n\t"
        "addc.cc.u32 %1, %9, %10; \n\t"
        "addc.cc.u32 %2, %11, %12; \n\t"
        "addc.cc.u32 %3, %13, %14; \n\t"
        "addc.cc.u32 %4, %15, %16; \n\t"
        "addc.cc.u32 %5, %17, %18; \n\t"
        "addc.u32 %6, %19, 0; \n\t"
        : "=r"(t[2]), "=r"(t[3]), "=r"(t[4]), "=r"(t[5]), "=r"(t[6]),
          "=r"(t[7]), "=r"(t[8])
        : "r"(Word(p[0] >> 32)), "r"(Word(p[1])), "r"(Word(p[1] >> 32)),
          "r"(Word(p[2])), "r"(Word(p[2] >> 32)), "r"(Word(p[3])),
          "r"(Word(p[3] >> 32)), "r"(Word(p[4])), "r"(Word(p[4] >> 32)),
          "r"(Word(p[5])), "r"(Word(p[5] >> 32)), "r"(Word(p[6])),
          "r"(Word(p[6] >> 32)));
  }
  {
    Wide p[6];
#pragma unroll
    for (int j = 0; j < 6; ++j)
      p[j] = Wide(a.v[1]) * a.v[2 + j] + t[3 + j];
    t[3] = Word(p[0]);
    asm("add.cc.u32 %0, %6, %7; \n\t"
        "addc.cc.u32 %1, %8, %9; \n\t"
        "addc.cc.u32 %2, %10, %11; \n\t"
        "addc.cc.u32 %3, %12, %13; \n\t"
        "addc.cc.u32 %4, %14, %15; \n\t"
        "addc.u32 %5, %16, 0; \n\t"
        : "=r"(t[4]), "=r"(t[5]), "=r"(t[6]), "=r"(t[7]), "=r"(t[8]), "=r"(t[9])
        : "r"(Word(p[0] >> 32)), "r"(Word(p[1])), "r"(Word(p[1] >> 32)),
          "r"(Word(p[2])), "r"(Word(p[2] >> 32)), "r"(Word(p[3])),
          "r"(Word(p[3] >> 32)), "r"(Word(p[4])), "r"(Word(p[4] >> 32)),
          "r"(Word(p[5])), "r"(Word(p[5] >> 32)));
  }
  {
    Wide p[5];
#pragma unroll
    for (int j = 0; j < 5; ++j)
      p[j] = Wide(a.v[2]) * a.v[3 + j] + t[5 + j];
    t[5] = Word(p[0]);
    asm("add.cc.u32 %0, %5, %6; \n\t"
        "addc.cc.u32 %1, %7, %8; \n\t"
        "addc.cc.u32 %2, %9, %10; \n\t"
        "addc.cc.u32 %3, %11, %12; \n\t"
        "addc.u32 %4, %13, 0; \n\t"
        : "=r"(t[6]), "=r"(t[7]), "=r"(t[8]), "=r"(t[9]), "=r"(t[10])
        : "r"(Word(p[0] >> 32)), "r"(Word(p[1])), "r"(Word(p[1] >> 32)),
          "r"(Word(p[2])), "r"(Word(p[2] >> 32)), "r"(Word(p[3])),
          "r"(Word(p[3] >> 32)), "r"(Word(p[4])), "r"(Word(p[4] >> 32)));
  }
  {
    Wide p[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      p[j] = Wide(a.v[3]) * a.v[4 + j] + t[7 + j];
    t[7] = Word(p[0]);
    asm("add.cc.u32 %0, %4, %5; \n\t"
        "addc.cc.u32 %1, %6, %7; \n\t"
        "addc.cc.u32 %2, %8, %9; \n\t"
        "addc.u32 %3, %10, 0; \n\t"
        : "=r"(t[8]), "=r"(t[9]), "=r"(t[10]), "=r"(t[11])
        : "r"(Word(p[0] >> 32)), "r"(Word(p[1])), "r"(Word(p[1] >> 32)),
          "r"(Word(p[2])), "r"(Word(p[2] >> 32)), "r"(Word(p[3])),
          "r"(Word(p[3] >> 32)));
  }
  {
    Wide p[3];
#pragma unroll
    for (int j = 0; j < 3; ++j)
      p[j] = Wide(a.v[4]) * a.v[5 + j] + t[9 + j];
    t[9] = Word(p[0]);
    asm("add.cc.u32 %0, %3, %4; \n\t"
        "addc.cc.u32 %1, %5, %6; \n\t"
        "addc.u32 %2, %7, 0; \n\t"
        : "=r"(t[10]), "=r"(t[11]), "=r"(t[12])
        : "r"(Word(p[0] >> 32)), "r"(Word(p[1])), "r"(Word(p[1] >> 32)),
          "r"(Word(p[2])), "r"(Word(p[2] >> 32)));
  }
  {
    Wide p[2];
#pragma unroll
    for (int j = 0; j < 2; ++j)
      p[j] = Wide(a.v[5]) * a.v[6 + j] + t[11 + j];
    t[11] = Word(p[0]);
    asm("add.cc.u32 %0, %2, %3; \n\t"
        "addc.u32 %1, %4, 0; \n\t"
        : "=r"(t[12]), "=r"(t[13])
        : "r"(Word(p[0] >> 32)), "r"(Word(p[1])), "r"(Word(p[1] >> 32)));
  }
  {
    Wide p[1];
#pragma unroll
    for (int j = 0; j < 1; ++j)
      p[j] = Wide(a.v[6]) * a.v[7 + j] + t[13 + j];
    t[13] = Word(p[0]);
    t[14] = p[0] >> 32;
  }
  Word d[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    Wide v = Wide(a.v[i]) * a.v[i];
    d[2 * i] = Word(v);
    d[2 * i + 1] = v >> 32;
  }
#pragma unroll
  for (int i = 15; i > 0; --i)
    t[i] = __funnelshift_l(t[i - 1], t[i], 1);
  asm("add.cc.u32 %0, %0, %16; \n\t"
      "addc.cc.u32 %1, %1, %17; \n\t"
      "addc.cc.u32 %2, %2, %18; \n\t"
      "addc.cc.u32 %3, %3, %19; \n\t"
      "addc.cc.u32 %4, %4, %20; \n\t"
      "addc.cc.u32 %5, %5, %21; \n\t"
      "addc.cc.u32 %6, %6, %22; \n\t"
      "addc.cc.u32 %7, %7, %23; \n\t"
      "addc.cc.u32 %8, %8, %24; \n\t"
      "addc.cc.u32 %9, %9, %25; \n\t"
      "addc.cc.u32 %10, %10, %26; \n\t"
      "addc.cc.u32 %11, %11, %27; \n\t"
      "addc.cc.u32 %12, %12, %28; \n\t"
      "addc.cc.u32 %13, %13, %29; \n\t"
      "addc.cc.u32 %14, %14, %30; \n\t"
      "addc.u32 %15, %15, %31; \n\t"
      : "+r"(t[0]), "+r"(t[1]), "+r"(t[2]), "+r"(t[3]), "+r"(t[4]), "+r"(t[5]),
        "+r"(t[6]), "+r"(t[7]), "+r"(t[8]), "+r"(t[9]), "+r"(t[10]),
        "+r"(t[11]), "+r"(t[12]), "+r"(t[13]), "+r"(t[14]), "+r"(t[15])
      : "r"(d[0]), "r"(d[1]), "r"(d[2]), "r"(d[3]), "r"(d[4]), "r"(d[5]),
        "r"(d[6]), "r"(d[7]), "r"(d[8]), "r"(d[9]), "r"(d[10]), "r"(d[11]),
        "r"(d[12]), "r"(d[13]), "r"(d[14]), "r"(d[15]));
  return reduce_product<8, C, false>(t);
}
// Fixed public exponents p-2 have a long prefix of one bits.
// Reuse powers for 2^k - 1 rather than repeatedly multiplying by the input.
template <Wide C> F __noinline__ B squares(B x, int count) {
  do {
    x = square<C>(x);
  } while (--count);
  return x;
}
template <Wide C> F __noinline__ B inverse(B x) {
  B two = mul<8, C>(square<C>(x), x);
  B four = mul<8, C>(squares<C>(two, 2), two);
  B eight = mul<8, C>(squares<C>(four, 4), four);
  B x16 = mul<8, C>(squares<C>(eight, 8), eight);
  B x32 = mul<8, C>(squares<C>(x16, 16), x16);
  B x64 = mul<8, C>(squares<C>(x32, 32), x32);
  B x128 = mul<8, C>(squares<C>(x64, 64), x64);
  B v = mul<8, C>(squares<C>(x128, 64), x64);
  if constexpr (C != curve)
    v = mul<8, C>(squares<C>(v, 32), x32);
  constexpr Wide tail = ~(C + 1);
#pragma unroll 1
  for (int i = C == curve ? 63 : 31; i >= 0; --i) {
    v = square<C>(v);
    if ((tail >> i) & 1)
      v = mul<8, C>(v, x);
  }
  return norm(v, C);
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
      if constexpr (N == 8)
        x = square<C>(x);
      else
        x = mul<N, C>(x, x);
    x = mul<N, C>(x, table[(e.v[pos / 8] >> (4 * (pos % 8))) & 15]);
  }
  return x;
}
// The three public round exponents never change. Decode them once at
// compile time, using the standard left-to-right sliding window method.
// The general power() above still handles variable setup exponents.
struct Step {
  Byte squares, odd_index;
};
template <int N, int W> struct Schedule {
  Step steps[(32 * N + W - 1) / W] = {};
  int size = 0;

  constexpr Schedule() = default;
  constexpr Schedule(U<N> exponent) {
    int bit = 32 * N - 1;
    int previous = 32 * N;
    while (bit >= 0) {
      if (!((exponent.v[bit / 32] >> (bit % 32)) & 1)) {
        --bit;
        continue;
      }
      int low = bit >= W - 1 ? bit - W + 1 : 0;
      while (!((exponent.v[low / 32] >> (low % 32)) & 1))
        ++low;
      Word digit = 0;
      for (int j = bit; j >= low; --j)
        digit = (digit << 1) | ((exponent.v[j / 32] >> (j % 32)) & 1);
      steps[size++] = {Byte(previous - low), Byte(digit / 2)};
      previous = low;
      bit = low - 1;
    }
  }
};
static_assert((E64.v[0] & E128.v[0] & E256.v[0] & 1) != 0,
              "Round schedules require odd exponents");
D Schedule<2, 3> steps64 = Schedule<2, 3>(E64);
D Schedule<4, 4> steps128 = Schedule<4, 4>(E128);
D Schedule<8, 4> steps256 = Schedule<8, 4>(E256);

template <int N, Wide C, int W>
F __noinline__ U<N> round_power(U<N> a, const Schedule<N, W> &plan) {
  U<N> odd[1 << (W - 1)];
  odd[0] = a;
  U<N> a2 = mul<N, C>(a, a);
#pragma unroll 1
  for (int i = 1; i < (1 << (W - 1)); ++i)
    odd[i] = mul<N, C>(odd[i - 1], a2);
  U<N> x = odd[plan.steps[0].odd_index];
#pragma unroll 1
  for (int i = 1; i < plan.size; ++i) {
    Step step = plan.steps[i];
#pragma unroll 1
    for (int j = 0; j < step.squares; ++j) {
      if constexpr (N == 8)
        x = square<C>(x);
      else
        x = mul<N, C>(x, x);
    }
    x = mul<N, C>(x, odd[step.odd_index]);
  }
  return x;
}
F B plusP(B a, B b) {
  Word h;
  a = a.add(b, h);
  return h ? a + small<8>(curve) : norm(a, curve);
}
F B sub(B a, B b) {
  Word borrow;
  asm("sub.cc.u32  %0, %0, %9;  \n\t"
      "subc.cc.u32 %1, %1, %10; \n\t"
      "subc.cc.u32 %2, %2, %11; \n\t"
      "subc.cc.u32 %3, %3, %12; \n\t"
      "subc.cc.u32 %4, %4, %13; \n\t"
      "subc.cc.u32 %5, %5, %14; \n\t"
      "subc.cc.u32 %6, %6, %15; \n\t"
      "subc.cc.u32 %7, %7, %16; \n\t"
      "subc.u32    %8, 0, 0;"
      : "+r"(a.v[0]), "+r"(a.v[1]), "+r"(a.v[2]), "+r"(a.v[3]), "+r"(a.v[4]),
        "+r"(a.v[5]), "+r"(a.v[6]), "+r"(a.v[7]), "=r"(borrow)
      : "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]), "r"(b.v[4]),
        "r"(b.v[5]), "r"(b.v[6]), "r"(b.v[7]));
  return borrow ? a + ~small<8>(curve - 1) : a;
}
F __forceinline__ B times(B a, B b) { return mul<8, curve>(a, b); }
F __noinline__ B sq_point(B a) { return norm(square<curve>(a), curve); }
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
    B zz = sq_point(z), h = sub(times(a, zz), x),
      r = sub(times(b, times(z, zz)), y);
    B hh = sq_point(h), hhh = times(hh, h), v = times(x, hh);
    z = times(z, h);
    x = sub(sub(sq_point(r), hhh), twice(v));
    y = sub(times(r, sub(v, x)), times(y, hhh));
  }
  if (z.zero())
    return {points[8], points[9]};
  B inv = power<8, curve>(z, ~small<8>(curve + 1)), ii = sq_point(inv);
  return {times(x, ii), times(y, times(ii, inv))};
}
// Fixed-base window table for the four public BC3 constants. Build once on
// each device using the original forward operation, outside the scan kernel.
struct PointTable {
  Point *data;
  int width;
};
D PointTable windows;
template <int W> struct Window {
  static constexpr int positions = (256 + W - 1) / W;
  static constexpr int digits = (1 << W) - 1;
  static constexpr int entries = 4 * positions * digits;
};

// The last BC3 rounds use the same public base on every scan.
__device__ B fixed_powers[16][65536];
F __noinline__ B fixed_power(B e) {
  B value = fixed_powers[0][e.v[0] & 65535];
  for (int i = 1; i < 16; ++i) {
    Word digit = (e.v[i / 2] >> (16 * (i % 2))) & 65535;
    value = mul<8, p256>(value, fixed_powers[i][digit]);
  }
  return value;
}

__device__ U<2> powers64[8][256];
__device__ U<4> powers128[16][256];

template <int N, Wide C>
F __noinline__ U<N> small_fixed(U<N> e, const U<N> (*table)[256]) {
  U<N> p = table[0][e.v[0] & 255];
#pragma unroll 1
  for (int i = 1; i < N * 4; ++i)
    p = mul<N, C>(p, table[i][(e.v[i / 4] >> (8 * (i % 4))) & 255]);
  return p;
}

template <int W> __global__ void prepare_windows(int offset, Point *table) {
  int id = offset + blockIdx.x * blockDim.x + threadIdx.x;
  if (id < 16 * 65536) {
    int pos = id / 65536;
    B exponent = {};
    exponent.v[pos / 2] = Word(id % 65536) << (16 * (pos % 2));
    fixed_powers[pos][id % 65536] = power<8, p256>(g256, exponent);
  }
  if (id < 16 * 256) {
    int pos = id / 256;
    B exponent = {};
    exponent.v[pos / 4] = Word(id % 256) << (8 * (pos % 4));

    if (pos < 16) {
      U<4> e;
      memcpy(&e, &exponent, sizeof(e));
      powers128[pos][id % 256] = power<4, p128>(g128, e);
    }
    if (pos < 8) {
      U<2> e;
      memcpy(&e, &exponent, sizeof(e));
      powers64[pos][id % 256] = power<2, p64>(g64, e);
    }
  }
  using Layout = Window<W>;
  if (id >= Layout::entries)
    return;
  int row = id / Layout::digits;
  int base_id = row / Layout::positions;
  int bit = (row % Layout::positions) * W;
  int limb = bit / 32, shift = bit % 32;
  Word digit = id % Layout::digits + 1;
  // The most significant window may be narrower than W.
  if (limb == 7 && digit > (~0u >> shift))
    return;
  B k = {};
  k.v[limb] = digit << shift;
  if (shift && limb < 7)
    k.v[limb + 1] = digit >> (32 - shift);
  table[id] = point_reference(k, base_id);
}

struct Projective {
  B x, y, z;
};
template <int W> F __noinline__ Projective project_window(B k, int index) {
  B x = {}, y = {}, z = {};
  using Layout = Window<W>;
  for (int pos = Layout::positions - 1; pos >= 0; --pos) {
    int bit = pos * W, limb = bit / 32, shift = bit % 32;
    Word digit = k.v[limb] >> shift;
    if (shift && limb < 7)
      digit |= k.v[limb + 1] << (32 - shift);
    digit &= Layout::digits;
    if (!digit)
      continue;
    int row = index * Layout::positions + pos;
    const Point &p = windows.data[row * Layout::digits + digit - 1];
    if (z.zero()) {
      x = p.x;
      y = p.y;
      z = small<8>(1);
      continue;
    }
    B zz = sq_point(z), h = sub(times(p.x, zz), x);
    // Preserve the reference behavior for exceptional additions.
    if (h.zero()) {
      Point p = point_reference(k, index);
      return {p.x, p.y, small<8>(1)};
    }
    B r = sub(times(p.y, times(z, zz)), y);
    B hh = sq_point(h), hhh = times(hh, h), v = times(x, hh);
    z = times(z, h);
    x = sub(sub(sq_point(r), hhh), twice(v));
    y = sub(times(r, sub(v, x)), times(y, hhh));
  }
  if (z.zero())
    return {points[8], points[9], small<8>(1)};
  return {x, y, z};
}

F Point affine(Projective p, B inv) {
  B ii = sq_point(inv);
  return {times(p.x, ii), times(p.y, times(ii, inv))};
}

F Projective project(B k, int index) {
  if (windows.width == 22)
    return project_window<22>(k, index);
  return windows.width == 20 ? project_window<20>(k, index)
                             : project_window<16>(k, index);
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
struct State {
  B h, l;
};
F __noinline__ State mix_head(const Byte *data, B *schedule) {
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
    auto d1 =
        round_power<2, P64>(c[0] ^ s0(c[1]), steps64) + c[5].r(7) + c[4].r(51);
    auto d2 = round_power<2, P64>(c[2] ^ s1(c[3]), steps64) +
              ch(c[4], c[5], c[6]) + maj(c[0], c[3], c[7]);
    auto d3 = c[7] + S0(c[6]) + cast<2>(rc[i]);
    auto d4 = c[4] + S1(c[0]) + d1 + a[t] + small_fixed<2, p64>(d3, powers64);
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
    auto u =
        round_power<4, P128>(x ^ beta(z), steps128) + s0(y ^ w) + ch(y, z, w);
    auto v =
        round_power<4, P128>(y ^ beta(w), steps128) + s1(x ^ z) + maj(x, y, z);
    auto r = (~x).r(99) + (~y).r(7) + z + ~w + m[t] +
             small_fixed<4, p128>(z, powers128);
    auto s = (~z).r(99) + w.r(7) + y + ~x + cast<4>(rc[i]);
    w = z + u;
    z = y;
    y = x + r + beta(s);
    x = v + S0(u ^ r ^ s);
  }
  for (int i = 0; i < 8; i++)
    schedule[i] = cast<8>(m[i]);
  B h = join(x, z), l = join(y, w);
  return {h, l};
}
// Keep each candidate's message schedule independent. Across the group,
// use the existing batch normalization for all four points per candidate.
template <int K>
F __noinline__ void middle(State (&states)[K], B (&schedule)[K][8]) {
  for (int i = 48; i < 64; i++) {
    struct Row {
      B j, k, r, s;
      Projective a, c, e, g;
      B ac, eg, prefix;
    } rows[K];
    B total = small<8>(1);
#pragma unroll 1
    for (int u = 0; u < K; ++u) {
      B h = states[u].h, l = states[u].l;
      B *n = schedule[u];
      int t = i % 8;
      n[t] = beta(n[(t + 1) % 8]) + beta(n[(t + 2) % 8]) +
             beta(n[(t + 6) % 8]) + beta(n[(t + 7) % 8]);
      B j = round_power<8, P256>(h.r(245) ^ l, steps256) + beta(h ^ l);
      B k = round_power<8, P256>(h ^ beta(~l), steps256) + mixG(h, l);
      B r = mixG(j, k) + round_power<8, P256>(j, steps256) + rc[i];
      B s = mixG(r, beta(l)) + round_power<8, P256>(k, steps256) + n[t] +
            ch(j, k, r);

      Row &row = rows[u];
      row.j = j;
      row.k = k;
      row.r = r;
      row.s = s;
      row.a = project(h, 0);
      row.c = project(l, 1);
      row.e = project(j, 2);
      row.g = project(r, 3);
      row.ac = times(row.a.z, row.c.z);
      row.eg = times(row.e.z, row.g.z);
      row.prefix = total;
      total = times(total, times(row.ac, row.eg));
    }
    // Walk backward to recover each row using the saved prefix products.
    B inv = inverse<curve>(total);
#pragma unroll 1
    for (int u = K - 1; u >= 0; --u) {
      Row &row = rows[u];
      B h = states[u].h, l = states[u].l;
      B j = row.j, k = row.k, r = row.r, s = row.s;
      B each = times(inv, row.prefix);
      inv = times(inv, times(row.ac, row.eg));
      B left = times(each, row.eg), right = times(each, row.ac);
      Point A = affine(row.a, times(left, row.c.z)),
            C = affine(row.c, times(left, row.a.z)),
            E = affine(row.e, times(right, row.g.z)),
            G = affine(row.g, times(right, row.e.z));
      l = h + mixG(j, r) + maj(k, r, s) + A.x + C.y + ch(j, A.y, C.x) +
          beta(E.y) + G.x;
      h = beta(k) + mixG(r, s) + S1(mul<8, P256>(j, k)) + maj(C.x, A.y, A.x) +
          S0(E.x) + G.y;

      states[u] = {h, l};
    }
  }
}
F __forceinline__ B product(B a, B b) { return mul<8, p256>(a, b); }

// The final rounds use the public prime 2^256 - 36113. Batch inversion
// preserves zero inputs by substituting one and restoring zero afterwards.
template <int K> F __noinline__ void finish(State (&states)[K]) {
  for (int i = 0; i < 64; ++i) {
    B j[K], k[K], prefix[K];
    B total = small<8>(1);
#pragma unroll
    for (int t = 0; t < K; ++t) {
      B h = states[t].h, l = states[t].l;
      j[t] = fixed_power(h) + beta(l);
      k[t] = fixed_power(l) + mixG(h, l) + ch(j[t], l, h);
      prefix[t] = total;
      B factor = norm(k[t], p256);
      if (!factor.zero())
        total = product(total, factor);
    }
    B inv = inverse<p256>(total);
#pragma unroll
    for (int t = K - 1; t >= 0; --t) {
      B h = states[t].h, l = states[t].l, factor = norm(k[t], p256);
      B reciprocal = {};
      if (!factor.zero()) {
        reciprocal = product(inv, prefix[t]);
        inv = product(inv, factor);
      }
      B r = reciprocal + beta(h) + beta(l ^ j[t] ^ fc[i]);
      states[t].l = (j[t] ^ h) + maj(j[t], k[t], l) + beta(r);
      states[t].h = beta(j[t]) + k[t];
    }
  }
}
