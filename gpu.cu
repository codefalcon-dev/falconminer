#include <cstring>
#include <cuda_runtime.h>
#include <map>
#include <mutex>
#include <stdint.h>
namespace {
// clang-format off
#include "sha3.cuh"
#include "mix.cuh"
#include "bc3.cuh"
// clang-format on

struct Work {
  Byte header[80], target[32];
};
constexpr int kBc3Group = 8;
cudaError_t ensure_windows(int id) {
  struct Setup {
    std::mutex lock;
    bool ready = false;
  };
  static std::map<int, Setup> devices;
  static std::mutex registry;
  std::unique_lock<std::mutex> lookup(registry);
  Setup &setup = devices[id];
  lookup.unlock();
  std::lock_guard<std::mutex> guard(setup.lock);
  if (setup.ready)
    return cudaSuccess;
  cudaDeviceProp prop;
  auto query = cudaGetDeviceProperties(&prop, id);
  if (query != cudaSuccess)
    return query;
  const bool blackwell = prop.major == 12 && prop.minor == 0;
  // Leave room for the scan stack and other applications. Allocate only
  // on first BC3 use; a device retains its table for the CUDA context lifetime.
  size_t free_bytes, total_bytes;
  auto status = cudaMemGetInfo(&free_bytes, &total_bytes);
  if (status != cudaSuccess)
    return status;
  PointTable table = {};
  int entries = 0;
  // Prefer the larger tables only on cards with ample free memory.
  // Try the next size on allocation pressure, not on unrelated CUDA errors.
  for (int width : {22, 20, 16}) {
    if (width == 22 && (!blackwell || free_bytes < (size_t(24) << 30)))
      continue;
    if (width == 20 && (!blackwell || free_bytes < (size_t(6) << 30)))
      continue;
    entries = width == 22   ? Window<22>::entries
              : width == 20 ? Window<20>::entries
                            : Window<16>::entries;
    status = cudaMalloc(&table.data, size_t(entries) * sizeof(Point));
    if (status == cudaSuccess) {
      table.width = width;
      break;
    }
    if (status != cudaErrorMemoryAllocation || width == 16)
      return status;
    cudaGetLastError();
  }
  constexpr int chunk = 131072;
  for (int offset = 0; offset < entries; offset += chunk) {
    if (table.width == 22)
      prepare_windows<22><<<chunk / 32, 32>>>(offset, table.data);
    else if (table.width == 20)
      prepare_windows<20><<<chunk / 32, 32>>>(offset, table.data);
    else
      prepare_windows<16><<<chunk / 32, 32>>>(offset, table.data);
    status = cudaGetLastError();
    if (status == cudaSuccess)
      status = cudaStreamSynchronize(nullptr);
    if (status != cudaSuccess)
      break;
  }
  if (status == cudaSuccess)
    status = cudaMemcpyToSymbol(windows, &table, sizeof(table));
  if (status != cudaSuccess) {
    cudaFree(table.data);
    return status;
  }
  setup.ready = true;
  return cudaSuccess;
}
} // namespace
// Public ABI: internal linkage here can hide fm_scan_v2 on Linux.
struct Result {
  Word count, nonce[64];
  Byte sample[32];
  Byte proofs[64][32];
};
namespace {
F void submit(Word idx, Word nonce, const Byte *hash, const Work &work,
              Result *result) {
  if (idx == 0)
    memcpy(result->sample, hash, 32);
  for (int i = 31; i >= 0; --i) {
    if (hash[i] > work.target[i])
      return;
    if (hash[i] < work.target[i])
      break;
  }
  Word pos = atomicAdd(&result->count, 1);
  if (pos < 64) {
    result->nonce[pos] = nonce;
    memcpy(result->proofs[pos], hash, 32);
  }
}

__global__ void scan_fjar(Work work, Word count, Result *result) {
  Word idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count)
    return;
  Word nonce;
  memcpy(&nonce, work.header + 76, 4);
  nonce += idx;
  memcpy(work.header + 76, &nonce, 4);
  Byte hash[32];
  sha3_256t(work.header, hash);
  submit(idx, nonce, hash, work, result);
}

// Column-major scratch: eight rotating schedule words, h/l, then j/k/r/s.
// Adjacent lanes read adjacent candidates. Each stage runs in stream order.
constexpr Word kColumns = 14;
constexpr Word kChunk = 348160;
__global__ void initialize(Work work, B *d, Word count, Word base) {
  Word id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= count)
    return;
  Word nonce;
  memcpy(&nonce, work.header + 76, 4);
  nonce += base + id;
  memcpy(work.header + 76, &nonce, 4);
  B n[8];
  State pair = start_bc3(work.header, n);
  for (int i = 0; i < 8; i++)
    d[id + i * count] = n[i];
  d[id + 8 * count] = pair.h;
  d[id + 9 * count] = pair.l;
}
__global__ void pow_phase(B *d, Word count, int i) {
  Word id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= count)
    return;
  d += id;
  B h = d[8 * count], l = d[9 * count];
  int t = i % 8;
  B nt = beta(d[((t + 1) % 8) * count]) + beta(d[((t + 2) % 8) * count]) +
         beta(d[((t + 6) % 8) * count]) + beta(d[((t + 7) % 8) * count]);
  d[t * count] = nt;
  B j = round_power<8, P256>(h.r(245) ^ l, steps256) + beta(h ^ l);
  B k = round_power<8, P256>(h ^ beta(~l), steps256) + mixG(h, l);
  B r = mixG(j, k) + round_power<8, P256>(j, steps256) + rc[i];
  B s = mixG(r, beta(l)) + round_power<8, P256>(k, steps256) + nt + ch(j, k, r);
  d[10 * count] = j;
  d[11 * count] = k;
  d[12 * count] = r;
  d[13 * count] = s;
}
// Batch the four points per candidate across independent rows. The last
// group may be short; only include rows that exist in both passes.
template <int K>
__global__ __launch_bounds__(256, 1) void point_phase(B *d, Word count) {
  Word id = blockIdx.x * blockDim.x + threadIdx.x;
  Word stride = (count + K - 1) / K;
  if (id >= stride)
    return;
  struct Row {
    Projective a, c, e, g;
    B ac, eg, prefix;
  } rows[K];
  B total = small<8>(1);
#pragma unroll 1
  for (int u = 0; u < K; ++u) {
    Word idx = id + u * stride;
    if (idx >= count)
      break;
    Row &row = rows[u];
    row.a = project(d[idx + 8 * count], 0);
    row.c = project(d[idx + 9 * count], 1);
    row.e = project(d[idx + 10 * count], 2);
    row.g = project(d[idx + 12 * count], 3);
    row.ac = times(row.a.z, row.c.z);
    row.eg = times(row.e.z, row.g.z);
    row.prefix = total;
    total = times(total, times(row.ac, row.eg));
  }
  B inv = inverse<curve>(total);
#pragma unroll 1
  for (int u = K - 1; u >= 0; --u) {
    Word idx = id + u * stride;
    if (idx >= count)
      continue;
    Row &row = rows[u];
    B h = d[idx + 8 * count], l = d[idx + 9 * count], j = d[idx + 10 * count],
      k = d[idx + 11 * count], r = d[idx + 12 * count], s = d[idx + 13 * count];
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

    d[idx + 8 * count] = h;
    d[idx + 9 * count] = l;
  }
}
template <int K>
__global__ __launch_bounds__(256, 1) void complete(Work work, B *d, Word count,
                                                   Word base, Result *out) {
  Word id = blockIdx.x * blockDim.x + threadIdx.x, stride = (count + K - 1) / K;
  if (id >= stride)
    return;
  // Only the final transform needs padding. Never submit a duplicate.
  State states[K];
#pragma unroll 1
  for (int u = 0; u < K; ++u) {
    Word idx = id + u * stride < count ? id + u * stride : id;
    states[u] = {d[idx + 8 * count], d[idx + 9 * count]};
  }
  finish(states);
  Word first;
  memcpy(&first, work.header + 76, 4);
#pragma unroll 1
  for (int u = 0; u < K; ++u) {
    Word idx = id + u * stride;
    if (idx >= count)
      break;
    Word nonce = first + base + idx;
    memcpy(work.header + 76, &nonce, 4);
    Byte hash[32];
    end_bc3(work.header, hash, states[u].h + beta(states[u].l));
    submit(base + idx, nonce, hash, work, out);
  }
}

cudaError_t launch_bc3(Work work, Word count, Word base, Result *out,
                       B *scratch, int threads) {
  const Word single = (count + threads - 1) / threads;
  const Word batch = threads * kBc3Group;
  const Word grouped = (count + batch - 1) / batch;
  initialize<<<single, threads>>>(work, scratch, count, base);
  auto status = cudaGetLastError();
  for (int i = 48; i < 64 && status == cudaSuccess; ++i) {
    pow_phase<<<single, threads>>>(scratch, count, i);
    status = cudaGetLastError();
    if (status != cudaSuccess)
      break;
    point_phase<kBc3Group><<<grouped, threads>>>(scratch, count);
    status = cudaGetLastError();
  }
  if (status != cudaSuccess)
    return status;
  complete<kBc3Group><<<grouped, threads>>>(work, scratch, count, base, out);
  return cudaGetLastError();
}
} // namespace
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
#define CHECK(call)                                                            \
  do {                                                                         \
    auto status = (call);                                                      \
    if (status != cudaSuccess)                                                 \
      return status;                                                           \
  } while (0)
API const char *fm_error(int code) {
  return cudaGetErrorString(cudaError_t(code));
}
API int fm_count(int *count) { return cudaGetDeviceCount(count); }
API int fm_name(int id, char *name) {
  cudaDeviceProp prop;
  CHECK(cudaGetDeviceProperties(&prop, id));
  memcpy(name, prop.name, 256);
  return 0;
}
API int fm_scan_v2(int id, int algo, const Byte *header, const Byte *target,
                   Word n, Result *out) {
  CHECK(cudaSetDevice(id));
  if (algo)
    CHECK(ensure_windows(id));
  Work work;
  memcpy(work.header, header, 80);
  memcpy(work.target, target, 32);
  if (!n)
    return cudaErrorInvalidValue;
  Result *d;
  // Reuse bounded scratch for callers scanning a larger nonce interval.
  constexpr size_t offset =
      (sizeof(Result) + alignof(B) - 1) & ~(alignof(B) - 1);
  Word capacity = algo ? (n < kChunk ? n : kChunk) : 0;
  cudaError_t status;
  for (;;) {
    status = cudaMalloc(&d, offset + size_t(capacity) * kColumns * sizeof(B));
    if (status == cudaSuccess)
      break;
    if (status != cudaErrorMemoryAllocation || capacity <= 2048)
      return status;
    cudaGetLastError();
    capacity /= 2;
  }
  status = cudaMemset(d, 0, sizeof(Result));
  if (status == cudaSuccess && algo) {
    B *scratch = reinterpret_cast<B *>(reinterpret_cast<Byte *>(d) + offset);
    for (Word base = 0; base < n && status == cudaSuccess;) {
      Word count = n - base < capacity ? n - base : capacity;
      status = launch_bc3(work, count, base, d, scratch, 256);
      base += count;
    }
  } else if (status == cudaSuccess) {
    scan_fjar<<<(n + 127) / 128, 128>>>(work, n, d);
    status = cudaGetLastError();
  }
  if (status == cudaSuccess)
    status = cudaMemcpy(out, d, sizeof(Result), cudaMemcpyDeviceToHost);
  auto released = cudaFree(d);
  return status == cudaSuccess ? released : status;
}
