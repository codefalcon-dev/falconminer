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
cudaError_t ensure_windows(int id, int &threads) {
  struct Setup {
    std::mutex lock;
    int block_size = 0;
  };
  static std::map<int, Setup> devices;
  static std::mutex registry;
  std::unique_lock<std::mutex> lookup(registry);
  Setup &setup = devices[id];
  lookup.unlock();
  std::lock_guard<std::mutex> guard(setup.lock);
  if (setup.block_size) {
    threads = setup.block_size;
    return cudaSuccess;
  }
  cudaDeviceProp prop;
  auto query = cudaGetDeviceProperties(&prop, id);
  if (query != cudaSuccess)
    return query;
  threads = prop.major == 12 && prop.minor == 0 ? 256 : 32;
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
    if (width == 22 && (threads != 256 || free_bytes < (size_t(24) << 30)))
      continue;
    if (width == 20 && (threads != 256 || free_bytes < (size_t(6) << 30)))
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
  setup.block_size = threads;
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

// On sm_120 allow a full register budget for one 256-thread block.
// Earlier architectures keep the build's register cap and original grid.
template <bool BC>
__global__ void
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
__launch_bounds__(256, 1)
#endif
    scan(Work work, Word count, Result *result) {
  constexpr int K = BC ? kBc3Group : 1;
  Word idx = (blockIdx.x * blockDim.x + threadIdx.x) * K;
  if (idx >= count)
    return;
  Word first;
  memcpy(&first, work.header + 76, 4);
  first += idx;
  [[maybe_unused]] State states[K];
  if constexpr (BC) {
    B schedule[K][8];
#pragma unroll 1
    for (int i = 0; i < K; ++i) {
      // Pad a partial group for finish(), but never submit the padding.
      Word nonce = first + (idx + i < count ? i : 0);
      memcpy(work.header + 76, &nonce, 4);
      states[i] = start_bc3(work.header, schedule[i]);
    }
    middle(states, schedule);
    finish(states);
  }
#pragma unroll 1
  for (int i = 0; i < K && idx + i < count; ++i) {
    Word nonce = first + i;
    memcpy(work.header + 76, &nonce, 4);
    Byte hash[32];
    if constexpr (BC)
      end_bc3(work.header, hash, states[i].h + beta(states[i].l));
    else
      sha3_256t(work.header, hash);
    submit(idx + i, nonce, hash, work, result);
  }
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
  int threads = 0;
  if (algo)
    CHECK(ensure_windows(id, threads));
  Work work;
  memcpy(work.header, header, 80);
  memcpy(work.target, target, 32);
  Result *d;
  CHECK(cudaMalloc(&d, sizeof(Result)));
  auto status = cudaMemset(d, 0, sizeof(Result));
  if (status == cudaSuccess) {
    if (algo) {
      const Word batch = threads * kBc3Group;
      scan<true><<<(n + batch - 1) / batch, threads>>>(work, n, d);
    } else
      scan<false><<<(n + 127) / 128, 128>>>(work, n, d);
    status = cudaGetLastError();
  }
  if (status == cudaSuccess)
    status = cudaMemcpy(out, d, sizeof(Result), cudaMemcpyDeviceToHost);
  auto released = cudaFree(d);
  return status == cudaSuccess ? released : status;
}
