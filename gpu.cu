#include <cstring>
#include <cuda_runtime.h>
#include <stdint.h>
#include <mutex>
#include <set>
namespace {
// clang-format off
#include "sha3.cuh"
#include "mix.cuh"
#include "bc3.cuh"
// clang-format on

struct Work {
  Byte header[80], target[32];
};
cudaError_t ensure_windows(int id) {
  static std::mutex lock;
  static std::set<int> ready;
  std::lock_guard<std::mutex> guard(lock);
  if (ready.count(id))
    return cudaSuccess;
  constexpr int entries = 4 * 32 * 255;
  prepare_windows<<<entries / 32, 32>>>();
  auto status = cudaGetLastError();
  if (status == cudaSuccess)
    status = cudaStreamSynchronize(nullptr);
  if (status == cudaSuccess)
    ready.insert(id);
  return status;
}
} // namespace
// Public ABI: internal linkage here can hide fm_scan_v2 on Linux.
struct Result {
  Word count, nonce[64];
  Byte sample[32];
  Byte proofs[64][32];
};
namespace {
template <bool BC> __global__ void scan(Work work, Word count, Result *result) {
  Word idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count)
    return;
  Word nonce;
  memcpy(&nonce, work.header + 76, 4);
  nonce += idx;
  memcpy(work.header + 76, &nonce, 4);
  Byte hash[32];
  if (BC)
    bc3(work.header, hash);
  else
    sha3_256t(work.header, hash);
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
  Result *d;
  CHECK(cudaMalloc(&d, sizeof(Result)));
  auto status = cudaMemset(d, 0, sizeof(Result));
  if (status == cudaSuccess) {
    if (algo)
      scan<true><<<(n + 31) / 32, 32>>>(work, n, d);
    else
      scan<false><<<(n + 127) / 128, 128>>>(work, n, d);
    status = cudaGetLastError();
  }
  if (status == cudaSuccess)
    status = cudaMemcpy(out, d, sizeof(Result), cudaMemcpyDeviceToHost);
  auto released = cudaFree(d);
  return status == cudaSuccess ? released : status;
}
