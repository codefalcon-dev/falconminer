// Offline BC3 launch timings. This translation unit is not part of the miner.
#include "gpu.cu"
#include <chrono>
#include <cstdio>
#include <cstdlib>

static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(status));
    exit(1);
  }
}

int main() {
  cudaDeviceProp prop;
  cudaFuncAttributes attr;
  check(cudaGetDeviceProperties(&prop, 0));
  int production;
  check(ensure_windows(0, production));
  check(cudaFuncGetAttributes(&attr, scan<true>));
  fprintf(stderr, "%s SMs=%d threads_per_SM=%d reg/thread=%d local_bytes/thread=%zu shared=%zu\n",
          prop.name, prop.multiProcessorCount, prop.maxThreadsPerMultiProcessor,
          attr.numRegs, attr.localSizeBytes, attr.sharedSizeBytes);
  Work work{};
  Result *device, result;
  check(cudaMalloc(&device, sizeof(Result)));
  cudaEvent_t begin, end;
  check(cudaEventCreate(&begin));
  check(cudaEventCreate(&end));
  constexpr int count = 170 * 256 * kBc3Group;
  constexpr int sizes[] = {32, 64, 128, 256};
  puts("round,threads,grid,active_blocks_per_sm_limit,occupancy_ceiling_pct,kernel_ms,host_ms,hashes_s,sample_ok");
  // Rotate the order so the second launch uses the production block size.
  int offset = production == 256 ? 3 : 0;
  for (int round = -1; round < 5; ++round) {
    for (int j = 0; j < 4; ++j) {
      int threads = sizes[(j + round + offset + 4) % 4], blocks = 0;
      check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, scan<true>, threads, 0));
      check(cudaMemset(device, 0, sizeof(Result)));
      auto start = std::chrono::steady_clock::now();
      check(cudaEventRecord(begin));
      scan<true><<<count / (threads * kBc3Group), threads>>>(work, count, device);
      check(cudaGetLastError());
      check(cudaEventRecord(end));
      check(cudaEventSynchronize(end));
      double host = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - start).count();
      float ms;
      check(cudaEventElapsedTime(&ms, begin, end));
      check(cudaMemcpy(&result, device, sizeof(Result), cudaMemcpyDeviceToHost));
      char hex[65];
      for (int k = 0; k < 32; ++k)
        snprintf(hex + 2 * k, 3, "%02x", unsigned(result.sample[k]));
      bool valid = !strcmp(hex, "3dee43e22a9013835273f41de90f2de4cde152bd38c91cdc22d689ca2d58cab3");
      printf("%d,%d,%d,%d,%.3f,%.4f,%.4f,%.1f,%d\n", round, threads, count / (threads * kBc3Group),
             blocks, 100. * blocks * threads / prop.maxThreadsPerMultiProcessor,
             ms, host, 1000. * count / ms, valid);
      fflush(stdout);
      if (!valid)
        return 2;
    }
  }
  check(cudaEventDestroy(begin));
  check(cudaEventDestroy(end));
  check(cudaFree(device));
}
