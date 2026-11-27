// vector_add.cu: the "hello world" of CUDA, and a memory-bandwidth benchmark.
//
//   nvcc -O3 -o vector_add vector_add.cu && ./vector_add
//
// c[i] = a[i] + b[i] does 1 FLOP per 12 bytes moved (two 4-byte reads, one write), so it is
// completely memory-bound: its speed tells you how close a simple kernel gets to HBM bandwidth.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CHECK(call)                                                                  \
  do {                                                                               \
    cudaError_t err = (call);                                                        \
    if (err != cudaSuccess) {                                                        \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err), __FILE__, \
              __LINE__);                                                             \
      exit(1);                                                                       \
    }                                                                                \
  } while (0)

// One thread per element. blockIdx/blockDim/threadIdx give each thread its global index.
__global__ void vector_add(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];  // neighbouring threads touch neighbouring addresses: coalesced
}

int main(int argc, char** argv) {
  int n = argc > 1 ? atoi(argv[1]) : (1 << 26);  // 64M floats = 256 MB per array
  int threads = argc > 2 ? atoi(argv[2]) : 256;  // try 32, 64, 128, 256, 1024
  size_t bytes = (size_t)n * sizeof(float);

  float *h_a = (float*)malloc(bytes), *h_b = (float*)malloc(bytes), *h_c = (float*)malloc(bytes);
  for (int i = 0; i < n; i++) { h_a[i] = 1.0f; h_b[i] = 2.0f; }

  float *a, *b, *c;
  CHECK(cudaMalloc(&a, bytes));
  CHECK(cudaMalloc(&b, bytes));
  CHECK(cudaMalloc(&c, bytes));
  CHECK(cudaMemcpy(a, h_a, bytes, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(b, h_b, bytes, cudaMemcpyHostToDevice));

  int blocks = (n + threads - 1) / threads;
  vector_add<<<blocks, threads>>>(a, b, c, n);  // warm-up launch
  CHECK(cudaGetLastError());

  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  const int reps = 20;
  CHECK(cudaEventRecord(start));
  for (int r = 0; r < reps; r++) vector_add<<<blocks, threads>>>(a, b, c, n);
  CHECK(cudaEventRecord(stop));
  CHECK(cudaEventSynchronize(stop));
  float ms = 0;
  CHECK(cudaEventElapsedTime(&ms, start, stop));
  ms /= reps;

  // Reference point: a device-to-device copy (1 read + 1 write per element).
  CHECK(cudaEventRecord(start));
  for (int r = 0; r < reps; r++) CHECK(cudaMemcpy(c, a, bytes, cudaMemcpyDeviceToDevice));
  CHECK(cudaEventRecord(stop));
  CHECK(cudaEventSynchronize(stop));
  float ms_copy = 0;
  CHECK(cudaEventElapsedTime(&ms_copy, start, stop));
  ms_copy /= reps;

  CHECK(cudaMemcpy(h_c, c, bytes, cudaMemcpyDeviceToHost));  // c now holds the copy of a
  vector_add<<<blocks, threads>>>(a, b, c, n);
  CHECK(cudaMemcpy(h_c, c, bytes, cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; i++)
    if (h_c[i] != 3.0f) { printf("WRONG at %d: %f\n", i, h_c[i]); return 1; }

  cudaDeviceProp prop;
  CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("GPU: %s, %d SMs\n", prop.name, prop.multiProcessorCount);
  printf("n=%d floats, %d threads/block, %d blocks\n", n, threads, blocks);
  printf("vector_add: %.3f ms  ->  %.1f GB/s  (3 x %.0f MB moved)\n", ms, 3.0 * bytes / ms / 1e6, bytes / 1e6);
  printf("cudaMemcpy D2D: %.3f ms  ->  %.1f GB/s  (2 x %.0f MB moved)\n", ms_copy, 2.0 * bytes / ms_copy / 1e6, bytes / 1e6);

  cudaFree(a); cudaFree(b); cudaFree(c);
  free(h_a); free(h_b); free(h_c);
  return 0;
}
