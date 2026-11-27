// matmul.cu: three ways to multiply two N x N matrices, plus cuBLAS as the bar to beat.
//
//   nvcc -O3 -o matmul matmul.cu -lcublas && ./matmul 2048
//
//   1. naive, uncoalesced: threadIdx.x walks down a COLUMN of C, so the 32 threads of a warp
//      read 32 different rows of A (addresses N floats apart) and write C with a stride.
//   2. naive, coalesced:   threadIdx.x walks along a ROW of C, so a warp reads 32 neighbouring
//      floats of B in one transaction, and A's element is broadcast to the whole warp.
//   3. tiled:              each block loads a TILE x TILE piece of A and B into shared memory
//      once, then every thread reuses it TILE times. Global memory traffic drops ~TILE times.
//
// All three do the same 2*N^3 FLOPs. Only the memory access pattern changes.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CHECK(call)                                                                  \
  do {                                                                               \
    cudaError_t err = (call);                                                        \
    if (err != cudaSuccess) {                                                        \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err), __FILE__, \
              __LINE__);                                                             \
      exit(1);                                                                       \
    }                                                                                \
  } while (0)

constexpr int TILE = 32;

// C = A * B, all row-major N x N.
__global__ void matmul_uncoalesced(const float* A, const float* B, float* C, int N) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;  // x varies fastest inside a warp...
  int col = blockIdx.y * blockDim.y + threadIdx.y;  // ...so a warp spans 32 ROWS: bad
  if (row < N && col < N) {
    float acc = 0.f;
    for (int k = 0; k < N; k++) acc += A[row * N + k] * B[k * N + col];
    C[row * N + col] = acc;
  }
}

__global__ void matmul_coalesced(const float* A, const float* B, float* C, int N) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;  // a warp spans 32 neighbouring COLUMNS
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < N && col < N) {
    float acc = 0.f;
    for (int k = 0; k < N; k++) acc += A[row * N + k] * B[k * N + col];
    C[row * N + col] = acc;
  }
}

__global__ void matmul_tiled(const float* A, const float* B, float* C, int N) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];
  int tx = threadIdx.x, ty = threadIdx.y;
  int col = blockIdx.x * TILE + tx;
  int row = blockIdx.y * TILE + ty;
  float acc = 0.f;
  for (int t = 0; t < (N + TILE - 1) / TILE; t++) {
    // Each thread loads ONE element of each tile (coalesced), then the block shares them.
    int a_col = t * TILE + tx, b_row = t * TILE + ty;
    As[ty][tx] = (row < N && a_col < N) ? A[row * N + a_col] : 0.f;
    Bs[ty][tx] = (b_row < N && col < N) ? B[b_row * N + col] : 0.f;
    __syncthreads();  // wait until the whole tile is in shared memory
    for (int k = 0; k < TILE; k++) acc += As[ty][k] * Bs[k][tx];
    __syncthreads();  // wait before anyone overwrites the tile
  }
  if (row < N && col < N) C[row * N + col] = acc;
}

typedef void (*Kernel)(const float*, const float*, float*, int);

float time_kernel(Kernel k, dim3 grid, dim3 block, const float* A, const float* B, float* C, int N, int reps) {
  k<<<grid, block>>>(A, B, C, N);  // warm-up
  CHECK(cudaGetLastError());
  cudaEvent_t s, e;
  cudaEventCreate(&s);
  cudaEventCreate(&e);
  cudaEventRecord(s);
  for (int r = 0; r < reps; r++) k<<<grid, block>>>(A, B, C, N);
  cudaEventRecord(e);
  CHECK(cudaEventSynchronize(e));
  float ms;
  cudaEventElapsedTime(&ms, s, e);
  return ms / reps;
}

float max_abs_diff(const float* x, const float* y, size_t n) {
  float m = 0.f;
  for (size_t i = 0; i < n; i++) m = fmaxf(m, fabsf(x[i] - y[i]));
  return m;
}

int main(int argc, char** argv) {
  int N = argc > 1 ? atoi(argv[1]) : 2048;
  int reps = argc > 2 ? atoi(argv[2]) : 5;
  size_t n = (size_t)N * N, bytes = n * sizeof(float);
  double flops = 2.0 * N * N * (double)N;

  float *hA = (float*)malloc(bytes), *hB = (float*)malloc(bytes);
  float *hRef = (float*)malloc(bytes), *hC = (float*)malloc(bytes);
  srand(0);
  for (size_t i = 0; i < n; i++) { hA[i] = rand() / (float)RAND_MAX - 0.5f; hB[i] = rand() / (float)RAND_MAX - 0.5f; }

  float *A, *B, *C;
  CHECK(cudaMalloc(&A, bytes));
  CHECK(cudaMalloc(&B, bytes));
  CHECK(cudaMalloc(&C, bytes));
  CHECK(cudaMemcpy(A, hA, bytes, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(B, hB, bytes, cudaMemcpyHostToDevice));

  // cuBLAS reference. cuBLAS is column-major: computing B^T A^T in column-major gives
  // (AB) in row-major, so we swap the operands.
  cublasHandle_t h;
  cublasCreate(&h);
  const float one = 1.f, zero = 0.f;
  cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, B, N, A, N, &zero, C, N);
  CHECK(cudaDeviceSynchronize());
  cudaEvent_t s, e;
  cudaEventCreate(&s);
  cudaEventCreate(&e);
  cudaEventRecord(s);
  for (int r = 0; r < reps; r++) cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, B, N, A, N, &zero, C, N);
  cudaEventRecord(e);
  CHECK(cudaEventSynchronize(e));
  float ms_blas;
  cudaEventElapsedTime(&ms_blas, s, e);
  ms_blas /= reps;
  CHECK(cudaMemcpy(hRef, C, bytes, cudaMemcpyDeviceToHost));

  cudaDeviceProp prop;
  CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("GPU: %s | N=%d | %.1f GFLOP per matmul\n\n", prop.name, N, flops / 1e9);
  printf("%-22s %10s %12s %10s\n", "kernel", "ms", "GFLOP/s", "max err");

  dim3 block(TILE, TILE);
  dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
  struct { const char* name; Kernel k; } ks[] = {
      {"naive, uncoalesced", matmul_uncoalesced},
      {"naive, coalesced", matmul_coalesced},
      {"tiled, shared memory", matmul_tiled},
  };
  for (auto& k : ks) {
    CHECK(cudaMemset(C, 0, bytes));
    float ms = time_kernel(k.k, grid, block, A, B, C, N, reps);
    CHECK(cudaMemcpy(hC, C, bytes, cudaMemcpyDeviceToHost));
    printf("%-22s %10.2f %12.0f %10.2e\n", k.name, ms, flops / ms / 1e6, max_abs_diff(hC, hRef, n));
  }
  printf("%-22s %10.2f %12.0f %10s\n", "cuBLAS sgemm", ms_blas, flops / ms_blas / 1e6, "(ref)");
  printf("\nFP32 only. cuBLAS may use TF32 tensor cores on Ampere+ unless disabled; compare with the\n"
         "GPU's FP32 (non-tensor) peak from its spec sheet.\n");

  cublasDestroy(h);
  cudaFree(A); cudaFree(B); cudaFree(C);
  free(hA); free(hB); free(hRef); free(hC);
  return 0;
}
