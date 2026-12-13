// OPTIONAL CUDA path (UNVERIFIED on the build machine: no NVIDIA GPU/nvcc was
// available). Build only on a CUDA host: nvcc -O3 matmul_cuda.cu -o matmul_cuda
// Time includes host->device and device->host transfers (CUDA events).
// Output uses the same RESULT line format as the CPU benchmarks.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cuda_runtime.h>
#include "../common/matgen.h"
#define TILE 16
__global__ void mm(const double *A, const double *B, double *C, int n) {
    __shared__ double As[TILE][TILE], Bs[TILE][TILE];
    int r = blockIdx.y * TILE + threadIdx.y, c = blockIdx.x * TILE + threadIdx.x;
    double acc = 0.0;
    for (int t = 0; t < (n + TILE - 1) / TILE; t++) {
        int ac = t * TILE + threadIdx.x, br = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (r < n && ac < n) ? A[(size_t)r * n + ac] : 0.0;
        Bs[threadIdx.y][threadIdx.x] = (br < n && c < n) ? B[(size_t)br * n + c] : 0.0;
        __syncthreads();
        for (int k = 0; k < TILE; k++) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (r < n && c < n) C[(size_t)r * n + c] = acc;
}
int main(int argc, char **argv) {
    long n; uint64_t seed = 42;
    if (argc < 2 || parse_size(argv[1], &n) != 0) { fprintf(stderr, "usage: %s N\n", argv[0]); return 2; }
    size_t nn = (size_t)n * n, bytes = nn * sizeof(double);
    double *hA = (double *)malloc(bytes), *hB = (double *)malloc(bytes), *hC = (double *)malloc(bytes);
    if (!hA || !hB || !hC) { fprintf(stderr, "allocation failed\n"); return 2; }
    for (long i = 0; i < n; i++) for (long j = 0; j < n; j++) {
        hA[i * n + j] = mat_elem(i, j, seed, 0); hB[i * n + j] = mat_elem(i, j, seed, 1); }
    double *dA, *dB, *dC;
    if (cudaMalloc(&dA, bytes) || cudaMalloc(&dB, bytes) || cudaMalloc(&dC, bytes)) {
        fprintf(stderr, "allocation failed\n"); return 2; }
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice); cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice);
    dim3 blk(TILE, TILE), grd((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
    mm<<<grd, blk>>>(dA, dB, dC, (int)n);
    cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    int ok = verify_samples(hC, n, seed);
    printf("RESULT,matmul_cuda,%ld,1,%.6f,%s,%.12e,%.6f\n", n, ms / 1000.0, ok ? "OK" : "WRONG",
           checksum_matrix(hC, nn), ms / 1000.0);
    return ok ? 0 : 1;
}
