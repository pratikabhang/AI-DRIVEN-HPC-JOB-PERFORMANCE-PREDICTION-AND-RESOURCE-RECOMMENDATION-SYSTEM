/* OpenMP shared-memory version. Rows of C are shared among threads, so no two
 * threads write the same element (no data race). Arrays are first touched
 * inside a parallel loop (NUMA first-touch). Thread count comes from
 * OMP_NUM_THREADS. Build: gcc -O3 -fopenmp matmul_omp.c -o matmul_omp -lm
 * Usage: ./matmul_omp N [SEED]
 * Output: RESULT,matmul_omp,<n>,<threads>,<runtime_sec>,<OK|WRONG>,<checksum>,<compute_sec> */
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include "../common/matgen.h"

int main(int argc, char **argv) {
    long n;
    uint64_t seed = 42;
    if (argc < 2 || argc > 3 || parse_size(argv[1], &n) != 0 ||
        (argc == 3 && parse_seed(argv[2], &seed) != 0)) {
        fprintf(stderr, "usage: OMP_NUM_THREADS=T %s N [SEED]   (1 <= N <= %ld)\n", argv[0], MAX_N);
        return 2;
    }
    size_t nn = (size_t)n * (size_t)n;
    double *A = malloc(nn * sizeof(double));
    double *B = malloc(nn * sizeof(double));
    double *C = malloc(nn * sizeof(double));
    if (!A || !B || !C) {
        fprintf(stderr, "allocation failed\n");
        return 2;
    }
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++)
        for (long j = 0; j < n; j++) {
            A[i * n + j] = mat_elem((uint64_t)i, (uint64_t)j, seed, 0);
            B[i * n + j] = mat_elem((uint64_t)i, (uint64_t)j, seed, 1);
            C[i * n + j] = 0.0;
        }
    int threads = omp_get_max_threads();
    double t0 = omp_get_wtime();
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++)
        for (long k = 0; k < n; k++) {
            double a = A[i * n + k];
            for (long j = 0; j < n; j++) C[i * n + j] += a * B[k * n + j];
        }
    double t = omp_get_wtime() - t0;
    int ok = verify_samples(C, n, seed);
    printf("RESULT,matmul_omp,%ld,%d,%.6f,%s,%.12e,%.6f\n", n, threads, t, ok ? "OK" : "WRONG",
           checksum_matrix(C, nn), t);
    free(A); free(B); free(C);
    return ok ? 0 : 1;
}
