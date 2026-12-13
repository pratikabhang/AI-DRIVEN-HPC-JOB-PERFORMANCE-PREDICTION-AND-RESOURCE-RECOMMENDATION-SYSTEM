/* Sequential baseline: C = A * B, double precision, i-k-j loop order.
 * Build: gcc -O3 matmul_seq.c -o matmul_seq -lm
 * Usage: ./matmul_seq N [SEED]
 * Output (one line):
 *   RESULT,matmul_seq,<n>,<workers>,<runtime_sec>,<OK|WRONG>,<checksum>,<compute_sec>
 * Exit codes: 0 ok, 1 wrong result, 2 bad arguments or allocation failure.   */
#include <stdio.h>
#include <stdlib.h>
#include "../common/matgen.h"

int main(int argc, char **argv) {
    long n;
    uint64_t seed = 42;
    if (argc < 2 || argc > 3 || parse_size(argv[1], &n) != 0 ||
        (argc == 3 && parse_seed(argv[2], &seed) != 0)) {
        fprintf(stderr, "usage: %s N [SEED]   (1 <= N <= %ld)\n", argv[0], MAX_N);
        return 2;
    }
    size_t nn = (size_t)n * (size_t)n;
    double *A = malloc(nn * sizeof(double));
    double *B = malloc(nn * sizeof(double));
    double *C = calloc(nn, sizeof(double));
    if (!A || !B || !C) {
        fprintf(stderr, "allocation failed\n");
        return 2;
    }
    for (long i = 0; i < n; i++)
        for (long j = 0; j < n; j++) {
            A[i * n + j] = mat_elem((uint64_t)i, (uint64_t)j, seed, 0);
            B[i * n + j] = mat_elem((uint64_t)i, (uint64_t)j, seed, 1);
        }
    double t0 = wtime_mono();
    for (long i = 0; i < n; i++)
        for (long k = 0; k < n; k++) {
            double a = A[i * n + k];
            for (long j = 0; j < n; j++) C[i * n + j] += a * B[k * n + j];
        }
    double t = wtime_mono() - t0;
    int ok = verify_samples(C, n, seed);
    printf("RESULT,matmul_seq,%ld,1,%.6f,%s,%.12e,%.6f\n", n, t, ok ? "OK" : "WRONG",
           checksum_matrix(C, nn), t);
    free(A); free(B); free(C);
    return ok ? 0 : 1;
}
