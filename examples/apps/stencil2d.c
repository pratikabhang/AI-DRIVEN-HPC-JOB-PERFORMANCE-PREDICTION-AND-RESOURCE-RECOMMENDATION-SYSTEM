/* 2-D Jacobi heat stencil. usage: stencil2d N STEPS   (grid N x N, STEPS sweeps). Memory 2*8*N^2 bytes, work ~ 5*N^2*STEPS. */
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s N STEPS\n", argv[0]); return 2; }
    long n = atol(argv[1]), steps = atol(argv[2]);
    if (n < 3 || steps < 1) { fprintf(stderr, "bad arguments\n"); return 2; }
    double *a = malloc(sizeof(double) * n * n), *b = malloc(sizeof(double) * n * n);
    if (!a || !b) { fprintf(stderr, "allocation failed\n"); return 3; }
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) for (long j = 0; j < n; j++) { a[i*n+j] = (i == 0) ? 100.0 : 0.0; b[i*n+j] = a[i*n+j]; }
    double t0 = omp_get_wtime();
    for (long s = 0; s < steps; s++) {
        #pragma omp parallel for schedule(static)
        for (long i = 1; i < n - 1; i++)
            for (long j = 1; j < n - 1; j++)
                b[i*n+j] = 0.25 * (a[(i-1)*n+j] + a[(i+1)*n+j] + a[i*n+j-1] + a[i*n+j+1]);
        double *t = a; a = b; b = t;
    }
    double t1 = omp_get_wtime();
    double sum = 0; for (long i = 0; i < n * n; i += 97) sum += a[i];
    printf("CHECKSUM=%.6e\nELAPSED_SEC=%.6f\n", sum, t1 - t0);
    free(a); free(b);
    return 0;
}
