/* Direct-summation N-body. usage: nbody BODIES STEPS.  Work ~ BODIES^2 * STEPS, memory ~ 56*BODIES bytes. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s BODIES STEPS\n", argv[0]); return 2; }
    long n = atol(argv[1]), steps = atol(argv[2]);
    if (n < 2 || steps < 1) { fprintf(stderr, "bad arguments\n"); return 2; }
    double *x = malloc(7 * sizeof(double) * n);
    if (!x) { fprintf(stderr, "allocation failed\n"); return 3; }
    double *y = x + n, *z = y + n, *vx = z + n, *vy = vx + n, *vz = vy + n, *m = vz + n;
    srand(1);
    for (long i = 0; i < n; i++) { x[i] = rand() / (double)RAND_MAX; y[i] = rand() / (double)RAND_MAX; z[i] = rand() / (double)RAND_MAX;
                                   vx[i] = vy[i] = vz[i] = 0; m[i] = 1.0 / n; }
    double t0 = omp_get_wtime();
    for (long s = 0; s < steps; s++) {
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < n; i++) {
            double ax = 0, ay = 0, az = 0;
            for (long j = 0; j < n; j++) {
                double dx = x[j]-x[i], dy = y[j]-y[i], dz = z[j]-z[i], r2 = dx*dx+dy*dy+dz*dz+1e-3, inv = 1.0 / (r2 * sqrt(r2));
                ax += m[j]*dx*inv; ay += m[j]*dy*inv; az += m[j]*dz*inv;
            }
            vx[i] += 1e-3*ax; vy[i] += 1e-3*ay; vz[i] += 1e-3*az;
        }
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < n; i++) { x[i] += 1e-3*vx[i]; y[i] += 1e-3*vy[i]; z[i] += 1e-3*vz[i]; }
    }
    double t1 = omp_get_wtime();
    printf("X0=%.6e\nELAPSED_SEC=%.6f\n", x[0], t1 - t0);
    free(x);
    return 0;
}
