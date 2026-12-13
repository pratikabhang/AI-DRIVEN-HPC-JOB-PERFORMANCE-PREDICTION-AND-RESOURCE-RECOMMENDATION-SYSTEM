/* Monte-Carlo estimate of pi. usage: montecarlo_pi MILLIONS   (MILLIONS x 1e6 samples). Tiny memory, work ~ samples. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <omp.h>
static inline uint64_t xs(uint64_t *s) { uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return *s = x; }
int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s MILLIONS\n", argv[0]); return 2; }
    long total = atol(argv[1]) * 1000000L;
    if (total < 1) { fprintf(stderr, "bad arguments\n"); return 2; }
    long hits = 0;
    double t0 = omp_get_wtime();
    #pragma omp parallel reduction(+:hits)
    {
        uint64_t s = 88172645463325252ULL + 7919ULL * omp_get_thread_num();
        #pragma omp for schedule(static)
        for (long i = 0; i < total; i++) {
            double x = (xs(&s) >> 11) * (1.0 / 9007199254740992.0), y = (xs(&s) >> 11) * (1.0 / 9007199254740992.0);
            hits += (x * x + y * y <= 1.0);
        }
    }
    double t1 = omp_get_wtime();
    printf("PI=%.6f\nELAPSED_SEC=%.6f\n", 4.0 * hits / total, t1 - t0);
    return 0;
}
