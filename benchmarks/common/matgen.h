/* Shared helpers for all matmul benchmarks: deterministic matrix generation,
 * monotonic timer, argument parsing and sampled correctness verification.
 * The same (i, j, seed) always gives the same element, so every implementation
 * (sequential, OpenMP, MPI, CUDA) multiplies exactly the same matrices.      */
#ifndef MATGEN_H
#define MATGEN_H
#include <stdint.h>
#include <stdlib.h>
#include <errno.h>
#include <time.h>
#include <math.h>

#define MAX_N 40000L /* n*n must fit in a 32-bit MPI count: 40000^2 = 1.6e9 */

static inline double wtime_mono(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27; x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

/* which = 0 -> matrix A, which = 1 -> matrix B. Result in [0,1). */
static inline double mat_elem(uint64_t i, uint64_t j, uint64_t seed, int which) {
    uint64_t h = mix64(seed + 0x9E3779B97F4A7C15ULL * (i + 1));
    h = mix64(h ^ (0xD1B54A32D192ED03ULL * (j + 1)) ^ ((uint64_t)which * 0x2545F4914F6CDD1DULL));
    return (double)(h >> 11) * (1.0 / 9007199254740992.0);
}

/* Strict parse of the matrix dimension. Returns 0 on success, -1 on error. */
static inline int parse_size(const char *s, long *out) {
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < 1 || v > MAX_N) return -1;
    *out = v;
    return 0;
}

static inline int parse_seed(const char *s, uint64_t *out) {
    char *end = NULL;
    errno = 0;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return -1;
    *out = (uint64_t)v;
    return 0;
}

/* Sum of all elements of C in memory order (cheap cross-implementation checksum). */
static inline double checksum_matrix(const double *C, size_t nn) {
    double s = 0.0;
    for (size_t i = 0; i < nn; i++) s += C[i];
    return s;
}

/* Recompute 24 randomly chosen C[i][j] from the definition (O(n) each) and
 * compare. Returns 1 when all samples agree within 1e-9 (relative). */
static inline int verify_samples(const double *C, long n, uint64_t seed) {
    for (int s = 0; s < 24; s++) {
        uint64_t h = mix64(seed ^ ((uint64_t)(s + 1) * 0xA24BAED4963EE407ULL));
        uint64_t i = h % (uint64_t)n, j = mix64(h) % (uint64_t)n;
        double ref = 0.0;
        for (long k = 0; k < n; k++)
            ref += mat_elem(i, (uint64_t)k, seed, 0) * mat_elem((uint64_t)k, j, seed, 1);
        double c = C[i * (uint64_t)n + j];
        if (fabs(c - ref) > 1e-9 * fmax(1.0, fabs(ref))) return 0;
    }
    return 1;
}
#endif
