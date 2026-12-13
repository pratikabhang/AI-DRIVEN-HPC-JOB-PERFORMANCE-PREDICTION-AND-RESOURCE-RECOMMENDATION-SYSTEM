/* MPI distributed-memory version (row-block decomposition).
 * Rank 0 builds A and B. MPI_Scatterv hands each rank a block of rows of A
 * (any n works, blocks differ by at most one row), MPI_Bcast sends all of B to
 * every rank, each rank computes its rows of C, MPI_Gatherv collects C.
 * Reported runtime = max over ranks of (scatter + bcast + compute + gather).
 * compute_sec = max over ranks of the compute loop only.
 * Build: mpicc -O3 matmul_mpi.c -o matmul_mpi -lm
 * Run:   mpirun -np P ./matmul_mpi N [SEED]
 * Output: RESULT,matmul_mpi,<n>,<P>,<runtime_sec>,<OK|WRONG>,<checksum>,<compute_sec> */
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include "../common/matgen.h"

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    long n = 0;
    unsigned long long seed_u = 42;
    int err = 0;
    if (rank == 0) {
        uint64_t seed_tmp = 42;
        if (argc < 2 || argc > 3 || parse_size(argv[1], &n) != 0 ||
            (argc == 3 && parse_seed(argv[2], &seed_tmp) != 0)) {
            fprintf(stderr, "usage: mpirun -np P %s N [SEED]   (1 <= N <= %ld)\n", argv[0], MAX_N);
            err = 2;
        }
        seed_u = seed_tmp;
    }
    MPI_Bcast(&err, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (err) { MPI_Finalize(); return 2; }
    MPI_Bcast(&n, 1, MPI_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&seed_u, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    uint64_t seed = (uint64_t)seed_u;

    int *counts = malloc((size_t)size * sizeof(int));
    int *displs = malloc((size_t)size * sizeof(int));
    long base = n / size, rem = n % size, off = 0;
    for (int r = 0; r < size; r++) {
        long rows_r = base + (r < rem ? 1 : 0);
        counts[r] = (int)(rows_r * n);
        displs[r] = (int)off;
        off += rows_r * n;
    }
    long rows = counts[rank] / n;
    size_t nn = (size_t)n * (size_t)n;

    double *A = NULL, *C = NULL;
    double *B = malloc(nn * sizeof(double));
    double *Al = malloc(((size_t)counts[rank] + 1) * sizeof(double));
    double *Cl = calloc((size_t)counts[rank] + 1, sizeof(double));
    if (rank == 0) {
        A = malloc(nn * sizeof(double));
        C = malloc(nn * sizeof(double));
    }
    int bad = (!counts || !displs || !B || !Al || !Cl || (rank == 0 && (!A || !C)));
    int any_bad = 0;
    MPI_Allreduce(&bad, &any_bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (any_bad) {
        if (rank == 0) fprintf(stderr, "allocation failed\n");
        MPI_Finalize();
        return 2;
    }
    if (rank == 0)
        for (long i = 0; i < n; i++)
            for (long j = 0; j < n; j++) {
                A[i * n + j] = mat_elem((uint64_t)i, (uint64_t)j, seed, 0);
                B[i * n + j] = mat_elem((uint64_t)i, (uint64_t)j, seed, 1);
            }

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    MPI_Scatterv(A, counts, displs, MPI_DOUBLE, Al, counts[rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(B, (int)nn, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    double tc0 = MPI_Wtime();
    for (long i = 0; i < rows; i++)
        for (long k = 0; k < n; k++) {
            double a = Al[i * n + k];
            for (long j = 0; j < n; j++) Cl[i * n + j] += a * B[k * n + j];
        }
    double tc = MPI_Wtime() - tc0;
    MPI_Gatherv(Cl, counts[rank], MPI_DOUBLE, C, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    double t = MPI_Wtime() - t0, tmax = 0.0, tcmax = 0.0;
    MPI_Reduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&tc, &tcmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    int ok = 1;
    if (rank == 0) {
        ok = verify_samples(C, n, seed);
        printf("RESULT,matmul_mpi,%ld,%d,%.6f,%s,%.12e,%.6f\n", n, size, tmax, ok ? "OK" : "WRONG",
               checksum_matrix(C, nn), tcmax);
        fflush(stdout);
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    free(A); free(B); free(C); free(Al); free(Cl); free(counts); free(displs);
    MPI_Finalize();
    return ok ? 0 : 1;
}
