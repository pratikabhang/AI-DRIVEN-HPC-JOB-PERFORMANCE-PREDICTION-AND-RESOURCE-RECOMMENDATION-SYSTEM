# Build all CPU benchmarks into ../build/bin  (MPI target only if mpicc exists)
CC      ?= gcc
CFLAGS  ?= -O3 -Wall -Wextra -std=gnu11
BIN      = ../build/bin
MPICC   := $(shell command -v mpicc 2>/dev/null)

all: $(BIN)/matmul_seq $(BIN)/matmul_omp $(if $(MPICC),$(BIN)/matmul_mpi)
	@echo "Built: $$(ls $(BIN) | tr '\n' ' ')"
	@$(if $(MPICC),,echo "NOTE: mpicc not found - MPI benchmark skipped (sudo apt install openmpi-bin libopenmpi-dev)")

$(BIN):
	mkdir -p $(BIN)

$(BIN)/matmul_seq: sequential/matmul_seq.c common/matgen.h | $(BIN)
	$(CC) $(CFLAGS) $< -o $@ -lm

$(BIN)/matmul_omp: openmp/matmul_omp.c common/matgen.h | $(BIN)
	$(CC) $(CFLAGS) -fopenmp $< -o $@ -lm

$(BIN)/matmul_mpi: mpi/matmul_mpi.c common/matgen.h | $(BIN)
	$(MPICC) $(CFLAGS) $< -o $@ -lm

clean:
	rm -f $(BIN)/matmul_*
.PHONY: all clean
