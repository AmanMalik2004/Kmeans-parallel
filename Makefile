CC      = gcc
MPICC   = mpicc
CFLAGS  = -O2 -std=gnu11

all: gen_data kmeans_seq kmeans_mpi kmeans_hybrid kmeans_diag

gen_data: src/gen_data.c
	$(CC) $(CFLAGS) $< -o $@ -lm

kmeans_seq: src/kmeans_seq.c src/common.h
	$(CC) $(CFLAGS) $< -o $@ -lm

kmeans_mpi: src/kmeans_mpi.c src/common.h
	$(MPICC) $(CFLAGS) $< -o $@ -lm

kmeans_hybrid: src/kmeans_hybrid.c src/common.h
	$(MPICC) -fopenmp $(CFLAGS) $< -o $@ -lm

kmeans_diag: src/kmeans_diag.c src/common.h
	$(MPICC) $(CFLAGS) $< -o $@ -lm

clean:
	rm -f gen_data kmeans_seq kmeans_mpi kmeans_hybrid kmeans_diag

.PHONY: all clean
