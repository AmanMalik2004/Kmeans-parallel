#ifndef COMMON_H
#define COMMON_H

#define _FILE_OFFSET_BITS 64
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

static double wall_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint64_t rng_state;

static uint64_t rng_next(void) {
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double rng_uniform(void) {
    return ((rng_next() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static int read_header(const char *path, int64_t *N, int64_t *D) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror("fopen"); return -1; }
    if (fread(N, sizeof(int64_t), 1, f) != 1 ||
        fread(D, sizeof(int64_t), 1, f) != 1) {
        fprintf(stderr, "bad header\n"); fclose(f); return -1;
    }
    fclose(f);
    return 0;
}

static int read_rows(const char *path, int64_t start, int64_t count,
                     int64_t D, float *buf) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror("fopen"); return -1; }
    off_t off = 16 + (off_t)start * D * sizeof(float);
    if (fseeko(f, off, SEEK_SET) != 0) { perror("fseeko"); fclose(f); return -1; }
    size_t want = (size_t)(count * D);
    size_t got = fread(buf, sizeof(float), want, f);
    fclose(f);
    if (got != want) { fprintf(stderr, "short read\n"); return -1; }
    return 0;
}

static inline double sq_dist(const float *a, const float *b, int D) {
    double s = 0.0;
    for (int j = 0; j < D; j++) {
        double d = (double)a[j] - (double)b[j];
        s += d * d;
    }
    return s;
}

static void kmeanspp_init(const float *X, int64_t n, int D, int K, float *C) {
    double *d2 = malloc((size_t)n * sizeof(double));
    int64_t first = (int64_t)(rng_next() % (uint64_t)n);
    memcpy(C, X + first * D, (size_t)D * sizeof(float));
    for (int64_t i = 0; i < n; i++)
        d2[i] = sq_dist(X + i * D, C, D);

    for (int c = 1; c < K; c++) {
        double total = 0.0;
        for (int64_t i = 0; i < n; i++) total += d2[i];
        double r = rng_uniform() * total, acc = 0.0;
        int64_t pick = n - 1;
        for (int64_t i = 0; i < n; i++) {
            acc += d2[i];
            if (acc >= r) { pick = i; break; }
        }
        memcpy(C + (size_t)c * D, X + pick * D, (size_t)D * sizeof(float));
        for (int64_t i = 0; i < n; i++) {
            double d = sq_dist(X + i * D, C + (size_t)c * D, D);
            if (d < d2[i]) d2[i] = d;
        }
    }
    free(d2);
}

#endif
