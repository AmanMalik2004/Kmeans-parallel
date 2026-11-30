#include "common.h"

int main(int argc, char **argv) {
    if (argc != 7) {
        fprintf(stderr, "Usage: %s data.bin K max_iter tol seed out_centroids\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    int K = atoi(argv[2]);
    int max_iter = atoi(argv[3]);
    double tol = atof(argv[4]);
    rng_state = (uint64_t)atoll(argv[5]);
    const char *out_path = argv[6];

    int64_t N, D64;
    if (read_header(path, &N, &D64) != 0) return 1;
    int D = (int)D64;

    float *X = malloc((size_t)N * D * sizeof(float));
    if (!X || read_rows(path, 0, N, D, X) != 0) return 1;

    float  *C    = malloc((size_t)K * D * sizeof(float));
    double *sums = malloc((size_t)K * D * sizeof(double));
    int64_t *cnt = malloc((size_t)K * sizeof(int64_t));
    int32_t *lab = malloc((size_t)N * sizeof(int32_t));

    double t0 = wall_time();
    kmeanspp_init(X, (N < 200000) ? N : 200000, D, K, C);
    double t_init = wall_time() - t0;

    double t_loop = wall_time();
    int iter;
    for (iter = 0; iter < max_iter; iter++) {
        memset(sums, 0, (size_t)K * D * sizeof(double));
        memset(cnt, 0, (size_t)K * sizeof(int64_t));

        for (int64_t i = 0; i < N; i++) {
            const float *x = X + i * D;
            int best = 0;
            double bd = sq_dist(x, C, D);
            for (int c = 1; c < K; c++) {
                double d = sq_dist(x, C + (size_t)c * D, D);
                if (d < bd) { bd = d; best = c; }
            }
            lab[i] = best;
            cnt[best]++;
            double *s = sums + (size_t)best * D;
            for (int j = 0; j < D; j++) s[j] += x[j];
        }

        double max_shift = 0.0;
        for (int c = 0; c < K; c++) {
            if (cnt[c] == 0) continue;
            float *cc = C + (size_t)c * D;
            double shift = 0.0;
            for (int j = 0; j < D; j++) {
                float nv = (float)(sums[(size_t)c * D + j] / (double)cnt[c]);
                double d = (double)nv - (double)cc[j];
                shift += d * d;
                cc[j] = nv;
            }
            shift = sqrt(shift);
            if (shift > max_shift) max_shift = shift;
        }
        if (max_shift < tol) { iter++; break; }
    }
    double t_total_loop = wall_time() - t_loop;

     double inertia = 0.0;
    for (int64_t i = 0; i < N; i++) {
        double bd = sq_dist(X + i * D, C, D);
        for (int c = 1; c < K; c++) {
            double d = sq_dist(X + i * D, C + (size_t)c * D, D);
            if (d < bd) bd = d;
        }
        inertia += bd;
    }

    FILE *fo = fopen(out_path, "wb");
    if (fo) { fwrite(C, sizeof(float), (size_t)K * D, fo); fclose(fo); }

    printf("N=%lld D=%d K=%d\n", (long long)N, D, K);
    printf("iterations : %d\n", iter);
    printf("init time  : %.4f s\n", t_init);
    printf("loop time  : %.4f s\n", t_total_loop);
    printf("inertia    : %.6e\n", inertia);

    free(X); free(C); free(sums); free(cnt); free(lab);
    return 0;
}
