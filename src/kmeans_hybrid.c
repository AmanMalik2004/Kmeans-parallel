#include <mpi.h>
#include <omp.h>
#include "common.h"

#define INIT_SAMPLE_MAX 200000

int main(int argc, char **argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    if (argc != 7) {
        if (rank == 0)
            fprintf(stderr, "Usage: %s data.bin K max_iter tol seed out_centroids\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    const char *path = argv[1];
    int K = atoi(argv[2]);
    int max_iter = atoi(argv[3]);
    double tol = atof(argv[4]);
    uint64_t seed = (uint64_t)atoll(argv[5]);
    const char *out_path = argv[6];

    int64_t hdr[2] = {0, 0};
    if (rank == 0 && read_header(path, &hdr[0], &hdr[1]) != 0)
        MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Bcast(hdr, 2, MPI_INT64_T, 0, MPI_COMM_WORLD);
    int64_t N = hdr[0];
    int D = (int)hdr[1];

    int64_t base = N / P, rem = N % P;
    int64_t n_loc = base + (rank < rem ? 1 : 0);
    int64_t start = (int64_t)rank * base + (rank < rem ? rank : rem);

    float *X = malloc((size_t)n_loc * D * sizeof(float));
    if (!X || read_rows(path, start, n_loc, D, X) != 0)
        MPI_Abort(MPI_COMM_WORLD, 1);

    float  *C    = malloc((size_t)K * D * sizeof(float));
    double *sums = malloc((size_t)K * D * sizeof(double));
    int64_t *cnt = malloc((size_t)K * sizeof(int64_t));

    int T = omp_get_max_threads();
    size_t sstride = (((size_t)K * D + 7) / 8) * 8;
    size_t cstride = (((size_t)K + 7) / 8) * 8;
    double  *tsums = aligned_alloc(64, (size_t)T * sstride * sizeof(double));
    int64_t *tcnt  = aligned_alloc(64, (size_t)T * cstride * sizeof(int64_t));
    if (!tsums || !tcnt) MPI_Abort(MPI_COMM_WORLD, 1);

    double t_init0 = MPI_Wtime();
    if (rank == 0) {
        int64_t n_init = (N < INIT_SAMPLE_MAX) ? N : INIT_SAMPLE_MAX;
        float *Xs = malloc((size_t)n_init * D * sizeof(float));
        if (!Xs || read_rows(path, 0, n_init, D, Xs) != 0)
            MPI_Abort(MPI_COMM_WORLD, 1);
        rng_state = seed;
        kmeanspp_init(Xs, n_init, D, K, C);
        free(Xs);
    }
    MPI_Bcast(C, K * D, MPI_FLOAT, 0, MPI_COMM_WORLD);
    double t_init = MPI_Wtime() - t_init0;

    MPI_Barrier(MPI_COMM_WORLD);
    double t_loop0 = MPI_Wtime();
    double t_comm = 0.0;
    int iter;
    for (iter = 0; iter < max_iter; iter++) {
        memset(sums, 0, (size_t)K * D * sizeof(double));
        memset(cnt, 0, (size_t)K * sizeof(int64_t));
        memset(tsums, 0, (size_t)T * sstride * sizeof(double));
        memset(tcnt,  0, (size_t)T * cstride * sizeof(int64_t));

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            double  *ts = tsums + (size_t)tid * sstride;
            int64_t *tc = tcnt  + (size_t)tid * cstride;

            #pragma omp for schedule(runtime)
            for (int64_t i = 0; i < n_loc; i++) {
                const float *x = X + i * D;
                int best = 0;
                double bd = sq_dist(x, C, D);
                for (int c = 1; c < K; c++) {
                    double d = sq_dist(x, C + (size_t)c * D, D);
                    if (d < bd) { bd = d; best = c; }
                }
                tc[best]++;
                double *s = ts + (size_t)best * D;
                for (int j = 0; j < D; j++) s[j] += x[j];
            }
        }

        for (int t = 0; t < T; t++) {
            for (size_t j = 0; j < (size_t)K * D; j++)
                sums[j] += tsums[(size_t)t * sstride + j];
            for (int c = 0; c < K; c++)
                cnt[c] += tcnt[(size_t)t * cstride + c];
        }

        double tc0 = MPI_Wtime();
        MPI_Allreduce(MPI_IN_PLACE, sums, K * D, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, cnt, K, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
        t_comm += MPI_Wtime() - tc0;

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
    MPI_Barrier(MPI_COMM_WORLD);
    double t_loop = MPI_Wtime() - t_loop0;

    double loc_in = 0.0, inertia = 0.0;
    #pragma omp parallel for reduction(+:loc_in) schedule(static)
    for (int64_t i = 0; i < n_loc; i++) {
        double bd = sq_dist(X + i * D, C, D);
        for (int c = 1; c < K; c++) {
            double d = sq_dist(X + i * D, C + (size_t)c * D, D);
            if (d < bd) bd = d;
        }
        loc_in += bd;
    }
    MPI_Reduce(&loc_in, &inertia, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        FILE *fo = fopen(out_path, "wb");
        if (fo) { fwrite(C, sizeof(float), (size_t)K * D, fo); fclose(fo); }
        printf("N=%lld D=%d K=%d  ranks=%d  threads/rank=%d\n",
               (long long)N, D, K, P, T);
        printf("iterations : %d\n", iter);
        printf("init time  : %.4f s\n", t_init);
        printf("loop time  : %.4f s  (comm %.4f s)\n", t_loop, t_comm);
        printf("inertia    : %.6e\n", inertia);
    }

    free(X); free(C); free(sums); free(cnt); free(tsums); free(tcnt);
    MPI_Finalize();
    return 0;
}
