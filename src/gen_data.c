#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

#define PI 3.14159265358979323846
#define CHUNK 100000

static uint64_t state;

static uint64_t splitmix64(void) {
	uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9Ull;
	z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
	return z ^ (z >> 31);
}

static double rand_uniform(void) {
	return ((splitmix64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static double rand_normal(void) {
	double u1 = rand_uniform(), u2 = rand_uniform();
	return sqrt(-2.0 * log(u1)) * cos(2.0 * PI * u2);
}

int main(int argc, char **argv) {
	if (argc != 7) {
		fprintf(stderr, "Usage: %s N D K sigma seed out_prefix\n", argv[0]);
		return 1;
	}
	int64_t N = atoll(argv[1]);
	int64_t D = atoll(argv[2]);
	int K = atoi(argv[3]);
	double sigma = atof(argv[4]);
	state = (uint64_t)atoll(argv[5]);
	const char *prefix = argv[6];

	char path[512];
	snprintf(path, sizeof(path), "%s.bin", prefix);
	FILE *fd = fopen(path, "wb");
	snprintf(path, sizeof(path), "%s.labels", prefix);
	FILE *f1 = fopen(path, "wb");
	if (!fd || !f1) { perror("fopen"); return 1; }

	fwrite(&N, sizeof(int64_t), 1, fd);
	fwrite(&D, sizeof(int64_t), 1, fd);

	float *centers = malloc((size_t)K * D * sizeof(float));
	for (int64_t i = 0; i < (int64_t)K * D; i++)
		centers[i] = (float)(rand_uniform() * 20.0 - 10.0);

	float *buf = malloc((size_t)CHUNK * D * sizeof(float));
	int32_t *lab = malloc((size_t)CHUNK * sizeof(int32_t));
	if(!centers || !buf || !lab) { fprintf(stderr, "malloc failed\n"); return 1; }

	for (int64_t start = 0; start < N; start += CHUNK) {
		int64_t n = (N - start < CHUNK) ? (N - start) : CHUNK;
		for (int64_t i = 0; i < n; i++) {
			int c = (int)(splitmix64() % (uint64_t)K);
			lab[i] = c;
			for (int64_t j = 0; j < D; j++)
				buf[i * D + j] = centers[(int64_t)c * D + j] + (float)(sigma * rand_normal());
		}
		fwrite(buf, sizeof(float), (size_t)(n * D), fd);
		fwrite(lab, sizeof(int32_t), (size_t)n, f1);
	}

	fclose(fd); fclose(f1);
	free(centers); free(buf); free(lab);
	printf("Wrote N=%lld D=%lld K=%d sigma=%.2f\n",
		(long long)N, (long long)D, K, sigma);
	return 0;
}
