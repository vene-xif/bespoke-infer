// stream.c: sustained DRAM read GB/s for T threads, each streaming its own share of a 2 GB buffer (AVX2 loads)
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static char* buf; static size_t N = 2ull << 30; static int T, S = 1; static int pins[8] = {2,4,6,8,10,0,1,3};
static volatile long long sink;
static void* run(void* a) {
    long i = (long) a; cpu_set_t s; CPU_ZERO(&s); CPU_SET(pins[i], &s); sched_setaffinity(0, sizeof s, &s);
    size_t lo = N / T * i, hi = N / T * (i + 1);
    __m256i acc = _mm256_setzero_si256();
    for (int r = 0; r < 3; ++r)
        for (size_t o0 = lo; o0 < lo + (hi - lo) / S; o0 += 128) for (int k = 0; k < S; ++k) { size_t o = o0 + k * ((hi - lo) / S);
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_load_si256((__m256i*)(buf + o)), _mm256_setzero_si256()));
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_load_si256((__m256i*)(buf + o + 32)), _mm256_setzero_si256()));
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_load_si256((__m256i*)(buf + o + 64)), _mm256_setzero_si256()));
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_load_si256((__m256i*)(buf + o + 96)), _mm256_setzero_si256()));
        }
    sink += _mm256_extract_epi64(acc, 0);
    return 0;
}
#include <sys/mman.h>
int main(int argc, char** argv) {
    S = argc > 1 ? atoi(argv[1]) : 1;
    buf = aligned_alloc(2 << 20, N);
    if (argc > 2) madvise(buf, N, atoi(argv[2]) ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    memset(buf, 1, N);
    for (T = 1; T <= 6; ++T) {
        pthread_t th[8]; struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a);
        for (long i = 0; i < T; ++i) pthread_create(&th[i], 0, run, (void*) i);
        for (int i = 0; i < T; ++i) pthread_join(th[i], 0);
        clock_gettime(CLOCK_MONOTONIC, &b);
        double s = (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) * 1e-9;
        printf("streams/thread %d, threads %d: %.1f GB/s\n", S, T, 3.0 * N / s / 1e9);
    }
    return 0;
}
