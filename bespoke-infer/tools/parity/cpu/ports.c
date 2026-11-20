// ports.c: single-core throughput of the IQ3_XXS decode's parts (cycles from a 1-cycle vpaddd chain), to bound the
// gate/up kernel: cycles per 32-value sub-block = decode + rows * per-row ops, if the parts don't overlap.
#define _GNU_SOURCE
#include <immintrin.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint32_t tab32[256] __attribute__((aligned(64)));
static uint64_t tab64[128] __attribute__((aligned(64)));
static uint8_t blk[98 * 4096] __attribute__((aligned(64)));
static int8_t xq[256 * 8] __attribute__((aligned(64)));
#define N 20000000L
int main(void) {
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(2, &s); sched_setaffinity(0, sizeof s, &s);
    for (int i = 0; i < 256; ++i) tab32[i] = i * 0x01010101u;
    for (int i = 0; i < 128; ++i) tab64[i] = i * 0x0101010101010101ull;
    for (int i = 0; i < (int) sizeof blk; ++i) blk[i] = (uint8_t) (i * 37 + 11);
    for (int i = 0; i < (int) sizeof xq; ++i) xq[i] = (int8_t) (i * 13);
    for (volatile long w = 0; w < 400000000L; ++w) {}
    // clock: dependent vpaddd chain, 8 per iteration
    __m256i a = _mm256_set1_epi32(1), b = _mm256_set1_epi32(3);
    double t0 = now();
    for (long i = 0; i < N; ++i) {
        __asm__ volatile("vpaddd %1, %0, %0\n vpaddd %1, %0, %0\n vpaddd %1, %0, %0\n vpaddd %1, %0, %0\n"
                         "vpaddd %1, %0, %0\n vpaddd %1, %0, %0\n vpaddd %1, %0, %0\n vpaddd %1, %0, %0" : "+x"(a) : "x"(b));
    }
    double ghz = 8.0 * N / (now() - t0) / 1e9;
    printf("core clock %.2f GHz\n", ghz);
    const long M = 4000000;
    // 8-lane dword gather, independent (index varies per iteration)
    __m256i acc = _mm256_setzero_si256(), ones = _mm256_set1_epi32(-1);
    t0 = now();
    for (long i = 0; i < M; ++i) {
        __m256i idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (blk + (i & 4095) * 8)));
        acc = _mm256_add_epi32(acc, _mm256_mask_i32gather_epi32(_mm256_setzero_si256(), (const int*) tab32, idx, ones, 4));
    }
    printf("vpgatherdd ymm: %.2f cycles\n", (now() - t0) * ghz * 1e9 / M);
    t0 = now();
    for (long i = 0; i < M; ++i) {
        uint32_t w; __builtin_memcpy(&w, blk + (i & 4095) * 4, 4);
        __m128i idx = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) w), _mm_setr_epi32(0, 7, 14, 21)), _mm_set1_epi32(127));
        acc = _mm256_add_epi64(acc, _mm256_mask_i32gather_epi64(_mm256_setzero_si256(), (const long long*) tab64, idx, ones, 8));
    }
    printf("vpgatherdq ymm (with index setup): %.2f cycles\n", (now() - t0) * ghz * 1e9 / M);
    // decode only: both gathers, scale, per 32 values (8 sub-blocks per 98-byte block)
    t0 = now();
    __m256i g0 = _mm256_setzero_si256(), s0 = g0, c0 = g0;
    for (long i = 0; i < M / 8; ++i) {
        const uint8_t* b = blk + (i & 4095) * 98;
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t w; __builtin_memcpy(&w, b + 66 + 4 * ib, 4);
            __m256i g = _mm256_mask_i32gather_epi32(_mm256_setzero_si256(), (const int*) tab32,
                                                    _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (b + 2 + 8 * ib))), ones, 4);
            __m128i idx = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) w), _mm_setr_epi32(0, 7, 14, 21)), _mm_set1_epi32(127));
            __m256i sg = _mm256_mask_i32gather_epi64(_mm256_setzero_si256(), (const long long*) tab64, idx, ones, 8);
            g0 = _mm256_xor_si256(g0, g); s0 = _mm256_xor_si256(s0, sg);
            c0 = _mm256_add_epi16(c0, _mm256_set1_epi16(2 * (w >> 28) + 1));
        }
    }
    printf("decode only (2 gathers + setup): %.2f cycles per sub-block\n", (now() - t0) * ghz * 1e9 / M);
    // B: one gather from a 16 KB signed table [sign nibble][grid byte]: sign nibbles from the 7-bit index + parity
    // (scalar pdep), lane k gets nibble k << 8
    static uint32_t tab16k[4096] __attribute__((aligned(64)));
    for (int i = 0; i < 4096; ++i) tab16k[i] = i * 0x01000193u;
    t0 = now();
    __m256i g1 = _mm256_setzero_si256(), c1 = g1;
    const __m256i shl = _mm256_setr_epi32(8, 4, 0, 0, 0, 0, 0, 0), shr = _mm256_setr_epi32(0, 0, 0, 4, 8, 12, 16, 20);
    for (long i = 0; i < M / 8; ++i) {
        const uint8_t* b = blk + (i & 4095) * 98;
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t w; __builtin_memcpy(&w, b + 66 + 4 * ib, 4);
            uint32_t s7 = _pdep_u32(w, 0x7F7F7F7Fu), p = s7 ^ (s7 >> 4); p ^= p >> 2; p ^= p >> 1;
            uint32_t s8 = s7 | ((p & 0x01010101u) << 7);
            __m256i sv = _mm256_set1_epi32((int) s8);
            __m256i nib = _mm256_and_si256(_mm256_srlv_epi32(_mm256_sllv_epi32(sv, shl), shr), _mm256_set1_epi32(0xF00));
            __m256i idx = _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (b + 2 + 8 * ib))), nib);
            __m256i g = _mm256_mask_i32gather_epi32(_mm256_setzero_si256(), (const int*) tab16k, idx, ones, 4);
            g1 = _mm256_xor_si256(g1, g);
            c1 = _mm256_add_epi16(c1, _mm256_set1_epi16(2 * (w >> 28) + 1));
        }
    }
    printf("decode B (one gather, 16 KB signed table): %.2f cycles per sub-block\n", (now() - t0) * ghz * 1e9 / M);
    // B per-row ops: load x_u8, maddubs, dpwssd (no sign)
    const __m256i u = _mm256_set1_epi8(5), sc = _mm256_set1_epi16(3);
    __m256i q0 = _mm256_setzero_si256(), q1 = q0, q2 = q0, q3 = q0;
    t0 = now();
    for (long i = 0; i < M; ++i) {
        const int8_t* xp = xq + (i & 63) * 32;
        q0 = _mm256_dpwssd_avx_epi32(q0, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i*) xp), u), sc);
        q1 = _mm256_dpwssd_avx_epi32(q1, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i*) (xp + 32)), u), sc);
        q2 = _mm256_dpwssd_avx_epi32(q2, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i*) (xp + 64)), u), sc);
        q3 = _mm256_dpwssd_avx_epi32(q3, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i*) (xp + 96)), u), sc);
    }
    printf("B per-row ops (load, maddubs, dpwssd): %.2f cycles per sub-block-row\n", (now() - t0) * ghz * 1e9 / (4.0 * M));
    acc = _mm256_xor_si256(acc, _mm256_xor_si256(_mm256_xor_si256(g1, c1), _mm256_xor_si256(_mm256_xor_si256(q0, q1), _mm256_xor_si256(q2, q3))));
    // per-row ops: load x, vpsignb, vpmaddubsw, vpdpwssd; 4 independent accumulators
    __m256i r0 = _mm256_setzero_si256(), r1 = r0, r2 = r0, r3 = r0, sg = _mm256_set1_epi8(-1);
    t0 = now();
    for (long i = 0; i < M; ++i) {
        const int8_t* xp = xq + (i & 63) * 32;
        __m256i p0 = _mm256_maddubs_epi16(u, _mm256_sign_epi8(_mm256_load_si256((const __m256i*) xp), sg));
        r0 = _mm256_dpwssd_avx_epi32(r0, p0, sc);
        __m256i p1 = _mm256_maddubs_epi16(u, _mm256_sign_epi8(_mm256_load_si256((const __m256i*) (xp + 32)), sg));
        r1 = _mm256_dpwssd_avx_epi32(r1, p1, sc);
        __m256i p2 = _mm256_maddubs_epi16(u, _mm256_sign_epi8(_mm256_load_si256((const __m256i*) (xp + 64)), sg));
        r2 = _mm256_dpwssd_avx_epi32(r2, p2, sc);
        __m256i p3 = _mm256_maddubs_epi16(u, _mm256_sign_epi8(_mm256_load_si256((const __m256i*) (xp + 96)), sg));
        r3 = _mm256_dpwssd_avx_epi32(r3, p3, sc);
    }
    printf("per-row ops (load, sign, maddubs, dpwssd): %.2f cycles per sub-block-row\n", (now() - t0) * ghz * 1e9 / (4.0 * M));
    volatile int sink = _mm256_extract_epi32(_mm256_xor_si256(_mm256_xor_si256(acc, g0), _mm256_xor_si256(_mm256_xor_si256(s0, c0), _mm256_xor_si256(_mm256_xor_si256(r0, r1), _mm256_xor_si256(r2, r3)))), 0);
    (void) sink; (void) a;
    return 0;
}
