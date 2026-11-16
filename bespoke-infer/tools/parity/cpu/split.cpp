// Strata's CPU expert rows, gate/up and down timed separately, one thread, IQ3_XXS/IQ4_NL, experts streamed from DRAM.
#include "strata/kernels/cpu/native_expert.hpp"
#include "ggml.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>
namespace cpu = strata::kernels::cpu;
int main(int argc, char** argv) {
    const int64_t H = 2560, FF = 640;
    const int E = argc > 1 ? atoi(argv[1]) : 480;
    ggml_cpu_init();
    cpu::NativeFmt f; std::string err;
    if (!cpu::native_fmt(18, 20, H, FF, f, err)) { printf("%s\n", err.c_str()); return 1; }
    ggml_quantize_init(GGML_TYPE_IQ3_XXS); ggml_quantize_init(GGML_TYPE_IQ4_NL);
    std::unique_ptr<uint8_t[]> mem(new uint8_t[(size_t) E * f.bytes + 4096]);
    uint8_t* blobs = (uint8_t*) (((uintptr_t) mem.get() + 4095) & ~(uintptr_t) 4095);
    std::mt19937 rng(5); std::normal_distribution<float> nd(0.f, 0.02f);
    std::vector<float> row(H), im(H, 1.f);
    for (int e = 0; e < 16 && e < E; ++e) {
        uint8_t* b = blobs + (size_t) e * f.bytes;
        for (int r = 0; r < 2 * FF; ++r) { for (auto& v : row) v = nd(rng); ggml_quantize_chunk(GGML_TYPE_IQ3_XXS, row.data(), b + r * f.gu_row, 0, 1, H, im.data()); }
        for (int r = 0; r < H; ++r) { for (int i = 0; i < FF; ++i) row[i] = nd(rng); ggml_quantize_chunk(GGML_TYPE_IQ4_NL, row.data(), b + f.down_off + r * f.d_row, 0, 1, FF, nullptr); }
    }
    for (int e = 16; e < E; ++e) memcpy(blobs + (size_t) e * f.bytes, blobs + (size_t) (e % 16) * f.bytes, f.bytes);
    std::vector<std::vector<uint8_t>> xa(8, std::vector<uint8_t>(cpu::kNativeActBytes)), ha(8, std::vector<uint8_t>(cpu::kNativeHBytes));
    const void* act[8]; const void* hq[8];
    std::normal_distribution<float> n1(0.f, 1.f);
    for (int t = 0; t < 8; ++t) {
        std::vector<float> x(H), h(FF);
        for (auto& v : x) v = n1(rng);
        for (auto& v : h) v = 0.1f * n1(rng);
        cpu::native_quant_act(f, x.data(), xa[t].data()); cpu::native_quant_h(f, h.data(), ha[t].data());
        act[t] = xa[t].data(); hq[t] = ha[t].data();
    }
    std::vector<float> ffb(8 * FF), outb(8 * H);
    float* ff[8]; float* out[8];
    for (int t = 0; t < 8; ++t) { ff[t] = &ffb[t * FF]; out[t] = &outb[t * H]; }
    if (getenv("HOT")) {   // gate/up rows 0..64 of expert 0, cache-resident, kernel only
        for (int nt = 1; nt <= 3; ++nt) {
            for (int i = 0; i < 200; ++i) cpu::native_gu_rows(f, blobs, act, nt, ff, 0, 64);
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 2000; ++i) cpu::native_gu_rows(f, blobs, act, nt, ff, 0, 64);
            double us = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 2000 * 1e6;
            printf("strata hot nt %d: %.2f us per 64 gate+up rows (%.1f us scaled to 640)\n", nt, us, us * 10);
        }
        return 0;
    }
    for (int nt = 1; nt <= 3; ++nt) {
        double tg = 0, td = 0, tq = 0;
        for (int it = 0; it < 4; ++it)
            for (int e = 0; e < E; ++e) {
                const uint8_t* b = blobs + (size_t) e * f.bytes;
                auto t0 = std::chrono::steady_clock::now();
                std::vector<float> x(H, 0.3f); std::vector<uint8_t> qa(cpu::kNativeActBytes);
                for (int t = 0; t < nt; ++t) cpu::native_quant_act(f, x.data(), qa.data());
                auto t1 = std::chrono::steady_clock::now();
                cpu::native_gu_rows(f, b, act, nt, ff, 0, FF);
                auto t2 = std::chrono::steady_clock::now();
                cpu::native_down_rows(f, b, hq, nt, out, 0, H);
                auto t3 = std::chrono::steady_clock::now();
                if (it) { tq += std::chrono::duration<double>(t1 - t0).count(); tg += std::chrono::duration<double>(t2 - t1).count(); td += std::chrono::duration<double>(t3 - t2).count(); }
            }
        const double n = 3.0 * E;
        printf("strata nt %d: quant x %.1f us, gate/up %.1f us, down %.1f us, total %.1f us per expert\n", nt, tq / n * 1e6 * 1, tg / n * 1e6, td / n * 1e6, (tg + td) / n * 1e6);
    }
    return 0;
}
