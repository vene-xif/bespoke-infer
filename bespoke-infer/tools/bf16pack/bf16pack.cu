// bf16pack: lossless BF16 / FP16 packing formats — encode, decode on CPU and GPU, verify bit-exact, measure.
// Study tool for docs/quant-study/06-lossless-float-ladder.md. Not engine code.
//
// Build (VENE):  nvcc -O3 -std=c++17 -arch=sm_86 -Xcompiler "-O3 -march=native" bf16pack.cu -o bf16pack
// Run:           ./bf16pack DATASET [format ...]      (DATASET = path prefix of <DATASET>.u16 + <DATASET>.json)
//
// Every value is split into an exponent field (E bits) and a sign+mantissa field (1+M bits). The sign+mantissa field
// is stored verbatim in every format (it is incompressible); the formats differ only in how the exponent is coded.
// Formats (names as in the doc):
//   raw     the original (reference for speed)
//   fixw    per 32-value group a base exponent byte + per-tensor fixed-width offsets, no exceptions
//   pk4     per 160-value group a base (group min) + 4-bit offsets; groups with spread > 15 stored raw (pk12)
//   pal4    per-tensor palette of the 16 most frequent exponents, 4-bit index; 64-groups with a miss stored raw
//   pf3r    per 160-group base = group max, 3-bit "steps below max" 0..6, 7 = escape + 4-bit nibble (7..21); group raw beyond
//   pf3z    per-tensor window of 7 consecutive exponents, 3-bit code 1..7, 0 = escape + raw exponent byte (ZipServ)
//   huf     per-tensor length-limited (12-bit) canonical Huffman on the exponent, 160-groups, u16 group offsets
//   hufpg   huf in fixed-size pages of 64 groups (offsets inside the page), over-budget pages raw (size + CPU only)
//   rans    32-lane interleaved rANS per 16384-value tile, per-tensor 12-bit tables (size + CPU only)
//   pair    Huffman over adjacent exponent pairs (size only: upper bound of the gain, NeuralZip's idea)
// FP16 data whose low 3 mantissa bits are all zero is converted to BF16 losslessly first ("bf16-exact"), and the
// decoders convert back.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <map>
#include <algorithm>
#include <chrono>
#include <immintrin.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t;
using std::vector; using std::string;

// ------------------------------------------------------------------------------------------------ dataset
struct Tensor { string name; size_t start, n; };
struct DS {
    int E = 8, M = 7;            // field widths of the packed domain (bf16 after the bf16-exact conversion)
    bool xbf = false;            // stored as fp16, packed as bf16 (all low 3 mantissa bits zero)
    bool fp16 = false;
    vector<u16> orig;            // original values (fp16 or bf16 bits)
    vector<u16> v;               // packed-domain values
    vector<Tensor> t;
    vector<u32> pidx; vector<u16> pval;   // bf16-exact fp16: the few values that are not, restored after decoding
};
static string slurp(const string& p) { FILE* f = fopen(p.c_str(), "rb"); if (!f) { perror(p.c_str()); exit(1); }
    string s; char b[65536]; size_t r; while ((r = fread(b, 1, sizeof b, f)) > 0) s.append(b, r); fclose(f); return s; }
static u16 f16_to_bf16(u16 h) { float f = _cvtsh_ss(h); u32 b; memcpy(&b, &f, 4); return (u16) (b >> 16); }
static u16 bf16_to_f16(u16 x) { u32 b = (u32) x << 16; float f; memcpy(&f, &b, 4); return (u16) _cvtss_sh(f, 0); }
static DS load(const string& pre) {
    DS d; string js = slurp(pre + ".json");
    d.fp16 = js.find("\"fp16\"") != string::npos;
    size_t p = 0, start = 0;
    while ((p = js.find("\"name\":", p)) != string::npos) {
        size_t a = js.find('"', p + 7) + 1, b = js.find('"', a); string nm = js.substr(a, b - a);
        size_t q = js.find("\"n\":", b); size_t n = strtoull(js.c_str() + q + 4, nullptr, 10);
        d.t.push_back({nm, start, n}); start += n; p = q;
    }
    d.orig.resize(start);
    FILE* f = fopen((pre + ".u16").c_str(), "rb"); if (fread(d.orig.data(), 2, start, f) != start) { fprintf(stderr, "short read\n"); exit(1); } fclose(f);
    if (d.fp16) {
        size_t nz = 0; for (u16 x : d.orig) nz += (x & 7) != 0;
        if (nz * 1000 < start) {            // (almost) every value bf16-exact: pack as bf16, patch the rest
            d.xbf = true; d.v.resize(start);
            for (size_t i = 0; i < start; i++) { d.v[i] = f16_to_bf16(d.orig[i]);
                if (bf16_to_f16(d.v[i]) != d.orig[i]) { d.pidx.push_back((u32) i); d.pval.push_back(d.orig[i]); } }
        } else { d.E = 5; d.M = 10; d.v = d.orig; }
    } else d.v = d.orig;
    return d;
}

// ------------------------------------------------------------------------------------------------ bit streams
struct Bits {                      // LSB-first bit stream in u32 words
    vector<u32> w; u64 n = 0;
    void put(u32 val, int k) { if (!k) return; u64 i = n >> 5; int o = n & 31; if (w.size() < i + 3) w.resize(i + 3, 0);
        w[i] |= val << o; if (o + k > 32) w[i + 1] |= val >> (32 - o); n += k; }
    void align32() { n = (n + 31) & ~31ull; if (w.size() < (n >> 5) + 3) w.resize((n >> 5) + 3, 0); }
    u64 bytes() const { return (n + 7) / 8; }
};
static inline u32 getbits(const u32* w, u64 pos, int k) {
    u64 x = (u64) w[pos >> 5] | ((u64) w[(pos >> 5) + 1] << 32); return (u32) (x >> (pos & 31)) & ((1u << k) - 1); }
__device__ __forceinline__ u32 dgetbits(const u32* __restrict__ w, u64 pos, int k) {
    u64 x = (u64) __ldg(w + (pos >> 5)) | ((u64) __ldg(w + (pos >> 5) + 1) << 32); return (u32) (x >> (pos & 31)) & ((1u << k) - 1); }

// ------------------------------------------------------------------------------------------------ common pieces
struct Grp { size_t start; int len; int t; };
static vector<Grp> groups(const DS& d, int G, vector<u32>& gfirst) {
    vector<Grp> g; gfirst.clear();
    for (int ti = 0; ti < (int) d.t.size(); ti++) { gfirst.push_back((u32) g.size());
        for (size_t s = 0; s < d.t[ti].n; s += G) g.push_back({d.t[ti].start + s, (int) std::min<size_t>(G, d.t[ti].n - s), ti}); }
    gfirst.push_back((u32) g.size());
    return g;
}
static inline int expo(const DS& d, u16 x) { return (x >> d.M) & ((1 << d.E) - 1); }
static inline u32 smf(const DS& d, u16 x) { return ((u32) (x >> 15) << d.M) | (x & ((1u << d.M) - 1)); }
static inline u16 rebuild(int E_, int M_, u32 e, u32 sm) { (void) E_; return (u16) (((sm >> M_) << 15) | (e << M_) | (sm & ((1u << M_) - 1))); }

// The sign+mantissa stream (shared by all formats): bf16 = one byte per value, fp16 = 11-bit fields.
struct SM { Bits b; int S; };
static SM sm_stream(const DS& d) { SM s; s.S = d.M + 1; for (u16 x : d.v) s.b.put(smf(d, x), s.S); return s; }

// Group exceptions (pk4 / pal4 / pf3r): a flag bit per group, rank directory per 64 groups, raw exponent bytes.
struct Exc { vector<u64> flag; vector<u32> dir; vector<u8> raw; int G; };
static void exc_init(Exc& x, size_t ng, int G) { x.flag.assign((ng + 63) / 64, 0); x.dir.assign((ng + 63) / 64 + 1, 0); x.G = G; }
static void exc_add(Exc& x, const DS& d, size_t gi, const Grp& g) { x.flag[gi >> 6] |= 1ull << (gi & 63);
    size_t b = x.raw.size(); x.raw.resize(b + x.G, 0); for (int j = 0; j < g.len; j++) x.raw[b + j] = (u8) expo(d, d.v[g.start + j]); }
static void exc_finish(Exc& x) { u32 r = 0; for (size_t i = 0; i < x.flag.size(); i++) { x.dir[i] = r; r += __builtin_popcountll(x.flag[i]); } x.dir.back() = r; }
static inline bool exc_has(const u64* fl, size_t gi) { return (fl[gi >> 6] >> (gi & 63)) & 1; }
static inline u32 exc_rank(const u64* fl, const u32* dir, size_t gi) { return dir[gi >> 6] + __builtin_popcountll(fl[gi >> 6] & ((1ull << (gi & 63)) - 1)); }
__device__ __forceinline__ bool dexc_has(const u64* fl, size_t gi) { return (__ldg(fl + (gi >> 6)) >> (gi & 63)) & 1; }
__device__ __forceinline__ u32 dexc_rank(const u64* fl, const u32* dir, size_t gi) { return __ldg(dir + (gi >> 6)) + __popcll(__ldg(fl + (gi >> 6)) & ((1ull << (gi & 63)) - 1)); }
static u64 exc_bits(const Exc& x, size_t ng) { return ng + (u64) x.dir.size() * 32 + (u64) x.raw.size() * 8; }

// Device-side tensor table (value start of each tensor, first group, per-tensor parameters).
#define MAXT 512
struct TT { int nt; u64 vstart[MAXT + 1]; u32 gfirst[MAXT + 1]; u64 cbase[MAXT]; int w[MAXT]; int par[MAXT]; };
__device__ __forceinline__ int dfind_v(const TT* tt, u64 i) { int lo = 0, hi = tt->nt - 1; while (lo < hi) { int m = (lo + hi + 1) >> 1; if (tt->vstart[m] <= i) lo = m; else hi = m - 1; } return lo; }
__device__ __forceinline__ int dfind_g(const TT* tt, u32 g) { int lo = 0, hi = tt->nt - 1; while (lo < hi) { int m = (lo + hi + 1) >> 1; if (tt->gfirst[m] <= g) lo = m; else hi = m - 1; } return lo; }
__device__ __forceinline__ u16 dout(u32 e, u32 sm, int M, bool xbf) {
    u16 x = (u16) (((sm >> M) << 15) | (e << M) | (sm & ((1u << M) - 1)));
    if (xbf) { float f = __uint_as_float((u32) x << 16); return __half_as_ushort(__float2half_rn(f)); }
    return x; }
__device__ __forceinline__ u32 dsm(const u32* smw, u64 i, int S) { return S == 8 ? (u32) __ldg((const u8*) smw + i) : dgetbits(smw, i * (u64) S, S); }

// ------------------------------------------------------------------------------------------------ results
struct Res { string fmt; double bits = 0; std::map<string, double> part; double cpu_gbs = 0, gpu_gbs = 0; bool cpu_ok = false, gpu_ok = false, has_gpu = false, has_cpu = true; string note; };
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class F> static double best_time(F f, int reps) { double b = 1e30; for (int r = 0; r < reps; r++) { double t0 = now(); f(); b = std::min(b, now() - t0); } return b; }
static bool check(const DS& d, vector<u16> out) { for (size_t k = 0; k < d.pidx.size(); k++) out[d.pidx[k]] = d.pval[k]; return out.size() == d.orig.size() && memcmp(out.data(), d.orig.data(), out.size() * 2) == 0; }
static inline u16 hout(const DS& d, u32 e, u32 sm) { u16 x = rebuild(d.E, d.M, e, sm); return d.xbf ? bf16_to_f16(x) : x; }

template <class K> static double gpu_time(K k, int reps = 10) {
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); for (int i = 0; i < 3; i++) k();
    vector<float> ts; for (int r = 0; r < reps; r++) { CK(cudaEventRecord(a)); k(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms, a, b)); ts.push_back(ms); }
    std::sort(ts.begin(), ts.end()); CK(cudaGetLastError()); return ts[ts.size() / 2] * 1e-3; }
template <class T> static T* up(const vector<T>& v) { T* p; CK(cudaMalloc(&p, std::max<size_t>(v.size(), 1) * sizeof(T) + 64)); CK(cudaMemset(p, 0, std::max<size_t>(v.size(), 1) * sizeof(T) + 64)); if (!v.empty()) CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
static bool gpu_check(const DS& d, u16* dout_) { vector<u16> h(d.orig.size()); CK(cudaMemcpy(h.data(), dout_, h.size() * 2, cudaMemcpyDeviceToHost)); return check(d, h); }

// ------------------------------------------------------------------------------------------------ 8-value chunks
// Decoders work on chunks of 8 consecutive values (every tensor length is a multiple of 8): one load of 8
// sign+mantissa fields, one code window, one 16-byte store.
static inline u64 win(const u32* w, u64 pos) { u64 i = pos >> 5; int sh = pos & 31; u64 lo = (u64) w[i] | ((u64) w[i + 1] << 32); return sh ? (lo >> sh) | ((u64) w[i + 2] << (64 - sh)) : lo; }
__device__ __forceinline__ u64 dwin(const u32* __restrict__ w, u64 pos) { u64 i = pos >> 5; int sh = pos & 31; u64 lo = (u64) __ldg(w + i) | ((u64) __ldg(w + i + 1) << 32); return sh ? (lo >> sh) | ((u64) __ldg(w + i + 2) << (64 - sh)) : lo; }
static inline void sm8(const SM& s, u64 i, u32 o[8]) {
    if (s.S == 8) { u64 x; memcpy(&x, (const u8*) s.b.w.data() + i, 8); for (int k = 0; k < 8; k++) o[k] = (x >> (8 * k)) & 255; return; }
    u64 a = win(s.b.w.data(), i * s.S), b = win(s.b.w.data(), i * s.S + 5 * s.S); u32 m = (1u << s.S) - 1;
    for (int k = 0; k < 8; k++) o[k] = k < 5 ? (u32) (a >> (k * s.S)) & m : (u32) (b >> ((k - 5) * s.S)) & m; }
__device__ __forceinline__ void dsm8(const u32* __restrict__ smw, u64 i, int S, u32 o[8]) {
    if (S == 8) { u64 x = __ldg((const unsigned long long*) ((const u8*) smw + i)); for (int k = 0; k < 8; k++) o[k] = (x >> (8 * k)) & 255; return; }
    u64 a = dwin(smw, i * S), b = dwin(smw, i * S + 5 * S); u32 m = (1u << S) - 1;
    for (int k = 0; k < 8; k++) o[k] = k < 5 ? (u32) (a >> (k * S)) & m : (u32) (b >> ((k - 5) * S)) & m; }
__device__ __forceinline__ void dstore8(u16* __restrict__ out, u64 i, const u32 e[8], const u32 s[8], int M, bool xbf) {
    u32 o[4]; for (int k = 0; k < 4; k++) o[k] = (u32) dout(e[2 * k], s[2 * k], M, xbf) | ((u32) dout(e[2 * k + 1], s[2 * k + 1], M, xbf) << 16);
    *(uint4*) (out + i) = make_uint4(o[0], o[1], o[2], o[3]); }
__device__ __forceinline__ void dcopytt(TT* st, const TT* tt) { for (int k = threadIdx.x; k < (int) (sizeof(TT) / 4); k += blockDim.x) ((u32*) st)[k] = ((const u32*) tt)[k]; __syncthreads(); }

// ================================================================================================ raw (reference)
static Res f_raw(const DS& d, u16* dout_) {
    Res r; r.fmt = "raw"; r.bits = 16; r.part["value"] = 16; size_t N = d.orig.size();
    vector<u16> out(N); r.cpu_gbs = N * 2 / best_time([&] { memcpy(out.data(), d.orig.data(), N * 2); }, 3) / 1e9; r.cpu_ok = check(d, out);
    u16* src = up(d.orig); r.has_gpu = true;
    r.gpu_gbs = N * 2 / gpu_time([&] { CK(cudaMemcpyAsync(dout_, src, N * 2, cudaMemcpyDeviceToDevice)); }) / 1e9; r.gpu_ok = gpu_check(d, dout_); CK(cudaFree(src));
    r.note = "copy"; return r;
}

// ================================================================================================ fixw / pk4 / pal4 (fixed-width codes)
// mode 0 fixw: code = e - base[g] (w bits per tensor), no exceptions (G = 32)
// mode 1 pk4 : code = e - base[g] (4 bits), group exception if spread > 15 (G = 160)
// mode 2 pal4: code = palette index (4 bits), group exception if any miss (G = 64); par[t] = palette offset
template <int G, int MODE>
__global__ void k_fixed(const TT* tt, const u32* __restrict__ codes, const u8* __restrict__ base, const u8* __restrict__ pal,
                        const u64* __restrict__ fl, const u32* __restrict__ dir, const u8* __restrict__ raw, const u32* __restrict__ smw,
                        u16* __restrict__ out, u64 nch, int M, int S, bool xbf) {
    __shared__ TT st; dcopytt(&st, tt);
    for (u64 c = blockIdx.x * (u64) blockDim.x + threadIdx.x; c < nch; c += (u64) gridDim.x * blockDim.x) {
        u64 i = c * 8; int t = dfind_v(&st, i); u32 loc = (u32) (i - st.vstart[t]); u32 g = st.gfirst[t] + loc / G, j0 = loc % G; u32 e[8], s[8];
        if (MODE != 0 && dexc_has(fl, g)) { u64 x = __ldg((const unsigned long long*) (raw + (u64) dexc_rank(fl, dir, g) * G + j0)); for (int k = 0; k < 8; k++) e[k] = (x >> (8 * k)) & 255; }
        else { int w = st.w[t]; u64 x = dwin(codes, st.cbase[t] + (u64) loc * w); u32 m = (1u << w) - 1;
            if (MODE == 2) { const u8* pp = pal + st.par[t]; for (int k = 0; k < 8; k++) e[k] = __ldg(pp + ((x >> (k * w)) & m)); }
            else { u32 b = __ldg(base + g); for (int k = 0; k < 8; k++) e[k] = b + (u32) ((x >> (k * w)) & m); } }
        dsm8(smw, i, S, s); dstore8(out, i, e, s, M, xbf);
    }
}
static Res f_fixed(const DS& d, u16* dout_, int mode) {
    const int G = mode == 0 ? 32 : mode == 1 ? 160 : 64; Res r; r.fmt = mode == 0 ? "fixw" : mode == 1 ? "pk4" : "pal4";
    vector<u32> gf; auto gr = groups(d, G, gf); size_t N = d.v.size();
    SM sm = sm_stream(d); Bits codes; vector<u8> base(gr.size(), 0), pal; Exc x; exc_init(x, gr.size(), G);
    TT tt{}; tt.nt = (int) d.t.size(); if (tt.nt > MAXT) { fprintf(stderr, "too many tensors\n"); exit(1); } tt.vstart[tt.nt] = N; tt.gfirst[tt.nt] = gf[tt.nt];
    vector<int> palv(d.t.size() * 16, -1);
    for (int ti = 0; ti < tt.nt; ti++) {
        tt.vstart[ti] = d.t[ti].start; tt.gfirst[ti] = gf[ti];
        int w = 4;
        if (mode == 0) { int ms = 0; for (u32 gi = gf[ti]; gi < gf[ti + 1]; gi++) { int lo = 255, hi = 0; for (int j = 0; j < gr[gi].len; j++) { int e = expo(d, d.v[gr[gi].start + j]); lo = std::min(lo, e); hi = std::max(hi, e); } ms = std::max(ms, hi - lo); }
            w = 0; while ((1 << w) <= ms) w++; }
        if (mode == 2) { vector<size_t> c(256, 0); for (size_t i = 0; i < d.t[ti].n; i++) c[expo(d, d.v[d.t[ti].start + i])]++;
            vector<int> idx(256); for (int k = 0; k < 256; k++) idx[k] = k; std::sort(idx.begin(), idx.end(), [&](int a, int b) { return c[a] > c[b]; });
            tt.par[ti] = (int) pal.size(); for (int k = 0; k < 16; k++) { pal.push_back((u8) idx[k]); palv[ti * 16 + k] = idx[k]; } }
        tt.w[ti] = w; codes.align32(); tt.cbase[ti] = codes.n;
        for (u32 gi = gf[ti]; gi < gf[ti + 1]; gi++) {
            const Grp& g = gr[gi]; int lo = 255, hi = 0; for (int j = 0; j < g.len; j++) { int e = expo(d, d.v[g.start + j]); lo = std::min(lo, e); hi = std::max(hi, e); }
            bool exc = false;
            if (mode == 1) exc = hi - lo > 15;
            if (mode == 2) for (int j = 0; j < g.len && !exc; j++) { int e = expo(d, d.v[g.start + j]); bool f = false; for (int k = 0; k < 16; k++) f |= palv[ti * 16 + k] == e; exc = !f; }
            base[gi] = (u8) lo; if (exc) exc_add(x, d, gi, g);
            for (int j = 0; j < g.len; j++) { int e = expo(d, d.v[g.start + j]); u32 c = 0;
                if (!exc) { if (mode == 2) { for (int k = 0; k < 16; k++) if (palv[ti * 16 + k] == e) c = k; } else c = e - lo; }
                codes.put(c, w); }
        }
    }
    exc_finish(x);
    r.part["sign+mantissa"] = (double) sm.S;
    r.part["exponent codes"] = codes.n / (double) N;
    if (mode != 2) r.part["group base"] = gr.size() * 8.0 / N; else r.part["palettes"] = pal.size() * 8.0 / N;
    if (mode != 0) r.part["exceptions"] = exc_bits(x, gr.size()) / (double) N;
    for (auto& p : r.part) r.bits += p.second;
    char nb[96]; if (mode != 0) snprintf(nb, sizeof nb, "%.3f %% groups raw", 100.0 * x.dir.back() / gr.size()); else { int wmax = 0; for (int ti = 0; ti < tt.nt; ti++) wmax = std::max(wmax, tt.w[ti]); snprintf(nb, sizeof nb, "offset width up to %d", wmax); } r.note = nb;
    // CPU decode
    vector<u16> out(N);
    auto dec = [&] { u32 e[8], sv[8];
        for (int ti = 0; ti < tt.nt; ti++) { int w = tt.w[ti]; u32 m = (1u << w) - 1; const u8* pp = mode == 2 ? pal.data() + tt.par[ti] : nullptr;
            for (u32 gi = gf[ti]; gi < gf[ti + 1]; gi++) { const Grp& g = gr[gi]; bool ex = mode != 0 && exc_has(x.flag.data(), gi);
                const u8* rw = ex ? x.raw.data() + (u64) exc_rank(x.flag.data(), x.dir.data(), gi) * G : nullptr; u32 b = base[gi];
                for (int j0 = 0; j0 < g.len; j0 += 8) { u64 i = g.start + j0;
                    if (ex) for (int k = 0; k < 8; k++) e[k] = rw[j0 + k];
                    else { u64 cx = win(codes.w.data(), tt.cbase[ti] + (i - d.t[ti].start) * w); for (int k = 0; k < 8; k++) { u32 c = (u32) (cx >> (k * w)) & m; e[k] = pp ? pp[c] : b + c; } }
                    sm8(sm, i, sv); for (int k = 0; k < 8; k++) out[i + k] = hout(d, e[k], sv[k]); } } } };
    r.cpu_gbs = N * 2 / best_time(dec, 2) / 1e9; r.cpu_ok = check(d, out);
    // GPU
    TT* dtt; CK(cudaMalloc(&dtt, sizeof tt)); CK(cudaMemcpy(dtt, &tt, sizeof tt, cudaMemcpyHostToDevice));
    u32* dc = up(codes.w); u8* db = up(base); u8* dp = up(pal); u64* dfl = up(x.flag); u32* ddir = up(x.dir); u8* draw = up(x.raw); u32* dsmw = up(sm.b.w);
    r.has_gpu = true;
    u64 nch = N / 8;
    auto launch = [&] { if (mode == 0) k_fixed<32, 0><<<82 * 8, 256>>>(dtt, dc, db, dp, dfl, ddir, draw, dsmw, dout_, nch, d.M, sm.S, d.xbf);
                        else if (mode == 1) k_fixed<160, 1><<<82 * 8, 256>>>(dtt, dc, db, dp, dfl, ddir, draw, dsmw, dout_, nch, d.M, sm.S, d.xbf);
                        else k_fixed<64, 2><<<82 * 8, 256>>>(dtt, dc, db, dp, dfl, ddir, draw, dsmw, dout_, nch, d.M, sm.S, d.xbf); };
    r.gpu_gbs = N * 2 / gpu_time(launch) / 1e9;
    r.gpu_ok = gpu_check(d, dout_);
    for (void* p : {(void*) dtt, (void*) dc, (void*) db, (void*) dp, (void*) dfl, (void*) ddir, (void*) draw, (void*) dsmw}) CK(cudaFree(p));
    return r;
}

// ================================================================================================ pf3r / pf3z (3-bit codes + escapes)
// pf3r: base[g] = group max; c = max - e; code c for c < 7, else 7 + nibble (c - 7, c <= 21); groups with c > 21: raw.
// pf3z: per-tensor window b; code e - b + 1 for e in [b, b + 6], else 0 + raw exponent byte.
// Escapes are stored in group order; esc_dir[sb] = index of the first escape of superblock sb (64 groups).
#define SBG 64
template <int MODE>
__global__ void __launch_bounds__(256) k_pf3(const TT* tt, const u32* __restrict__ codes, const u8* __restrict__ base, const u32* __restrict__ escw,
                      const u32* __restrict__ escdir, const u64* __restrict__ fl, const u32* __restrict__ dir, const u8* __restrict__ raw,
                      const u32* __restrict__ smw, u16* __restrict__ out, u32 ngroups, int M, int S, bool xbf) {
    __shared__ TT st; __shared__ u32 wsum[8]; dcopytt(&st, tt);
    const int G = 160; int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    for (u32 sb = blockIdx.x; sb * SBG < ngroups; sb += gridDim.x) {
        u32 g0 = sb * SBG, g1 = min(ngroups, g0 + SBG);
        int ta = dfind_g(&st, g0); u64 v0 = st.vstart[ta] + (u64) (g0 - st.gfirst[ta]) * G;
        int tb = dfind_g(&st, g1 - 1); u64 vb = st.vstart[tb] + (u64) (g1 - 1 - st.gfirst[tb]) * G; u64 v1 = min(vb + G, st.vstart[tb + 1]);
        u32 nch = (u32) ((v1 - v0) / 8), carry = __ldg(escdir + sb);
        for (u32 r0 = 0; r0 < nch; r0 += 256) {
            u32 lc = r0 + tid; bool act = lc < nch; u64 i = v0 + 8ull * lc; int t = 0; u32 g = 0, j0 = 0, cnt = 0; u64 x = 0; bool ex = false;
            if (act) { t = dfind_v(&st, i); u32 loc = (u32) (i - st.vstart[t]); g = st.gfirst[t] + loc / G; j0 = loc % G; ex = MODE == 0 && dexc_has(fl, g);
                if (!ex) { x = dwin(codes, st.cbase[t] + (u64) loc * 3); for (int k = 0; k < 8; k++) { u32 c = (u32) (x >> (3 * k)) & 7; cnt += MODE == 0 ? c == 7 : c == 0; } } }
            u32 inc = cnt; for (int o = 1; o < 32; o <<= 1) { u32 y = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += y; }
            if (lane == 31) wsum[wid] = inc;
            __syncthreads();
            u32 wpre = 0, tot = 0; for (int k = 0; k < 8; k++) { if (k < wid) wpre += wsum[k]; tot += wsum[k]; }
            u32 ei = carry + wpre + inc - cnt;
            if (act) { u32 e[8], s[8];
                if (ex) { u64 rv = __ldg((const unsigned long long*) (raw + (u64) dexc_rank(fl, dir, g) * G + j0)); for (int k = 0; k < 8; k++) e[k] = (rv >> (8 * k)) & 255; }
                else if (MODE == 0) { u32 b = __ldg(base + g); for (int k = 0; k < 8; k++) { u32 c = (u32) (x >> (3 * k)) & 7; e[k] = c == 7 ? b - 7 - dgetbits(escw, (u64) (ei++) * 4, 4) : b - c; } }
                else { u32 b = (u32) st.par[t]; for (int k = 0; k < 8; k++) { u32 c = (u32) (x >> (3 * k)) & 7; e[k] = c == 0 ? (u32) __ldg((const u8*) escw + ei++) : b + c - 1; } }
                dsm8(smw, i, S, s); dstore8(out, i, e, s, M, xbf); }
            carry += tot; __syncthreads();
        }
    }
}
static Res f_pf3(const DS& d, u16* dout_, int mode) {
    const int G = 160; Res r; r.fmt = mode == 0 ? "pf3r" : "pf3z"; vector<u32> gf; auto gr = groups(d, G, gf); size_t N = d.v.size();
    SM sm = sm_stream(d); Bits codes, escn; vector<u8> escb, base(gr.size(), 0); vector<u32> escdir; Exc x; exc_init(x, gr.size(), G);
    TT tt{}; tt.nt = (int) d.t.size(); u64 nesc = 0, run = 0;
    for (int ti = 0; ti <= tt.nt; ti++) { tt.vstart[ti] = ti < tt.nt ? d.t[ti].start : N; tt.gfirst[ti] = gf[ti]; }
    for (int ti = 0; ti < tt.nt; ti++) {
        int bwin = 0;
        if (mode == 1) { vector<size_t> c(257, 0); for (size_t i = 0; i < d.t[ti].n; i++) c[expo(d, d.v[d.t[ti].start + i])]++;
            size_t best = 0; for (int b = 0; b + 7 <= (1 << d.E); b++) { size_t s = 0; for (int k = 0; k < 7; k++) s += c[b + k]; if (s > best) { best = s; bwin = b; } } }
        tt.par[ti] = bwin; tt.w[ti] = 3; tt.cbase[ti] = run; run = (run + 3 * (u64) d.t[ti].n + 31) & ~31ull;
    }
    for (u32 gi = 0; gi < gr.size(); gi++) {
        if (gi % SBG == 0) escdir.push_back((u32) nesc);
        const Grp& g = gr[gi]; int ti = g.t; int hi = 0, lo = 255; for (int j = 0; j < g.len; j++) { int e = expo(d, d.v[g.start + j]); hi = std::max(hi, e); lo = std::min(lo, e); }
        bool ex = mode == 0 && hi - lo > 21; base[gi] = (u8) hi; if (ex) exc_add(x, d, gi, g);
        u64 cb = tt.cbase[ti] + (g.start - d.t[ti].start) * 3; codes.n = cb;
        for (int j = 0; j < g.len; j++) { int e = expo(d, d.v[g.start + j]); u32 c = 0;
            if (!ex) { if (mode == 0) { int s = hi - e; if (s < 7) c = s; else { c = 7; escn.put(s - 7, 4); nesc++; } }
                       else { int b = tt.par[ti]; if (e >= b && e <= b + 6) c = e - b + 1; else { c = 0; escb.push_back((u8) e); nesc++; } } }
            codes.put(c, 3); }
    }
    escdir.push_back((u32) nesc); exc_finish(x); codes.n = run; codes.w.resize((run >> 5) + 3, 0);
    r.part["sign+mantissa"] = (double) sm.S; r.part["exponent codes"] = 3.0;
    if (mode == 0) { r.part["group base"] = gr.size() * 8.0 / N; r.part["escapes"] = (nesc * 4.0) / N; r.part["exceptions"] = exc_bits(x, gr.size()) / (double) N; }
    else r.part["escapes"] = nesc * 8.0 / N;
    r.part["escape directory"] = escdir.size() * 32.0 / N;
    for (auto& p : r.part) r.bits += p.second;
    char nb[96]; snprintf(nb, sizeof nb, "%.2f %% values escaped%s", 100.0 * nesc / N, mode == 0 ? (", " + std::to_string(x.dir.back()) + " groups raw").c_str() : ""); r.note = nb;
    if (mode == 1) { vector<u32> w((escb.size() + 3) / 4 + 2, 0); memcpy(w.data(), escb.data(), escb.size()); escn.w = w; }
    vector<u16> out(N);
    auto dec = [&] { u64 ei = 0; u32 e[8], sv[8]; const u8* eb = (const u8*) escn.w.data();
        for (u32 gi = 0; gi < gr.size(); gi++) { const Grp& g = gr[gi]; int ti = g.t; bool ex = mode == 0 && exc_has(x.flag.data(), gi);
            const u8* rw = ex ? x.raw.data() + (u64) exc_rank(x.flag.data(), x.dir.data(), gi) * G : nullptr; u32 b = mode == 0 ? base[gi] : (u32) tt.par[ti];
            for (int j0 = 0; j0 < g.len; j0 += 8) { u64 i = g.start + j0;
                if (ex) for (int k = 0; k < 8; k++) e[k] = rw[j0 + k];
                else { u64 cx = win(codes.w.data(), tt.cbase[ti] + (i - d.t[ti].start) * 3);
                    for (int k = 0; k < 8; k++) { u32 c = (u32) (cx >> (3 * k)) & 7;
                        if (mode == 0) e[k] = c == 7 ? b - 7 - getbits(escn.w.data(), (ei++) * 4, 4) : b - c; else e[k] = c == 0 ? eb[ei++] : b + c - 1; } }
                sm8(sm, i, sv); for (int k = 0; k < 8; k++) out[i + k] = hout(d, e[k], sv[k]); } } };
    r.cpu_gbs = N * 2 / best_time(dec, 2) / 1e9; r.cpu_ok = check(d, out);
    TT* dtt; CK(cudaMalloc(&dtt, sizeof tt)); CK(cudaMemcpy(dtt, &tt, sizeof tt, cudaMemcpyHostToDevice));
    u32* dc = up(codes.w); u8* db = up(base); u32* de = up(escn.w); u32* ded = up(escdir); u64* dfl = up(x.flag); u32* ddir = up(x.dir); u8* draw = up(x.raw); u32* dsmw = up(sm.b.w);
    r.has_gpu = true; u32 ng = (u32) gr.size(); u32 nsb = (ng + SBG - 1) / SBG;
    auto launch = [&] { if (mode == 0) k_pf3<0><<<std::min<u32>(nsb, 82 * 6), 256>>>(dtt, dc, db, de, ded, dfl, ddir, draw, dsmw, dout_, ng, d.M, sm.S, d.xbf);
                        else k_pf3<1><<<std::min<u32>(nsb, 82 * 6), 256>>>(dtt, dc, db, de, ded, dfl, ddir, draw, dsmw, dout_, ng, d.M, sm.S, d.xbf); };
    r.gpu_gbs = N * 2 / gpu_time(launch) / 1e9;
    r.gpu_ok = gpu_check(d, dout_);
    for (void* p : {(void*) dtt, (void*) dc, (void*) db, (void*) de, (void*) ded, (void*) dfl, (void*) ddir, (void*) draw, (void*) dsmw}) CK(cudaFree(p));
    return r;
}

// ================================================================================================ Huffman
static vector<int> huff_ll(const vector<u64>& freq, int L) {        // length-limited code lengths (package-merge)
    int n = (int) freq.size(); vector<int> len(n, 0); vector<int> sym; for (int i = 0; i < n; i++) if (freq[i]) sym.push_back(i);
    if (sym.empty()) return len; if (sym.size() == 1) { len[sym[0]] = 1; return len; }
    struct It { u64 w; int a, b, s; }; vector<It> pool; vector<int> leaves;
    std::sort(sym.begin(), sym.end(), [&](int a, int b) { return freq[a] < freq[b]; });
    for (int s : sym) { pool.push_back({freq[s], -1, -1, s}); leaves.push_back((int) pool.size() - 1); }
    vector<int> cur = leaves;
    for (int lev = 1; lev < L; lev++) {
        vector<int> pk; for (size_t k = 0; k + 1 < cur.size(); k += 2) { pool.push_back({pool[cur[k]].w + pool[cur[k + 1]].w, cur[k], cur[k + 1], -1}); pk.push_back((int) pool.size() - 1); }
        vector<int> m; size_t a = 0, b = 0; while (a < leaves.size() || b < pk.size()) { if (b >= pk.size() || (a < leaves.size() && pool[leaves[a]].w <= pool[pk[b]].w)) m.push_back(leaves[a++]); else m.push_back(pk[b++]); }
        cur = m;
    }
    vector<int> st; for (size_t k = 0; k < 2 * sym.size() - 2; k++) st.push_back(cur[k]);
    while (!st.empty()) { int x = st.back(); st.pop_back(); if (pool[x].s >= 0) len[pool[x].s]++; else { st.push_back(pool[x].a); st.push_back(pool[x].b); } }
    return len;
}
struct Code { vector<u32> code; vector<int> len; vector<u16> lut; };   // lut[12-bit peek] = sym << 4 | len (LSB-first stream)
static Code huff_code(const vector<u64>& freq, int L) {
    Code c; c.len = huff_ll(freq, L); int n = (int) freq.size(); c.code.assign(n, 0); c.lut.assign(1 << L, 0);
    vector<int> ord; for (int i = 0; i < n; i++) if (c.len[i]) ord.push_back(i);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return c.len[a] != c.len[b] ? c.len[a] < c.len[b] : a < b; });
    u32 code = 0; int pl = ord.empty() ? 0 : c.len[ord[0]];
    for (int s : ord) { code <<= (c.len[s] - pl); pl = c.len[s]; u32 rv = 0; for (int k = 0; k < pl; k++) rv |= ((code >> k) & 1) << (pl - 1 - k);
        c.code[s] = rv; for (u32 x = rv; x < (1u << L); x += 1u << pl) c.lut[x] = (u16) (s << 4 | pl); code++; }
    return c;
}
#define HL 12
#define HSB 32          // groups per superblock (u32 bit base); u16 offset per group within it
#define EXP 164         // shared row pitch of decoded exponents (41 words: no bank conflicts)
// One thread decodes one 160-value group serially (table lookup per symbol, the block's main tensor's table in shared
// memory); the block then writes its 128 groups' values in coalesced 8-value chunks.
__global__ void __launch_bounds__(128) k_huf(const TT* tt, const u32* __restrict__ stream, const u32* __restrict__ sbbase, const u16* __restrict__ goff,
                      const u16* __restrict__ luts, const u32* __restrict__ smw, u16* __restrict__ out, u32 ngroups, int M, int S, bool xbf) {
    __shared__ u16 lut_s[1 << HL]; __shared__ u8 ex[128 * EXP]; __shared__ u64 gsv[128]; __shared__ int glen[128];
    const int G = 160; int tid = threadIdx.x; u32 g0 = blockIdx.x * 128, g = g0 + tid;
    int t0 = dfind_g(tt, g0);
    for (int k = tid; k < (1 << HL); k += 128) lut_s[k] = __ldg(luts + (u64) t0 * (1 << HL) + k);
    int t = -1, len = 0; u64 gs = 0;
    if (g < ngroups) { t = dfind_g(tt, g); gs = tt->vstart[t] + (u64) (g - tt->gfirst[t]) * G; len = (int) min((u64) G, tt->vstart[t + 1] - gs); }
    gsv[tid] = gs; glen[tid] = len; __syncthreads();
    if (len) {
        const u16* lut = t == t0 ? lut_s : luts + (u64) t * (1 << HL); u64 pos = (u64) __ldg(sbbase + g / HSB) + __ldg(goff + g);
        u64 wi = pos >> 5; int sh = pos & 31; u64 buf = ((u64) __ldg(stream + wi) | ((u64) __ldg(stream + wi + 1) << 32)) >> sh; int have = 64 - sh; wi += 2;
        u8* row = ex + tid * EXP;
        for (int j = 0; j < len; j++) {
            if (have < HL) { buf |= (u64) __ldg(stream + wi) << have; have += 32; wi++; }
            u16 en = lut[buf & ((1 << HL) - 1)]; int l = en & 15; row[j] = (u8) (en >> 4); buf >>= l; have -= l;
        }
    }
    __syncthreads();
    int ngb = (int) min(128u, ngroups - g0); u64 vb = gsv[0]; u32 nch = (u32) ((gsv[ngb - 1] + glen[ngb - 1] - vb) / 8);
    for (u32 ch = tid; ch < nch; ch += 128) {
        u64 v = vb + 8ull * ch; int lo = 0, hi = ngb - 1; while (lo < hi) { int m = (lo + hi + 1) >> 1; if (gsv[m] <= v) lo = m; else hi = m - 1; }
        u32 j = (u32) (v - gsv[lo]); u32 e[8], s[8]; for (int k = 0; k < 8; k++) e[k] = ex[lo * EXP + j + k];
        dsm8(smw, v, S, s); dstore8(out, v, e, s, M, xbf);
    }
}
struct Huf { vector<Code> codes; Bits st; vector<u32> sbbase; vector<u16> goff; vector<u64> gbits; vector<Grp> gr; vector<u32> gf; };
static Huf huf_build(const DS& d) {
    Huf h; h.gr = groups(d, 160, h.gf); int A = 1 << d.E;
    for (size_t ti = 0; ti < d.t.size(); ti++) { vector<u64> f(A, 0); for (size_t i = 0; i < d.t[ti].n; i++) f[expo(d, d.v[d.t[ti].start + i])]++; h.codes.push_back(huff_code(f, HL)); }
    for (u32 gi = 0; gi < h.gr.size(); gi++) {
        if (gi % HSB == 0) { h.sbbase.push_back((u32) h.st.n); if (h.st.n >> 32) { fprintf(stderr, "stream > 4 Gbit\n"); exit(1); } }
        h.goff.push_back((u16) (h.st.n - h.sbbase.back())); u64 b0 = h.st.n; const Grp& g = h.gr[gi]; const Code& c = h.codes[g.t];
        for (int j = 0; j < g.len; j++) { int e = expo(d, d.v[g.start + j]); h.st.put(c.code[e], c.len[e]); }
        h.gbits.push_back(h.st.n - b0);
    }
    h.st.w.resize((h.st.n >> 5) + 4, 0);
    return h;
}
static Res f_huf(const DS& d, u16* dout_) {
    Res r; r.fmt = "huf"; size_t N = d.v.size(); Huf h = huf_build(d); SM sm = sm_stream(d);
    r.part["sign+mantissa"] = sm.S; r.part["exponent codes"] = h.st.n / (double) N; r.part["group offsets"] = (h.goff.size() * 16.0 + h.sbbase.size() * 32.0) / N;
    r.part["code tables"] = d.t.size() * (double) (1 << d.E) * 4 / N; for (auto& p : r.part) r.bits += p.second;
    int maxl = 0; for (auto& c : h.codes) for (int l : c.len) maxl = std::max(maxl, l); r.note = "max code length " + std::to_string(maxl);
    vector<u16> out(N);
    auto dec = [&] { const u8* s8 = (const u8*) sm.b.w.data();
        for (u32 gi = 0; gi < h.gr.size(); gi++) { const Grp& g = h.gr[gi]; const u16* lut = h.codes[g.t].lut.data();
            u64 pos = (u64) h.sbbase[gi / HSB] + h.goff[gi]; u64 wi = pos >> 5; int sh = pos & 31;
            u64 buf = ((u64) h.st.w[wi] | ((u64) h.st.w[wi + 1] << 32)) >> sh; int have = 64 - sh; wi += 2;
            for (int j = 0; j < g.len; j++) { if (have < HL) { buf |= (u64) h.st.w[wi++] << have; have += 32; }
                u16 en = lut[buf & ((1 << HL) - 1)]; int l = en & 15; buf >>= l; have -= l; u64 i = g.start + j; u32 e = en >> 4;
                out[i] = (sm.S == 8 && !d.xbf) ? (u16) (((u32) (s8[i] >> 7) << 15) | (e << 7) | (s8[i] & 127)) : hout(d, e, sm.S == 8 ? s8[i] : getbits(sm.b.w.data(), i * sm.S, sm.S)); } } };
    r.cpu_gbs = N * 2 / best_time(dec, 2) / 1e9; r.cpu_ok = check(d, out);
    TT tt{}; tt.nt = (int) d.t.size(); for (int ti = 0; ti <= tt.nt; ti++) { tt.vstart[ti] = ti < tt.nt ? d.t[ti].start : N; tt.gfirst[ti] = h.gf[ti]; }
    vector<u16> luts; for (auto& c : h.codes) luts.insert(luts.end(), c.lut.begin(), c.lut.end());
    TT* dtt; CK(cudaMalloc(&dtt, sizeof tt)); CK(cudaMemcpy(dtt, &tt, sizeof tt, cudaMemcpyHostToDevice));
    u32* dst = up(h.st.w); u32* dsb = up(h.sbbase); u16* dgo = up(h.goff); u16* dl = up(luts); u32* dsmw = up(sm.b.w); u32 ng = (u32) h.gr.size();
    r.has_gpu = true;
    r.gpu_gbs = N * 2 / gpu_time([&] { k_huf<<<(ng + 127) / 128, 128>>>(dtt, dst, dsb, dgo, dl, dsmw, dout_, ng, d.M, sm.S, d.xbf); }) / 1e9;
    r.gpu_ok = gpu_check(d, dout_);
    for (void* p : {(void*) dtt, (void*) dst, (void*) dsb, (void*) dgo, (void*) dl, (void*) dsmw}) CK(cudaFree(p));
    return r;
}

// hufpg: huf in fixed-size pages of P groups. A page holds P u16 offsets then the groups' code bits; its size is a fixed
// budget (chosen to minimize the total); a page over budget is "spilled": flag bit set, its exponents raw in a side store.
// Page address = page index × budget: no index in memory. Random access: one page read.
static Res f_hufpg(const DS& d) {
    Res r; r.fmt = "hufpg"; r.has_gpu = false; size_t N = d.v.size(); Huf h = huf_build(d); SM sm = sm_stream(d); const int P = 64;
    size_t ng = h.gr.size(), np = (ng + P - 1) / P; vector<u64> pbits(np, 0);
    for (size_t gi = 0; gi < ng; gi++) pbits[gi / P] += h.gbits[gi];
    for (size_t p = 0; p < np; p++) pbits[p] += 16 * P;
    vector<u64> srt = pbits; std::sort(srt.begin(), srt.end()); u64 bestB = 0; double best = 1e30;
    for (double q : {0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9995, 0.9999, 1.0}) { u64 B = (srt[std::min(np - 1, (size_t) (q * np))] + 31) & ~31ull; if (B > 65535) B = 65504; double tot = 0;
        for (size_t p = 0; p < np; p++) { tot += B; if (pbits[p] > B) { size_t g0 = p * P, g1 = std::min(ng, g0 + P); for (size_t g = g0; g < g1; g++) tot += h.gr[g].len * 8.0; } }
        if (tot < best) { best = tot; bestB = B; } }
    // build pages for real
    vector<u32> pages(np * (bestB / 32) + 4, 0); vector<u64> spill((np + 63) / 64, 0); vector<u8> side; size_t nsp = 0;
    for (size_t p = 0; p < np; p++) { size_t g0 = p * P, g1 = std::min(ng, g0 + P);
        if (pbits[p] > bestB) { spill[p >> 6] |= 1ull << (p & 63); nsp++; for (size_t g = g0; g < g1; g++) for (int j = 0; j < h.gr[g].len; j++) side.push_back((u8) expo(d, d.v[h.gr[g].start + j])); continue; }
        Bits pb; u64 off = 16 * P; for (size_t g = g0; g < g0 + P; g++) { pb.put((u32) (g < g1 ? off : 0), 16); if (g < g1) off += h.gbits[g]; }
        for (size_t g = g0; g < g1; g++) { const Grp& gg = h.gr[g]; const Code& c = h.codes[gg.t]; for (int j = 0; j < gg.len; j++) { int e = expo(d, d.v[gg.start + j]); pb.put(c.code[e], c.len[e]); } }
        memcpy(pages.data() + p * (bestB / 32), pb.w.data(), std::min<size_t>(pb.w.size(), bestB / 32) * 4); }
    r.part["sign+mantissa"] = sm.S; r.part["pages (codes + in-page offsets + slack)"] = (np * (double) bestB) / N; r.part["spilled pages raw"] = side.size() * 8.0 / N + np / (double) N;
    r.part["code tables"] = d.t.size() * (double) (1 << d.E) * 4 / N; for (auto& p : r.part) r.bits += p.second;
    char nb[96]; snprintf(nb, sizeof nb, "%d-group pages of %llu B, %.3f %% spilled", P, (unsigned long long) bestB / 8, 100.0 * nsp / np); r.note = nb;
    vector<u16> out(N);
    auto dec = [&] { const u8* s8 = (const u8*) sm.b.w.data(); size_t sp = 0;
        for (size_t p = 0; p < np; p++) { size_t g0 = p * P, g1 = std::min(ng, g0 + P);
            if ((spill[p >> 6] >> (p & 63)) & 1) { for (size_t g = g0; g < g1; g++) for (int j = 0; j < h.gr[g].len; j++) { u64 i = h.gr[g].start + j; out[i] = hout(d, side[sp++], sm.S == 8 ? s8[i] : getbits(sm.b.w.data(), i * sm.S, sm.S)); } continue; }
            const u32* pw = pages.data() + p * (bestB / 32);
            for (size_t g = g0; g < g1; g++) { const Grp& gg = h.gr[g]; const u16* lut = h.codes[gg.t].lut.data(); u64 pos = getbits(pw, (g - g0) * 16, 16);
                for (int j = 0; j < gg.len; j++) { u16 en = lut[getbits(pw, pos, HL)]; pos += en & 15; u64 i = gg.start + j; out[i] = hout(d, en >> 4, sm.S == 8 ? s8[i] : getbits(sm.b.w.data(), i * sm.S, sm.S)); } } } };
    r.cpu_gbs = N * 2 / best_time(dec, 2) / 1e9; r.cpu_ok = check(d, out);
    return r;
}

// ================================================================================================ rANS (CPU)
// Static per-tensor 12-bit frequencies; 32 interleaved 32-bit states per 16384-value tile (lane = i % 32), 16-bit
// renormalization, a u32 offset per tile, the 32 final states stored per tile.
static Res f_rans(const DS& d) {
    Res r; r.fmt = "rans"; r.has_gpu = false; size_t N = d.v.size(); const int T = 16384, LN = 32, PB = 12; const u32 RL = 1u << 16; int A = 1 << d.E;
    SM sm = sm_stream(d); vector<vector<u32>> fq(d.t.size()), cf(d.t.size()); vector<vector<u8>> slot(d.t.size());
    for (size_t ti = 0; ti < d.t.size(); ti++) { vector<u64> c(A, 0); for (size_t i = 0; i < d.t[ti].n; i++) c[expo(d, d.v[d.t[ti].start + i])]++;
        vector<u32> f(A, 0); u64 tot = d.t[ti].n; int used = 0; for (int s = 0; s < A; s++) if (c[s]) { f[s] = std::max<u32>(1, (u32) ((double) c[s] / tot * (1 << PB))); used += f[s]; }
        while (used != (1 << PB)) { int bs = (int) (std::max_element(f.begin(), f.end()) - f.begin()); if (used > (1 << PB)) { int dlt = std::min<int>(used - (1 << PB), f[bs] - 1); f[bs] -= dlt; used -= dlt; } else { f[bs] += (1 << PB) - used; used = 1 << PB; } }
        vector<u32> cm(A + 1, 0); for (int s = 0; s < A; s++) cm[s + 1] = cm[s] + f[s]; vector<u8> sl(1 << PB); for (int s = 0; s < A; s++) for (u32 k = cm[s]; k < cm[s + 1]; k++) sl[k] = (u8) s;
        fq[ti] = f; cf[ti] = cm; slot[ti] = sl; }
    struct Tile { size_t s, n; int t; }; vector<Tile> tiles; for (size_t ti = 0; ti < d.t.size(); ti++) for (size_t s = 0; s < d.t[ti].n; s += T) tiles.push_back({d.t[ti].start + s, std::min<size_t>(T, d.t[ti].n - s), (int) ti});
    vector<vector<u16>> outw(tiles.size()); vector<vector<u32>> fin(tiles.size()); u64 wbits = 0;
    for (size_t k = 0; k < tiles.size(); k++) { const Tile& tl = tiles[k]; u32 st[LN]; for (int l = 0; l < LN; l++) st[l] = RL; vector<u16> o;
        for (size_t jj = tl.n; jj-- > 0;) { int l = jj % LN; int s = expo(d, d.v[tl.s + jj]); u32 f = fq[tl.t][s]; u64 xmax = ((u64) (RL >> PB) << 16) * f;
            while (st[l] >= xmax) { o.push_back((u16) st[l]); st[l] >>= 16; } st[l] = ((st[l] / f) << PB) + (st[l] % f) + cf[tl.t][s]; }
        std::reverse(o.begin(), o.end()); outw[k] = o; fin[k].assign(st, st + LN); wbits += o.size() * 16; }
    r.part["sign+mantissa"] = sm.S; r.part["exponent stream"] = wbits / (double) N; r.part["tile states + offsets"] = tiles.size() * (LN * 32.0 + 32) / N;
    r.part["frequency tables"] = d.t.size() * (double) A * 12 / N; for (auto& p : r.part) r.bits += p.second;
    vector<u16> out(N);
    auto dec = [&] { const u8* s8 = (const u8*) sm.b.w.data();
        for (size_t k = 0; k < tiles.size(); k++) { const Tile& tl = tiles[k]; u32 st[LN]; for (int l = 0; l < LN; l++) st[l] = fin[k][l]; size_t p = 0; const auto& sl = slot[tl.t]; const auto& f = fq[tl.t]; const auto& cm = cf[tl.t];
            for (size_t j = 0; j < tl.n; j++) { int l = j % LN; u32 x = st[l]; u32 m = x & ((1 << PB) - 1); int s = sl[m]; x = f[s] * (x >> PB) + m - cm[s];
                while (x < RL) x = (x << 16) | outw[k][p++]; st[l] = x; u64 i = tl.s + j; out[i] = hout(d, s, sm.S == 8 ? s8[i] : getbits(sm.b.w.data(), i * sm.S, sm.S)); } } };
    r.cpu_gbs = N * 2 / best_time(dec, 2) / 1e9; r.cpu_ok = check(d, out);
    return r;
}

// ================================================================================================ pairs (size only)
static Res f_pair(const DS& d) {
    Res r; r.fmt = "pair"; r.has_gpu = false; r.has_cpu = false; size_t N = d.v.size(); int A = 1 << d.E; double bits = 0;
    for (size_t ti = 0; ti < d.t.size(); ti++) { std::map<u32, u64> c; size_t n = d.t[ti].n, s = d.t[ti].start;
        for (size_t i = 0; i + 1 < n; i += 2) c[(u32) expo(d, d.v[s + i]) * A + expo(d, d.v[s + i + 1])]++;
        vector<u64> f; for (auto& kv : c) f.push_back(kv.second); vector<int> L = huff_ll(f, 30); for (size_t k = 0; k < f.size(); k++) bits += (double) f[k] * L[k];
        if (n & 1) bits += 8; bits += c.size() * (16.0 + 5); }
    r.part["sign+mantissa"] = d.M + 1; r.part["exponent pairs (unlimited Huffman, ideal)"] = bits / N; for (auto& p : r.part) r.bits += p.second;
    r.note = "size only: an upper bound on the gain"; return r;
}

// ================================================================================================ entropy floor
static void floor_report(const DS& d) {
    int A = 1 << d.E; double He = 0, Hm = 0; size_t N = d.v.size();
    for (auto& t : d.t) { vector<u64> c(A, 0); for (size_t i = 0; i < t.n; i++) c[expo(d, d.v[t.start + i])]++; for (u64 x : c) if (x) He -= x * log2((double) x / t.n); }
    vector<u64> j((size_t) A << d.M, 0); vector<u64> ce(A, 0); for (u16 x : d.v) { j[((size_t) expo(d, x) << d.M) | (x & ((1u << d.M) - 1))]++; ce[expo(d, x)]++; }
    for (size_t k = 0; k < j.size(); k++) if (j[k]) Hm -= j[k] * log2((double) j[k] / ce[k >> d.M]);
    printf("entropy floor: sign 1 + mantissa|exponent %.3f + exponent (per-tensor) %.3f = %.3f bits = %.1f %%\n", Hm / N, He / N, 1 + Hm / N + He / N, (1 + Hm / N + He / N) / 16 * 100);
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: bf16pack DATASET [formats]\n"); return 1; }
    DS d = load(argv[1]); size_t N = d.orig.size();
    printf("dataset %s: %zu tensors, %.1fM values, %s%s\n", argv[1], d.t.size(), N / 1e6, d.fp16 ? "fp16" : "bf16", d.xbf ? " (bf16-exact: packed as bf16)" : "");
    if (d.xbf) printf("bf16-exact: %zu values (%.4f %%) are not, stored as patches (index + value)\n", d.pidx.size(), 100.0 * d.pidx.size() / N);
    floor_report(d);
    vector<string> fm; for (int i = 2; i < argc; i++) fm.push_back(argv[i]);
    if (fm.empty()) fm = {"raw", "fixw", "pk4", "pal4", "pf3r", "pf3z", "huf", "hufpg", "rans", "pair"};
    u16* dout_; CK(cudaMalloc(&dout_, N * 2 + 64));
    printf("%-6s %7s %7s  %9s %9s  %-5s %s\n", "format", "bits", "size", "CPU GB/s", "GPU GB/s", "exact", "breakdown (bits / value) · notes");
    for (auto& f : fm) {
        Res r;
        if (f == "raw") r = f_raw(d, dout_); else if (f == "fixw") r = f_fixed(d, dout_, 0); else if (f == "pk4") r = f_fixed(d, dout_, 1);
        else if (f == "pal4") r = f_fixed(d, dout_, 2); else if (f == "pf3r") r = f_pf3(d, dout_, 0); else if (f == "pf3z") r = f_pf3(d, dout_, 1);
        else if (f == "huf") r = f_huf(d, dout_); else if (f == "hufpg") r = f_hufpg(d); else if (f == "rans") r = f_rans(d); else if (f == "pair") r = f_pair(d);
        else { fprintf(stderr, "unknown format %s\n", f.c_str()); continue; }
        if (!d.pidx.empty() && r.fmt != "raw") { r.part["fp16 patches"] = d.pidx.size() * 48.0 / N; r.bits += r.part["fp16 patches"]; }
        string bd; char b[96]; for (auto& p : r.part) { snprintf(b, sizeof b, "%s%s %.3f", bd.empty() ? "" : ", ", p.first.c_str(), p.second); bd += b; }
        string ex = !r.has_cpu ? "-" : (r.cpu_ok ? "cpu" : "CPU!") + string(r.has_gpu ? (r.gpu_ok ? "+gpu" : "+GPU!") : "");
        char cg[16], gg[16]; snprintf(cg, sizeof cg, r.has_cpu ? "%.2f" : "-", r.cpu_gbs); snprintf(gg, sizeof gg, r.has_gpu ? "%.0f" : "-", r.gpu_gbs);
        printf("%-6s %7.3f %6.1f%%  %9s %9s  %-7s %s · %s\n", r.fmt.c_str(), r.bits, r.bits / 16 * 100, cg, gg, ex.c_str(), bd.c_str(), r.note.c_str());
        fflush(stdout);
    }
    return 0;
}
