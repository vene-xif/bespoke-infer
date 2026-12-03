# Decode auxiliary wiring — exact coordinator patch

Date: 2026-11-30. Target: `bespoke-infer/cores/cherry-inkling2-vulkan`.

## Scope and measured basis

Wire the three remaining bit-exact prototypes in one pass:

| Change | Spec constants | Phase-1 grid | Phase-2 / table grid | Measured saving |
|---|---|---|---|---|
| `mix_a_conv.comp` compact active products | `[NS, NQ]` | `(1, D/256, 1)` | — | 0.0673 ms/step |
| `mix_b.comp` wave64 vec4 output | none | — | `(n, D/64, 1)` | 0.1829 ms/step |
| `reltab.comp` head/offset parallel | none | — | `(n, ceil((extent+1)/32), 3)` | 0.0990 ms/step |

`D = 2304`; therefore phase 1 has 9 partial slices and phase 2 has 36 output tiles. The 0.2478 ms mix saving and 0.0990 ms reltab saving are standalone interleaved kernel-replay measurements, not an end-to-end engine claim. Correctness evidence: 10 mix shape/flag cases with zero output/partial bit differences; 24,600 reltab values with zero bit differences. Keep the existing wave32 `mix_a_32`/`mix_b_32` path unchanged.

## 1. GLSL: replace these three files exactly

The complete production unified diffs follow. Apply all three; no other GLSL changes are required.

```diff
--- a/engine/shaders/mix_a_conv.comp
+++ b/engine/shaders/mix_a_conv.comp
@@ -1,152 +1,95 @@
 #version 460
-// Depth mix, phase 1 (see mix_b.comp) with the preceding short convolution folded in (decode P0/P2, plan rank 1).
-// Same 60 products as mix_a.comp: per row and 256-wide slice of D, partial sums of the state Gram matrix
-// G[s][s'] (s <= s', at s * 6 + s') and of the query dots <state s, query qi> (at 36 + s * 4 + qi): part[r][slice][60].
-//
-// The workgroup already owns the channel slice i = sl * 256 + t, the same 256-channel partition conv.comp uses, so it
-// first computes the convolution's output for those channels exactly as conv.comp's mode 2 does (same 4-tap
-// accumulation order, same residual / routed-expert-combine inputs), writes it to `cy` (the residual b.x), commits
-// the 3-tap state in the same slot / channel offset, and then uses that output as the `cy` state in the Gram / query
-// partials. That removes the separate conv dispatch (and its barrier epoch) without moving a single bit.
-//
-// Two shapes, both with grid.x == 1 and static taps (hd == 0):
-//   n == 1: one row per sequence; single fused row, as before.
-//   n in 2..8: one sequence of `row_nseq(tick, 0)` consecutive rows (speculative verify, conv.comp mode 2's
-//   `runs1` dispatch). Each channel lane loops r = r0..r0+nseq-1: conv output + b.x write + mix partials per row,
-//   then one state commit at the end (exact conv.comp mode 2 order). `chist` (L-006) captures the 3 past taps and
-//   the batch inputs [seq][3+nseq][totC] before the commit, exactly as conv.comp mode 2 does.
-// Every other shape keeps conv.comp + mix_a.comp.
+// mix_a_conv.comp with compact active products: 21 Gram + NS*NQ query dots instead of 60.
+// Specialize NS/NQ (constant IDs 0/1). Active partial values keep the exact wave64 reduction tree.
 #include "common.glsl"
 layout(local_size_x = 256) in;
+layout(constant_id = 0) const uint NS = 5u;
+layout(constant_id = 1) const uint NQ = 1u;
 layout(push_constant, scalar) uniform P {
-    // mix_a.comp prefix (same offsets as mix_a.comp: 0..84)
-    uint64_t st[6];   // state base addresses, [rows][ld] each
-    uint64_t q;       // queries [nq][D]
-    uint64_t part;    // [rows][slices][60]
-    uint64_t tick;
-    uint ns, nq, D;
-    // conv mode-2 fold (offset 88 on; host Push aligns the first u64 to 8)
-    uint64_t cx;      // conv input x (post-attn: b.opre; post-FFN: unused, routed combine reads cdn/crw)
-    uint64_t cy;      // conv output y / residual b.x (also the state consumed by the mix)
-    uint64_t cw;      // conv weight, [C][4] f32
-    uint64_t cstate;  // per-slot conv state [seq][3][CONV_C], channel offset ccoff
-    uint64_t cdn;     // routed-expert down outputs, [row * k + e][ld]
-    uint64_t crw;     // routed-expert weights, [row * k + e]
-    uint cC, ccoff, csstride, cld;
-    float cnorm;
-    uint cflags, ck;
-    uint64_t chist;   // 0 = off; else [seq][3 + nseq][totC] tap history (L-006)
+    uint64_t st[6]; uint64_t q, part, tick; uint ns, nq, D;
+    uint32_t pad; uint64_t cx, cy, cw, cstate, cdn, crw;
+    uint cC, ccoff, csstride, cld; float cnorm; uint cflags, ck; uint64_t chist;
 } p;
 shared float red[4][60];
-
-// Verbatim copy of conv.comp's input / state helpers (static taps, hd == 0).
 float xin(uint row, uint c) {
     if ((p.cflags & 2u) != 0u) {
         float s = 0.0;
-        for (uint e = 0u; e < p.ck; ++e)
-            s += GF32(p.crw).v[row * p.ck + e] * ldf(p.cdn, uint64_t((uint64_t(row) * p.ck + e) * p.cld + c));
+        for (uint e = 0u; e < p.ck; ++e) s += GF32(p.crw).v[row * p.ck + e] * ldf(p.cdn, uint64_t((uint64_t(row) * p.ck + e) * p.cld + c));
         return s;
     }
     return ldf(p.cx, uint64_t(row) * p.cld + c);
 }
 float past(uint seq, uint tap, uint c) {
-    // tap 0 = oldest (t-3), 2 = newest (t-1); layout [3][totC]
     uint totc = p.csstride / 3u;
     return ldf(p.cstate, uint64_t(uint64_t(seq) * p.csstride + tap * totc + p.ccoff + c));
 }
-// conv.comp conv_out for one row `r` (relative index i in its sequence), returning the value stored in cy.
 float conv_row(uint r, uint r0, uint seq, int i, uint c) {
-    float xs[4];   // xs[k] = x[t-k]
-    for (int k = 0; k < 4; ++k) {
-        int j = i - k;
-        if (j >= 0) xs[k] = xin(r0 + uint(j), c);
-        else xs[k] = past(seq, uint(3 + j), c);
-    }
+    float xs[4];
+    for (int k = 0; k < 4; ++k) { int j = i - k; xs[k] = j >= 0 ? xin(r0 + uint(j), c) : past(seq, uint(3 + j), c); }
     float o = 0.0;
     for (uint j = 0u; j < 4u; ++j) o += xs[3u - j] * F32(p.cw).v[c * 4u + j];
     uint64_t yi = uint64_t(r) * p.cld + c;
     float res = (xs[0] + o) * p.cnorm;
     if ((p.cflags & 1u) != 0u) res = ldf(p.cy, yi) + res;
-    stf(p.cy, yi, res);
-    return res;
+    stf(p.cy, yi, res); return res;
 }
-// conv.comp mode-2 state commit, one invocation per (sequence, channel) at the sequence's last batch row.
 void commit(uint r0, uint seq, uint nseq, uint c) {
     float h[3];
     for (uint k = 0u; k < 3u; ++k) {
-        // new tap k holds x at relative index nseq - 3 + k
         int j = int(nseq) - 3 + int(k);
-        if (j >= 0) h[k] = xin(r0 + uint(j), c);
-        else h[k] = past(seq, uint(int(k) + int(nseq)), c);
+        h[k] = j >= 0 ? xin(r0 + uint(j), c) : past(seq, uint(int(k) + int(nseq)), c);
     }
     uint totc = p.csstride / 3u;
-    for (uint k = 0u; k < 3u; ++k)
-        stf(p.cstate, uint64_t(uint64_t(seq) * p.csstride + k * totc + p.ccoff + c), h[k]);
+    for (uint k = 0u; k < 3u; ++k) stf(p.cstate, uint64_t(uint64_t(seq) * p.csstride + k * totc + p.ccoff + c), h[k]);
 }
-// conv.comp mode-2 L-006 history: 3 pre-batch taps then the batch inputs [seq][3 + nseq][totC].
 void capture(uint seq, uint r0, uint nseq, uint c) {
-    uint totc = p.csstride / 3u;
-    uint64_t hb = p.chist + uint64_t(seq) * 11u * totc * 4u;
+    uint totc = p.csstride / 3u; uint64_t hb = p.chist + uint64_t(seq) * 11u * totc * 4u;
     for (uint k = 0u; k < 3u; ++k) stf(hb, k * totc + p.ccoff + c, past(seq, k, c));
     for (uint j = 0u; j < nseq; ++j) stf(hb, (3u + j) * totc + p.ccoff + c, xin(r0 + j, c));
 }
-
-// mix_a.comp body for one row. `xout` replaces the b.x state slot (p.st[s] == p.cy) when `fused`.
 void mix_row(uint r, uint i, bool in_, float xout, bool fused) {
     uint t = gl_LocalInvocationID.x;
-    float v[6], qv[4];
-    for (uint s = 0u; s < 6u; ++s)
-        v[s] = in_ && s < p.ns ? (fused && p.st[s] == p.cy ? xout : ldf(p.st[s], uint64_t(uint64_t(r) * p.D + i))) : 0.0;
-    for (uint qi = 0u; qi < 4u; ++qi) qv[qi] = in_ && qi < p.nq ? F32(p.q).v[qi * p.D + i] : 0.0;
-    float a[60];
-    for (uint s = 0u; s < 6u; ++s) {
-        for (uint s2 = 0u; s2 < 6u; ++s2) a[s * 6u + s2] = s2 >= s ? v[s] * v[s2] : 0.0;
-        for (uint qi = 0u; qi < 4u; ++qi) a[36u + s * 4u + qi] = v[s] * qv[qi];
-    }
-    for (uint k = 0u; k < 60u; ++k) a[k] = subgroupAdd(a[k]);
-    if (subgroupElect()) for (uint k = 0u; k < 60u; ++k) red[gl_SubgroupID][k] = a[k];
+    float v[NS], qv[NQ];
+    for (uint s = 0u; s < NS; ++s) v[s] = in_ ? (fused && p.st[s] == p.cy ? xout : ldf(p.st[s], uint64_t(uint64_t(r) * p.D + i))) : 0.0;
+    for (uint qi = 0u; qi < NQ; ++qi) qv[qi] = in_ ? F32(p.q).v[qi * p.D + i] : 0.0;
+    {
+        for (uint s = 0u; s < NS; ++s) for (uint s2 = s; s2 < NS; ++s2) {
+            float x = subgroupAdd(v[s] * v[s2]);
+            if (subgroupElect()) red[gl_SubgroupID][s * 6u + s2] = x;
+        }
+        for (uint s = 0u; s < NS; ++s) for (uint qi = 0u; qi < NQ; ++qi) {
+            float x = subgroupAdd(v[s] * qv[qi]);
+            if (subgroupElect()) red[gl_SubgroupID][36u + s * 4u + qi] = x;
+        }
+    }
     barrier();
     if (t < 60u) {
-        float s = 0.0;
-        for (uint w = 0u; w < gl_NumSubgroups; ++w) s += red[w][t];
-        stf(p.part, uint64_t((uint64_t(r) * gl_NumWorkGroups.y + gl_WorkGroupID.y) * 60u + t), s);
+        uint s = t / 6u, s2 = t % 6u;
+        bool is_active = t < 36u ? (s < NS && s2 >= s && s2 < NS) : ((t - 36u) / 4u < NS && (t - 36u) % 4u < NQ);
+        float sum = 0.0;
+        if (is_active) for (uint w = 0u; w < gl_NumSubgroups; ++w)
+            sum += red[w][t < 36u ? s * 6u + s2 : 36u + ((t - 36u) / 4u) * 4u + (t - 36u) % 4u];
+        stf(p.part, uint64_t((uint64_t(r) * gl_NumWorkGroups.y + gl_WorkGroupID.y) * 60u + t), sum);
     }
 }
-
 void main() {
-    uint sl = gl_WorkGroupID.y;
-    uint t = gl_LocalInvocationID.x;
-    uint i = sl * 256u + t;
-    bool in_ = i < p.D;
-    uint nrows = tick_n(p.tick);
-    // grid.x == 1: one channel tile workgroup handles the whole (single) sequence run.
+    uint sl = gl_WorkGroupID.y, t = gl_LocalInvocationID.x, i = sl * 256u + t;
+    bool in_ = i < p.D; uint nrows = tick_n(p.tick);
     if (gl_WorkGroupID.x != 0u || nrows == 0u) return;
     uint seq = row_seq(p.tick, 0u), r0 = row_r0(p.tick, 0u), nseq = row_nseq(p.tick, 0u);
     if (nrows == 1u) {
-        // n == 1 fast path: one row per sequence.
-        float xout = 0.0;
-        bool fused = false;
+        float xout = 0.0; bool fused = false;
         if (in_ && nseq == 1u) {
             if (p.chist != 0u) capture(seq, r0, nseq, i);
-            xout = conv_row(0u, 0u, seq, 0, i);
-            commit(0u, seq, 1u, i);
-            fused = true;
+            xout = conv_row(0u, 0u, seq, 0, i); commit(0u, seq, 1u, i); fused = true;
         }
         mix_row(0u, i, in_, xout, fused);
     } else {
-        // n in 2..8, one sequence of `nseq` rows (speculative verify). conv.comp mode 2 order: capture, all
-        // outputs, one commit; the per-row mix partials interleave because their inputs are row-local.
         if (in_ && p.chist != 0u && nseq <= 8u) capture(seq, r0, nseq, i);
         for (uint j = 0u; j < nseq; ++j) {
-            float xout = 0.0;
-            bool fused = false;
-            if (in_) {
-                xout = conv_row(r0 + j, r0, seq, int(j), i);
-                fused = true;
-            }
-            mix_row(r0 + j, i, in_, xout, fused);
-            // red[][] is reused by the next row: keep a slow subgroup from overwriting it under a fast reader.
-            barrier();
+            float xout = 0.0; bool fused = false;
+            if (in_) { xout = conv_row(r0 + j, r0, seq, int(j), i); fused = true; }
+            mix_row(r0 + j, i, in_, xout, fused); barrier();
         }
         if (in_) commit(r0, seq, nseq, i);
     }
--- a/engine/shaders/mix_b.comp
+++ b/engine/shaders/mix_b.comp
@@ -1,29 +1,19 @@
 #version 460
-// Depth mix (block attention residuals), phase 2. States = blocks + cur, each RMS-normed (eps 1e-6, no gain); for each
-// of nq queries: softmax over states of <state, query> / sqrt(D), output = sum p * normed state. eps > 0: each output
-// is RMS-normed with eps and gain nw[qi] (the following input norm), its square norm taken from the Gram matrix:
-// |o|^2 = sum p_s p_s' rms_s rms_s' G[s][s']. Up to 6 states and 4 queries (3 with the norm). Grid: rows x slices of
-// 256; every workgroup sums the phase-1 partials itself.
+// mix_b.comp math, one wave64 per 64-channel output tile, vec4 loads/stores.
+// Partial reduction and coefficient order are unchanged; more output tiles raise CU coverage.
 #include "common.glsl"
-layout(local_size_x = 256) in;
+layout(local_size_x = 64) in;
 layout(push_constant, scalar) uniform P {
-    uint64_t st[6];
-    uint64_t q;
-    uint64_t dst;     // outputs: out + qi * ostride floats
-    uint64_t tick;
-    uint64_t part;    // [rows][slices][60] from mix_a
-    uint64_t nw[3];
-    uint ns, nq, D, ostride;   // states, queries and outputs are [rows][D]
-    float eps;
+    uint64_t st[6]; uint64_t q, dst, tick, part; uint64_t nw[3];
+    uint ns, nq, D, ostride; float eps;
 } p;
 shared float tot[60];
-shared float coef[4][6];   // p_qs * rms_s
+shared float coef[4][6];
 shared float osc[4];
 void main() {
-    uint r = gl_WorkGroupID.x, sl = gl_WorkGroupID.y;
+    uint r = gl_WorkGroupID.x, sl = gl_WorkGroupID.y, t = gl_LocalInvocationID.x;
     if (r >= tick_n(p.tick)) return;
-    uint t = gl_LocalInvocationID.x;
-    uint nsl = gl_NumWorkGroups.y;
+    uint nsl = 9u; // phase-1 partial layout stays 9 x 60; output tiling is independent
     if (t < 60u) {
         float s = 0.0;
         for (uint k = 0u; k < nsl; ++k) s += ldf(p.part, uint64_t((uint64_t(r) * nsl + k) * 60u + t));
@@ -31,13 +21,11 @@
     }
     barrier();
     if (t < p.nq) {
-        uint qi = t;
-        float isd = 1.0 / sqrt(float(p.D));
+        uint qi = t; float isd = 1.0 / sqrt(float(p.D));
         float rr[6], sc[6], m = -1e30;
         for (uint s = 0u; s < p.ns; ++s) {
             rr[s] = 1.0 / sqrt(tot[s * 7u] / float(p.D) + 1e-6);
-            sc[s] = tot[36u + s * 4u + qi] * rr[s] * isd;
-            m = max(m, sc[s]);
+            sc[s] = tot[36u + s * 4u + qi] * rr[s] * isd; m = max(m, sc[s]);
         }
         float l = 0.0;
         for (uint s = 0u; s < p.ns; ++s) { sc[s] = exp(sc[s] - m); l += sc[s]; }
@@ -46,22 +34,20 @@
         for (uint s = 0u; s < 6u; ++s) coef[qi][s] = c[s];
         if (p.eps > 0.0) {
             float o2 = 0.0;
-            for (uint s = 0u; s < p.ns; ++s)
-                for (uint s2 = 0u; s2 < p.ns; ++s2) o2 += c[s] * c[s2] * tot[min(s, s2) * 6u + max(s, s2)];
+            for (uint s = 0u; s < p.ns; ++s) for (uint s2 = 0u; s2 < p.ns; ++s2)
+                o2 += c[s] * c[s2] * tot[min(s, s2) * 6u + max(s, s2)];
             osc[qi] = 1.0 / sqrt(max(o2, 0.0) / float(p.D) + p.eps);
         }
     }
     barrier();
-    uint i = sl * 256u + t;
+    uint i = sl * 64u + t * 4u;
     if (i >= p.D) return;
-    float v[6];
-    for (uint s = 0u; s < 6u; ++s) v[s] = s < p.ns ? ldf(p.st[s], uint64_t(uint64_t(r) * p.D + i)) : 0.0;
-    for (uint qi = 0u; qi < 4u; ++qi) {
-        if (qi < p.nq) {
-            float a = 0.0;
-            for (uint s = 0u; s < 6u; ++s) a += coef[qi][s] * v[s];
-            if (p.eps > 0.0) a = (a * osc[qi]) * F32(p.nw[min(qi, 2u)]).v[i];
-            stf(p.dst, uint64_t(qi * p.ostride + uint64_t(r) * p.D + i), a);
-        }
+    vec4 v[6];
+    for (uint s = 0u; s < 6u; ++s) v[s] = s < p.ns ? V4(p.st[s] + uint64_t(uint64_t(r) * p.D + i) * 4u).v[0] : vec4(0.0);
+    for (uint qi = 0u; qi < 4u; ++qi) if (qi < p.nq) {
+        vec4 a = vec4(0.0);
+        for (uint s = 0u; s < 6u; ++s) a += coef[qi][s] * v[s];
+        if (p.eps > 0.0) a = (a * osc[qi]) * V4(p.nw[min(qi, 2u)] + uint64_t(i) * 4u).v[0];
+        V4(p.dst + uint64_t(qi * p.ostride + uint64_t(r) * p.D + i) * 4u).v[0] = a;
     }
 }
--- a/engine/shaders/reltab.comp
+++ b/engine/shaders/reltab.comp
@@ -1,39 +1,32 @@
 #version 460
-// Relative bias table per row and head: tab[d] = <R[h], relb[:, d]> - sink[h] for d < extent, tab[extent] = -sink[h].
-// Workgroup (row, block of 256 offsets d): each thread reads relb[d] (16 floats) once and serves all 24 heads.
+// Same table and summation order as reltab.comp, parallel over (head, offset).
+// 256 threads = 8 heads x 32 offsets; grid.z selects the 8-head group.
 #include "common.glsl"
 layout(local_size_x = 256) in;
-layout(push_constant, scalar) uniform P {
-    uint64_t r, sink, relb, tab, tick;
-    uint extent;
-    uint emu;      // 1: round to f16 like llama.cpp's F16 flash-attention mask
-} p;
-shared vec4 rv[24][4];
-shared float sk[24];
+layout(push_constant, scalar) uniform P { uint64_t r, sink, relb, tab, tick; uint extent; uint emu; } p;
+shared vec4 rv[8][4];
+shared vec4 bv[32][4];
 void main() {
-    uint row = gl_WorkGroupID.x;
+    uint row = gl_WorkGroupID.x, t = gl_LocalInvocationID.x;
     if (row >= tick_n(p.tick)) return;
-    uint t = gl_LocalInvocationID.x;
-    if (t < 96u) rv[t >> 2][t & 3u] = V4(p.r + uint64_t(row) * 384u * 4u).v[t];
-    if (t < 24u) sk[t] = F32(p.sink).v[row * 24u + t];
+    uint h = gl_WorkGroupID.z * 8u + (t >> 5u);
+    uint j = t & 31u;
+    uint d = gl_WorkGroupID.y * 32u + j;
+    if (j < 4u) rv[t >> 5u][j] = V4(p.r + uint64_t(row) * 384u * 4u).v[h * 4u + j];
+    if (d <= p.extent)
+        for (uint i = 0u; i < 4u; ++i) bv[j][i] = d < p.extent ? V4(p.relb + uint64_t(d) * 64u).v[i] : vec4(0.0);
     barrier();
-    uint d = gl_WorkGroupID.y * 256u + t;
     if (d > p.extent) return;
-    vec4 b[4];
-    for (uint i = 0u; i < 4u; ++i) b[i] = d < p.extent ? V4(p.relb + uint64_t(d) * 64u).v[i] : vec4(0.0);
-    for (uint h = 0u; h < 24u; ++h) {
-        float acc = 0.0;
-        if (d < p.extent) {
-            // same summation order as the per-element loop (i = 0..15)
-            for (uint i = 0u; i < 4u; ++i) {
-                acc += rv[h][i].x * b[i].x;
-                acc += rv[h][i].y * b[i].y;
-                acc += rv[h][i].z * b[i].z;
-                acc += rv[h][i].w * b[i].w;
-            }
-        }
-        float v = acc - sk[h];
-        if (p.emu != 0u) v = unpackHalf2x16(packHalf2x16(vec2(v, 0.0))).x;
-        stf(p.tab, (uint64_t(row) * 24u + h) * (p.extent + 1u) + d, v);
-    }
+    float acc = 0.0;
+    if (d < p.extent) {
+        for (uint i = 0u; i < 4u; ++i) {
+            acc += rv[t >> 5u][i].x * bv[j][i].x;
+            acc += rv[t >> 5u][i].y * bv[j][i].y;
+            acc += rv[t >> 5u][i].z * bv[j][i].z;
+            acc += rv[t >> 5u][i].w * bv[j][i].w;
+        }
+    }
+    float v = acc - F32(p.sink).v[row * 24u + h];
+    if (p.emu != 0u) v = unpackHalf2x16(packHalf2x16(vec2(v, 0.0))).x;
+    stf(p.tab, (uint64_t(row) * 24u + h) * (p.extent + 1u) + d, v);
 }
```

## 2. `engine.rs`: exact line-by-line changes

Line numbers below refer to the current working tree and may shift after the router-only promotion; anchors are authoritative.

### 2.1 `K::mix_a_conv` (current lines 2143–2164)

Replace the signature and pipeline lookup only. Keep the 176-byte push construction and `(1, D/256, 1)` dispatch unchanged.

```diff
-    fn mix_a_conv(&self, rec: &mut Rec, push_a: &Push, pc: &PendingConv) -> Result<()> {
+    fn mix_a_conv(&self, rec: &mut Rec, push_a: &Push, pc: &PendingConv, ns: usize, nq: usize) -> Result<()> {
         let (dn, rw, kk) = pc.ci.comb.unwrap_or((pc.x, pc.x, 0));
         let push = push_a
             .clone()
@@
         assert_eq!(push.0.len(), 176, "mix_a_conv push layout");
-        let p = self.g().pipe("mix_a_conv", &[])?;
+        let p = self.g().pipe("mix_a_conv", &[ns as u32, nq as u32])?;
         rec.dispatch(self.g(), &p, &push, (1, D.div_ceil(256) as u32, 1));
         Ok(())
     }
```

### 2.2 `K::mixes` phase-1 call (current lines 2206–2215)

Iterate with the original `Mix` so each fused phase-1 pipeline receives its own `NS`/`NQ` specialization. This matters when the two side-by-side mixes have different state/query counts.

```diff
-        for (a, pc, _) in &pushes {
+        for (m, (a, pc, _)) in ms.iter().zip(&pushes) {
             match pc {
-                Some(pc) => self.mix_a_conv(rec, a, pc)?,
+                Some(pc) => self.mix_a_conv(rec, a, pc, m.states.len(), m.nq)?,
                 None => rec.dispatch(self.g(), &pa, a, grid),
             }
         }
```

### 2.3 `K::mixes` phase-2 grid (current lines 2177–2185 and 2217–2220)

Use separate grids for the two phases. The old `grid` remains the wave64 phase-1 grid `(n, 9, 1)` and the wave32 grid `(72, n, 1)`. The new `grid_b` is `(n, 36, 1)` only on the wave64 path.

```diff
         let slices = D.div_ceil(256) as u32;
         let (pa, pb, grid) = if w32 {
             (self.g().pipe_w32("mix_a_32", &[])?, self.g().pipe_w32("mix_b_32", &[])?, (D as u32 / 32, self.n as u32, 1))
         } else {
             (self.g().pipe("mix_a", &[])?, self.g().pipe("mix_b", &[])?, (self.n as u32, slices, 1))
         };
+        let grid_b = if w32 { grid } else { (self.n as u32, D as u32 / 64, 1) };
@@
         rec.group_begin_t("L847");
         for (_, _, b) in &pushes {
-            rec.dispatch(self.g(), &pb, b, grid);
+            rec.dispatch(self.g(), &pb, b, grid_b);
         }
```

No push-constant offsets change. `mix_b.comp` still reads `[row][9][60]`; its `grid.y = 36` selects output tiles, not partial slices.

### 2.4 Reltab dispatch (current lines 2726–2730)

Replace only the dispatch grid:

```diff
         let p = g.pipe("reltab", &[])?;
         let push = Push::new().p(b.r.addr).p(b.sink.addr).p(lw.get("attn_rel_bias.weight").addr).p(b.tab.addr).p(k.tick).u(hp.extent as u32).u(self.emu as u32);
         if !pf {
-            rec.dispatch(g, &p, &push, (k.n as u32, (hp.extent as u32 + 1).div_ceil(256), 1));
+            rec.dispatch(g, &p, &push, (k.n as u32, (hp.extent as u32 + 1).div_ceil(32), 3));
         }
```

## 3. `gpu.rs`: no source changes required

`Gpu::pipe` already maps specialization IDs `0,1` to the first two `u32` values and forces wave64 on cherry. Therefore `pipe("mix_a_conv", &[ns, nq])` needs no new API, cache key, or layout. `pipe("mix_b", &[])` and `pipe("reltab", &[])` also remain unchanged. Do not route the new 64-thread `mix_b.comp` through `pipe_w32`; the existing wave32 branch must keep using `mix_b_32`.

## 4. Coordinator acceptance gates

```bash
S=bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders
for f in mix_a_conv mix_b reltab router; do
  glslc -O --target-env=vulkan1.3 -I"$S" "$S/$f.comp" -o "/tmp/$f.spv" || exit
  spirv-val --target-env vulkan1.3 --scalar-block-layout "/tmp/$f.spv" || exit
done
flock /tmp/cherry-inkling2-gpu.lock /tmp/decode_aux_opt_test mixdiff
flock /tmp/cherry-inkling2-gpu.lock /tmp/decode_aux_opt_test reldiff
```

After Rust wiring, run the engine selftest/spec-check and a short depth-0 benchmark. Require zero output/partial/table bit differences and zero spec-check mismatches. Preserve `CHERRY_MIX32` behavior and the existing `mix_conv_fuse` gate. The new `mix_b.comp` is intentionally specialized to `D=2304` (`nsl=9`, 64-channel tiles); do not reuse it for another D without changing both constants and the host grid.

