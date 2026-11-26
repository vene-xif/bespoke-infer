// L-010 reference: replicate mtmd_graph_inkling2v::build() with plain ggml (no scheduler, no mtmd),
// so every intermediate stays in its node buffer and can be dumped for engine parity bisection.
//
// weights: exported f32 raw files per tensor, /mnt/off/vw/<name>.f32 + sizes.txt ("<name> d0,d1,.. ty")
// input:   /tmp/mtstages/inp_raw-0.f32 (planar [x + w*y + w*h*c], exactly the vector mtmd feeds)
//
// g++ -O2 -std=c++17 tools/vit_ref.cpp -o /tmp/vit_ref \
//     -I /mnt/off/build/llama-inkling2-pr32694/ggml/include -L /mnt/off/build/llama-inkling2-pr32694/build/ggml/src \
//     -lggml -lggml-base -lggml-cpu -Wl,-rpath,/mnt/off/build/llama-inkling2-pr32694/build/ggml/src
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cmath>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static std::map<std::string, std::vector<int64_t>> g_sizes;
static ggml_context * g_ctx = nullptr;

static ggml_tensor * load_w(const std::string & name_) {
    const char * name = name_.c_str();
    auto it = g_sizes.find(name);
    if (it == g_sizes.end()) { fprintf(stderr, "missing weight %s\n", name); exit(1); }
    auto & d = it->second;
    ggml_tensor * t = nullptr;
    if (d.size() == 1) t = ggml_new_tensor_1d(g_ctx, GGML_TYPE_F32, d[0]);
    else if (d.size() == 2) t = ggml_new_tensor_2d(g_ctx, GGML_TYPE_F32, d[0], d[1]);
    else if (d.size() == 3) t = ggml_new_tensor_3d(g_ctx, GGML_TYPE_F32, d[0], d[1], d[2]);
    else if (d.size() == 4) t = ggml_new_tensor_4d(g_ctx, GGML_TYPE_F32, d[0], d[1], d[2], d[3]);
    else { fprintf(stderr, "bad dims %s\n", name); exit(1); }
    char path[512];
    snprintf(path, sizeof(path), "/mnt/off/vw/%s.f32", name);
    FILE * fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "no file %s\n", path); exit(1); }
    size_t n = ggml_nelements(t);
    if (fread(t->data, 4, n, fp) != n) { fprintf(stderr, "short read %s\n", path); exit(1); }
    fclose(fp);
    return t;
}

int main(int argc, char ** argv) {
    const int W = argc > 1 ? atoi(argv[1]) : 40;
    const int H = argc > 2 ? atoi(argv[2]) : 40;
    const std::string outdir = argc > 3 ? argv[3] : "/tmp/vref";

    // sizes
    {
        std::ifstream f("/mnt/off/vw/sizes.txt");
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream ss(line);
            std::string nm, dims; int ty;
            ss >> nm >> dims >> ty;
            std::vector<int64_t> d; size_t p = 0;
            while (p < dims.size()) { size_t q = dims.find(',', p); d.push_back(std::stoll(dims.substr(p, q - p))); p = q == std::string::npos ? dims.size() : q + 1; }
            g_sizes[nm] = d;
        }
    }

    const int patch = 20, n_embd = 1024, n_head = 16, d_head = 64, n_layer = 23, merge = 2;
    const float eps = 1e-5f;
    const float kq_scale = 1.0f / sqrtf((float)d_head);
    const float base = 10000.0f;
    const int npw = W / patch, nph = H / patch;
    const int n_patches = npw * nph, n_pos = n_patches + 1;

    size_t msize = n_pos > 1100 ? (36ull << 30) : (n_pos > 300 ? (12ull << 30) : (4ull << 30));
    ggml_init_params ip = { msize, nullptr, false };
    g_ctx = ggml_init(ip);

    ggml_time_init();
    ggml_backend_t be = ggml_backend_cpu_init();
    // Compute per stage-graph: node buffers die (talloc reuse) once later nodes compute, so each stage is
    // computed and dumped before the next stage's graph is built. The residual stream lives in X (a ctx
    // tensor with stable memory; graph inputs read it, we memcpy the block output back after each compute).
    auto run_dump = [&](ggml_cgraph * g2) {
        int rc = ggml_backend_graph_compute(be, g2);
        if (rc != 0) { fprintf(stderr, "compute failed: %d\n", rc); exit(1); }
        int n = ggml_graph_n_nodes(g2);
        for (int i = 0; i < n; ++i) {
            ggml_tensor * t = ggml_graph_node(g2, i);
            const char * nm = ggml_get_name(t);
            if (!nm || !nm[0] || t->type != GGML_TYPE_F32) continue;
            if (ggml_nelements(t) * 4ull > 150ull * 1024 * 1024) continue; // skip huge intermediates (tmpfs)
            char path[512];
            snprintf(path, sizeof(path), "%s/%s.f32", outdir.c_str(), nm);
            FILE * fp = fopen(path, "wb");
            if (!fp) continue;
            fwrite(t->data, 4, ggml_nelements(t), fp);
            fclose(fp);
        }
    };
    ggml_cgraph * gf = ggml_new_graph_custom(g_ctx, 20000, false);

    // ---- input ----
    ggml_tensor * inp_raw = ggml_new_tensor_4d(g_ctx, GGML_TYPE_F32, W, H, 3, 1);
    ggml_set_name(inp_raw, "inp_raw");
    {
        char path[512]; snprintf(path, sizeof(path), "%s", argc > 4 ? argv[4] : "/tmp/mtstages/inp_raw-0.f32");
        FILE * fp = fopen(path, "rb");
        if (!fp) { fprintf(stderr, "need %s\n", path); return 1; }
        fread(inp_raw->data, 4, ggml_nelements(inp_raw), fp);
        fclose(fp);
    }

    ggml_tensor * pos_w = ggml_new_tensor_1d(g_ctx, GGML_TYPE_I32, n_pos);
    ggml_tensor * pos_h = ggml_new_tensor_1d(g_ctx, GGML_TYPE_I32, n_pos);
    {
        std::vector<int> pw, ph;
        pw.push_back(0); ph.push_back(0);
        for (int y = 0; y < nph; ++y) for (int x = 0; x < npw; ++x) { pw.push_back(x + 1); ph.push_back(y + 1); }
        memcpy(pos_w->data, pw.data(), pw.size() * 4);
        memcpy(pos_h->data, ph.data(), ph.size() * 4);
    }

    auto addf = [&](ggml_tensor * cur, const std::string & name) {
        ggml_tensor * b = load_w(name);
        if (!(b->ne[0] == 1 || b->ne[0] == cur->ne[0]) || b->ne[1] > 1 || cur->ne[3] != b->ne[3]) {
            fprintf(stderr, "addf %s: cur=[%ld,%ld,%ld,%ld] b=[%ld,%ld,%ld,%ld]\n", name, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3], b->ne[0], b->ne[1], b->ne[2], b->ne[3]);
        }
        return ggml_add(g_ctx, cur, b);
    };
    auto mm   = [&](ggml_tensor * cur, const std::string & w)   { return ggml_mul_mat(g_ctx, load_w(w), cur); };
    auto norm = [&](ggml_tensor * cur, const std::string & w, const std::string & b) {
        cur = ggml_norm(g_ctx, cur, eps);
        cur = ggml_mul(g_ctx, cur, load_w(w));
        if (!b.empty()) cur = ggml_add(g_ctx, cur, load_w(b));
        return cur;
    };

    // ---- stem: conv patch embd ----
    ggml_tensor * conv = ggml_conv_2d(g_ctx, load_w("v.patch_embd.weight"), inp_raw, patch, patch, 0, 0, 1, 1);
    ggml_set_name(conv, "patch_embd");
    conv = ggml_reshape_3d(g_ctx, conv, n_patches, n_embd, 1);
    conv = ggml_cont(g_ctx, ggml_transpose(g_ctx, conv));
    ggml_set_name(conv, "patch_embd_c");

    // ---- posemb bilinear resize (mtmd_graph::resize_position_embeddings) ----
    const int n_per_side = (int)(sqrtf((float)g_sizes["v.position_embd.weight"][1]) + 0.5f);
    ggml_tensor * pos_embd = load_w("v.position_embd.weight"); // ne [1024, 1024]
    if (nph != n_per_side || npw != n_per_side) {
        pos_embd = ggml_reshape_3d(g_ctx, pos_embd, n_embd, n_per_side, n_per_side);
        pos_embd = ggml_permute(g_ctx, pos_embd, 2, 0, 1, 3);
        pos_embd = ggml_interpolate(g_ctx, pos_embd, npw, nph, n_embd, 1, GGML_SCALE_MODE_BILINEAR);
        pos_embd = ggml_permute(g_ctx, pos_embd, 1, 2, 0, 3);
        pos_embd = ggml_cont_2d(g_ctx, pos_embd, n_embd, npw * nph);
    }
    ggml_tensor * cur = ggml_add(g_ctx, conv, pos_embd);
    ggml_set_name(cur, "pos_added");

    // CLS = class_embd + class_position_embd, concat as token 0
    ggml_tensor * cls = ggml_add(g_ctx, load_w("v.class_embd"), load_w("v.class_position_embd.weight"));
    ggml_set_name(cls, "cls");
    cur = ggml_concat(g_ctx, cls, cur, 1);
    ggml_set_name(cur, "embeddings");

    // pre-LN
    ggml_tensor * inpL = norm(cur, "v.pre_ln.weight", "v.pre_ln.bias");
    ggml_set_name(inpL, "pre_ln");
    ggml_build_forward_expand(gf, inpL);
    run_dump(gf);

    // residual stream carrier: persistent ctx tensor, graph input for every block
    ggml_tensor * X = ggml_new_tensor_2d(g_ctx, GGML_TYPE_F32, n_embd, n_pos);
    ggml_set_input(X);
    ggml_set_name(X, "resid_in");
    memcpy(X->data, inpL->data, ggml_nbytes(inpL));

    auto BLK=[&](int il, const char * s){ return std::string("v.blk.")+std::to_string(il)+"."+s; };
    auto NM=[&](const char * s, int il){ return std::string(s)+"-"+std::to_string(il); };

    // ---- blocks: one graph per block ----
    for (int il = 0; il < n_layer; ++il) {
        ggml_cgraph * gb = ggml_new_graph_custom(g_ctx, 20000, false);
        cur = norm(X, BLK(il, "ln1.weight"), BLK(il, "ln1.bias"));
        ggml_set_name(cur, NM("layer_inp_normed", il).c_str());

        ggml_tensor * Qcur = addf(mm(cur, BLK(il, "attn_q.weight")), BLK(il, "attn_q.bias"));
        ggml_tensor * Kcur = addf(mm(cur, BLK(il, "attn_k.weight")), BLK(il, "attn_k.bias"));
        ggml_tensor * Vcur = addf(mm(cur, BLK(il, "attn_v.weight")), BLK(il, "attn_v.bias"));
        ggml_set_name(Qcur, NM("Qcur", il).c_str());
        ggml_set_name(Kcur, NM("Kcur", il).c_str());
        ggml_set_name(Vcur, NM("Vcur", il).c_str());
        Qcur = ggml_reshape_4d(g_ctx, Qcur, d_head, n_head, n_pos, 1);
        Kcur = ggml_reshape_4d(g_ctx, Kcur, d_head, n_head, n_pos, 1);
        Vcur = ggml_reshape_4d(g_ctx, Vcur, d_head, n_head, n_pos, 1);

        // rope 2d (interleave=false): rotate dims [0,32) by pos_w, then [32,64) by pos_h (offset trick)
        auto rope2d = [&](ggml_tensor * x, const char * tag) {
            x = ggml_rope_ext(g_ctx, x, pos_w, nullptr, d_head / 2, 0, 0, base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            x = ggml_rope_ext(g_ctx, x, pos_h, nullptr, d_head / 2, 0, 0, base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            x = ggml_rope_set_offset(x, d_head / 2);
            static std::string xnm; xnm = std::string(tag)+"_pos-"+std::to_string(il); ggml_set_name(x, xnm.c_str());
            return x;
        };
        Qcur = rope2d(Qcur, "Qcur");
        Kcur = rope2d(Kcur, "Kcur");

        ggml_tensor * q = ggml_permute(g_ctx, Qcur, 0, 2, 1, 3);
        ggml_tensor * k = ggml_permute(g_ctx, Kcur, 0, 2, 1, 3);
        ggml_tensor * v = ggml_cont(g_ctx, ggml_permute(g_ctx, Vcur, 1, 2, 0, 3));
        ggml_tensor * kq = ggml_mul_mat(g_ctx, k, q);
        kq = ggml_soft_max_ext(g_ctx, kq, nullptr, kq_scale, 0.0f);
        ggml_tensor * kqv = ggml_mul_mat(g_ctx, v, kq);
        cur = ggml_cont_2d(g_ctx, ggml_permute(g_ctx, kqv, 0, 2, 1, 3), n_embd, n_pos);
        ggml_set_name(cur, NM("kqv_out", il).c_str());
        cur = addf(mm(cur, BLK(il, "attn_out.weight")), BLK(il, "attn_out.bias"));
        ggml_set_name(cur, NM("attn_out", il).c_str());
        cur = ggml_mul(g_ctx, cur, load_w(BLK(il, "ls1.weight")));
        cur = ggml_add(g_ctx, cur, X);
        ggml_set_name(cur, NM("resid_post", il).c_str());
        ggml_tensor * resid = cur;

        cur = norm(resid, BLK(il, "ln2.weight"), BLK(il, "ln2.bias"));
        ggml_set_name(cur, NM("ffn_inp_normed", il).c_str());
        cur = addf(mm(cur, BLK(il, "ffn_up.weight")), BLK(il, "ffn_up.bias"));
        ggml_set_name(cur, NM("ffn_up_out", il).c_str());
        cur = ggml_gelu_erf(g_ctx, cur);
        ggml_set_name(cur, NM("ffn_gelu", il).c_str());
        cur = addf(mm(cur, BLK(il, "ffn_down.weight")), BLK(il, "ffn_down.bias"));
        ggml_set_name(cur, NM("ffn_out", il).c_str());
        cur = ggml_mul(g_ctx, cur, load_w(BLK(il, "ls2.weight")));
        cur = ggml_add(g_ctx, resid, cur);
        ggml_set_name(cur, NM("layer_out", il).c_str());
        ggml_build_forward_expand(gb, cur);
        run_dump(gb);
        memcpy(X->data, cur->data, ggml_nbytes(cur));
    }

    // ---- projector: one graph, residual stream = X ----
    ggml_cgraph * gp = ggml_new_graph_custom(g_ctx, 20000, false);

    // drop CLS, 2x2 merge
    ggml_tensor * pm = ggml_view_2d(g_ctx, X, n_embd, n_patches, X->nb[1], X->nb[1]);
    int mw = npw, mh = nph;
    ggml_tensor * mc = ggml_reshape_3d(g_ctx, pm, n_embd, mw, mh);
    mc = ggml_reshape_3d(g_ctx, mc, n_embd * merge, mw / merge, mh);
    mc = ggml_permute(g_ctx, mc, 0, 2, 1, 3);
    mc = ggml_cont_3d(g_ctx, mc, n_embd * merge * merge, mh / merge, mw / merge);
    mc = ggml_permute(g_ctx, mc, 0, 2, 1, 3);
    mc = ggml_cont_2d(g_ctx, mc, n_embd * merge * merge, (mw / merge) * (mh / merge));
    ggml_set_name(mc, "pixel_shuffle");

    // projector: mm.1 gelu_erf mm.2 (no biases in this mmproj)
    cur = mm(mc, "mm.1.weight");
    cur = ggml_gelu_erf(g_ctx, cur);
    cur = mm(cur, "mm.2.weight");
    ggml_set_name(cur, "projected");

    ggml_build_forward_expand(gp, cur);
    run_dump(gp);
    ggml_backend_free(be);
    printf("done\n");
    return 0;
}
