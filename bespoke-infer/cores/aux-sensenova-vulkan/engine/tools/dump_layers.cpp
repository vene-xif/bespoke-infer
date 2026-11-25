// Dump every named intermediate activation of one prompt forward as raw f32.
// The fork's graph builder names tensors via cparams.cb / llm_graph_context::cb();
// a ggml_backend_sched_eval_callback then copies the matching nodes to the host.
// Build on AUX1 like ref_logits.cpp:
//   g++ -O2 -std=c++17 dump_layers.cpp -I <fork>/include -I <fork>/ggml/include \
//       -L <fork>/build-vk/bin -lllama -lggml -lggml-base \
//       -Wl,-rpath,<fork>/build-vk/bin -o dump_layers
#include "llama.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

struct dump_state {
    std::string outdir;
    std::regex filter;
    FILE * index = nullptr;
    std::map<std::string, int> seen;
    std::vector<uint8_t> raw;
    size_t dumped = 0;
};

float to_f32(const uint8_t * p, ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  { float v; memcpy(&v, p, sizeof(v)); return v; }
        case GGML_TYPE_F16:  return ggml_fp16_to_fp32(*reinterpret_cast<const ggml_fp16_t *>(p));
        case GGML_TYPE_BF16: return ggml_bf16_to_fp32(*reinterpret_cast<const ggml_bf16_t *>(p));
        default:             return NAN;
    }
}

bool eval_cb(ggml_tensor * t, bool ask, void * user_data) {
    dump_state * st = static_cast<dump_state *>(user_data);

    if (ask) {
        if (!t->name || !std::regex_match(t->name, st->filter)) return false;
        // Weights are quantized and are not activations; only plain float nodes can be dumped as f32.
        if (ggml_is_quantized(t->type)) return false;
        if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) return false;
        return true;
    }

    // Returning false here would skip the rest of the split's nodes; always return true.
    const size_t nbytes = ggml_nbytes(t);
    if (nbytes == 0) return true;
    st->raw.resize(nbytes);
    ggml_backend_tensor_get(t, st->raw.data(), 0, nbytes);

    std::string name = t->name ? t->name : "unnamed";
    int & count = st->seen[name];
    ++count;
    if (count > 1) name += "#" + std::to_string(count);

    const std::string path = st->outdir + "/" + name + ".f32";
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s: %s\n", path.c_str(), strerror(errno));
        return true;
    }

    // Write in ggml logical order: ne[0] fastest, then ne[1], ne[2], ne[3].
    // Respect the tensor's strides: named nodes include non-contiguous views (mhc streams, Q/K/V).
    std::vector<float> row(static_cast<size_t>(t->ne[0]));
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                const uint8_t * base = st->raw.data() + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    row[i0] = to_f32(base + i0*t->nb[0], t->type);
                }
                if (fwrite(row.data(), sizeof(float), row.size(), f) != row.size()) {
                    fprintf(stderr, "short write to %s\n", path.c_str());
                    break;
                }
            }
        }
    }
    fclose(f);
    fprintf(st->index, "%s\t%lld\t%lld\t%lld\t%lld\t%s\n", name.c_str(),
            (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
            ggml_type_name(t->type));
    ++st->dumped;
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr,
                "usage: %s model.gguf prompt.txt outdir [ngl=99] [nth=6] [maxt=24] "
                "[device=Vulkan1] [regex]\n"
                "  default regex: ^(.*-[0-9]+|result_norm|result_output)$\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    const char * text_path  = argv[2];
    const char * outdir     = argv[3];
    const int ngl   = argc > 4 ? atoi(argv[4]) : 99;
    const int nth   = argc > 5 ? atoi(argv[5]) : 6;
    const int maxt  = argc > 6 ? atoi(argv[6]) : 24;
    const char * devname = argc > 7 ? argv[7] : "Vulkan1";
    const char * pattern = argc > 8 ? argv[8] : nullptr;

    if (mkdir(outdir, 0755) != 0 && errno != EEXIST) {
        fprintf(stderr, "cannot create %s: %s\n", outdir, strerror(errno));
        return 5;
    }

    dump_state st;
    st.outdir = outdir;
    const std::string re_pattern = pattern ? pattern : "^(.*-[0-9]+|result_norm|result_output)$";
    try {
        st.filter = std::regex(re_pattern);
    } catch (const std::regex_error & e) {
        fprintf(stderr, "bad regex '%s': %s\n", re_pattern.c_str(), e.what());
        return 1;
    }
    const std::string index_path = std::string(outdir) + "/index.tsv";
    st.index = fopen(index_path.c_str(), "w");
    if (!st.index) { fprintf(stderr, "cannot write %s\n", index_path.c_str()); return 5; }
    fprintf(st.index, "name\tne0\tne1\tne2\tne3\ttype\n");

    std::ifstream in(text_path);
    std::stringstream ss; ss << in.rdbuf();
    std::string text = ss.str();

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    ggml_backend_dev_t devs[2] = { nullptr, nullptr };
    if (devname[0]) {
        devs[0] = ggml_backend_dev_by_name(devname);
        if (!devs[0]) { fprintf(stderr, "device not found: %s\n", devname); return 2; }
        mp.devices = devs;
    } else if (ngl == 0) {
        mp.devices = devs;
    }
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) return 2;
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<llama_token> toks(text.size() + 16);
    int n = llama_tokenize(vocab, text.c_str(), text.size(), toks.data(), toks.size(), false, true);
    if (n < 0) {
        toks.resize(-n);
        n = llama_tokenize(vocab, text.c_str(), text.size(), toks.data(), toks.size(), false, true);
    }
    if (n < 0) { fprintf(stderr, "tokenization failed\n"); return 4; }
    if (maxt > 0 && n > maxt) n = maxt;
    toks.resize(n);
    const int nv = llama_vocab_n_tokens(vocab);
    fprintf(stderr, "%d tokens, vocab %d, device %s, regex %s\n", n, nv, devname, re_pattern.c_str());

    const std::string tok_path = std::string(outdir) + "/tokens.u32";
    FILE * ft = fopen(tok_path.c_str(), "wb");
    if (!ft) return 5;
    for (auto t : toks) { uint32_t u = t; fwrite(&u, 4, 1, ft); }
    fclose(ft);

    auto cp = llama_context_default_params();
    cp.n_ctx = ((n + 255) / 256) * 256 + 256;
    cp.n_batch = n;                 // whole prompt, one batch
    cp.n_ubatch = n;                // and one ubatch
    cp.n_threads = nth;
    cp.n_threads_batch = nth;
    cp.type_k = GGML_TYPE_Q8_0;
    cp.type_v = GGML_TYPE_Q8_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.no_perf = true;
    cp.cb_eval = eval_cb;
    cp.cb_eval_user_data = &st;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;

    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; ++i) {
        batch.token[i] = toks[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    batch.n_tokens = n;
    const int rc = llama_decode(ctx, batch);
    if (rc != 0) fprintf(stderr, "llama_decode failed: %d\n", rc);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    fclose(st.index);

    fprintf(stderr, "dumped %zu tensors to %s (rc=%d)\n", st.dumped, outdir, rc);
    return rc;
}
