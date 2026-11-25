// Oracle reference: tokenize a text with this fork's llama.cpp and dump the token ids (u32 LE) and the
// logits of selected positions (f32 [positions][n_vocab]) with a q8_0 KV cache, so the core is compared
// against the same KV quantization. Use `device` to pin one backend (e.g. Vulkan1). Not part of the engine.
// Build: g++ -O2 -std=c++17 ref_logits.cpp -I <fork>/include -I <fork>/ggml/include -L <fork>/build-vk/bin
//        -lllama -lggml -lggml-base -Wl,-rpath,<fork>/build-vk/bin -o ref_logits
#include "llama.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s model.gguf text.txt out.tokens out.logits [ngl=99] [threads=6] [max_tokens=0] [ubatch=512] [device=] [keep_last=0]\n", argv[0]);
        return 1;
    }
    const int ngl = argc > 5 ? atoi(argv[5]) : 99;
    const int nth = argc > 6 ? atoi(argv[6]) : 6;
    const int maxt = argc > 7 ? atoi(argv[7]) : 0;
    const int ub = argc > 8 ? atoi(argv[8]) : 512;
    const char * devname = argc > 9 ? argv[9] : "";
    const int keep_last = argc > 10 ? atoi(argv[10]) : 0;
    std::ifstream in(argv[2]);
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
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> toks(text.size() + 16);
    int n = llama_tokenize(vocab, text.c_str(), text.size(), toks.data(), toks.size(), false, true);
    if (n < 0) { toks.resize(-n); n = llama_tokenize(vocab, text.c_str(), text.size(), toks.data(), toks.size(), false, true); }
    toks.resize(n);
    if (maxt > 0 && (int) toks.size() > maxt) toks.resize(maxt);
    n = toks.size();
    const int nv = llama_vocab_n_tokens(vocab);
    const int first_pos = (keep_last > 0 && keep_last < n) ? n - keep_last : 0;
    fprintf(stderr, "%d tokens, vocab %d, first logits position %d\n", n, nv, first_pos);
    if (getenv("REF_DEBUG_TOKENS")) {
        fprintf(stderr, "add_bos %d eos %d device %s\n", (int) llama_vocab_get_add_bos(vocab), llama_vocab_eos(vocab), devname);
        for (int i = 0; i < std::min(n, 8); ++i) {
            std::string piece(128, '\0');
            int len = llama_token_to_piece(vocab, toks[i], &piece[0], piece.size(), 0, true);
            piece.resize(len > 0 ? len : 0);
            for (char & c : piece) if (c == '\n') c = ' ';
            fprintf(stderr, "tok[%d] %d '%s'\n", i, toks[i], piece.c_str());
        }
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = ((n + 255) / 256) * 256 + 256;
    cp.n_batch = ub;
    cp.n_ubatch = ub;
    cp.n_threads = nth;
    cp.n_threads_batch = nth;
    cp.type_k = GGML_TYPE_Q8_0;
    cp.type_v = GGML_TYPE_Q8_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;

    FILE * ft = fopen(argv[3], "wb");
    if (!ft) return 5;
    for (auto t : toks) { uint32_t u = t; fwrite(&u, 4, 1, ft); }
    fclose(ft);
    FILE * fl = fopen(argv[4], "wb");
    if (!fl) return 5;
    for (int p0 = 0; p0 < n; p0 += ub) {
        int m = std::min(ub, n - p0);
        llama_batch b = llama_batch_init(m, 0, 1);
        for (int i = 0; i < m; ++i) {
            b.token[i] = toks[p0 + i]; b.pos[i] = p0 + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
        }
        b.n_tokens = m;
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); return 4; }
        for (int i = 0; i < m; ++i) {
            if (p0 + i >= first_pos) fwrite(llama_get_logits_ith(ctx, i), 4, nv, fl);
        }
        llama_batch_free(b);
    }
    fclose(fl);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
