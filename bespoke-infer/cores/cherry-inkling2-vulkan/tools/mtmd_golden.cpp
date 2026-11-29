// L-010 golden generator: dump the reference inkling2v vision embeddings (mtmd, ggml CPU f32) for synthetic
// fixtures, to gate the cherry engine's GPU vision tower against an independent implementation.
//
//   g++ -O2 -std=c++17 tools/mtmd_golden.cpp -o /tmp/mtmd_golden \
//       -I /mnt/off/build/llama-inkling2-pr32694/include -I /mnt/off/build/llama-inkling2-pr32694/tools/mtmd \
//       -L /mnt/off/build/llama-inkling2-pr32694/build/bin -lllama -lmtmd -lggml \
//       -Wl,-rpath,/mnt/off/build/llama-inkling2-pr32694/build/bin
//
// usage: mtmd_golden MODEL GGUF_DIR MMPPROJ OUT_PREFIX WxH [WxH ...]
//
// The fixture pixels come from the pattern formula below (kept in sync with
// engine/src/vision.rs test pattern): the same raw RGB8 buffer feeds mtmd here and the engine's own
// preprocessor + tower in the selftest.
#include "ggml.h"
#include "llama.h"
#include "mtmd.h"

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>

// deterministic fixture pattern (RGB8); keep identical in engine/src/vision.rs
static void pattern(int w, int h, std::vector<unsigned char> & out) {
    out.resize((size_t) w * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            unsigned char * p = &out[((size_t) y * w + x) * 3];
            p[0] = (unsigned char) ((x * 255) / (w - 1));
            p[1] = (unsigned char) ((y * 255) / (h - 1));
            p[2] = (unsigned char) (((x + y) * 255) / (w + h - 2));
            if (((x / 7) + (y / 5)) % 2 == 0) {
                p[0] = (unsigned char) (255 - p[0]);  // high-frequency region
            }
        }
    }
}

int main(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s MODEL GGUF_DIR MMPPROJ OUT_PREFIX WxH [WxH ...]\n", argv[0]);
        return 1;
    }
    ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; // CPU backend: the deterministic fp32 reference
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }
    mtmd_context_params mparams = mtmd_context_params_default();
    mparams.use_gpu = false;
    mparams.print_timings = false;
    mparams.n_threads = 8;
    mparams.warmup = false;
    mtmd_context * ctx = mtmd_init_from_file(argv[3], model, mparams);
    if (!ctx) {
        fprintf(stderr, "failed to load mmproj %s\n", argv[3]);
        return 1;
    }
    const int n_embd = llama_model_n_embd_inp(model);
    for (int i = 5; i < argc; ++i) {
        int w = 0, h = 0;
        if (sscanf(argv[i], "%dx%d", &w, &h) != 2) {
            fprintf(stderr, "bad size %s\n", argv[i]);
            return 1;
        }
        std::vector<unsigned char> rgb;
        pattern(w, h, rgb);
        if (getenv("MTMD_VIT_DUMP")) {
            char path[512];
            snprintf(path, sizeof(path), "%s/tool_fixture.rgb", getenv("MTMD_VIT_DUMP"));
            FILE * fp = fopen(path, "wb"); fwrite(rgb.data(), 1, rgb.size(), fp); fclose(fp);
        }
        mtmd_bitmap * bmp = mtmd_bitmap_init(w, h, rgb.data());
        const mtmd_bitmap * bitmaps[1] = { bmp };
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        std::string marker = mtmd_default_marker();
        mtmd_input_text text;
        text.text          = marker.c_str();
        text.text_len      = marker.size();
        text.add_special   = false;
        text.parse_special = true;
        if (mtmd_tokenize(ctx, chunks, &text, bitmaps, 1) != 0) {
            fprintf(stderr, "tokenize failed\n");
            return 1;
        }
        const mtmd_input_chunk * chunk = nullptr;
        size_t n_chunks = mtmd_input_chunks_size(chunks);
        for (size_t c = 0; c < n_chunks; ++c) {
            if (mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks, c)) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                chunk = mtmd_input_chunks_get(chunks, c);
            }
        }
        if (!chunk) {
            fprintf(stderr, "no image chunk\n");
            return 1;
        }
        size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
        if (mtmd_encode_chunk(ctx, chunk) != 0) {
            fprintf(stderr, "encode failed\n");
            return 1;
        }
        const float * embd = mtmd_get_output_embd(ctx);
        std::string out = std::string(argv[2]) + "_" + std::to_string(w) + "x" + std::to_string(h) + ".f32";
        FILE * f = fopen(out.c_str(), "wb");
        fwrite(embd, sizeof(float), n_tokens * (size_t) n_embd, f);
        fclose(f);
        printf("%s: %dx%d -> %zu tokens x %d embd -> %s\n", argv[i], w, h, n_tokens, n_embd, out.c_str());
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bmp);
    }
    mtmd_free(ctx);
    llama_model_free(model);
    return 0;
}
