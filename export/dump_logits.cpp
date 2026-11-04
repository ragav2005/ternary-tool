// dump_logits MODEL.gguf IDS.txt OUT.bin [n_threads]
// IDS.txt: one prompt per line, space-separated token ids. OUT.bin: float32 [n_prompts, n_vocab]
// Feeds token ids directly (no re-tokenising), takes logits at the last position.
#include "llama.h"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model.gguf ids.txt out.bin [threads]\n", argv[0]); return 1; }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 2; }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::ifstream in(argv[2]); std::string line; FILE * out = fopen(argv[3], "wb"); int n = 0;
    while (std::getline(in, line)) {
        std::istringstream ss(line); std::vector<llama_token> ids; long t;
        while (ss >> t) ids.push_back((llama_token) t);
        if (ids.empty()) continue;
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 2048; cp.n_batch = 2048; cp.n_ubatch = 2048;
        if (argc > 4) { cp.n_threads = cp.n_threads_batch = atoi(argv[4]); }
        llama_context * ctx = llama_init_from_model(model, cp);
        llama_batch b = llama_batch_init((int) ids.size(), 0, 1);
        for (size_t i = 0; i < ids.size(); i++) {
            b.token[i] = ids[i]; b.pos[i] = (int) i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0;
            b.logits[i] = (i == ids.size() - 1);
        }
        b.n_tokens = (int) ids.size();
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed on prompt %d\n", n); return 3; }
        fwrite(llama_get_logits_ith(ctx, (int) ids.size() - 1), sizeof(float), n_vocab, out);
        llama_batch_free(b); llama_free(ctx); n++;
    }
    fclose(out); llama_model_free(model);
    fprintf(stderr, "wrote %d x %d logits\n", n, n_vocab);
    return 0;
}
