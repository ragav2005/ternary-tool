// greedy_gguf MODEL.gguf PROMPTS.txt TARGETS.txt [threads]
// Each line of PROMPTS/TARGETS: space-separated token ids (written by train/overfit.py).
// Feeds the prompt ids directly (no re-tokenising), greedy-decodes len(target) tokens
// with the KV cache, and reports how many examples reproduce their target exactly.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<std::vector<llama_token>> read_ids(const char * path) {
    std::vector<std::vector<llama_token>> rows; std::ifstream in(path); std::string line;
    while (std::getline(in, line)) {
        std::istringstream ss(line); std::vector<llama_token> r; long t;
        while (ss >> t) r.push_back((llama_token) t);
        if (!r.empty()) rows.push_back(r);
    }
    return rows;
}

static bool decode(llama_context * ctx, const std::vector<llama_token> & toks, int pos0) {
    llama_batch b = llama_batch_init((int) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); i++) {
        b.token[i] = toks[i]; b.pos[i] = pos0 + (int) i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0;
        b.logits[i] = (i == toks.size() - 1);
    }
    b.n_tokens = (int) toks.size();
    bool ok = llama_decode(ctx, b) == 0;
    llama_batch_free(b);
    return ok;
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model.gguf prompts.txt targets.txt [threads]\n", argv[0]); return 1; }
    llama_backend_init();
    llama_model * model = llama_model_load_from_file(argv[1], llama_model_default_params());
    if (!model) { fprintf(stderr, "load failed\n"); return 2; }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto prompts = read_ids(argv[2]), targets = read_ids(argv[3]);
    if (prompts.size() != targets.size()) { fprintf(stderr, "prompt/target count mismatch\n"); return 3; }
    int exact = 0;
    for (size_t e = 0; e < prompts.size(); e++) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 4096; cp.n_batch = 4096; cp.n_ubatch = 4096;
        if (argc > 4) cp.n_threads = cp.n_threads_batch = atoi(argv[4]);
        llama_context * ctx = llama_init_from_model(model, cp);
        const auto & p = prompts[e]; const auto & t = targets[e];
        if (!decode(ctx, p, 0)) { fprintf(stderr, "decode failed\n"); return 4; }
        int first_diff = -1;
        for (size_t k = 0; k < t.size(); k++) {
            const float * lg = llama_get_logits_ith(ctx, -1);
            int best = 0; for (int v = 1; v < n_vocab; v++) if (lg[v] > lg[best]) best = v;
            if (best != t[k]) { first_diff = (int) k; break; }
            if (k + 1 < t.size() && !decode(ctx, {(llama_token) best}, (int) (p.size() + k))) return 4;
        }
        if (first_diff < 0) exact++;
        else if (e < 10) fprintf(stderr, "example %zu: first wrong token at position %d of %zu\n", e, first_diff, t.size());
        llama_free(ctx);
    }
    printf("exact greedy matches in llama.cpp: %d/%zu\n", exact, prompts.size());
    llama_model_free(model);
    return exact == (int) prompts.size() ? 0 : 5;
}
