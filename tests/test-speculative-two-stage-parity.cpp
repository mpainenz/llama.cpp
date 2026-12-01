#include "common.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

// One greedy candidate block across two contiguous TensorRelay stages.
// The final stage's output at input position i predicts token i+1.

static int64_t now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration_cast<std::chrono::microseconds>(clock::now().time_since_epoch()).count();
}

static void result(const char * line) {
    std::fprintf(stdout, "%s\n", line);
    std::fflush(stdout);
}

static int fail_msg(const char * msg) {
    std::fprintf(stdout, "FAIL: %s\n", msg);
    std::fflush(stdout);
    return 1;
}

static int fail_unsupported(const char * msg) {
    std::fprintf(stdout, "UNSUPPORTED RECOVERY: %s\n", msg);
    std::fflush(stdout);
    return 1;
}

struct layout {
    std::string arch;
    uint32_t n_embd = 0;
    uint32_t n_layer_all = 0;
    uint32_t n_nextn = 0;
    uint32_t n_main = 0;
    uint32_t split = 0;
    std::vector<uint8_t> recr;
};

static bool gguf_u32(gguf_context * ctx, const char * key, uint32_t & out) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) {
        return false;
    }
    const gguf_type type = gguf_get_kv_type(ctx, id);
    if (type == GGUF_TYPE_UINT32) {
        out = gguf_get_val_u32(ctx, id);
        return true;
    }
    if (type == GGUF_TYPE_INT32) {
        const int32_t v = gguf_get_val_i32(ctx, id);
        if (v < 0) {
            return false;
        }
        out = (uint32_t) v;
        return true;
    }
    return false;
}

static bool read_layout(const std::string & path, layout & out, std::string & err) {
    gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * ctx = gguf_init_from_file(path.c_str(), params);
    if (ctx == nullptr) {
        err = "failed to read GGUF metadata";
        return false;
    }
    const int64_t arch_id = gguf_find_key(ctx, "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(ctx, arch_id) != GGUF_TYPE_STRING) {
        gguf_free(ctx);
        err = "missing general.architecture";
        return false;
    }
    out.arch = gguf_get_val_str(ctx, arch_id);
    if (out.arch != "qwen35" && out.arch != "qwen35moe") {
        gguf_free(ctx);
        err = "model architecture is not a recurrent Qwen (qwen35 or qwen35moe)";
        return false;
    }
    const std::string prefix = out.arch + ".";
    if (!gguf_u32(ctx, (prefix + "embedding_length").c_str(), out.n_embd) ||
            !gguf_u32(ctx, (prefix + "block_count").c_str(), out.n_layer_all)) {
        gguf_free(ctx);
        err = "missing embedding_length or block_count";
        return false;
    }
    gguf_u32(ctx, (prefix + "nextn_predict_layers").c_str(), out.n_nextn);
    if (out.n_nextn >= out.n_layer_all) {
        gguf_free(ctx);
        err = "nextn_predict_layers is not smaller than block_count";
        return false;
    }
    out.n_main = out.n_layer_all - out.n_nextn;
    out.recr.assign(out.n_main, 0);

    const std::string recr_key = prefix + "attention.recurrent_layers";
    const int64_t recr_id = gguf_find_key(ctx, recr_key.c_str());
    bool have_recr = false;
    if (recr_id >= 0 && gguf_get_kv_type(ctx, recr_id) == GGUF_TYPE_ARRAY) {
        const gguf_type elem = gguf_get_arr_type(ctx, recr_id);
        const size_t n = gguf_get_arr_n(ctx, recr_id);
        if (n >= out.n_main && (elem == GGUF_TYPE_BOOL || elem == GGUF_TYPE_UINT8 || elem == GGUF_TYPE_INT32 || elem == GGUF_TYPE_UINT32)) {
            const uint8_t * raw = (const uint8_t *) gguf_get_arr_data(ctx, recr_id);
            const size_t stride = elem == GGUF_TYPE_BOOL || elem == GGUF_TYPE_UINT8 ? 1 : 4;
            for (uint32_t i = 0; i < out.n_main; ++i) {
                uint32_t v = 0;
                std::memcpy(&v, raw + (size_t) i * stride, stride == 1 ? 1 : 4);
                out.recr[i] = v != 0 ? 1 : 0;
            }
            have_recr = true;
        }
    }
    if (!have_recr) {
        uint32_t interval = 4;
        gguf_u32(ctx, (prefix + "full_attention_interval").c_str(), interval);
        if (interval == 0) {
            gguf_free(ctx);
            err = "full_attention_interval is zero";
            return false;
        }
        for (uint32_t i = 0; i < out.n_main; ++i) {
            out.recr[i] = ((i + 1) % interval) != 0 ? 1 : 0;
        }
    }
    gguf_free(ctx);

    int best = -1;
    int best_dist = 1000000;
    for (uint32_t mid = 1; mid < out.n_main; ++mid) {
        bool r0 = false, a0 = false, r1 = false, a1 = false;
        for (uint32_t i = 0; i < mid; ++i) {
            (out.recr[i] ? r0 : a0) = true;
        }
        for (uint32_t i = mid; i < out.n_main; ++i) {
            (out.recr[i] ? r1 : a1) = true;
        }
        if (r0 && a0 && r1 && a1) {
            const int dist = (int) mid > (int) out.n_main / 2 ? (int) mid - (int) out.n_main / 2 : (int) out.n_main / 2 - (int) mid;
            if (dist < best_dist) {
                best = (int) mid;
                best_dist = dist;
            }
        }
    }
    if (best < 0) {
        err = "no contiguous split keeps a linear-attention layer and a full-attention layer in both stages";
        return false;
    }
    out.split = (uint32_t) best;
    return true;
}

static bool stamp_stage(const std::string & src, const std::string & dst, uint32_t index, uint32_t count, uint32_t first, uint32_t last, std::string & err) {
    gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * ctx = gguf_init_from_file(src.c_str(), params);
    if (ctx == nullptr) {
        err = "failed to open source GGUF for stage stamp";
        return false;
    }
    const size_t data_off = gguf_get_data_offset(ctx);
    gguf_set_val_bool(ctx, "tensorrelay.stage", true);
    gguf_set_val_u32(ctx, "tensorrelay.stage.index", index);
    gguf_set_val_u32(ctx, "tensorrelay.stage.count", count);
    gguf_set_val_u32(ctx, "tensorrelay.stage.first_layer", first);
    gguf_set_val_u32(ctx, "tensorrelay.stage.last_layer_exclusive", last);
    if (!gguf_write_to_file(ctx, dst.c_str(), /*only_meta =*/ true)) {
        gguf_free(ctx);
        err = "failed to write stage GGUF metadata";
        return false;
    }
    gguf_free(ctx);

    FILE * in = std::fopen(src.c_str(), "rb");
    FILE * out = std::fopen(dst.c_str(), "ab");
    if (in == nullptr || out == nullptr) {
        if (in) std::fclose(in);
        if (out) std::fclose(out);
        err = "failed to append stage tensor data";
        return false;
    }
    if (std::fseek(in, (long) data_off, SEEK_SET) != 0) {
        std::fclose(in);
        std::fclose(out);
        err = "failed to seek to source tensor blob";
        return false;
    }
    std::vector<char> buf(8 * 1024 * 1024);
    while (true) {
        const size_t n = std::fread(buf.data(), 1, buf.size(), in);
        if (n > 0 && std::fwrite(buf.data(), 1, n, out) != n) {
            std::fclose(in);
            std::fclose(out);
            err = "short write while copying stage tensor data";
            return false;
        }
        if (n < buf.size()) {
            if (std::ferror(in)) {
                std::fclose(in);
                std::fclose(out);
                err = "read error while copying stage tensor data";
                return false;
            }
            break;
        }
    }
    std::fclose(in);
    std::fclose(out);
    return true;
}

struct slot_ckpt {
    std::vector<uint8_t> bytes;
    int64_t capture_us = 0;
    int64_t restore_us = 0;

    bool capture(llama_context * ctx) {
        const int64_t t0 = now_us();
        const size_t n = llama_state_seq_get_size(ctx, 0);
        if (n == 0) {
            return false;
        }
        bytes.resize(n);
        const size_t w = llama_state_seq_get_data(ctx, bytes.data(), bytes.size(), 0);
        capture_us = now_us() - t0;
        return w == n;
    }

    bool restore(llama_context * ctx) {
        const int64_t t0 = now_us();
        const size_t r = llama_state_seq_set_data(ctx, bytes.data(), bytes.size(), 0);
        restore_us = now_us() - t0;
        return r == bytes.size();
    }
};

struct engine {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    int n_embd = 0;
    int n_vocab = 0;
    bool activations = false;
};

static bool progress_cb(float, void *) {
    return true;
}

static llama_model * load_model(const std::string & path) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.progress_callback = progress_cb;
    return llama_model_load_from_file(path.c_str(), mp);
}

static llama_context * make_ctx(llama_model * model, bool activations, int n_threads) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.offload_kqv = false;
    cp.embeddings = activations;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx != nullptr && activations) {
        llama_set_embeddings(ctx, true);
    }
    return ctx;
}

static llama_token argmax_row(const float * logits, int n_vocab) {
    int best = 0;
    float best_v = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return (llama_token) best;
}

static bool read_argmax(llama_context * ctx, int index, int n_vocab, llama_token & tok) {
    const float * logits = llama_get_logits_ith(ctx, index);
    if (logits == nullptr) {
        return false;
    }
    tok = argmax_row(logits, n_vocab);
    return true;
}

// qwen35 / qwen35moe use IM-RoPE (4 position streams). Token batches broadcast
// stream 0 inside the engine. Embedding batches must supply the streams.
static int decode_tokens(llama_context * ctx, const llama_token * toks, int n, llama_pos pos0, bool all_logits) {
    std::vector<llama_pos> pos(n);
    std::vector<int32_t> n_seq(n, 1);
    std::vector<llama_seq_id> seq(n, 0);
    std::vector<llama_seq_id *> seq_ptr(n);
    std::vector<int8_t> logits(n, 0);
    for (int i = 0; i < n; ++i) {
        pos[i] = pos0 + i;
        seq_ptr[i] = &seq[i];
        logits[i] = all_logits || i + 1 == n ? 1 : 0;
    }
    llama_batch batch = {};
    batch.n_tokens = n;
    batch.token = const_cast<llama_token *>(toks);
    batch.pos = pos.data();
    batch.n_seq_id = n_seq.data();
    batch.seq_id = seq_ptr.data();
    batch.logits = logits.data();
    return llama_decode(ctx, batch);
}

static int decode_embd(llama_context * ctx, const float * embd, int n, llama_pos pos0, bool all_logits) {
    const int n_streams = 4;
    std::vector<llama_pos> pos((size_t) n * n_streams);
    std::vector<int32_t> n_seq(n, 1);
    std::vector<llama_seq_id> seq(n, 0);
    std::vector<llama_seq_id *> seq_ptr(n);
    std::vector<int8_t> logits(n, 0);
    for (int s = 0; s < n_streams; ++s) {
        for (int i = 0; i < n; ++i) {
            const llama_pos p = (s == 3) ? 0 : pos0 + i;
            pos[(size_t) s * n + i] = p;
        }
    }
    for (int i = 0; i < n; ++i) {
        seq_ptr[i] = &seq[i];
        logits[i] = all_logits || i + 1 == n ? 1 : 0;
    }
    llama_batch batch = {};
    batch.n_tokens = n;
    batch.embd = const_cast<float *>(embd);
    batch.pos = pos.data();
    batch.n_seq_id = n_seq.data();
    batch.seq_id = seq_ptr.data();
    batch.logits = logits.data();
    return llama_decode(ctx, batch);
}

static bool copy_activations(llama_context * ctx, int n, int n_embd, std::vector<float> & out) {
    out.resize((size_t) n * n_embd);
    for (int i = 0; i < n; ++i) {
        const float * row = llama_get_embeddings_ith(ctx, i);
        if (row == nullptr) {
            return false;
        }
        std::memcpy(out.data() + (size_t) i * n_embd, row, (size_t) n_embd * sizeof(float));
    }
    return true;
}

struct stages {
    engine full;
    engine s0;
    engine s1;
    const llama_vocab * vocab = nullptr;
};

static bool forward_full(engine & e, const llama_token * toks, int n, llama_pos pos0, bool all_logits, std::vector<llama_token> & preds) {
    if (decode_tokens(e.ctx, toks, n, pos0, all_logits) != 0) {
        return false;
    }
    const int n_out = all_logits ? n : 1;
    preds.resize(n_out);
    for (int i = 0; i < n_out; ++i) {
        const int index = all_logits ? i : -1;
        if (!read_argmax(e.ctx, index, e.n_vocab, preds[i])) {
            return false;
        }
    }
    return true;
}

static bool forward_stages(stages & st, const llama_token * toks, int n, llama_pos pos0, bool all_logits, std::vector<llama_token> & preds) {
    if (decode_tokens(st.s0.ctx, toks, n, pos0, true) != 0) {
        return false;
    }
    std::vector<float> act;
    if (!copy_activations(st.s0.ctx, n, st.s0.n_embd, act)) {
        return false;
    }
    if (decode_embd(st.s1.ctx, act.data(), n, pos0, all_logits) != 0) {
        return false;
    }
    const int n_out = all_logits ? n : 1;
    preds.resize(n_out);
    for (int i = 0; i < n_out; ++i) {
        const int index = all_logits ? i : -1;
        if (!read_argmax(st.s1.ctx, index, st.s1.n_vocab, preds[i])) {
            return false;
        }
    }
    return true;
}

static bool greedy_full(engine & e, const std::vector<llama_token> & prompt, int n_gen, const llama_vocab * vocab, std::vector<llama_token> & out) {
    std::vector<llama_token> preds;
    if (!forward_full(e, prompt.data(), (int) prompt.size(), 0, false, preds)) {
        return false;
    }
    llama_token next = preds[0];
    out.clear();
    for (int i = 0; i < n_gen; ++i) {
        out.push_back(next);
        if (llama_vocab_is_eog(vocab, next)) {
            break;
        }
        if (!forward_full(e, &next, 1, (llama_pos) prompt.size() + i, false, preds)) {
            return false;
        }
        next = preds[0];
    }
    return true;
}

static bool greedy_stages(stages & st, const std::vector<llama_token> & prompt, int n_gen, std::vector<llama_token> & out) {
    std::vector<llama_token> preds;
    if (!forward_stages(st, prompt.data(), (int) prompt.size(), 0, false, preds)) {
        return false;
    }
    llama_token next = preds[0];
    out.clear();
    for (int i = 0; i < n_gen; ++i) {
        out.push_back(next);
        if (llama_vocab_is_eog(st.vocab, next)) {
            break;
        }
        if (!forward_stages(st, &next, 1, (llama_pos) prompt.size() + i, false, preds)) {
            return false;
        }
        next = preds[0];
    }
    return true;
}

static void print_ids(const char * name, const std::vector<llama_token> & ids);

struct case_cost {
    int64_t capture_us = 0;
    int64_t restore_us = 0;
    int64_t replay_us = 0;
    size_t bytes0 = 0;
    size_t bytes1 = 0;
    int accept = 0;
    int subsequent_match = 0;
    bool eog = false;
};

// Checkpoint is the confirmed prefix (end of prompt) before the candidate block.
// A mismatch consumes rejected positions, so both stages restore that checkpoint
// and replay only the accepted candidate tokens. Logits are not in the sequence
// state: an empty accept uses the argmax captured at that boundary.
static bool run_block(
        stages & st,
        const std::vector<llama_token> & prompt,
        const std::vector<llama_token> & greedy,
        const std::vector<llama_token> & cand,
        int n_cont,
        bool expect_eog,
        case_cost & cost,
        std::string & err) {
    std::vector<llama_token> prompt_preds;
    if (!forward_stages(st, prompt.data(), (int) prompt.size(), 0, false, prompt_preds)) {
        err = "prompt forward through the two stages failed";
        return false;
    }
    const llama_token boundary_next = prompt_preds[0];

    llama_sampler * sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
    const llama_token sampled = llama_sampler_sample(sampler, st.s1.ctx, -1);
    const uint32_t seed = llama_sampler_get_seed(sampler);
    llama_sampler_free(sampler);
    if (sampled != boundary_next) {
        err = "greedy sampler disagrees with logit argmax at the prompt boundary";
        return false;
    }
    std::fprintf(stdout, "SAMPLING seed=%u boundary_token=%d (greedy sampler has no mutable state; sequence state API does not store it)\n",
            seed, (int) sampled);
    std::fflush(stdout);

    slot_ckpt ck0;
    slot_ckpt ck1;
    if (!ck0.capture(st.s0.ctx) || !ck1.capture(st.s1.ctx)) {
        err = "UNSUPPORTED";
        return false;
    }
    cost.capture_us = ck0.capture_us + ck1.capture_us;
    cost.bytes0 = ck0.bytes.size();
    cost.bytes1 = ck1.bytes.size();

    std::vector<llama_token> block_preds;
    if (!forward_stages(st, cand.data(), (int) cand.size(), (llama_pos) prompt.size(), true, block_preds)) {
        err = "candidate block forward through the two stages failed";
        return false;
    }
    if ((int) block_preds.size() != (int) cand.size()) {
        err = "final stage did not return one prediction per candidate input";
        return false;
    }

    std::vector<llama_token> shifted(cand.size());
    shifted[0] = boundary_next;
    for (size_t i = 1; i < cand.size(); ++i) {
        shifted[i] = block_preds[i - 1];
    }
    const llama_token bonus = block_preds.back();
    print_ids("CAND", cand);
    print_ids("SHIFTED", shifted);

    int accept = 0;
    bool saw_eog = false;
    for (size_t i = 0; i < cand.size(); ++i) {
        if (i >= greedy.size()) {
            err = "greedy reference ended before this candidate position";
            return false;
        }
        // Predictions after a rejected token are conditioned on that token.
        if ((int) i <= accept && shifted[i] != greedy[i]) {
            err = "shifted target prediction does not match sequential greedy at a confirmed position";
            return false;
        }
        if (shifted[i] != cand[i]) {
            break;
        }
        accept++;
        if (llama_vocab_is_eog(st.vocab, cand[i])) {
            saw_eog = true;
            break;
        }
    }
    cost.accept = accept;
    cost.eog = saw_eog;
    if (expect_eog && !saw_eog) {
        err = "EOG case did not accept an end-of-generation token";
        return false;
    }

    const bool consumed_reject = accept < (int) cand.size();
    llama_token next = 0;
    int cont_pos = 0;
    if (consumed_reject) {
        if (!ck0.restore(st.s0.ctx) || !ck1.restore(st.s1.ctx)) {
            err = "UNSUPPORTED";
            return false;
        }
        cost.restore_us = ck0.restore_us + ck1.restore_us;
        const int64_t t0 = now_us();
        if (accept == 0) {
            next = boundary_next;
        } else {
            std::vector<llama_token> replay_preds;
            if (!forward_stages(st, cand.data(), accept, (llama_pos) prompt.size(), false, replay_preds)) {
                err = "replay of the accepted prefix failed";
                return false;
            }
            next = replay_preds[0];
        }
        cost.replay_us = now_us() - t0;
        cont_pos = accept;
    } else {
        next = bonus;
        cont_pos = accept;
        if (!saw_eog && accept < (int) greedy.size() && bonus != greedy[accept]) {
            err = "bonus token after a fully accepted block does not match sequential greedy";
            return false;
        }
    }

    int matched = 0;
    if (saw_eog) {
        cost.subsequent_match = 0;
        return true;
    }
    for (int i = 0; i < n_cont; ++i) {
        const int gidx = cont_pos + i;
        if (gidx >= (int) greedy.size()) {
            err = "not enough sequential greedy tokens to compare the continuation";
            return false;
        }
        if (next != greedy[gidx]) {
            err = "continuation token does not match sequential greedy";
            return false;
        }
        matched++;
        if (llama_vocab_is_eog(st.vocab, next)) {
            break;
        }
        if (i + 1 == n_cont) {
            break;
        }
        std::vector<llama_token> preds;
        if (!forward_stages(st, &next, 1, (llama_pos) prompt.size() + gidx, false, preds)) {
            err = "continuation forward failed";
            return false;
        }
        next = preds[0];
    }
    cost.subsequent_match = matched;
    if (matched != n_cont && !(matched > 0 && llama_vocab_is_eog(st.vocab, greedy[cont_pos + matched - 1]))) {
        err = "continuation ended before the requested greedy tokens";
        return false;
    }
    return true;
}

static bool open_pair(stages & st, int n_threads, std::string & err) {
    st.full.ctx = make_ctx(st.full.model, false, n_threads);
    st.s0.ctx = make_ctx(st.s0.model, true, n_threads);
    st.s1.ctx = make_ctx(st.s1.model, false, n_threads);
    if (st.full.ctx == nullptr || st.s0.ctx == nullptr || st.s1.ctx == nullptr) {
        err = "failed to create a context";
        return false;
    }
    if (llama_pooling_type(st.s0.ctx) != LLAMA_POOLING_TYPE_NONE) {
        err = "stage 0 pooling is not NONE, so per-token activations are unavailable";
        return false;
    }
    return true;
}

static void close_pair(stages & st) {
    if (st.full.ctx) llama_free(st.full.ctx);
    if (st.s0.ctx) llama_free(st.s0.ctx);
    if (st.s1.ctx) llama_free(st.s1.ctx);
    st.full.ctx = nullptr;
    st.s0.ctx = nullptr;
    st.s1.ctx = nullptr;
}

static void print_ids(const char * name, const std::vector<llama_token> & ids) {
    std::fprintf(stdout, "%s:", name);
    for (llama_token id : ids) {
        std::fprintf(stdout, " %d", (int) id);
    }
    std::fprintf(stdout, "\n");
    std::fflush(stdout);
}

static bool same_ids(const std::vector<llama_token> & a, const std::vector<llama_token> & b) {
    return a == b;
}

static std::string cost_line(const char * name, const case_cost & c) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
            "RESULT %s accept=%d eog=%d subsequent=%d checkpoint_us=%lld restore_us=%lld replay_us=%lld checkpoint_bytes_stage0=%zu checkpoint_bytes_stage1=%zu",
            name, c.accept, c.eog ? 1 : 0, c.subsequent_match,
            (long long) c.capture_us, (long long) c.restore_us, (long long) c.replay_us,
            c.bytes0, c.bytes1);
    return buf;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <qwen35-gguf> [stage-dir]\n", argv[0]);
        return 2;
    }
    const std::string model_path = argv[1];
    const std::string stage_dir = argc >= 3 ? argv[2] : "/tmp/tensorrelay-two-stage-parity";

    common_init();
    ggml_backend_load_all();

    layout lay;
    std::string err;
    if (!read_layout(model_path, lay, err)) {
        return fail_msg(err.c_str());
    }
    std::fprintf(stdout, "MODEL arch=%s layers=%u nextn=%u split=%u n_embd=%u\n",
            lay.arch.c_str(), lay.n_main, lay.n_nextn, lay.split, lay.n_embd);
    std::fflush(stdout);

    std::filesystem::create_directories(stage_dir);
    const std::string path0 = stage_dir + "/stage0.gguf";
    const std::string path1 = stage_dir + "/stage1.gguf";
    if (!stamp_stage(model_path, path0, 0, 2, 0, lay.split, err) ||
            !stamp_stage(model_path, path1, 1, 2, lay.split, lay.n_main, err)) {
        return fail_msg(err.c_str());
    }

    stages st;
    st.full.model = load_model(model_path);
    st.s0.model = load_model(path0);
    st.s1.model = load_model(path1);
    if (st.full.model == nullptr || st.s0.model == nullptr || st.s1.model == nullptr) {
        return fail_msg("failed to load the full model or a stage shard");
    }
    if (!llama_model_is_hybrid(st.full.model) && !llama_model_is_recurrent(st.full.model)) {
        return fail_msg("loaded model is not hybrid or recurrent");
    }
    st.vocab = llama_model_get_vocab(st.full.model);
    st.full.n_vocab = llama_vocab_n_tokens(st.vocab);
    st.s0.n_vocab = st.full.n_vocab;
    st.s1.n_vocab = st.full.n_vocab;
    st.full.n_embd = llama_model_n_embd(st.full.model);
    st.s0.n_embd = llama_model_n_embd_out(st.s0.model);
    st.s1.n_embd = llama_model_n_embd_inp(st.s1.model);
    if (st.s0.n_embd != st.s1.n_embd || st.s0.n_embd != st.full.n_embd) {
        return fail_msg("stage activation width does not match the full model embedding width");
    }
    if (llama_vocab_eos(st.vocab) < 0) {
        return fail_msg("model vocab has no EOS token, so the EOG case cannot be evaluated");
    }

    const int n_threads = 4;
    const int n_block = 4;
    const int n_cont = 4;
    const int n_gen = n_block + n_cont;
    const int n_eog_gen = 48;

    const std::string prompt_text = "The capital of France is";
    // Qwen3.5 greedy generation opens a long <think> block. Close that block in the
    // prompt so a normal short answer is followed by the real <|im_end|> token.
    const std::string eog_text =
            "<|im_start|>user\nWhat is 1+1? Reply with one digit only.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n";

    auto run_reference = [&](const std::string & text, bool parse_special, int n_want, std::vector<llama_token> & prompt, std::vector<llama_token> & greedy) -> bool {
        prompt = common_tokenize(st.vocab, text, true, parse_special);
        if (prompt.empty()) {
            err = "prompt tokenized to zero tokens";
            return false;
        }
        if (!open_pair(st, n_threads, err)) {
            return false;
        }
        std::vector<llama_token> from_full;
        std::vector<llama_token> from_stages;
        const bool ok_full = greedy_full(st.full, prompt, n_want, st.vocab, from_full);
        const bool ok_st = ok_full && greedy_stages(st, prompt, (int) from_full.size(), from_stages);
        close_pair(st);
        if (!ok_full || !ok_st) {
            err = "sequential greedy generation failed";
            return false;
        }
        if (!same_ids(from_full, from_stages)) {
            print_ids("GREEDY_FULL", from_full);
            print_ids("GREEDY_STAGES", from_stages);
            err = "two-stage sequential greedy tokens do not match the full model";
            return false;
        }
        greedy = std::move(from_full);
        return true;
    };

    std::vector<llama_token> prompt;
    std::vector<llama_token> greedy;
    if (!run_reference(prompt_text, false, n_gen, prompt, greedy)) {
        return fail_msg(err.c_str());
    }
    print_ids("PROMPT", prompt);
    print_ids("GREEDY", greedy);
    int n_plain = 0;
    for (llama_token id : greedy) {
        if (llama_vocab_is_eog(st.vocab, id)) {
            break;
        }
        n_plain++;
    }
    if (n_plain < n_gen) {
        return fail_msg("sequential greedy hit EOG before the accept and continuation tokens were available");
    }

    auto mismatch_token = [&](llama_token good) {
        llama_token bad = (good + 1) % st.full.n_vocab;
        if (bad == good || llama_vocab_is_eog(st.vocab, bad)) {
            bad = (bad + 1) % st.full.n_vocab;
        }
        return bad;
    };

    struct spec {
        const char * name;
        std::vector<llama_token> cand;
        bool expect_eog;
        bool force_restore;
    };
    std::vector<spec> cases;
    {
        spec s;
        s.name = "all-accepted";
        s.cand.assign(greedy.begin(), greedy.begin() + n_block);
        s.expect_eog = false;
        s.force_restore = false;
        cases.push_back(s);
    }
    {
        spec s;
        s.name = "first-mismatch";
        s.cand.assign(greedy.begin(), greedy.begin() + n_block);
        s.cand[0] = mismatch_token(greedy[0]);
        s.expect_eog = false;
        s.force_restore = true;
        cases.push_back(s);
    }
    {
        spec s;
        s.name = "middle-mismatch";
        s.cand.assign(greedy.begin(), greedy.begin() + n_block);
        s.cand[2] = mismatch_token(greedy[2]);
        s.expect_eog = false;
        s.force_restore = true;
        cases.push_back(s);
    }

    for (const spec & s : cases) {
        if (!open_pair(st, n_threads, err)) {
            return fail_msg(err.c_str());
        }
        case_cost cost;
        const bool ok = run_block(st, prompt, greedy, s.cand, n_cont, s.expect_eog, cost, err);
        close_pair(st);
        if (!ok) {
            if (err == "UNSUPPORTED") {
                return fail_unsupported("llama_state_seq_get/set could not checkpoint or restore per-slot recurrent state on this engine");
            }
            if (s.force_restore && err.find("continuation") != std::string::npos) {
                return fail_unsupported(err.c_str());
            }
            return fail_msg((std::string(s.name) + ": " + err).c_str());
        }
        if (s.force_restore && cost.restore_us == 0) {
            return fail_msg((std::string(s.name) + ": forced mismatch did not restore the slot checkpoint").c_str());
        }
        result(cost_line(s.name, cost).c_str());
    }

    std::vector<llama_token> eog_prompt;
    std::vector<llama_token> eog_greedy;
    if (!run_reference(eog_text, true, n_eog_gen, eog_prompt, eog_greedy)) {
        return fail_msg(err.c_str());
    }
    print_ids("EOG_PROMPT", eog_prompt);
    print_ids("EOG_GREEDY", eog_greedy);
    int eog_at = -1;
    for (int i = 0; i < (int) eog_greedy.size(); ++i) {
        if (llama_vocab_is_eog(st.vocab, eog_greedy[i])) {
            eog_at = i;
            break;
        }
    }
    if (eog_at < 0) {
        return fail_msg("EOG case: sequential greedy did not emit an end-of-generation token on the chat prompt");
    }
    std::fprintf(stdout, "EOG_AT index=%d token=%d\n", eog_at, (int) eog_greedy[eog_at]);
    std::fflush(stdout);

    // Inside the block: one extra rejected token after EOG. At the end: the block stops on EOG.
    std::vector<llama_token> inside(eog_greedy.begin(), eog_greedy.begin() + eog_at + 1);
    inside.push_back(mismatch_token(eog_greedy[eog_at]));
    std::vector<llama_token> at_end(eog_greedy.begin(), eog_greedy.begin() + eog_at + 1);

    auto run_eog = [&](const char * name, const std::vector<llama_token> & cand) -> int {
        if (!open_pair(st, n_threads, err)) {
            return fail_msg(err.c_str());
        }
        case_cost cost;
        const bool ok = run_block(st, eog_prompt, eog_greedy, cand, n_cont, true, cost, err);
        close_pair(st);
        if (!ok) {
            if (err == "UNSUPPORTED") {
                return fail_unsupported("llama_state_seq_get/set could not checkpoint or restore per-slot recurrent state on this engine");
            }
            return fail_msg((std::string(name) + ": " + err).c_str());
        }
        const bool eog_at_end = (int) cand.size() == eog_at + 1;
        if (eog_at_end && cost.restore_us != 0) {
            return fail_msg("EOG at end of block restored even though no rejected position was consumed");
        }
        if (!eog_at_end && cost.restore_us == 0) {
            return fail_msg("EOG inside the block did not restore after the rejected trailing token");
        }
        if (cost.accept != eog_at + 1) {
            return fail_msg("EOG acceptance length does not stop on the end-of-generation token");
        }
        result(cost_line(name, cost).c_str());
        return 0;
    };

    if (int rc = run_eog("eog-inside", inside)) {
        return rc;
    }
    if (int rc = run_eog("eog-at-end", at_end)) {
        return rc;
    }

    result("RESULT all-cases pass");
    llama_model_free(st.full.model);
    llama_model_free(st.s0.model);
    llama_model_free(st.s1.model);
    return 0;
}
