#include "llama.h"

#include <algorithm>
#include <array>
#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <initializer_list>
#include <string>

static void collect_log(enum ggml_log_level, const char * text, void * data) {
    *static_cast<std::string *>(data) += text;
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    llama_backend_init();
    const std::filesystem::path dir = argv[1];
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mtp = false;
    const auto load = [&](const char * name) {
        return llama_model_load_from_file((dir / name).string().c_str(), mp);
    };
    auto * full = load("full.gguf");
    auto * first = load("first.gguf");
    auto * last = load("last.gguf");
    assert(full && first && last);
    const auto reject = [&](const char * name, const char * error) {
        std::string log;
        llama_log_set(collect_log, &log);
        auto * invalid = load(name);
        llama_log_set(nullptr, nullptr);
        assert(!invalid && log.find(error) != std::string::npos);
    };
    reject("shared-cut.gguf", "stage must start at a fresh indexer");
    reject("nextn-overrun.gguf", "stage must cover only ordinary decoder layers");
    reject("missing-indexer.gguf", "tensor 'blk.2.indexer.attn_k.weight' not found");

    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_seq_max = 2;
    cp.n_batch = 16;
    cp.n_ubatch = 16;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    const auto context = [&](llama_model * model, int main_layers, int indexer_layers) {
        std::string log;
        llama_log_set(collect_log, &log);
        auto * ctx = llama_init_from_model(model, cp);
        llama_log_set(nullptr, nullptr);
        assert(ctx);
        const auto main = log.find("creating main KV cache");
        const auto indexer = log.find("creating indexer KV cache");
        assert(main != std::string::npos && indexer != std::string::npos && main < indexer);
        assert(log.substr(main, indexer - main).find(std::to_string(main_layers) + " layers,") != std::string::npos);
        assert(log.substr(indexer).find(std::to_string(indexer_layers) + " layers,") != std::string::npos);
        return ctx;
    };
    auto * full_ctx = context(full, 4, 2);
    auto * last_ctx = context(last, 2, 1);
    cp.embeddings = true;
    auto * first_ctx = context(first, 2, 1);
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    assert(!llama_init_from_model(last, cp));

    constexpr int dim = 32;
    constexpr int vocab = 24;
    std::array<llama_pos, 2> next_pos = {0, 0};
    int evaluated_rows = 0;
    float max_error = 0.0f;
    struct input_row {
        llama_seq_id seq;
        llama_token token;
    };
    const auto check = [&](std::initializer_list<input_row> rows) {
        const int count = static_cast<int>(rows.size());
        auto source = llama_batch_init(count, 0, 1);
        auto boundary = llama_batch_init(count, dim, 1);
        source.n_tokens = boundary.n_tokens = count;
        int row = 0;
        for (const auto & input : rows) {
            source.token[row] = input.token;
            source.pos[row] = boundary.pos[row] = next_pos[input.seq]++;
            source.n_seq_id[row] = boundary.n_seq_id[row] = 1;
            source.seq_id[row][0] = boundary.seq_id[row][0] = input.seq;
            source.logits[row] = boundary.logits[row] = 1;
            ++row;
        }
        evaluated_rows += count;
        assert(llama_decode(full_ctx, source) == 0);
        assert(llama_decode(first_ctx, source) == 0);
        for (int row = 0; row < count; ++row) {
            const auto * hidden = llama_get_embeddings_ith(first_ctx, row);
            assert(hidden);
            for (int i = 0; i < dim; ++i) {
                boundary.embd[row * dim + i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(hidden[i]));
            }
        }
        assert(llama_decode(last_ctx, boundary) == 0);
        for (int row = 0; row < count; ++row) {
            const auto * expected = llama_get_logits_ith(full_ctx, row);
            const auto * split = llama_get_logits_ith(last_ctx, row);
            assert(expected && split);
            for (int i = 0; i < vocab; ++i) {
                assert(std::isfinite(expected[i]) && std::isfinite(split[i]));
                max_error = std::max(max_error, std::abs(expected[i] - split[i]));
            }
            assert(std::max_element(expected, expected + vocab) - expected ==
                   std::max_element(split, split + vocab) - split);
        }
        llama_batch_free(boundary);
        llama_batch_free(source);
    };
    check({{0, 1}, {0, 3}, {0, 4}, {0, 8}, {0, 11}, {1, 2}, {1, 17}, {1, 3}});
    check({{0, 7}, {1, 10}});
    check({{1, 13}, {0, 14}});
    check({{1, 18}});

    for (auto * ctx : {full_ctx, first_ctx, last_ctx}) {
        auto memory = llama_get_memory(ctx);
        assert(llama_memory_seq_pos_max(memory, 0) == next_pos[0] - 1);
        assert(llama_memory_seq_pos_max(memory, 1) == next_pos[1] - 1);
        assert(llama_memory_seq_rm(memory, 0, -1, -1));
        assert(llama_memory_seq_pos_max(memory, 0) == -1);
        assert(llama_memory_seq_pos_max(memory, 1) == next_pos[1] - 1);
    }
    next_pos[0] = 0;
    check({{0, 9}, {0, 8}, {0, 7}, {0, 6}, {0, 5}});
    check({{1, 20}, {0, 16}});
    assert(max_error < 2e-3f);
    std::printf("split/unsplit parity: %d rows, max abs error %.9g\n", evaluated_rows, max_error);

    llama_free(first_ctx);
    llama_free(last_ctx);
    llama_free(full_ctx);
    llama_model_free(last);
    llama_model_free(first);
    llama_model_free(full);
    llama_backend_free();
}
