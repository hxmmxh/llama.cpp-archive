#include "models.h"

void llama_model_spark3::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK, hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_KV_SOURCE_LAYER, hparams.kv_source_layer, false);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
    ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl, hparams.n_layer(), true);

    hparams.swa_type = hparams.is_swa_any() ? LLAMA_SWA_TYPE_STANDARD : LLAMA_SWA_TYPE_NONE;
    hparams.rope_freq_base_train_swa = hparams.rope_freq_base_train;
    hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, false);
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS_SWA, hparams.rope_sections_swa, 4, false);
    ml.get_key(LLM_KV_ROPE_INTERLEAVED, hparams.rope_interleaved, false);
    ml.get_key(LLM_KV_ROPE_INTERLEAVED_SWA, hparams.rope_interleaved_swa, false);

    const auto valid_sections = [](const std::array<int, 4> & sections, bool interleaved, uint32_t n_rot) {
        if (sections == std::array<int, 4>{}) {
            return !interleaved;
        }
        return sections[0] > 0 && sections[1] > 0 && sections[2] > 0 && sections[3] == 0 &&
               int64_t(sections[0]) + sections[1] + sections[2] == n_rot / 2;
    };
    if (!valid_sections(hparams.rope_sections, hparams.rope_interleaved, hparams.n_rot_full) ||
        !valid_sections(hparams.rope_sections_swa, hparams.rope_interleaved_swa, hparams.n_rot_swa)) {
        throw std::runtime_error("invalid Spark3 mRoPE sections");
    }

    const int32_t source = hparams.kv_source_layer;
    if (source < -1 || source >= (int32_t) hparams.n_layer() || (source >= 0 && hparams.is_swa(source))) {
        throw std::runtime_error("invalid Spark3 CED source layer");
    }
    if (hparams.n_lora_q == 0 || (hparams.is_swa_any() && (hparams.n_swa == 0 || hparams.n_swa > INT32_MAX))) {
        throw std::runtime_error("invalid Spark3 query rank or sliding window");
    }
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        const uint32_t head_dim = hparams.n_embd_head_k(il);
        const uint32_t n_rot = hparams.n_rot(il);
        const uint32_t n_head_kv = hparams.n_head_kv(il);
        if (head_dim != hparams.n_embd_head_v(il) || n_rot == 0 || n_rot > head_dim || n_rot % 2 != 0 ||
            n_head_kv == 0 || hparams.n_head(il) == 0 || hparams.n_head(il) % n_head_kv != 0 ||
            (!hparams.has_kv(il) && n_head_kv != hparams.n_head_kv(source))) {
            throw std::runtime_error("invalid Spark3 attention dimensions");
        }
    }

    type = LLM_TYPE_UNKNOWN;
    if (hparams.n_layer() == 40) {
        if (hparams.n_embd == 2560) {
            type = LLM_TYPE_4B;
        } else if (hparams.n_embd == 4096) {
            type = LLM_TYPE_9B;
        }
    }
}

void llama_model_spark3::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (!output) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    for (int il = 0; il < n_layer; ++il) {
        auto & layer = layers[il];

        const int64_t n_head = hparams.n_head(il);
        const int64_t n_kv = hparams.n_head_kv(il);
        const int64_t head_dim = hparams.n_embd_head_k(il);
        const int64_t n_ff = hparams.n_ff(il);

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", il), {n_embd}, 0);
        layer.wq_a = create_tensor(tn(LLM_TENSOR_ATTN_Q_A, "weight", il), {n_embd, hparams.n_lora_q}, 0);
        layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", il), {hparams.n_lora_q}, 0);
        layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q_B, "weight", il), {hparams.n_lora_q, head_dim * n_head}, 0);
        if (hparams.has_kv(il)) {
            layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", il), {n_embd, head_dim * n_kv}, 0);
            layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", il), {n_embd, head_dim * n_kv}, 0);
        }
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", il), {n_embd, n_head}, TENSOR_NOT_REQUIRED);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), {head_dim * n_head, n_embd}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", il), {n_embd}, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd, n_ff}, 0);
        layer.ffn_up = create_tensor(tn(LLM_TENSOR_FFN_UP, "weight", il), {n_embd, n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {n_ff, n_embd}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_spark3::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_spark3::graph::graph(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    ggml_tensor * inp = build_inp_embd(model.tok_embd);
    ggml_tensor * pos = build_inp_pos();
    const bool ced_prefill = params.spark3_ced.rows_after >= 0;
    const bool fixed_tail = params.spark3_ced.tail_skip >= 0;
    const uint32_t tail_bulk_rows = fixed_tail && params.spark3_ced.tail_skip < n_tokens ?
            n_tokens - (params.spark3_ced.rows_after == 0) : 0;
    ggml_tensor * out_ids = ced_prefill ? nullptr : build_inp_out_ids();
    std::array<int64_t, LLAMA_MAX_LAYERS> q_offsets = {};
    if (fixed_tail) {
        std::fill(q_offsets.begin() + hparams.kv_source_layer, q_offsets.begin() + n_layer, params.spark3_ced.tail_skip);
        q_offsets[n_layer - 1] = n_tokens - (params.spark3_ced.rows_after == 0);
    } else if (ced_prefill) {
        // Each late SWA needs a left halo for its earliest retained query.
        // CED consumers read the source's full cache and add no halo.
        int64_t first_query = int64_t(n_tokens) - 1 + params.spark3_ced.rows_after;
        for (int il = n_layer - 1; il > hparams.kv_source_layer; --il) {
            q_offsets[il] = std::clamp<int64_t>(first_query, 0, n_tokens);
            if (hparams.is_swa(il)) {
                first_query -= hparams.n_swa - 1;
            }
        }
        q_offsets[hparams.kv_source_layer] = std::clamp<int64_t>(first_query, 0, n_tokens);
    }
    auto * attn_swa = hparams.is_swa_any() ? build_attn_inp_kv_iswa(tail_bulk_rows) : nullptr;
    auto * attn = attn_swa ? nullptr : build_attn_inp_kv();

    auto * pos_t = pos;
    auto * pos_thwt = pos;
    if (hparams.n_pos_per_embd() > 1) {
        pos_t = ggml_view_1d(ctx0, pos, n_tokens, 0);
        const auto needs_temporal_fallback = [](const std::array<int, 4> & sections, uint32_t n_rot) {
            const int pairs = n_rot / 2;
            return sections[0] < (pairs + 2) / 3 || sections[1] < (pairs + 1) / 3 || sections[2] < pairs / 3;
        };
        if ((hparams.rope_interleaved && needs_temporal_fallback(hparams.rope_sections, hparams.n_rot_full)) ||
            (hparams.rope_interleaved_swa && needs_temporal_fallback(hparams.rope_sections_swa, hparams.n_rot_swa))) {
            // IMROPE assigns unclaimed interleaved channels to its fourth axis.
            auto * pos_thw = ggml_view_1d(ctx0, pos, 3 * n_tokens, 0);
            pos_thwt = ggml_concat(ctx0, pos_thw, pos_t, 0);
        }
    }

    const auto suffix_rows = [&](ggml_tensor * x, int64_t skip) {
        return skip == 0 ? x : ggml_view_2d(ctx0, x, x->ne[0], x->ne[1] - skip, x->nb[1], skip * x->nb[1]);
    };

    const auto suffix_pos = [&](ggml_tensor * p, int64_t skip) {
        if (skip == 0) {
            return p;
        }
        const int64_t axes = p->ne[0] / n_tokens;
        const int64_t rows = n_tokens - skip;
        if (axes == 1) {
            return ggml_view_1d(ctx0, p, rows, skip * p->nb[0]);
        }
        auto * view = ggml_view_2d(ctx0, p, rows, axes, n_tokens * p->nb[0], skip * p->nb[0]);
        return ggml_cont_1d(ctx0, view, rows * axes);
    };

    int64_t kv_offset = 0;
    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        res->t_layer_inp[il] = inp;

        const int64_t head_dim = hparams.n_embd_head_k(il);
        const int64_t n_head = hparams.n_head(il);
        const int64_t n_kv = hparams.n_head_kv(il);
        const bool swa = hparams.is_swa(il);
        const auto & sections = swa ? hparams.rope_sections_swa : hparams.rope_sections;
        const bool interleaved = swa ? hparams.rope_interleaved_swa : hparams.rope_interleaved;
        const auto rope = [&](ggml_tensor * x, int64_t offset) {
            if (sections[0] == 0) {
                return ggml_rope_ext(ctx0, x, suffix_pos(pos_t, offset), nullptr, hparams.n_rot(il), GGML_ROPE_TYPE_NEOX,
                        n_ctx_orig, model.get_rope_freq_base(cparams, il), model.get_rope_freq_scale(cparams, il),
                        ext_factor, attn_factor, beta_fast, beta_slow);
            }
            auto rope_sections = sections;
            return ggml_rope_multi(ctx0, x, suffix_pos(interleaved ? pos_thwt : pos, offset), nullptr, hparams.n_rot(il),
                    rope_sections.data(), interleaved ? GGML_ROPE_TYPE_IMROPE : GGML_ROPE_TYPE_MROPE,
                    n_ctx_orig, model.get_rope_freq_base(cparams, il), model.get_rope_freq_scale(cparams, il),
                    ext_factor, attn_factor, beta_fast, beta_slow);
        };

        const int64_t q_offset = q_offsets[il];
        const int64_t q_rows = n_tokens - q_offset;
        const int64_t kv_rows = n_tokens - kv_offset;
        auto * norm = build_norm(inp, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        ggml_tensor * q_norm = nullptr;
        ggml_tensor * q = nullptr;
        if (q_rows > 0) {
            q_norm = suffix_rows(norm, q_offset - kv_offset);
            q = build_lora_mm(layer.wq_a, q_norm);
            q = build_norm(q, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
            q = build_lora_mm(layer.wq_b, q);
            q = rope(ggml_reshape_3d(ctx0, q, head_dim, n_head, q_rows), q_offset);
            cb(q, "Qcur_rope", il);
        }

        ggml_tensor * k = nullptr;
        ggml_tensor * v = nullptr;
        if (hparams.has_kv(il)) {
            k = build_lora_mm(layer.wk, norm);
            k = rope(ggml_reshape_3d(ctx0, k, head_dim, n_kv, kv_rows), kv_offset);
            cb(k, "Kcur_rope", il);
            v = build_lora_mm(layer.wv, norm);
            v = ggml_reshape_3d(ctx0, v, head_dim, n_kv, kv_rows);
        }

        const float scale = 1.0f / sqrtf(float(head_dim));
        auto * cur = attn_swa
            ? build_attn(attn_swa, nullptr, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, scale, il, q_offset, kv_offset)
            : build_attn(attn, nullptr, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, scale, il);
        if (!q) {
            return;
        }

        inp = suffix_rows(inp, q_offset - kv_offset);
        kv_offset = q_offset;
        if (layer.wqkv_gate) {
            auto * gate = ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, q_norm));
            cur = ggml_reshape_3d(ctx0, cur, head_dim, n_head, q_rows);
            cur = ggml_mul(ctx0, cur, ggml_reshape_3d(ctx0, gate, 1, n_head, q_rows));
            cur = ggml_reshape_2d(ctx0, cur, head_dim * n_head, q_rows);
        }
        cur = build_lora_mm(layer.wo, cur, layer.wo_s);

        if (il == n_layer - 1 && out_ids) {
            cur = ggml_get_rows(ctx0, cur, out_ids);
            inp = ggml_get_rows(ctx0, inp, out_ids);
        }

        auto * ffn_inp = ggml_add(ctx0, inp, cur);
        cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cur = build_ffn(cur,
                layer.ffn_up, nullptr, nullptr,
                layer.ffn_gate, nullptr, nullptr,
                layer.ffn_down, nullptr, nullptr,
                nullptr,
                LLM_FFN_GELU_ERF, LLM_FFN_PAR, il);
        inp = build_cvec(ggml_add(ctx0, ffn_inp, cur), il);
        cb(inp, "l_out", il);
    }

    auto * cur = build_norm(inp, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}
