#include "models.h"

ggml_cgraph * clip_graph_spark3::build() {
    auto * pos_h = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_patches);
    auto * pos_w = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_patches);
    ggml_set_name(pos_h, "pos_h");
    ggml_set_name(pos_w, "pos_w");
    ggml_set_input(pos_h);
    ggml_set_input(pos_w);

    auto * inp = build_inp();
    auto * abs_pos = resize_position_embeddings(GGML_SCALE_MODE_BICUBIC);
    auto * cur = build_vit(inp, n_patches, NORM_TYPE_NORMAL, FFN_GELU, abs_pos,
            [&](ggml_tensor * x, const clip_layer &) {
                return build_rope_2d(ctx0, x, pos_h, pos_w, hparams.rope_theta, false, hparams.rope_alpha);
            });

    cur = build_norm(cur, model.mm_input_norm_w, model.mm_input_norm_b, NORM_TYPE_NORMAL, eps, -1);
    cur = build_patch_merge_permute(cur, hparams.n_merge);
    cur = build_ffn(cur,
            model.mm_0_w, model.mm_0_b,
            nullptr, nullptr,
            model.mm_1_w, model.mm_1_b,
            FFN_GELU_ERF, -1);

    ggml_build_forward_expand(gf, cur);
    return gf;
}
