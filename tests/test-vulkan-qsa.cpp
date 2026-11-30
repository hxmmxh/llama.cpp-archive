#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

// Store the exact values seen by the shader, including cache quantization.
static std::vector<float> init_cache(ggml_tensor * t, std::mt19937 & rng) {
    std::normal_distribution<float> normal;
    std::vector<float> data(ggml_nelements(t));
    for (auto & x : data) {
        x = normal(rng);
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    } else {
        std::vector<uint8_t> bytes(ggml_nbytes(t));
        const auto * traits = ggml_get_type_traits(t->type);
        traits->from_float_ref(data.data(), bytes.data(), data.size());
        ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
        traits->to_float(bytes.data(), data.data(), data.size());
    }
    return data;
}

static void check(ggml_backend_t backend, ggml_type kt, ggml_type vt, int nq, bool all_fit, bool transposed,
                  int dk = 64, int gqa = 4, int budget = 12) {
    constexpr int kv_heads = 2, streams = 2, kv = 2048;
    const int dv = dk, heads = kv_heads*gqa;
    constexpr int ratio = 8, nblocks = 128;
    const int rows = streams * nq;
    ggml_context * ctx = ggml_init({ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true});
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dk, nq, heads, streams);
    auto * k = ggml_new_tensor_4d(ctx, kt, dk, kv, kv_heads, streams);
    auto * storage = ggml_new_tensor_4d(ctx, vt, transposed ? kv : dv, transposed ? dv : kv, kv_heads, streams);
    auto * v = transposed ? ggml_transpose(ctx, storage) : storage;
    auto * picks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, budget, rows);
    auto * scores = all_fit ? nullptr : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nblocks, rows);
    auto * blocks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ratio, nblocks);
    auto * tail = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ratio - 1, rows);
    auto * out = ggml_flash_attn_qsa(ctx, q, k, v, picks, scores, blocks, tail, 1.0f / sqrtf(dk));
    GGML_ASSERT(ggml_backend_supports_op(backend, out));
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    std::mt19937 rng(1234);
    auto Q = init_cache(q, rng), K = init_cache(k, rng), V = init_cache(storage, rng);
    std::vector<int32_t> P(rows * budget), B(nblocks * ratio), T(rows * (ratio - 1), -1);
    std::vector<float> S(rows * nblocks);
    std::vector<std::vector<int>> selected(rows);
    for (int i = 0; i < int(B.size()); ++i) {
        B[i] = (i * 719 + 17) % kv;
    }
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < budget; ++j) {
            int b = (31 * r + 7 * j) % nblocks;
            const bool hidden = j % 4 == 0 || (nq > 1 && r == 0);
            P[r * budget + j] = all_fit && hidden ? -1 : b;
            if (hidden) {
                S[r * nblocks + b] = -INFINITY;
            } else {
                selected[r].insert(selected[r].end(), B.begin() + b * ratio, B.begin() + (b + 1) * ratio);
            }
        }
        for (int j = 0; j < r % ratio; ++j) {
            T[r * (ratio - 1) + j] = ((nblocks * ratio + j) * 719 + 17) % kv;
            selected[r].push_back(T[r * (ratio - 1) + j]);
        }
    }
    ggml_backend_tensor_set(picks, P.data(), 0, ggml_nbytes(picks));
    ggml_backend_tensor_set(blocks, B.data(), 0, ggml_nbytes(blocks));
    ggml_backend_tensor_set(tail, T.data(), 0, ggml_nbytes(tail));
    if (scores) {
        ggml_backend_tensor_set(scores, S.data(), 0, ggml_nbytes(scores));
    }
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> output(ggml_nelements(out));
    ggml_backend_tensor_get(out, output.data(), 0, ggml_nbytes(out));
    double max_error = 0;
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < heads; ++h) {
            const int kv_head = (r / nq) * kv_heads + h / (heads / kv_heads);
            const int qbase = (((r / nq) * heads + h) * nq + r % nq) * dk;
            std::vector<double> logits;
            for (int slot : selected[r]) {
                double dot = 0;
                for (int d = 0; d < dk; ++d) {
                    dot += double(Q[qbase + d]) * K[(kv_head * kv + slot) * dk + d];
                }
                logits.push_back(dot / sqrt(double(dk)));
            }
            const double m = logits.empty() ? 0 : *std::max_element(logits.begin(), logits.end());
            double sum = 0;
            for (auto & x : logits) {
                x = exp(x - m);
                sum += x;
            }
            for (int d = 0; d < dv; ++d) {
                double acc = 0;
                for (size_t i = 0; i < logits.size(); ++i) {
                    const int slot = selected[r][i];
                    acc += logits[i] * V[kv_head * kv * dv + (transposed ? d * kv + slot : slot * dv + d)];
                }
                const double y = output[(r * heads + h) * dv + d];
                GGML_ASSERT(std::isfinite(y));
                max_error = std::max(max_error, fabs(y - (sum > 0 ? acc / sum : 0)));
            }
        }
    }
    printf("K=%s V=%s queries=%d dk=%d gqa=%d budget=%d all_fit=%d transposed=%d max_abs=%.3g\n",
           ggml_type_name(kt), ggml_type_name(vt), nq, dk, gqa, budget, all_fit, transposed, max_error);
    GGML_ASSERT(max_error < 5e-5);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main() {
    ggml_backend_load_all();
    auto * dev = ggml_backend_dev_by_name("Vulkan0");
    if (!dev) {
        return 77;
    }
    auto backend = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(backend);
    check(backend, GGML_TYPE_F16, GGML_TYPE_F16, 1, false, false);
    check(backend, GGML_TYPE_F16, GGML_TYPE_F16, 3, false, false);
    check(backend, GGML_TYPE_F16, GGML_TYPE_F16, 9, true, true);
    check(backend, GGML_TYPE_F32, GGML_TYPE_BF16, 3, false, true);
    check(backend, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, 9, false, false);
    check(backend, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, 3, false, false);
    check(backend, GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_1, 1, false, false);
    check(backend, GGML_TYPE_F16, GGML_TYPE_F16, 1, false, false, 256, 16);
    check(backend, GGML_TYPE_F16, GGML_TYPE_F16, 5, true, false, 256, 32, 2);
    ggml_backend_free(backend);
}
