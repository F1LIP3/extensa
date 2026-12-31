#include "extensa/core/assert.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/mistral5/engine.hpp"
#include "extensa/ops/gemm_blackwell_mxfp4.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <string_view>

namespace extensa::models::mistral5 {
struct MtpEngineTest {
    static bool force(Mistral5Engine& e, std::span<const int32_t> window, std::vector<int32_t>& out, std::string& err) {
        return e.verify(window, {}, {}, out, err);
    }
    static bool run_verify_batch_logits(Mistral5Engine& e, std::span<const int32_t> window,
                                        std::vector<float>& out_all_rows, std::string& err) {
        e.verifying_ = true;
        const bool ok = e.run(window, /*logits=*/true, err);
        e.verifying_ = false;
        if (!ok)
            return false;
        out_all_rows.resize(window.size() * e.cfg_.vocab_size);
        return cuda_copy_d2h_async(out_all_rows.data(), e.device_logits_, out_all_rows.size() * sizeof(float),
                                   e.stream_, err) &&
               e.finish_sync(err);
    }
    static std::vector<uint8_t> cache(Mistral5Engine& e, uint32_t rows) {
        std::string err;
        const auto kv = e.mtp_kv_view();
        const auto idx = e.mtp_idx_view();
        const uint32_t kv_row_bytes = (kv.format == kernels::DsaKvFormat::Bf16_1024) ? 1024u : 528u;
        const uint8_t* kv_ptr = kv.contiguous ? kv.contiguous : e.mtp_.kv.contiguous;
        const uint8_t* idx_ptr = idx.contiguous ? idx.contiguous : e.mtp_.index.contiguous;
        EXTENSA_ASSERT(kv_ptr != nullptr && idx_ptr != nullptr);
        std::vector<uint8_t> bytes(size_t(rows) * (kv_row_bytes + 132u));
        EXTENSA_ASSERT_MSG(cuda_stream_sync(e.stream_, err) &&
                               cuda_copy_d2h(bytes.data(), kv_ptr, size_t(rows) * kv_row_bytes, err) &&
                               cuda_copy_d2h(bytes.data() + size_t(rows) * kv_row_bytes, idx_ptr,
                                             size_t(rows) * 132u, err),
                           err.c_str());
        return bytes;
    }
    static void keys(Mistral5Engine& e, int32_t token) {
        std::string err;
        const auto kv = e.mtp_kv_view();
        const auto idx = e.mtp_idx_view();
        const uint32_t kv_row_bytes = (kv.format == kernels::DsaKvFormat::Bf16_1024) ? 1024u : 528u;
        uint8_t* kv_ptr = kv.contiguous ? kv.contiguous : e.mtp_.kv.contiguous;
        uint8_t* idx_ptr = idx.contiguous ? idx.contiguous : e.mtp_.index.contiguous;
        EXTENSA_ASSERT(kv_ptr != nullptr && idx_ptr != nullptr);
        auto pos = e.current_pos() - 1;
        EXTENSA_ASSERT_MSG(e.mtp_step(token, pos, e.last_hidden_, MtpStepMode::FullDraft, err), err.c_str());
        auto full = cache(e, pos + 1);
        EXTENSA_ASSERT_MSG(cuda_memset_zero_async(kv_ptr + size_t(pos) * kv_row_bytes, kv_row_bytes, e.stream_, err) &&
                               cuda_memset_zero_async(idx_ptr + size_t(pos) * 132u, 132u, e.stream_, err) &&
                               e.mtp_step(token, pos, e.last_hidden_, MtpStepMode::KeysOnly, err),
                           err.c_str());
        EXTENSA_ASSERT(full == cache(e, pos + 1));
    }
    static void verify_s2_packing(const Mistral5Engine& e) {
        EXTENSA_ASSERT(e.plan_.dense_mode == DenseQuantMode::SelectiveS2);
        EXTENSA_ASSERT(e.blocks_.size() == 3u);
        // Block 0: GDP (qkv_gate RHT-128 NVFP4, wo Q6_256) + Dense FFN (w1 RHT-128 NVFP4, w2 Q6_1024).
        EXTENSA_ASSERT(e.blocks_[0].qkv_gate.nvfp4.data != nullptr && e.blocks_[0].qkv_gate.rht128);
        EXTENSA_ASSERT(e.blocks_[0].wo.q6_256.blocks != nullptr && !e.blocks_[0].wo.rht128);
        EXTENSA_ASSERT(e.blocks_[0].w1.nvfp4.data != nullptr && e.blocks_[0].w1.rht128);
        EXTENSA_ASSERT(e.blocks_[0].w2.q6.blocks != nullptr && !e.blocks_[0].w2.rht128);
        // Block 2: DSA (wq/wk/wv RHT-128 NVFP4, wo Q6_1024) + MoE (down Q6_1024, up Q6_256, shared w1 RHT-128, w2 Q6_256).
        EXTENSA_ASSERT(e.blocks_[2].wq.nvfp4.data != nullptr && e.blocks_[2].wq.rht128);
        EXTENSA_ASSERT(e.blocks_[2].wk.nvfp4.data != nullptr && e.blocks_[2].wk.rht128);
        EXTENSA_ASSERT(e.blocks_[2].wv.nvfp4.data != nullptr && e.blocks_[2].wv.rht128);
        EXTENSA_ASSERT(e.blocks_[2].wo.q6.blocks != nullptr && !e.blocks_[2].wo.rht128);
        EXTENSA_ASSERT(e.blocks_[2].down.q6.blocks != nullptr && !e.blocks_[2].down.rht128);
        EXTENSA_ASSERT(e.blocks_[2].up.q6_256.blocks != nullptr && !e.blocks_[2].up.rht128);
        EXTENSA_ASSERT(e.blocks_[2].up_exact == nullptr);
        EXTENSA_ASSERT(e.blocks_[2].w1.nvfp4.data != nullptr && e.blocks_[2].w1.rht128);
        EXTENSA_ASSERT(e.blocks_[2].w2.q6_256.blocks != nullptr && !e.blocks_[2].w2.rht128);
        EXTENSA_ASSERT(e.head_.q6.blocks != nullptr && !e.head_.rht128);
    }
    static void verify_s3_packing(const Mistral5Engine& e) {
        EXTENSA_ASSERT(e.plan_.dense_mode == DenseQuantMode::SelectiveS3);
        EXTENSA_ASSERT(e.blocks_.size() == 3u);
        // S3 puts unrotated NVFP4 on {shared.w2, dense.w2, gdp.wo} while keeping routed_expert_down_proj in Q6_32.
        EXTENSA_ASSERT(e.blocks_[0].wo.nvfp4.data != nullptr && !e.blocks_[0].wo.rht128);
        EXTENSA_ASSERT(e.blocks_[0].w2.nvfp4.data != nullptr && !e.blocks_[0].w2.rht128);
        EXTENSA_ASSERT(e.blocks_[2].down.q6.blocks != nullptr && !e.blocks_[2].down.rht128);
        EXTENSA_ASSERT(e.blocks_[2].w2.nvfp4.data != nullptr && !e.blocks_[2].w2.rht128);
        EXTENSA_ASSERT(e.blocks_[2].wo.q6.blocks != nullptr && !e.blocks_[2].wo.rht128);
        EXTENSA_ASSERT(e.blocks_[2].up.q6_256.blocks != nullptr && !e.blocks_[2].up.rht128);
        EXTENSA_ASSERT(e.head_.q6.blocks != nullptr && !e.head_.rht128);
    }
    static bool kv_pager_active(const Mistral5Engine& e) { return e.kv_pager_active_; }
    static Mistral5KvPager& kv_pager(Mistral5Engine& e) { return e.kv_pager_; }
    static bool ensure_kv_pages_for(Mistral5Engine& e, uint32_t needed_tokens, std::string& err) {
        return e.ensure_kv_pages_for(needed_tokens, err);
    }
    static kernels::DsaKvView block_kv_view(const Mistral5Engine& e, size_t block_idx, uint32_t dsa_idx) {
        return e.block_kv_view(e.blocks_[block_idx], dsa_idx);
    }
    static bool sync_stream(Mistral5Engine& e, std::string& err) { return cuda_stream_sync(e.stream_, err); }
    static bool mtp_hot_quant_active(const Mistral5Engine& e) { return e.mtp_hot_quant_active_; }
    static const MtpHotExpertPlan& mtp_hot_plan(const Mistral5Engine& e) { return e.mtp_hot_plan_; }
    static int8_t dflash2_block_tap_slot(const Mistral5Engine& e, size_t blk) { return e.dflash2_block_tap_slot_[blk]; }
    static int8_t dflash2_final_tap_slot(const Mistral5Engine& e) { return e.dflash2_final_tap_slot_; }
    static uint64_t dflash2_ring_bytes(const Mistral5Engine& e) {
        return e.dflash2_ ? e.dflash2_->ring_checkpoint_bytes() : 0ull;
    }
    static bool capture_dflash_ring(Mistral5Engine& e, std::vector<uint8_t>& out, std::string& err) {
        return e.capture_dflash_ring_host(out, err);
    }
    static bool restore_dflash_ring(Mistral5Engine& e, const std::vector<uint8_t>& data, std::string& err) {
        return e.restore_dflash_ring_host(data.data(), data.size(), err);
    }
    static void seed_dflash2_cost_priors(Mistral5Engine& e) {
        // Synthetic 5-block target runs faster than 2-layer DFlash2 (~0.5ms vs ~1.0ms); seed realistic
        // cost priors so SpecCostModel consistently exercises full B=8 verify_dflash2() without timing jitter.
        for (auto* cm : {&e.spec_cost_greedy_, &e.spec_cost_stoch_}) {
            cm->reset_all();
            cm->configure_hybrid_tier(/*draft_ms=*/0.0f, /*gpu_fixed_ms=*/20.0f, /*gpu_var_ms=*/0.0f,
                                      /*cpu_unit_ms=*/0.0f, /*shadow_ms=*/20.0f);
        }
    }
    static void verify_run_prepared_preserves_ws_w(Mistral5Engine& e, uint32_t count, bool expect_s3_nvfp4,
                                                   bool expect_mxfp8) {
        EXTENSA_ASSERT(count >= 1u && count <= e.chunk_);
        EXTENSA_ASSERT(e.ws_w_ != nullptr && e.ws_elements_ > 0ull);
        EXTENSA_ASSERT(e.blocks_.size() >= 3u);
        std::string err;
        const uint64_t ws_w_bytes = 2ull * e.ws_elements_;
        const uint64_t ws_x_bytes = 2ull * e.ws_x_elements_;
        const std::vector<uint8_t> w_canary(ws_w_bytes, 0xA5u);
        const std::vector<uint8_t> x_canary(ws_x_bytes, 0x5Au);
        std::vector<uint8_t> w_readback(ws_w_bytes);
        std::vector<uint8_t> x_readback(ws_x_bytes);

        // Seed deterministic non-trivial activations with outliers across x_, out_, and hidden_.
        const uint32_t dim = e.cfg_.dim;
        std::mt19937 rng(4136u + count);
        std::normal_distribution<float> dist(0.0f, 0.75f);
        std::vector<float> h_x(static_cast<size_t>(count) * dim);
        for (size_t i = 0u; i < h_x.size(); ++i)
            h_x[i] = dist(rng);
        for (uint32_t r = 0u; r < count; ++r)
            h_x[static_cast<size_t>(r) * dim + ((r * 19u) % dim)] = (r & 1u) ? 11.5f : -12.0f;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(e.x_, h_x.data(), h_x.size() * sizeof(float), err) &&
                               cuda_copy_h2d(e.out_, h_x.data(), h_x.size() * sizeof(float), err) &&
                               cuda_copy_h2d(e.hidden_, h_x.data(), h_x.size() * sizeof(float), err),
                           err.c_str());

        auto check_output = [](const std::vector<float>& got, const std::vector<float>& ref, double min_cos,
                               float max_abs_tol, float max_rel_tol = 0.0f) {
            EXTENSA_ASSERT(got.size() == ref.size() && !got.empty());
            double dot = 0.0, ng = 0.0, nr = 0.0;
            float max_abs = 0.0f;
            float max_ref = 0.0f;
            for (size_t i = 0u; i < got.size(); ++i) {
                EXTENSA_ASSERT(std::isfinite(got[i]) && std::isfinite(ref[i]));
                dot += static_cast<double>(got[i]) * static_cast<double>(ref[i]);
                ng += static_cast<double>(got[i]) * static_cast<double>(got[i]);
                nr += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
                max_abs = std::max(max_abs, std::abs(got[i] - ref[i]));
                max_ref = std::max(max_ref, std::abs(ref[i]));
            }
            const double cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 0.0;
            const float eff_tol = std::max(max_abs_tol, max_rel_tol * max_ref);
            EXTENSA_ASSERT(cos_sim >= min_cos && max_abs <= eff_tol);
        };

        auto compute_b1_ref = [&](const Mistral5Engine::Matrix& w, const float* x_dev, float* y_dev,
                                  uint32_t rows_cnt, std::vector<float>& out_ref) {
            out_ref.resize(static_cast<size_t>(rows_cnt) * w.rows);
            for (uint32_t r = 0u; r < rows_cnt; ++r) {
                EXTENSA_ASSERT_MSG(
                    e.linear(w, x_dev + static_cast<size_t>(r) * w.cols, y_dev + static_cast<size_t>(r) * w.rows, 1u,
                             err),
                    err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_sync(e.stream_, err) &&
                                   cuda_copy_d2h(out_ref.data(), y_dev, out_ref.size() * sizeof(float), err),
                               err.c_str());
        };

        auto check_fallback = [&](const Mistral5Engine::Matrix& w, const float* x_dev, float* y_dev,
                                  uint32_t rows_cnt, bool prerotate_x_rht, bool protect_ws_x) {
            std::vector<float> y_ref;
            compute_b1_ref(w, x_dev, y_dev, rows_cnt, y_ref);

            const float* call_x = x_dev;
            if (prerotate_x_rht && w.rht128) {
                EXTENSA_ASSERT(e.x_rht_ != nullptr);
                EXTENSA_ASSERT_MSG(extensa::ops::rht128_rotate_f32(x_dev, e.x_rht_, rows_cnt, w.cols, e.stream_, err),
                                   err.c_str());
                call_x = e.x_rht_;
            }

            EXTENSA_ASSERT_MSG(cuda_stream_sync(e.stream_, err) &&
                                   cuda_copy_h2d(e.ws_w_, w_canary.data(), ws_w_bytes, err) &&
                                   cuda_memset_zero(y_dev, static_cast<uint64_t>(rows_cnt) * w.rows * sizeof(float),
                                                    err),
                               err.c_str());
            const uint8_t* x_fp8 = nullptr;
            const float* x_sc = nullptr;
            if (protect_ws_x) {
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(e.ws_x_, x_canary.data(), ws_x_bytes, err), err.c_str());
                x_fp8 = reinterpret_cast<const uint8_t*>(e.ws_x_);
                x_sc = e.ws_x_sc_;
            }

            Mistral5Engine::PreparedMatrix pm{};
            pm.rows = w.rows;
            pm.cols = w.cols;
            pm.rht128 = w.rht128;
            pm.fallback = &w;
            EXTENSA_ASSERT_MSG(e.run_prepared(pm, call_x, y_dev, rows_cnt, err, x_fp8, x_sc, nullptr) &&
                                   cuda_stream_sync(e.stream_, err) &&
                                   cuda_copy_d2h(w_readback.data(), e.ws_w_, ws_w_bytes, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(w_readback == w_canary, "run_prepared fallback clobbered ws_w_ canary!");
            if (protect_ws_x) {
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(x_readback.data(), e.ws_x_, ws_x_bytes, err), err.c_str());
                EXTENSA_ASSERT_MSG(x_readback == x_canary, "run_prepared fallback clobbered ws_x_ canary!");
            }

            std::vector<float> y_got(static_cast<size_t>(rows_cnt) * w.rows);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(y_got.data(), y_dev, y_got.size() * sizeof(float), err), err.c_str());
            if (w.bf != nullptr && !protect_ws_x) {
                // gemm_bf16_batch rounds FP32 activations to BF16 before GEMM vs FP32 exact B=1 ref.
                check_output(y_got, y_ref, 0.999, 0.05f, 0.05f);
            } else {
                check_output(y_got, y_ref, 0.99999, 1e-4f);
            }
        };

        const auto& b0 = e.blocks_[0];
        const auto& b2 = e.blocks_[2];

        if (expect_mxfp8) {
            EXTENSA_ASSERT(b2.wq.mx.data != nullptr);
            check_fallback(b2.wq, e.x_, e.q_, count, false, false);
            check_fallback(b2.wq, e.x_, e.q_, count, false, true);
            return;
        }

        if (expect_s3_nvfp4) {
            EXTENSA_ASSERT(b0.wo.nvfp4.data != nullptr && !b0.wo.rht128);
            EXTENSA_ASSERT(b0.w2.nvfp4.data != nullptr && !b0.w2.rht128);
            check_fallback(b0.wo, e.out_, e.delta_, count, false, false);
            check_fallback(b0.w2, e.hidden_, e.delta_, count, false, true);
            return;
        }

        // 1. S2 direct fallback canary checks across EVERY matrix format (RHT-128 NVFP4, Q6_1024, Q6_256, BF16).
        EXTENSA_ASSERT(b0.qkv_gate.nvfp4.data != nullptr && b0.qkv_gate.rht128);
        EXTENSA_ASSERT(b2.wq.nvfp4.data != nullptr && b2.wq.rht128);
        EXTENSA_ASSERT(b0.w2.q6.blocks != nullptr);
        EXTENSA_ASSERT(b0.wo.q6_256.blocks != nullptr);
        EXTENSA_ASSERT(b0.decay_beta.bf != nullptr);

        for (uint32_t tail_n : {1u, count, 63u}) {
            check_fallback(b0.qkv_gate, e.x_, e.q_, tail_n, false, false);
        }
        check_fallback(b2.wq, e.x_, e.q_, count, false, true);
        check_fallback(b2.wq, e.x_, e.q_, count, true, true);
        check_fallback(b0.w2, e.hidden_, e.delta_, count, false, true);
        check_fallback(b0.wo, e.out_, e.delta_, count, false, true);
        check_fallback(b0.decay_beta, e.x_, e.ab_, count, false, false);
        check_fallback(b0.decay_beta, e.x_, e.ab_, count, false, true);

        // 2. Realistic layer prepare_bulk_matrix() + run_prepared(count=40) hoisting check (DSA + GDP).
        auto check_layer_hoisted_tail = [&](const Mistral5Engine::Matrix& nvfp4_w, const float* x_fp4, float* y_fp4,
                                            const Mistral5Engine::Matrix& hoisted_w, bool hoisted_is_qat,
                                            const float* x_hoist, float* y_hoist) {
            uint64_t cur = 0ull;
            const uint64_t cap = ws_w_bytes;
            Mistral5Engine::PreparedMatrix pm_fp4, pm_hoisted;
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(e.ws_w_, w_canary.data(), ws_w_bytes, err) &&
                                   e.prepare_bulk_matrix(nvfp4_w, true, cur, cap, pm_fp4, err) &&
                                   e.prepare_bulk_matrix(hoisted_w, hoisted_is_qat, cur, cap, pm_hoisted, err) &&
                                   cuda_stream_sync(e.stream_, err),
                               err.c_str());
            if (!e.blas_.is_sm61() && extensa::ops::nvfp4_prefill_w4a4_supported() &&
                extensa::ops::m5_prefill_fp4_dense_enabled()) {
                EXTENSA_ASSERT(pm_fp4.fallback == &nvfp4_w);
                EXTENSA_ASSERT(pm_hoisted.fallback == nullptr && cur > 0ull);
            }
            std::vector<uint8_t> snap(ws_w_bytes);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(snap.data(), e.ws_w_, ws_w_bytes, err), err.c_str());

            std::vector<float> ref_fp4, ref_hoist;
            compute_b1_ref(nvfp4_w, x_fp4, y_fp4, count, ref_fp4);
            compute_b1_ref(hoisted_w, x_hoist, y_hoist, count, ref_hoist);

            EXTENSA_ASSERT_MSG(cuda_memset_zero(y_fp4, static_cast<uint64_t>(count) * nvfp4_w.rows * sizeof(float),
                                                err) &&
                                   cuda_memset_zero(y_hoist,
                                                    static_cast<uint64_t>(count) * hoisted_w.rows * sizeof(float),
                                                    err) &&
                                   e.run_prepared(pm_fp4, x_fp4, y_fp4, count, err) &&
                                   cuda_stream_sync(e.stream_, err) &&
                                   cuda_copy_d2h(w_readback.data(), e.ws_w_, ws_w_bytes, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(w_readback == snap,
                               "run_prepared(nvfp4, count=40) corrupted hoisted sibling matrix in ws_w_!");

            EXTENSA_ASSERT_MSG(e.run_prepared(pm_hoisted, x_hoist, y_hoist, count, err) &&
                                   cuda_stream_sync(e.stream_, err),
                               err.c_str());
            std::vector<float> got_fp4(static_cast<size_t>(count) * nvfp4_w.rows);
            std::vector<float> got_hoist(static_cast<size_t>(count) * hoisted_w.rows);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_fp4.data(), y_fp4, got_fp4.size() * sizeof(float), err) &&
                                   cuda_copy_d2h(got_hoist.data(), y_hoist, got_hoist.size() * sizeof(float), err),
                               err.c_str());
            check_output(got_fp4, ref_fp4, 0.99999, 1e-4f);
            check_output(got_hoist, ref_hoist, 0.985, 0.25f, 0.20f);
        };

        check_layer_hoisted_tail(b2.wq, e.x_, e.q_, b2.wo, true, e.out_, e.delta_);
        check_layer_hoisted_tail(b2.wk, e.x_, e.k_, b2.ik, false, e.x_, e.ik_);
        check_layer_hoisted_tail(b0.qkv_gate, e.x_, e.q_, b0.wo, false, e.out_, e.delta_);
    }
};
} // namespace extensa::models::mistral5
namespace {
using namespace extensa;
using namespace extensa::models::mistral5;
namespace fs = std::filesystem;
constexpr char params[] = R"({
"dim":256,"hidden_dim":512,"vocab_size":256,"max_position_embeddings":2048,
"norm_eps":0.00001,"nope":"nope","unemb_logits_in_fp32":true,"tied_embeddings":false,
"n_layers":5,"hybrid_layer_pattern":"M-M*E","layer_naming_convention":"megatron",
"ffn_type":"squared_relu","squared_relu_tanh_clamp_scale":16,
"gdp":{"n_qk_heads":2,"n_v_heads":2,"qk_head_dim":128,"v_head_dim":64,"num_householder":3,
"conv_kernel_size":4,"output_gate":"mamba2","decay":{"activation":"softplus","lower_bound":null}},
"n_heads":4,"n_kv_heads":1,"head_dim":256,
"dsa":{"topk":8,"n_heads":4,"head_dim":128,"norm_eps":0.000001,"fp8_indexer":true,"fp8_kv_cache":true,
"sharing":["off","off","off","full","off"]},
"moe":{"num_experts":16,"num_experts_per_tok":4,"expert_latent_dim":64,"expert_hidden_dim":128,
"num_shared_experts":1,"routed_scale":3.16,"shortcut_moe_pos1":true,"renorm_strategy":"NORMALIZED_SIGMOID",
"experts_fake_quant":"mxfp4","router_bias_space":"score","use_load_balancing_bias":true,"expert_latent_rms_norm":true},
"residual":{"wide_residual":{"num_residuals":3,"wide_embedding":false,"write_init_scale":1,
"retention":{"init":0.999,"max_forget":0.1}}},
"mtp":{"n_layers":1,"depth":3,"is_moe":true,"shortcut_moe":true,
"dsa":{"topk":8,"n_heads":4,"head_dim":128,"fp8_indexer":true,"fp8_kv_cache":false}},
"quantization":{"qformat_weight":"fp8_e4m3","qscheme_weight":"BLOCK","block_size_in":32,"block_size_out":1,
"use_ue8m0_for_qscales":true,"quantize_attn_projections":true,"quantize_indexer_q_projection":true}
})";

const std::map<std::string, std::pair<int, int>> targets{
    {"layers.3.attention.wq", {1024, 256}},          {"layers.3.attention.wo", {256, 1024}},
    {"layers.3.routed_expert_down_proj", {64, 256}}, {"layers.3.routed_expert_up_proj", {256, 64}},
    {"layers.3.shared_experts.w1", {128, 256}},      {"layers.0.attention.wk", {768, 256}}};
// Offsets in the second GDP block's six-way, head-major in_proj B.
const std::map<std::string, uint32_t> fused_offsets{
    {"layers.2.attention.wq", 0},         {"layers.2.attention.wk", 256},       {"layers.2.attention.wv", 1024},
    {"layers.2.attention.wo_gate", 1408}, {"layers.2.attention.w_decay", 1536}, {"layers.2.attention.w_beta", 1538}};
float sign(uint32_t j) { return ((j * 2654435761u) >> 31) ? 1.f : -1.f; }
void checkpoint(const fs::path& dir, bool q6 = false, bool merged = false) {
    std::string json = params;
    if (q6) {
        json.replace(json.find("256"), 3, "1024");
        json.replace(json.find("true", json.find("\"shortcut_moe\"")), 4, "false");
    }
    std::ofstream(dir / "params.json") << json;
    Mistral5Config cfg;
    std::string err;
    EXTENSA_ASSERT_MSG(load_config(dir.string(), cfg, err), err.c_str());
    CheckpointKeyMap keys(cfg);
    std::map<std::string, CheckpointKeyMap::Entry> sorted(keys.entries().begin(), keys.entries().end());
    std::mt19937 rng(438);
    std::string header = "{";
    std::vector<uint8_t> data;
    for (auto& [name, t] : sorted) {
        auto start = data.size();
        auto module = name.substr(0, name.rfind('.'));
        bool target = !q6 && (targets.contains(module) || fused_offsets.contains(module));
        uint32_t offset = fused_offsets.contains(module) ? fused_offsets.at(module) : 0;
        bool bytes = t.dtype == DType::U8, f32 = t.dtype == DType::F32;
        for (uint32_t j = 0; j < t.rows * std::max(1u, t.cols); j++) {
            if (bytes) {
                data.push_back(name.ends_with("scale") ? 121 : rng() & 255);
                continue;
            }
            float r = (int(rng() % 2001) - 1000) * 0.001f;
            float v = r * 0.016f;
            if (name == "tok_embeddings.weight")
                v = r;
            if (name.ends_with("qscale_weight"))
                v = 1.f / 16384;
            if (name.find("norm") != std::string::npos && name.ends_with("weight"))
                v = 1 + r * 0.05f;
            if (name.find("conv1d") != std::string::npos)
                v = 0.5f * r;
            if (name.ends_with("router_biases"))
                v = j == 0 || j == 9 ? 1.f : 0.f;
            if (target && name.ends_with(".weight")) {
                v = std::round(v * 1024) / 1024;
                if (merged)
                    v += sign(j / t.cols + offset) * sign(j % t.cols) / 16;
            }
            if (target && merged && name.ends_with(".qscale_weight"))
                v = 1.f / 4096;
            uint32_t bits = std::bit_cast<uint32_t>(v);
            for (int byte = f32 ? 0 : 2; byte < 4; byte++)
                data.push_back(static_cast<uint8_t>((bits >> (8 * byte)) & 0xffu));
        }
        if (start)
            header += ",";
        header += "\"" + name + "\":{\"dtype\":\"" +
                  (bytes ? "U8"
                   : f32 ? "F32"
                         : "BF16") +
                  "\",\"shape\":[" + std::to_string(t.rows);
        if (t.cols)
            header += "," + std::to_string(t.cols);
        header += "],\"data_offsets\":[" + std::to_string(start) + "," + std::to_string(data.size()) + "]}";
    }
    header += "}";
    while (header.size() % 8)
        header += " ";
    uint64_t len = header.size();
    std::ofstream f(dir / "consolidated-00001-of-00001.safetensors", std::ios::binary);
    f.write(reinterpret_cast<char*>(&len), 8);
    f << header;
    f.write(reinterpret_cast<char*>(data.data()), data.size());
    f.close();
    EXTENSA_ASSERT(f);
    SafeTensorsArchive ar;
    EXTENSA_ASSERT_MSG(ar.open(dir.string(), err), err.c_str());
    auto inv = validate_checkpoint_tensors(ar, cfg);
    EXTENSA_ASSERT(inv.ok() && inv.mapped_text() == keys.size());
    std::printf("M5 miniature mapped=%zu missing=0 unmapped=0\n", keys.size());
}

struct Env {
    const char* key;
    std::optional<std::string> saved;
    explicit Env(const char* k) : key(k) {
        if (auto v = std::getenv(k))
            saved = v;
    }
    ~Env() {
        if (saved)
            compat::set_env(key, saved->c_str());
        else
            compat::unset_env(key);
    }
};
using Rows = std::vector<std::vector<float>>;
Rows exercise(const fs::path& dir, EngineOptions opt, bool serial) {
    compat::set_env("EXTENSA_M5_SERIAL_MOE", serial ? "1" : "0");
    Mistral5Engine engine;
    std::string err;
    EXTENSA_ASSERT_MSG(engine.init(dir.string(), opt, err), err.c_str());
    auto se = server::bind_serve_engine(&engine);
    EXTENSA_ASSERT(se.valid() && se.max_ctx() == opt.ctx_tokens && !se.has_drafter());
    Rows rows;
    for (uint32_t n : {4, 7, 8, 9, 12}) {
        std::vector<int32_t> ids;
        for (uint32_t j = 0; j < n; j++)
            ids.push_back(13 * j + 7);
        std::vector<float> batched, decoded;
        EXTENSA_ASSERT_MSG(engine.prefill(ids, err) && engine.copy_logits_to_host(batched, err), err.c_str());
        EXTENSA_ASSERT_MSG(engine.prefill({ids.data(), 1}, err), err.c_str());
        for (uint32_t j = 1; j < n; j++)
            EXTENSA_ASSERT_MSG(se.forward_token(ids[j], j + 1 == n, err), err.c_str());
        EXTENSA_ASSERT_MSG(engine.copy_logits_to_host(decoded, err), err.c_str());
        double xx = 0, yy = 0, xy = 0;
        float diff = 0;
        for (size_t j = 0; j < decoded.size(); j++) {
            float x = batched[j], y = decoded[j];
            xx += x * x;
            yy += y * y;
            xy += x * y;
            diff = std::max(diff, std::abs(x - y));
        }
        auto top = [](auto& v) { return std::max_element(v.begin(), v.end()) - v.begin(); };
        double cos = xy / std::sqrt(xx * yy);
        std::printf("M5 slots=%u serial=%d L=%u cos=%.9f max_abs=%.9g top=%td/%td\n", se.active_expert_slots(), serial,
                    n, cos, diff, top(batched), top(decoded));
        EXTENSA_ASSERT(cos > 0.9999 && diff < 0.002f && top(batched) == top(decoded));
        rows.push_back(decoded);
        uint32_t cached = 0;
        int32_t token = -1;
        EXTENSA_ASSERT(se.current_pos() == int32_t(n) && se.prefill_cached(ids, cached, err) && cached == n &&
                       se.sample_next({}, ids, token, err) && token == top(decoded));
    }
    auto stats = se.stats();
    EXTENSA_ASSERT(stats.decode_expert_hits > 0 && ((stats.decode_expert_misses > 0) == (opt.cache_slots < 16)));
    EXTENSA_ASSERT(se.reset(err) && se.current_pos() == 0);
    return rows;
}
void spec_test(const fs::path& dir) {
    Env mtp_bits("EXTENSA_M5_MTP_EXPERT_BITS");
    compat::set_env(mtp_bits.key, "4");
    EngineOptions opt;
    opt.ctx_tokens = 64;
    opt.draft_k = 3;
    opt.min_draft_prob = 0;
    opt.elastic_kv = false;
    Mistral5Engine spec, plain, mirror;
    std::string err;
    EXTENSA_ASSERT_MSG(spec.init(dir.string(), opt, err), err.c_str());
    EXTENSA_ASSERT_MSG(mirror.init(dir.string(), opt, err), err.c_str());
    opt.draft_k = 0;
    EXTENSA_ASSERT_MSG(plain.init(dir.string(), opt, err), err.c_str());
    auto se = server::bind_serve_engine(&spec);
    EXTENSA_ASSERT(se.has_drafter() && spec.active_expert_slots() == 32 && !plain.has_drafter());
    std::vector<int32_t> prompt{7, 20, 33, 46};
    EXTENSA_ASSERT_MSG(spec.prefill(prompt, err) && plain.prefill(prompt, err) && mirror.prefill(prompt, err),
                       err.c_str());
    int32_t anchor = 12;
    std::vector<int32_t> out;
    auto compare = [&] {
        std::vector<float> x, y;
        EXTENSA_ASSERT(spec.current_pos() == plain.current_pos());
        auto rows = spec.current_pos() - 1;
        EXTENSA_ASSERT(MtpEngineTest::cache(spec, rows) == MtpEngineTest::cache(mirror, rows));
        EXTENSA_ASSERT_MSG(spec.copy_logits_to_host(x, err) && plain.copy_logits_to_host(y, err), err.c_str());
        double xx = 0, yy = 0, xy = 0;
        float diff = 0;
        for (size_t j = 0; j < x.size(); ++j) {
            xx += x[j] * x[j];
            yy += y[j] * y[j];
            xy += x[j] * y[j];
            diff = std::max(diff, std::abs(x[j] - y[j]));
        }
        double cos = xy / std::sqrt(xx * yy);
        std::printf("M5 MTP pos=%d emitted=%zu max_abs=%.9g cos=%.10f\n", spec.current_pos(), out.size(), diff, cos);
        EXTENSA_ASSERT(diff < 1e-4 && cos > 0.99999);
        anchor = out.back();
    };
    for (unsigned accept : {0, 1, 2, 3, 0, 1, 2, 3}) {
        MtpEngineTest::keys(spec, anchor);
        std::array<int32_t, 4> window{anchor};
        std::vector<int32_t> expected;
        for (unsigned j = 0; j <= accept; ++j) {
            int32_t next;
            EXTENSA_ASSERT_MSG(mirror.forward_token(window[j], false, err) &&
                                   plain.forward_token(window[j], true, err) && plain.sample_next({}, {}, next, err),
                               err.c_str());
            expected.push_back(next);
            if (j < 3)
                window[j + 1] = (next + (j == accept)) % 256;
        }
        EXTENSA_ASSERT_MSG(MtpEngineTest::force(spec, window, out, err), err.c_str());
        EXTENSA_ASSERT(expected == out);
        compare();
    }
    EXTENSA_ASSERT(se.stats().spec_rounds == 8 && se.stats().spec_drafted == 24 && se.stats().spec_accepted == 12);
    std::vector<int32_t> recent{anchor};
    SamplingParams p;
    for (int round = 0; round < 6; ++round) {
        if (round == 2) {
            p.temperature = 0.8f;
            p.repetition_penalty = 1.1f;
        }
        EXTENSA_ASSERT_MSG(se.speculative_step(anchor, 4, p, recent, out, err), err.c_str());
        for (auto t : out) {
            int32_t next;
            EXTENSA_ASSERT_MSG(mirror.forward_token(anchor, false, err) && plain.forward_token(anchor, true, err) &&
                                   plain.sample_next(p, recent, next, err),
                               err.c_str());
            EXTENSA_ASSERT(t == next);
            recent.push_back(t);
            anchor = t;
        }
        compare();
    }
    EXTENSA_ASSERT(se.stats().spec_drafted == 42);
    std::printf("M5 MTP keys_only and committed KV/indexer rows bit-exact through %d tokens\n", spec.current_pos());
    EXTENSA_ASSERT_MSG(se.speculative_step(anchor, 1, p, recent, out, err) && out.size() == 1, err.c_str());
}

void lora_test(const fs::path& dir) {
    auto adapter = dir / "adapter", merged = dir / "merged";
    EXTENSA_ASSERT(fs::create_directory(adapter) && fs::create_directory(merged));
    checkpoint(merged, false, true);
    std::ofstream(adapter / "adapter_config.json")
        << R"({"peft_type":"LORA","r":1,"lora_alpha":2,"target_modules":["wq","wo","wk","w1","routed_expert_down_proj","routed_expert_up_proj"]})";
    auto modules = targets;
    modules["layers.2.attention.in_proj"] = {1544, 256};
    modules["layers.3.experts.0.w1"] = {128, 64};
    std::vector<float> data;
    std::string header = "{";
    for (auto& [name, shape] : modules) {
        for (bool a : {true, false}) {
            if (data.size())
                header += ",";
            auto start = data.size() * 4;
            int rows = a ? 1 : shape.first, cols = a ? shape.second : 1;
            for (int j = 0; j < rows * cols; ++j)
                data.push_back(sign(j) * 0.25f);
            header += "\"base_model.model." + name + (a ? ".lora_A" : ".lora_B") +
                      ".weight\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(rows) + "," + std::to_string(cols) +
                      "],\"data_offsets\":[" + std::to_string(start) + "," + std::to_string(data.size() * 4) + "]}";
        }
    }
    header += "}";
    while (header.size() % 8)
        header += " ";
    uint64_t len = header.size();
    std::ofstream f(adapter / "adapter_model.safetensors", std::ios::binary);
    f.write(reinterpret_cast<char*>(&len), 8);
    f << header;
    f.write(reinterpret_cast<char*>(data.data()), 4 * data.size());
    f.close();
    EngineOptions opt;
    opt.ctx_tokens = 64;
    opt.draft_k = 0;
    opt.elastic_kv = false;
    opt.dense_mode = DenseQuantMode::AllMxFp8;
    opt.lora_dir = adapter.string();
    opt.lora_scale = 0.5f;
    std::string err;
    Mistral5Engine strict;
    EXTENSA_ASSERT(!strict.init(dir.string(), opt, err) && err.find("routed-expert") != std::string::npos);
    auto eval = [&](auto path) {
        Mistral5Engine engine;
        std::vector<float> row;
        std::vector<int32_t> ids{7, 20, 33, 46, 59, 72, 85, 98, 111};
        std::string error;
        EXTENSA_ASSERT_MSG(engine.init(path.string(), opt, error) && engine.prefill(ids, error) &&
                               engine.copy_logits_to_host(row, error),
                           error.c_str());
        return row;
    };
    opt.lora_partial = true;
    auto actual = eval(dir);
    opt.lora_dir.clear();
    auto gold = eval(merged), base = eval(dir);
    double xx = 0, yy = 0, xy = 0;
    float diff = 0, change = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        xx += actual[i] * actual[i];
        yy += gold[i] * gold[i];
        xy += actual[i] * gold[i];
        diff = std::max(diff, std::abs(actual[i] - gold[i]));
        change = std::max(change, std::abs(actual[i] - base[i]));
    }
    auto top = [](auto& v) { return std::max_element(v.begin(), v.end()) - v.begin(); };
    double cos = xy / std::sqrt(xx * yy);
    std::printf("M5 LoRA cos=%.10f max_abs=%.9g top=%td/%td change=%.9g\n", cos, diff, top(actual), top(gold), change);
    EXTENSA_ASSERT(cos > 0.9999 && top(actual) == top(gold) && change > 0.001f);
    // Compare the FP32 host packer with the existing GPU packer on arbitrary non-dyadic BF16 inputs
    // (catches --use_fast_math div.approx drift vs CPU IEEE division in pack_merged_q6_host).
    std::vector<float> fp(4096);
    std::vector<uint16_t> bf(fp.size());
    for (size_t j = 0; j < fp.size(); ++j) {
        const float raw = (j < 2048)
                              ? float(int((j * 97) % 63) - 31) * std::ldexp(1.f, -int(j / 32 % 5))
                              : std::sin(float(j) * 0.137f) * (0.07f + 0.003f * float((j * 53) % 97));
        bf[j] = static_cast<uint16_t>((std::bit_cast<uint32_t>(raw) + 0x7FFFu +
                                       ((std::bit_cast<uint32_t>(raw) >> 16) & 1u)) >>
                                      16);
        fp[j] = std::bit_cast<float>(static_cast<uint32_t>(bf[j]) << 16);
    }
    VramArena arena;
    EXTENSA_ASSERT(arena.init(16384, err));
    auto src = arena.alloc(8192);
    auto packed = static_cast<uint8_t*>(arena.alloc(3200));
    auto scales = static_cast<float*>(arena.alloc(8));
    std::vector<uint8_t> qb, reference(3200);
    std::vector<float> qs, reference_scales(2);
    Env ceil_env("EXTENSA_Q6_CEIL_SCALE");
    for (const char* mode : {"0", "1"}) {
        compat::set_env(ceil_env.key, mode);
        EXTENSA_ASSERT_MSG(pack_merged_q6(fp, 2, 2048, qb, qs, err) && cuda_copy_h2d(src, bf.data(), 8192, err) &&
                               extensa::ops::quantize_bf16_to_q6_32(src, packed, scales, 2, 2048, err) &&
                               cuda_copy_d2h(reference.data(), packed, 3200, err) &&
                               cuda_copy_d2h(reference_scales.data(), scales, 8, err),
                           err.c_str());
        EXTENSA_ASSERT(qb == reference && qs == reference_scales);
    }
}
constexpr char s2_suite_params[] = R"({
"dim":1024,"hidden_dim":1024,"vocab_size":2048,"max_position_embeddings":16384,
"norm_eps":0.00001,"nope":"nope","unemb_logits_in_fp32":true,"tied_embeddings":false,
"n_layers":5,"hybrid_layer_pattern":"M-M*E","layer_naming_convention":"megatron",
"ffn_type":"squared_relu","squared_relu_tanh_clamp_scale":16,
"gdp":{"n_qk_heads":4,"n_v_heads":4,"qk_head_dim":128,"v_head_dim":64,"num_householder":3,
"conv_kernel_size":4,"output_gate":"mamba2","decay":{"activation":"softplus","lower_bound":null}},
"n_heads":4,"n_kv_heads":1,"head_dim":256,
"dsa":{"topk":8,"n_heads":4,"head_dim":128,"norm_eps":0.000001,"fp8_indexer":true,"fp8_kv_cache":true,
"sharing":["off","off","off","full","off"]},
"moe":{"num_experts":64,"num_experts_per_tok":4,"expert_latent_dim":256,"expert_hidden_dim":512,
"num_shared_experts":1,"routed_scale":3.16,"shortcut_moe_pos1":true,"renorm_strategy":"NORMALIZED_SIGMOID",
"experts_fake_quant":"mxfp4","router_bias_space":"score","use_load_balancing_bias":true,"expert_latent_rms_norm":true},
"residual":{"wide_residual":{"num_residuals":3,"wide_embedding":false,"write_init_scale":1,
"retention":{"init":0.999,"max_forget":0.1}}},
"mtp":{"n_layers":1,"depth":3,"is_moe":true,"shortcut_moe":true,
"dsa":{"topk":8,"n_heads":4,"head_dim":128,"fp8_indexer":true,"fp8_kv_cache":false}},
"quantization":{"qformat_weight":"fp8_e4m3","qscheme_weight":"BLOCK","block_size_in":32,"block_size_out":1,
"use_ue8m0_for_qscales":true,"quantize_attn_projections":true,"quantize_indexer_q_projection":true}
})";

uint16_t round_f32_to_bf16(float f) {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

size_t count_f32_bit_diffs(const float* a, const float* b, size_t n) {
    size_t diffs = 0u;
    for (size_t i = 0u; i < n; ++i) {
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i]))
            ++diffs;
    }
    return diffs;
}

void write_s2_suite_checkpoint(const fs::path& dir) {
    std::ofstream(dir / "params.json") << s2_suite_params;
    Mistral5Config cfg;
    std::string err;
    EXTENSA_ASSERT_MSG(load_config(dir.string(), cfg, err), err.c_str());
    CheckpointKeyMap keys(cfg);
    std::map<std::string, CheckpointKeyMap::Entry> sorted(keys.entries().begin(), keys.entries().end());

    uint32_t rng = 0x5A17C0DEu;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };

    std::string header = "{";
    std::vector<uint8_t> data;
    data.reserve(68ull << 20);
    for (const auto& [name, t] : sorted) {
        const size_t start = data.size();
        const bool is_u8 = (t.dtype == DType::U8);
        const bool is_f32 = (t.dtype == DType::F32);
        const uint64_t count = uint64_t(t.rows) * std::max(1u, t.cols);
        const bool is_scale = name.ends_with("scale");
        const bool is_embed = (name == "tok_embeddings.weight");
        const bool is_qscale = name.ends_with("qscale_weight");
        const bool is_norm = (name.find("norm") != std::string::npos && name.ends_with("weight"));
        const bool is_conv = (name.find("conv1d") != std::string::npos);
        const bool is_rbias = name.ends_with("router_biases");
        const bool is_head = (name == "output.weight");
        const size_t elem_bytes = is_u8 ? 1u : (is_f32 ? 4u : 2u);
        data.resize(start + count * elem_bytes);
        uint8_t* dst = data.data() + start;

        for (uint64_t j = 0; j < count; ++j) {
            if (is_u8) {
                dst[j] = is_scale ? 121u : static_cast<uint8_t>(next_u32() & 255u);
                continue;
            }
            const float r = (int(next_u32() % 2001u) - 1000) * 0.001f;
            float v = r * 0.016f;
            if (is_embed)
                v = r;
            else if (is_head)
                v = r * 0.08f;
            else if (is_qscale)
                v = 1.f / 16384.f;
            else if (is_norm)
                v = 1.f + r * 0.05f;
            else if (is_conv)
                v = 0.5f * r;
            else if (is_rbias)
                v = (j == 0 || j == 1 || j == 20 || j == 40) ? 1.f : 0.f;
            if (is_f32) {
                const uint32_t bits = std::bit_cast<uint32_t>(v);
                std::memcpy(dst + j * 4u, &bits, 4u);
            } else {
                const uint16_t bf = round_f32_to_bf16(v);
                std::memcpy(dst + j * 2u, &bf, 2u);
            }
        }
        if (start)
            header += ",";
        header += "\"" + name + "\":{\"dtype\":\"" + (is_u8 ? "U8" : (is_f32 ? "F32" : "BF16")) + "\",\"shape\":[" +
                  std::to_string(t.rows);
        if (t.cols)
            header += "," + std::to_string(t.cols);
        header += "],\"data_offsets\":[" + std::to_string(start) + "," + std::to_string(data.size()) + "]}";
    }
    header += "}";
    while (header.size() % 8)
        header += " ";
    const uint64_t len = header.size();
    std::ofstream f(dir / "consolidated-00001-of-00001.safetensors", std::ios::binary);
    f.write(reinterpret_cast<const char*>(&len), 8);
    f << header;
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    f.close();
    EXTENSA_ASSERT(f);
    SafeTensorsArchive ar;
    EXTENSA_ASSERT_MSG(ar.open(dir.string(), err), err.c_str());
    const auto inv = validate_checkpoint_tensors(ar, cfg);
    EXTENSA_ASSERT(inv.ok() && inv.mapped_text() == keys.size());
    std::printf("M5 S2 suite checkpoint mapped=%zu missing=0 unmapped=0\n", keys.size());
}

void write_synthetic_tlwu_dflash2(const fs::path& df_dir) {
    EXTENSA_ASSERT(fs::create_directories(df_dir));
    // Synthetic tlwu-schema checkpoint matching s2_suite_params (H=1024, V=2048, "M-M*E" taps [3, 5]).
    constexpr uint32_t kL = 2u, kH = 1024u, kFF = 2048u, kV = 2048u;
    constexpr uint32_t kNQ = 8u, kNKV = 2u, kHD = 128u, kNT = 2u;
    constexpr uint32_t kRank = 256u, kConvG = 16u, kGroups = kH / kConvG;

    const std::string cfg_json = R"({
      "architectures": ["DFlash2DraftModel"],
      "model_type": "qwen3",
      "hidden_size": 1024,
      "intermediate_size": 2048,
      "num_hidden_layers": 2,
      "num_attention_heads": 8,
      "num_key_value_heads": 2,
      "head_dim": 128,
      "rms_norm_eps": 1e-6,
      "rope_theta": 10000.0,
      "vocab_size": 2048,
      "is_causal": true,
      "num_target_layers": 5,
      "sliding_window": 256,
      "dflash_config": {
        "block_size": 16,
        "mask_token_id": 999,
        "target_layer_ids": [3, 5],
        "tap_mode": "readout",
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 32,
        "output_multiplier": 6.0
      }
    })";
    {
        std::ofstream cfg_out(df_dir / "config.json", std::ios::binary);
        cfg_out << cfg_json;
        EXTENSA_ASSERT(cfg_out);
    }

    struct TensorEntry {
        std::string name;
        std::vector<int64_t> shape;
        float scale;
        float bias;
    };
    std::vector<TensorEntry> entries;
    entries.push_back({"fc.weight", {kH, kH * kNT}, 0.04f, 0.0f});
    entries.push_back({"hidden_norm.weight", {kH}, 0.05f, 1.0f});
    entries.push_back({"norm.weight", {kH}, 0.05f, 1.0f});
    entries.push_back({"candidate_selector.hidden_projection.weight", {kRank, kH}, 0.04f, 0.0f});
    entries.push_back({"candidate_selector.predecessor_codebook", {kV, kRank}, 0.05f, 0.0f});
    entries.push_back({"candidate_selector.successor_codebook", {kV, kRank}, 0.05f, 0.0f});
    for (uint32_t l = 0u; l < kL; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        entries.push_back({p + "self_attn.q_proj.weight", {kNQ * kHD, kH}, 0.04f, 0.0f});
        entries.push_back({p + "self_attn.k_proj.weight", {kNKV * kHD, kH}, 0.04f, 0.0f});
        entries.push_back({p + "self_attn.v_proj.weight", {kNKV * kHD, kH}, 0.04f, 0.0f});
        entries.push_back({p + "self_attn.o_proj.weight", {kH, kNQ * kHD}, 0.04f, 0.0f});
        entries.push_back({p + "mlp.gate_proj.weight", {kFF, kH}, 0.04f, 0.0f});
        entries.push_back({p + "mlp.up_proj.weight", {kFF, kH}, 0.04f, 0.0f});
        entries.push_back({p + "mlp.down_proj.weight", {kH, kFF}, 0.04f, 0.0f});
        entries.push_back({p + "attention_conv.kernel_projection.weight", {4u * kGroups, kH}, 0.03f, 0.0f});
        entries.push_back({p + "mlp_conv.kernel_projection.weight", {4u * kGroups, kH}, 0.03f, 0.0f});
        entries.push_back({p + "input_layernorm.weight", {kH}, 0.05f, 1.0f});
        entries.push_back({p + "post_attention_layernorm.weight", {kH}, 0.05f, 1.0f});
        entries.push_back({p + "self_attn.q_norm.weight", {kHD}, 0.05f, 1.0f});
        entries.push_back({p + "self_attn.k_norm.weight", {kHD}, 0.05f, 1.0f});
        entries.push_back({p + "attention_conv.base_kernel", {2, 2, kH}, 0.05f, 0.5f});
        entries.push_back({p + "mlp_conv.base_kernel", {2, 2, kH}, 0.05f, 0.5f});
    }

    uint32_t rng = 0x2026DF20u;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };

    std::string hdr = "{";
    std::vector<uint16_t> payload;
    payload.reserve(24ull << 20);
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        uint64_t numel = 1ull;
        for (int64_t d : e.shape)
            numel *= static_cast<uint64_t>(d);
        const uint64_t byte_off = payload.size() * sizeof(uint16_t);
        const uint64_t byte_len = numel * sizeof(uint16_t);
        const size_t base = payload.size();
        payload.resize(base + numel);
        for (uint64_t j = 0; j < numel; ++j) {
            const float r = (int(next_u32() % 2001u) - 1000) * 0.001f;
            payload[base + j] = round_f32_to_bf16(e.bias + r * e.scale);
        }
        if (i > 0)
            hdr += ",";
        hdr += "\"" + e.name + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < e.shape.size(); ++d) {
            if (d > 0)
                hdr += ",";
            hdr += std::to_string(e.shape[d]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(byte_off) + "," + std::to_string(byte_off + byte_len) + "]}";
    }
    hdr += "}";
    while (hdr.size() % 8)
        hdr += " ";
    const uint64_t hdr_len = hdr.size();
    std::ofstream out(df_dir / "model.safetensors", std::ios::binary);
    out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    out.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size() * sizeof(uint16_t)));
    out.close();
    EXTENSA_ASSERT(out);
}

void s2_rht_q6_256_parity_test(const fs::path& dir) {
    Env serial("EXTENSA_M5_SERIAL_MOE"), dma("EXTENSA_CPU_OFF_ON_FAST_LINK"),
        mtp_bits("EXTENSA_M5_MTP_EXPERT_BITS"), graph("EXTENSA_DECODE_GRAPH");
    compat::set_env(serial.key, "0");
    compat::set_env(dma.key, "1");
    compat::set_env(mtp_bits.key, "4");
    compat::set_env(graph.key, "0");

    std::string err;
    EngineOptions ver_opt;
    ver_opt.ctx_tokens = 128;
    ver_opt.draft_k = 3;
    ver_opt.min_draft_prob = 0.0f;
    ver_opt.dense_mode = DenseQuantMode::SelectiveS2;
    ver_opt.elastic_kv = false;

    EngineOptions ref_opt = ver_opt;
    ref_opt.draft_k = 0;

    Mistral5Engine ver_eng, ref_eng;
    EXTENSA_ASSERT_MSG(ver_eng.init(dir.string(), ver_opt, err), err.c_str());
    EXTENSA_ASSERT_MSG(ref_eng.init(dir.string(), ref_opt, err), err.c_str());
    MtpEngineTest::verify_s2_packing(ver_eng);
    MtpEngineTest::verify_s2_packing(ref_eng);

    // 1. S2 prefill (RHT-128 + Q6_256 + NVFP4 dequant GEMM) vs sequential B=1 decode agreement.
    // Use 4-token prompt so pos + 4 == 8 <= dsa.topk (8): both B=1 and B=4 run identical dense attention order.
    const std::vector<int32_t> prompt{7, 20, 33, 46};
    std::vector<float> pf_logits, dec_logits;
    EXTENSA_ASSERT_MSG(ref_eng.prefill(prompt, err) && ref_eng.copy_logits_to_host(pf_logits, err), err.c_str());
    EXTENSA_ASSERT_MSG(ref_eng.prefill({prompt.data(), 1}, err), err.c_str());
    for (size_t i = 1; i < prompt.size(); ++i)
        EXTENSA_ASSERT_MSG(ref_eng.forward_token(prompt[i], i + 1 == prompt.size(), err), err.c_str());
    EXTENSA_ASSERT_MSG(ref_eng.copy_logits_to_host(dec_logits, err), err.c_str());
    double xx = 0.0, yy = 0.0, xy = 0.0;
    float pf_diff = 0.0f;
    for (size_t i = 0; i < pf_logits.size(); ++i) {
        xx += double(pf_logits[i]) * pf_logits[i];
        yy += double(dec_logits[i]) * dec_logits[i];
        xy += double(pf_logits[i]) * dec_logits[i];
        pf_diff = std::max(pf_diff, std::abs(pf_logits[i] - dec_logits[i]));
    }
    const double pf_cos = xy / std::sqrt(xx * yy);
    const auto argmax = [](const std::vector<float>& v) {
        return int32_t(std::max_element(v.begin(), v.end()) - v.begin());
    };
    EXTENSA_ASSERT(pf_cos > 0.9995 && pf_diff < 0.02f && argmax(pf_logits) == argmax(dec_logits));

    // 2. Strict 0-ULP B=1 vs B=4 forward/verify parity under S2 (RHT-128 NVFP4 + Q6_256 + Q6_1024).
    EXTENSA_ASSERT_MSG(ref_eng.prefill(prompt, err) && ver_eng.prefill(prompt, err), err.c_str());
    int32_t anchor = argmax(pf_logits);
    std::array<int32_t, 4> window{anchor, 0, 0, 0};
    std::vector<int32_t> expected_out;
    std::vector<float> b1_all_rows;
    b1_all_rows.reserve(4u * ref_eng.config().vocab_size);
    for (size_t j = 0; j < 4; ++j) {
        std::vector<float> row;
        EXTENSA_ASSERT_MSG(ref_eng.forward_token(window[j], true, err) && ref_eng.copy_logits_to_host(row, err),
                           err.c_str());
        const int32_t tok = argmax(row);
        expected_out.push_back(tok);
        if (j + 1 < 4)
            window[j + 1] = tok;
        b1_all_rows.insert(b1_all_rows.end(), row.begin(), row.end());
    }

    std::vector<float> b4_all_rows;
    EXTENSA_ASSERT_MSG(MtpEngineTest::run_verify_batch_logits(ver_eng, window, b4_all_rows, err), err.c_str());
    const size_t bit_diffs = count_f32_bit_diffs(b4_all_rows.data(), b1_all_rows.data(), b1_all_rows.size());
    std::printf("M5 S2 B=1 vs B=4 verify parity: pf_cos=%.7f bit_diffs=%zu/%zu\n", pf_cos, bit_diffs,
                b1_all_rows.size());
    EXTENSA_ASSERT(bit_diffs == 0u);

    // 3. Full verify() commit + post-commit next-token 0-ULP parity.
    EXTENSA_ASSERT_MSG(ver_eng.prefill(prompt, err), err.c_str());
    std::vector<int32_t> ver_out;
    EXTENSA_ASSERT_MSG(MtpEngineTest::force(ver_eng, window, ver_out, err), err.c_str());
    EXTENSA_ASSERT(ver_out == expected_out);
    std::vector<float> post_ref, post_ver;
    EXTENSA_ASSERT_MSG(ref_eng.forward_token(expected_out.back(), true, err) &&
                           ref_eng.copy_logits_to_host(post_ref, err) &&
                           ver_eng.forward_token(ver_out.back(), true, err) &&
                           ver_eng.copy_logits_to_host(post_ver, err),
                       err.c_str());
    EXTENSA_ASSERT(count_f32_bit_diffs(post_ref.data(), post_ver.data(), post_ref.size()) == 0u);

    // 4. Verify S3 dense packing & B=1 vs B=4 0-ULP parity as well.
    ver_opt.dense_mode = DenseQuantMode::SelectiveS3;
    ref_opt.dense_mode = DenseQuantMode::SelectiveS3;
    Mistral5Engine s3_ver, s3_ref;
    EXTENSA_ASSERT_MSG(s3_ver.init(dir.string(), ver_opt, err) && s3_ref.init(dir.string(), ref_opt, err), err.c_str());
    MtpEngineTest::verify_s3_packing(s3_ver);
    EXTENSA_ASSERT_MSG(s3_ref.prefill(prompt, err) && s3_ver.prefill(prompt, err), err.c_str());
    std::vector<float> s3_b1, s3_b4;
    s3_b1.reserve(4u * s3_ref.config().vocab_size);
    for (size_t j = 0; j < 4; ++j) {
        std::vector<float> row;
        EXTENSA_ASSERT_MSG(s3_ref.forward_token(window[j], true, err) && s3_ref.copy_logits_to_host(row, err),
                           err.c_str());
        s3_b1.insert(s3_b1.end(), row.begin(), row.end());
    }
    EXTENSA_ASSERT_MSG(MtpEngineTest::run_verify_batch_logits(s3_ver, window, s3_b4, err), err.c_str());
    EXTENSA_ASSERT(count_f32_bit_diffs(s3_b4.data(), s3_b1.data(), s3_b1.size()) == 0u);
    std::printf("[PASS] M5 S2/S3 RHT-128 + Q6_256 forward & 0-ULP B=1 vs B=4 verify parity\n");
}

void run_prepared_wsw_canary_test(const fs::path& dir) {
    Env serial("EXTENSA_M5_SERIAL_MOE"), dma("EXTENSA_CPU_OFF_ON_FAST_LINK"),
        fp4("EXTENSA_M5_PREFILL_FP4"), fp8("EXTENSA_M5_PREFILL_FP8_DENSE"), graph("EXTENSA_DECODE_GRAPH");
    compat::set_env(serial.key, "0");
    compat::set_env(dma.key, "1");
    compat::set_env(fp4.key, "auto");
    compat::set_env(fp8.key, "all");
    compat::set_env(graph.key, "0");

    std::string err;
    EngineOptions opt;
    opt.ctx_tokens = 128;
    opt.chunk_tokens = 64;
    opt.draft_k = 0;
    opt.elastic_kv = false;

    // 1. S2 engine: verify count = 40 (and 1, 63) across NVFP4 RHT-128, Q6_1024, Q6_256, BF16,
    //    plus real prepare_bulk_matrix() hoisted sibling preservation in ws_w_.
    opt.dense_mode = DenseQuantMode::SelectiveS2;
    Mistral5Engine s2_eng;
    EXTENSA_ASSERT_MSG(s2_eng.init(dir.string(), opt, err), err.c_str());
    MtpEngineTest::verify_run_prepared_preserves_ws_w(s2_eng, 40u, /*expect_s3_nvfp4=*/false,
                                                      /*expect_mxfp8=*/false);

    // 2. S3 engine: verify unrotated NVFP4 (row-major gdp.wo & dense.w2) leaves ws_w_ 100% intact.
    opt.dense_mode = DenseQuantMode::SelectiveS3;
    Mistral5Engine s3_eng;
    EXTENSA_ASSERT_MSG(s3_eng.init(dir.string(), opt, err), err.c_str());
    MtpEngineTest::verify_run_prepared_preserves_ws_w(s3_eng, 40u, /*expect_s3_nvfp4=*/true,
                                                      /*expect_mxfp8=*/false);

    // 3. AllMxFp8 engine: verify MXFP8 fallback path leaves ws_w_ and ws_x_ 100% intact.
    opt.dense_mode = DenseQuantMode::AllMxFp8;
    Mistral5Engine mx_eng;
    EXTENSA_ASSERT_MSG(mx_eng.init(dir.string(), opt, err), err.c_str());
    MtpEngineTest::verify_run_prepared_preserves_ws_w(mx_eng, 40u, /*expect_s3_nvfp4=*/false,
                                                      /*expect_mxfp8=*/true);

    // 4. End-to-end 40-token prefill under FP4=dense vs sequential B=1 decode: finite & accurate logits.
    compat::set_env(fp4.key, "dense");
    std::vector<int32_t> prompt40(40u);
    for (uint32_t i = 0u; i < 40u; ++i)
        prompt40[i] = static_cast<int32_t>((i * 37u + 11u) % 2048u);
    std::vector<float> pf_logits, dec_logits;
    EXTENSA_ASSERT_MSG(s2_eng.prefill(prompt40, err) && s2_eng.copy_logits_to_host(pf_logits, err), err.c_str());
    EXTENSA_ASSERT_MSG(s2_eng.prefill({prompt40.data(), 1}, err), err.c_str());
    for (size_t i = 1; i < prompt40.size(); ++i)
        EXTENSA_ASSERT_MSG(s2_eng.forward_token(prompt40[i], i + 1 == prompt40.size(), err), err.c_str());
    EXTENSA_ASSERT_MSG(s2_eng.copy_logits_to_host(dec_logits, err), err.c_str());

    double dot = 0.0, np = 0.0, nd = 0.0;
    for (size_t i = 0; i < pf_logits.size(); ++i) {
        EXTENSA_ASSERT(std::isfinite(pf_logits[i]) && std::isfinite(dec_logits[i]));
        dot += static_cast<double>(pf_logits[i]) * static_cast<double>(dec_logits[i]);
        np += static_cast<double>(pf_logits[i]) * static_cast<double>(pf_logits[i]);
        nd += static_cast<double>(dec_logits[i]) * static_cast<double>(dec_logits[i]);
    }
    const double cos_sim = dot / std::sqrt(np * nd);
    const auto top = [](const std::vector<float>& v) {
        return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
    };
    EXTENSA_ASSERT(cos_sim > 0.999 && top(pf_logits) == top(dec_logits));
    std::printf("[PASS] M5 run_prepared(count=40) ws_w_ canary + all-format fallback + finite logits (cos=%.6f)\n",
                cos_sim);
}

void elastic_kv_paging_test(const fs::path& dir) {
    Env serial("EXTENSA_M5_SERIAL_MOE"), dma("EXTENSA_CPU_OFF_ON_FAST_LINK"),
        bulk("EXTENSA_M5_BULK_PREFILL"), graph("EXTENSA_DECODE_GRAPH");
    compat::set_env(serial.key, "0");
    compat::set_env(dma.key, "1");
    compat::set_env(bulk.key, "0");
    compat::set_env(graph.key, "0");

    std::string err;
    EngineOptions opt;
    opt.ctx_tokens = 12288;
    opt.draft_k = 0;
    opt.dense_mode = DenseQuantMode::SelectiveS2;
    opt.elastic_kv = true;
    opt.cache_slots = 60;  // < 64 experts so all slots are unpinned for tail KV carving

    Mistral5Engine elastic_eng, vram_eng;
    elastic_eng.set_deterministic_prefill(true);
    vram_eng.set_deterministic_prefill(true);
    EXTENSA_ASSERT_MSG(elastic_eng.init(dir.string(), opt, err), err.c_str());
    EXTENSA_ASSERT_MSG(vram_eng.init(dir.string(), opt, err), err.c_str());

    // 1. 0 MiB static KV at startup.
    EXTENSA_ASSERT(MtpEngineTest::kv_pager_active(elastic_eng));
    auto& pager = MtpEngineTest::kv_pager(elastic_eng);
    EXTENSA_ASSERT(pager.allocated_pages() == 0u && pager.stats().carved_expert_slots == 0u);
    EXTENSA_ASSERT(elastic_eng.kv_page_tokens() == kKvPageTokens && elastic_eng.kv_spill_pages() == 0u);

    // 2. Demand-allocate page 0 via ensure_kv_pages_for().
    EXTENSA_ASSERT_MSG(MtpEngineTest::ensure_kv_pages_for(elastic_eng, 1024u, err), err.c_str());
    EXTENSA_ASSERT(pager.allocated_pages() == 1u && pager.stats().carved_expert_slots > 0u);
    EXTENSA_ASSERT(pager.main_kv_residence(0u) == KvPageResidence::Vram);
    EXTENSA_ASSERT(pager.main_idx_residence(0u) == KvPageResidence::Vram);

    // 3. Prefill 1,040 tokens (crosses page 0 -> page 1), shed live page 1 to HostMapped UVA RAM,
    //    and verify live decode attention with has_host_pages == true matches pure-VRAM reference!
    std::vector<int32_t> long_prompt(1040u);
    for (size_t i = 0; i < long_prompt.size(); ++i)
        long_prompt[i] = static_cast<int32_t>(11 + (i * 29u) % 1900u);
    EXTENSA_ASSERT_MSG(elastic_eng.prefill(long_prompt, err) && vram_eng.prefill(long_prompt, err), err.c_str());
    EXTENSA_ASSERT(pager.allocated_pages() >= 2u);
    EXTENSA_ASSERT(pager.main_kv_residence(0u) == KvPageResidence::Vram);
    EXTENSA_ASSERT(pager.main_kv_residence(1u) == KvPageResidence::Vram);

    EXTENSA_ASSERT_MSG(MtpEngineTest::sync_stream(elastic_eng, err), err.c_str());
    bool evicted = false;
    EXTENSA_ASSERT_MSG(pager.shed_one_vram_kv_page_to_host(evicted, err), err.c_str());
    EXTENSA_ASSERT(evicted);
    EXTENSA_ASSERT(pager.main_kv_residence(0u) == KvPageResidence::Vram);
    EXTENSA_ASSERT(pager.main_kv_residence(1u) == KvPageResidence::HostMapped);
    EXTENSA_ASSERT(elastic_eng.kv_spill_pages() == 1u);
    EXTENSA_ASSERT(MtpEngineTest::block_kv_view(elastic_eng, 2u, 0u).has_host_pages);
    EXTENSA_ASSERT(!MtpEngineTest::block_kv_view(vram_eng, 2u, 0u).has_host_pages);

    std::vector<float> logits_spilled, logits_vram;
    EXTENSA_ASSERT_MSG(elastic_eng.forward_token(42, true, err) && elastic_eng.copy_logits_to_host(logits_spilled, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(vram_eng.forward_token(42, true, err) && vram_eng.copy_logits_to_host(logits_vram, err),
                       err.c_str());
    float max_diff = 0.0f;
    for (size_t i = 0; i < logits_spilled.size(); ++i)
        max_diff = std::max(max_diff, std::abs(logits_spilled[i] - logits_vram[i]));
    EXTENSA_ASSERT(max_diff < 1e-4f);

    // 4. Demand-allocate up to 10 pages (10,240 tokens): Indexer K stays VRAM, sink page 0 stays VRAM,
    //    older pages spill cleanly to HostMapped, and reset() reclaims 100% of carved expert slots.
    EXTENSA_ASSERT_MSG(MtpEngineTest::ensure_kv_pages_for(elastic_eng, 10240u, err), err.c_str());
    EXTENSA_ASSERT(pager.allocated_pages() == 10u);
    EXTENSA_ASSERT(pager.stats().vram_idx_pages == 10u);
    EXTENSA_ASSERT(pager.main_kv_residence(0u) == KvPageResidence::Vram);
    EXTENSA_ASSERT(elastic_eng.kv_spill_pages() >= 1u);
    EXTENSA_ASSERT_MSG(elastic_eng.reset(err), err.c_str());
    EXTENSA_ASSERT(pager.allocated_pages() == 0u && pager.stats().carved_expert_slots == 0u &&
                   elastic_eng.kv_spill_pages() == 0u);

    // On <= 10 GiB GPUs (W_hot == 8), also exercise natural sliding-window eviction without manual shed.
    if (elastic_eng.kv_vram_cap_pages() <= 8u) {
        const uint32_t target_pages = elastic_eng.kv_vram_cap_pages() + 2u;
        EXTENSA_ASSERT_MSG(MtpEngineTest::ensure_kv_pages_for(elastic_eng, target_pages * kKvPageTokens, err),
                           err.c_str());
        EXTENSA_ASSERT(pager.allocated_pages() == target_pages);
        EXTENSA_ASSERT(pager.main_kv_residence(0u) == KvPageResidence::Vram);
        EXTENSA_ASSERT(elastic_eng.kv_spill_pages() >= 2u);
        EXTENSA_ASSERT_MSG(elastic_eng.reset(err), err.c_str());
        EXTENSA_ASSERT(pager.stats().carved_expert_slots == 0u);
    }
    std::printf("[PASS] M5 elastic KV paging (0 MiB boot, live UVA host spillover max_diff=%.3g, 100%% slot reclaim)\n",
                max_diff);
}

void radix_prefix_cache_test(const fs::path& dir) {
    Env serial("EXTENSA_M5_SERIAL_MOE"), dma("EXTENSA_CPU_OFF_ON_FAST_LINK"),
        bulk("EXTENSA_M5_BULK_PREFILL"), graph("EXTENSA_DECODE_GRAPH");
    compat::set_env(serial.key, "0");
    compat::set_env(dma.key, "1");
    compat::set_env(bulk.key, "0");
    compat::set_env(graph.key, "0");

    const fs::path pc_dir = dir / "radix-prefix-cache";
    EXTENSA_ASSERT(fs::create_directories(pc_dir));

    std::vector<int32_t> prefix(320u);  // 5 * 64 = exact chunk boundary & >= min_materialize_tokens (256)
    for (size_t i = 0; i < prefix.size(); ++i)
        prefix[i] = static_cast<int32_t>(10 + (i * 17u) % 1000u);
    std::vector<int32_t> prompt_a = prefix, prompt_b = prefix;
    for (size_t i = 0; i < 64u; ++i) {
        prompt_a.push_back(static_cast<int32_t>(1100u + (i * 7u) % 300u));
        prompt_b.push_back(static_cast<int32_t>(1500u + (i * 11u) % 300u));
    }
    std::vector<int32_t> prompt_b_ext = prompt_b;
    for (size_t i = 0; i < 16u; ++i)
        prompt_b_ext.push_back(static_cast<int32_t>(1850u + i));

    std::string err;
    constexpr uint64_t kModelFp = 0x5A5A123498765432ull;
    EngineOptions ref_opt;
    ref_opt.ctx_tokens = 2048;
    ref_opt.chunk_tokens = 64;
    ref_opt.draft_k = 0;
    ref_opt.dense_mode = DenseQuantMode::SelectiveS2;
    ref_opt.elastic_kv = true;
    ref_opt.cache_slots = 60;

    // 1. Clean cold baselines on a fresh reference engine.
    std::vector<float> gold_b, gold_b_ext;
    {
        Mistral5Engine ref_eng;
        ref_eng.set_deterministic_prefill(true);
        EXTENSA_ASSERT_MSG(ref_eng.init(dir.string(), ref_opt, err), err.c_str());
        EXTENSA_ASSERT_MSG(ref_eng.prefill(prompt_b, err) && ref_eng.copy_logits_to_host(gold_b, err), err.c_str());
        EXTENSA_ASSERT_MSG(ref_eng.prefill(prompt_b_ext, err) && ref_eng.copy_logits_to_host(gold_b_ext, err),
                           err.c_str());
    }

    // 2. Radix RAM prefix cache hit/restore on branching prompts -> bit-exact logits.
    EngineOptions cache_opt = ref_opt;
    cache_opt.prefix_cache_opts.dir = pc_dir.string();
    cache_opt.prefix_cache_opts.disk_budget_bytes = 64ull << 20;
    cache_opt.prefix_cache_opts.min_persist_tokens = 256u;
    cache_opt.prefix_cache_opts.min_free_disk_bytes = 0ull;
    cache_opt.prefix_cache_opts.write_mode = DiskPrefixCacheWriteMode::Lazy;
    cache_opt.prefix_cache_ram_bytes = 128ull << 20;

    {
        Mistral5Engine eng;
        eng.set_deterministic_prefill(true);
        EXTENSA_ASSERT_MSG(eng.init(dir.string(), cache_opt, err), err.c_str());
        EXTENSA_ASSERT_MSG(eng.configure_prefix_cache(cache_opt.prefix_cache_opts, kModelFp, err), err.c_str());

        auto se = server::bind_serve_engine(&eng);
        EXTENSA_ASSERT(se.supports_idle_compact());
        EXTENSA_ASSERT(se.stats().kv_page_tokens == kKvPageTokens);
        EXTENSA_ASSERT(se.stats().kv_vram_cap_pages.has_value());

        uint32_t cached_a = 0u, cached_b = 0u;
        EXTENSA_ASSERT_MSG(eng.prefill_cached(prompt_a, cached_a, err, /*sys_prefix_hint=*/320u), err.c_str());
        EXTENSA_ASSERT_MSG(eng.prefill_cached(prompt_b, cached_b, err, /*sys_prefix_hint=*/320u), err.c_str());
        EXTENSA_ASSERT(cached_b == 320u);
        EXTENSA_ASSERT(se.stats().radix.hits >= 1u);

        std::vector<float> restored_b;
        EXTENSA_ASSERT_MSG(eng.copy_logits_to_host(restored_b, err), err.c_str());
        EXTENSA_ASSERT(count_f32_bit_diffs(restored_b.data(), gold_b.data(), gold_b.size()) == 0u);

        // Flush active leaf (prompt_b, 384 tokens) to v3 NVMe disk prefix cache on idle-sleep.
        EXTENSA_ASSERT_MSG(eng.flush_prefix_cache_for_sleep(err), err.c_str());
    }

    // 3. Cold restart restore from NVMe v3 disk cache -> bit-exact logits + compact_prefix facade check.
    {
        Mistral5Engine woken;
        woken.set_deterministic_prefill(true);
        EXTENSA_ASSERT_MSG(woken.init(dir.string(), cache_opt, err), err.c_str());
        EXTENSA_ASSERT_MSG(woken.configure_prefix_cache(cache_opt.prefix_cache_opts, kModelFp, err), err.c_str());

        uint32_t cached_disk = 0u;
        EXTENSA_ASSERT_MSG(woken.prefill_cached(prompt_b_ext, cached_disk, err, /*sys_prefix_hint=*/320u), err.c_str());
        EXTENSA_ASSERT(cached_disk == 384u);
        EXTENSA_ASSERT(woken.radix_cache_stats().disk_hits >= 1u);

        std::vector<float> disk_b_ext;
        EXTENSA_ASSERT_MSG(woken.copy_logits_to_host(disk_b_ext, err), err.c_str());
        EXTENSA_ASSERT(count_f32_bit_diffs(disk_b_ext.data(), gold_b_ext.data(), gold_b_ext.size()) == 0u);

        auto se_woken = server::bind_serve_engine(&woken);
        EXTENSA_ASSERT(se_woken.supports_idle_compact());
        bool dirty = false;
        const std::vector<int32_t> compact_suf{1700, 1701, 1702, 1703};
        const auto cst = se_woken.compact_prefix(prefix, compact_suf, {}, dirty, err);
        EXTENSA_ASSERT(cst != server::CompactPrefixStatus::Error);
    }
    std::printf("[PASS] M5 Radix prefix cache RAM + NVMe sleep/wake restore bit-exact logits\n");
}

void hot_k_q2_mtp_parity_test(const fs::path& dir) {
    Env serial("EXTENSA_M5_SERIAL_MOE"), dma("EXTENSA_CPU_OFF_ON_FAST_LINK"),
        mtp_bits("EXTENSA_M5_MTP_EXPERT_BITS"), mtp_hot_k("EXTENSA_M5_MTP_HOT_K"),
        suffix_env("EXTENSA_M5_SUFFIX_DRAFT"), graph("EXTENSA_DECODE_GRAPH");
    compat::set_env(serial.key, "0");
    compat::set_env(dma.key, "1");
    compat::set_env(suffix_env.key, "0");
    compat::set_env(graph.key, "0");

    auto run_bits = [&](const char* bits_str, MtpExpertQuantFormat expected_fmt, int greedy_rounds, int stoch_rounds) {
        compat::set_env(mtp_bits.key, bits_str);
        compat::set_env(mtp_hot_k.key, "16");  // 16/64 hot Q2/Q3 experts pinned; 48 cold skipped on-device

        std::string err;
        EngineOptions opt;
        opt.ctx_tokens = 128;
        opt.draft_k = 3;
        opt.min_draft_prob = 0.0f;
        opt.dense_mode = DenseQuantMode::SelectiveS2;
        opt.elastic_kv = false;

        EngineOptions plain_opt = opt;
        plain_opt.draft_k = 0;

        Mistral5Engine mtp_eng, plain_eng;
        EXTENSA_ASSERT_MSG(mtp_eng.init(dir.string(), opt, err), err.c_str());
        EXTENSA_ASSERT_MSG(plain_eng.init(dir.string(), plain_opt, err), err.c_str());

        EXTENSA_ASSERT(mtp_eng.has_drafter() && !mtp_eng.dflash2_active());
        EXTENSA_ASSERT(MtpEngineTest::mtp_hot_quant_active(mtp_eng));
        EXTENSA_ASSERT(MtpEngineTest::mtp_hot_plan(mtp_eng).format == expected_fmt);
        EXTENSA_ASSERT(MtpEngineTest::mtp_hot_plan(mtp_eng).hot_k == 16u);

        auto se = server::bind_serve_engine(&mtp_eng);
        se.spec_label = mtp_eng.dflash2_active() ? "dflash2" : "mtp";
        EXTENSA_ASSERT(std::string_view(se.spec_label) == "mtp");

        const std::vector<int32_t> prompt{7, 20, 33, 46, 59, 72};
        EXTENSA_ASSERT_MSG(mtp_eng.prefill(prompt, err) && plain_eng.prefill(prompt, err), err.c_str());

        SamplingParams p{};
        int32_t anchor = -1, plain_anchor = -1;
        EXTENSA_ASSERT_MSG(mtp_eng.sample_next(p, {}, anchor, err) && plain_eng.sample_next(p, {}, plain_anchor, err),
                           err.c_str());
        EXTENSA_ASSERT(anchor == plain_anchor);

        std::vector<int32_t> recent{anchor};
        std::vector<int32_t> emitted;
        for (int round = 0; round < greedy_rounds + stoch_rounds; ++round) {
            if (round == greedy_rounds) {
                p.temperature = 0.8f;
                p.top_p = 0.95f;
                p.seed = 42ull;
            }
            EXTENSA_ASSERT_MSG(se.speculative_step(anchor, 8, p, recent, emitted, err), err.c_str());
            EXTENSA_ASSERT(!emitted.empty());
            for (int32_t t : emitted) {
                int32_t expected_t = -1;
                EXTENSA_ASSERT_MSG(plain_eng.forward_token(anchor, true, err) &&
                                       plain_eng.sample_next(p, recent, expected_t, err),
                                   err.c_str());
                EXTENSA_ASSERT(t == expected_t);
                recent.push_back(t);
                anchor = t;
            }
        }
        EXTENSA_ASSERT(mtp_eng.current_pos() == plain_eng.current_pos());
        EXTENSA_ASSERT(se.stats().spec_rounds >= static_cast<uint64_t>(greedy_rounds + stoch_rounds));
        EXTENSA_ASSERT(se.stats().spec_drafted > 0u);
    };

    run_bits("2", MtpExpertQuantFormat::Q2_32, 10, 6);
    run_bits("3", MtpExpertQuantFormat::Q3_32, 4, 0);
    std::printf("[PASS] M5 Hot-K Q2/Q3 MTP lossless parity (T=0 + T=0.8, hot_k=16/64)\n");
}

void dflash2_tlwu_parity_test(const fs::path& dir) {
    Env serial("EXTENSA_M5_SERIAL_MOE"), dma("EXTENSA_CPU_OFF_ON_FAST_LINK"),
        suffix_env("EXTENSA_M5_SUFFIX_DRAFT"), graph("EXTENSA_DECODE_GRAPH");
    compat::set_env(serial.key, "0");
    compat::set_env(dma.key, "1");
    compat::set_env(suffix_env.key, "0");
    compat::set_env(graph.key, "0");

    const fs::path df_dir = dir / "dflash2-tlwu-synth";
    write_synthetic_tlwu_dflash2(df_dir);

    // 1. Verify DrafterKind detection and tap-point mapping on synthetic tlwu schema.
    std::string err;
    kit::DrafterDetection det{};
    EXTENSA_ASSERT_MSG(kit::detect_drafter_kind(df_dir.string(), det, err), err.c_str());
    EXTENSA_ASSERT(det.kind == kit::DrafterKind::Mistral5DFlash2);
    std::vector<kit::Mistral5TapPoint> taps;
    EXTENSA_ASSERT_MSG(kit::resolve_mistral5_tap_points(det.dflash2, "M-M*E", taps, err), err.c_str());
    EXTENSA_ASSERT(taps.size() == 2u && taps[0].source == kit::Mistral5TapSource::BlockMixerInput &&
                   taps[0].block_idx == 2u && taps[1].source == kit::Mistral5TapSource::FinalTrunk);

    // 2. Warn-and-continue fallback when --dflash is missing or --dense-mode native lacks Q6 lm_head (STABILITY.md).
    {
        EngineOptions bad_opt;
        bad_opt.ctx_tokens = 128;
        bad_opt.draft_k = 0;
        bad_opt.dense_mode = DenseQuantMode::SelectiveS2;
        bad_opt.dflash_dir = (dir / "nonexistent-dflash").string();
        bad_opt.elastic_kv = false;
        Mistral5Engine fallback;
        EXTENSA_ASSERT_MSG(fallback.init(dir.string(), bad_opt, err), err.c_str());
        EXTENSA_ASSERT(!fallback.dflash2_active());

        bad_opt.dflash_dir = df_dir.string();
        bad_opt.dense_mode = DenseQuantMode::CheckpointNative;
        Mistral5Engine native_fallback;
        EXTENSA_ASSERT_MSG(native_fallback.init(dir.string(), bad_opt, err), err.c_str());
        EXTENSA_ASSERT(!native_fallback.dflash2_active());
    }

    // 3. Full tlwu-schema DFlash2 load + tap + T=0 greedy parity vs plain decode.
    EngineOptions df_opt;
    df_opt.ctx_tokens = 256;
    df_opt.dense_mode = DenseQuantMode::SelectiveS2;
    df_opt.dflash_dir = df_dir.string();
    df_opt.spec_window = 8;
    df_opt.elastic_kv = false;
    df_opt.min_p = 0.0f;

    EngineOptions plain_opt = df_opt;
    plain_opt.dflash_dir.clear();
    plain_opt.draft_k = 0;

    Mistral5Engine df_eng, plain_eng;
    EXTENSA_ASSERT_MSG(df_eng.init(dir.string(), df_opt, err), err.c_str());
    EXTENSA_ASSERT_MSG(plain_eng.init(dir.string(), plain_opt, err), err.c_str());
    EXTENSA_ASSERT(df_eng.dflash2_active() && df_eng.has_drafter() && !df_eng.plan().mtp_enabled);
    EXTENSA_ASSERT(MtpEngineTest::dflash2_block_tap_slot(df_eng, 2u) == 0);
    EXTENSA_ASSERT(MtpEngineTest::dflash2_final_tap_slot(df_eng) == 1);

    auto se = server::bind_serve_engine(&df_eng);
    se.spec_label = df_eng.dflash2_active() ? "dflash2" : "mtp";
    EXTENSA_ASSERT(std::string_view(se.spec_label) == "dflash2");

    const std::vector<int32_t> prompt{7, 20, 33, 46, 59, 72, 85, 98};
    EXTENSA_ASSERT_MSG(df_eng.prefill(prompt, err) && plain_eng.prefill(prompt, err), err.c_str());

    // Ring checkpoint save/restore round-trip right after prefill taps.
    std::vector<uint8_t> ring_ckpt;
    EXTENSA_ASSERT_MSG(MtpEngineTest::capture_dflash_ring(df_eng, ring_ckpt, err), err.c_str());
    EXTENSA_ASSERT(!ring_ckpt.empty() && ring_ckpt.size() == MtpEngineTest::dflash2_ring_bytes(df_eng));
    EXTENSA_ASSERT_MSG(MtpEngineTest::restore_dflash_ring(df_eng, ring_ckpt, err), err.c_str());

    SamplingParams greedy_sp{};
    int32_t anchor = -1, plain_anchor = -1;
    EXTENSA_ASSERT_MSG(df_eng.sample_next(greedy_sp, {}, anchor, err) &&
                           plain_eng.sample_next(greedy_sp, {}, plain_anchor, err),
                       err.c_str());
    EXTENSA_ASSERT(anchor == plain_anchor);

    std::vector<int32_t> recent{anchor};
    std::vector<int32_t> emitted;
    for (int round = 0; round < 10; ++round) {
        MtpEngineTest::seed_dflash2_cost_priors(df_eng);
        EXTENSA_ASSERT_MSG(se.speculative_step(anchor, 8, greedy_sp, recent, emitted, err), err.c_str());
        EXTENSA_ASSERT(!emitted.empty());
        for (int32_t t : emitted) {
            int32_t expected_t = -1;
            EXTENSA_ASSERT_MSG(plain_eng.forward_token(anchor, true, err) &&
                                   plain_eng.sample_next(greedy_sp, recent, expected_t, err),
                               err.c_str());
            EXTENSA_ASSERT(t == expected_t);
            recent.push_back(t);
            anchor = t;
        }
    }
    EXTENSA_ASSERT(df_eng.current_pos() == plain_eng.current_pos());
    EXTENSA_ASSERT(se.stats().spec_rounds == 10u && se.stats().spec_drafted >= 10u);
    {
        std::vector<float> df_log, pl_log;
        EXTENSA_ASSERT_MSG(df_eng.forward_token(anchor, true, err) && df_eng.copy_logits_to_host(df_log, err) &&
                               plain_eng.forward_token(anchor, true, err) && plain_eng.copy_logits_to_host(pl_log, err),
                           err.c_str());
        float diff = 0.0f;
        for (size_t i = 0; i < df_log.size(); ++i)
            diff = std::max(diff, std::abs(df_log[i] - pl_log[i]));
        EXTENSA_ASSERT(diff < 1e-4f);
    }

    // 4. Lossless Sun Block Verification parity at T=1.0, min_p=0.005:
    //    every emitted token satisfies the exact min_p=0.005 target support certificate, KV/GDP state stays
    //    synchronized with plain decode, and replaying the same seed is 100% deterministic.
    df_opt.min_p = 0.005f;
    plain_opt.min_p = 0.005f;
    Mistral5Engine stoch_df, stoch_plain;
    EXTENSA_ASSERT_MSG(stoch_df.init(dir.string(), df_opt, err) && stoch_plain.init(dir.string(), plain_opt, err),
                       err.c_str());
    EXTENSA_ASSERT(stoch_df.dflash2_active());

    SamplingParams stoch_sp{};
    stoch_sp.temperature = 1.0f;
    stoch_sp.top_p = 1.0f;
    stoch_sp.top_k = 0;
    stoch_sp.repetition_penalty = 1.0f;
    stoch_sp.seed = 42ull;

    auto run_stoch_trace = [&](Mistral5Engine& eng, Mistral5Engine* check_plain) {
        EXTENSA_ASSERT_MSG(eng.prefill(prompt, err), err.c_str());
        if (check_plain)
            EXTENSA_ASSERT_MSG(check_plain->prefill(prompt, err), err.c_str());
        int32_t cur = -1;
        EXTENSA_ASSERT_MSG(eng.sample_next(stoch_sp, {}, cur, err), err.c_str());
        std::vector<int32_t> trace{cur};
        std::vector<int32_t> step_toks;
        for (int round = 0; round < 8; ++round) {
            MtpEngineTest::seed_dflash2_cost_priors(eng);
            EXTENSA_ASSERT_MSG(eng.speculative_step(cur, 8, stoch_sp, trace, step_toks, err), err.c_str());
            EXTENSA_ASSERT(!step_toks.empty());
            for (int32_t t : step_toks) {
                EXTENSA_ASSERT(t >= 0 && t < static_cast<int32_t>(eng.config().vocab_size));
                if (check_plain) {
                    std::vector<float> ref_logits;
                    EXTENSA_ASSERT_MSG(check_plain->forward_token(cur, true, err) &&
                                           check_plain->copy_logits_to_host(ref_logits, err),
                                       err.c_str());
                    const float max_l = *std::max_element(ref_logits.begin(), ref_logits.end());
                    // p(t) / p_max == exp((l_t - max_l) / T) >= min_p (normalization cancels identically).
                    const float ratio = std::exp((ref_logits[static_cast<size_t>(t)] - max_l) / stoch_sp.temperature);
                    EXTENSA_ASSERT(ratio >= 0.005f - 1e-5f);
                }
                trace.push_back(t);
                cur = t;
            }
        }
        EXTENSA_ASSERT(eng.stats().spec_rounds == 8u && eng.stats().spec_drafted >= 8u);
        return trace;
    };

    const auto trace_a = run_stoch_trace(stoch_df, &stoch_plain);
    EXTENSA_ASSERT(stoch_df.current_pos() == stoch_plain.current_pos());
    {
        std::vector<float> df_log, pl_log;
        EXTENSA_ASSERT_MSG(stoch_df.forward_token(trace_a.back(), true, err) &&
                               stoch_df.copy_logits_to_host(df_log, err) &&
                               stoch_plain.forward_token(trace_a.back(), true, err) &&
                               stoch_plain.copy_logits_to_host(pl_log, err),
                           err.c_str());
        float diff = 0.0f;
        for (size_t i = 0; i < df_log.size(); ++i)
            diff = std::max(diff, std::abs(df_log[i] - pl_log[i]));
        EXTENSA_ASSERT(diff < 1e-4f);
    }
    Mistral5Engine stoch_df_replay;
    EXTENSA_ASSERT_MSG(stoch_df_replay.init(dir.string(), df_opt, err), err.c_str());
    const auto trace_b = run_stoch_trace(stoch_df_replay, nullptr);
    EXTENSA_ASSERT(trace_a == trace_b);
    std::printf("[PASS] M5 synthetic tlwu DFlash2 load + tap + T=0 & T=1.0/min_p=0.005 verify parity\n");
}

void engine_state_dirty_recovery_test(const fs::path& dir) {
    Env serial("EXTENSA_M5_SERIAL_MOE"), dma("EXTENSA_CPU_OFF_ON_FAST_LINK"),
        bulk("EXTENSA_M5_BULK_PREFILL"), graph("EXTENSA_DECODE_GRAPH");
    compat::set_env(serial.key, "0");
    compat::set_env(dma.key, "1");
    compat::set_env(bulk.key, "0");
    compat::set_env(graph.key, "0");

    const fs::path pc_dir = dir / "dirty-recovery-pc";
    EXTENSA_ASSERT(fs::create_directories(pc_dir));

    std::vector<int32_t> sys_prefix;
    for (int32_t i = 0; i < 16; ++i)
        sys_prefix.push_back(25 + i * 7);
    std::vector<int32_t> prompt_a = sys_prefix;
    std::vector<int32_t> prompt_b = sys_prefix;
    for (int32_t i = 0; i < 32; ++i) {
        prompt_a.push_back(300 + i * 5);
        prompt_b.push_back(700 + i * 3);
    }

    std::string err;
    EngineOptions opt;
    opt.ctx_tokens = 256;
    opt.chunk_tokens = 16;
    opt.draft_k = 0;
    opt.dense_mode = DenseQuantMode::SelectiveS2;
    opt.elastic_kv = true;
    opt.cache_slots = 60;
    opt.prefix_cache_opts.dir = pc_dir.string();
    opt.prefix_cache_opts.disk_budget_bytes = 32ull << 20;
    opt.prefix_cache_opts.min_persist_tokens = 8u;
    opt.prefix_cache_opts.min_free_disk_bytes = 0ull;
    opt.prefix_cache_opts.write_mode = DiskPrefixCacheWriteMode::Lazy;
    opt.prefix_cache_ram_bytes = 64ull << 20;

    // Clean cold baseline logits for prompt_b and post-decode prompt_b + {88, 99}.
    std::vector<float> gold_b, gold_b_post_decode;
    {
        Mistral5Engine ref_eng;
        ref_eng.set_deterministic_prefill(true);
        EXTENSA_ASSERT_MSG(ref_eng.init(dir.string(), opt, err), err.c_str());
        EXTENSA_ASSERT(ref_eng.engine_state() == EngineState::Clean);
        EXTENSA_ASSERT_MSG(ref_eng.prefill(prompt_b, err) && ref_eng.copy_logits_to_host(gold_b, err), err.c_str());
        EXTENSA_ASSERT_MSG(ref_eng.forward_token(88, false, err) && ref_eng.forward_token(99, true, err) &&
                               ref_eng.copy_logits_to_host(gold_b_post_decode, err),
                           err.c_str());
        EXTENSA_ASSERT(ref_eng.engine_state() == EngineState::Clean);
    }

    {
        Mistral5Engine eng;
        eng.set_deterministic_prefill(true);
        EXTENSA_ASSERT(eng.engine_state() == EngineState::Uninitialized);
        EXTENSA_ASSERT_MSG(eng.init(dir.string(), opt, err), err.c_str());
        EXTENSA_ASSERT(eng.engine_state() == EngineState::Clean);

        // Pre-mutation validation failure (oversized prompt) must NOT dirty a clean engine.
        {
            std::vector<int32_t> too_long(opt.ctx_tokens + 4u, 7);
            uint32_t c = 0u;
            EXTENSA_ASSERT(!eng.prefill_cached(too_long, c, err));
            EXTENSA_ASSERT(eng.engine_state() == EngineState::Clean);
        }

        // Cancel mid-prefill AFTER Root checkpoint (16 tokens) and 1 suffix chunk have run:
        //   call 1: prefill_cached entry check -> false
        //   call 2: prefill_tokens(sys_prefix, 16) chunk 0 -> false (Root captured!)
        //   call 3: prefill_tokens(suffix, 32) chunk 0 (16 tok) -> false (live GPU mutated to 32 tok!)
        //   call 4: prefill_tokens(suffix, 32) chunk 1 -> true (cancelled mid-prefill!)
        struct StepCancel {
            int calls{0};
            int cancel_at{4};
        } sc{};
        CancelCheck cancel{[](void* raw) -> bool {
            auto* s = static_cast<StepCancel*>(raw);
            return (++s->calls) >= s->cancel_at;
        }, &sc};

        uint32_t cached_a = 0u;
        bool was_cancelled = false;
        EXTENSA_ASSERT(!eng.prefill_cached(prompt_a, cached_a, err, /*sys_prefix_hint=*/16u, {}, cancel,
                                           &was_cancelled));
        EXTENSA_ASSERT(was_cancelled);
        EXTENSA_ASSERT(eng.engine_state() == EngineState::Dirty);

        // While Dirty, decode/logits/speculative ops MUST fail and compact_prefix MUST skip.
        std::vector<float> bad_logits;
        std::vector<int32_t> spec_out;
        int32_t sampled = -1;
        bool compact_dirty = false;
        EXTENSA_ASSERT(!eng.forward_token(7, true, err));
        EXTENSA_ASSERT(err.find("dirty") != std::string::npos);
        EXTENSA_ASSERT(!eng.forward_token_and_sample(7, {}, prompt_a, sampled, err));
        EXTENSA_ASSERT(!eng.speculative_step(7, 2, {}, prompt_a, spec_out, err));
        EXTENSA_ASSERT(!eng.copy_logits_to_host(bad_logits, err));
        EXTENSA_ASSERT(eng.compact_prefix(sys_prefix, {99, 100}, {}, compact_dirty, err) ==
                       server::CompactPrefixStatus::Skipped);
        EXTENSA_ASSERT(eng.engine_state() == EngineState::Dirty);

        // flush_prefix_cache_for_sleep() and apply_guardrails_pressure(flush_radix_to_disk) while Dirty
        // MUST invalidate live state rather than persisting the half-prefilled 32-token live prompt to disk,
        // while still flushing the clean 16-token Root.
        GuardrailDecision gd_flush{};
        gd_flush.flush_radix_to_disk = true;
        EXTENSA_ASSERT_MSG(eng.apply_guardrails_pressure(gd_flush, err), err.c_str());
        EXTENSA_ASSERT_MSG(eng.flush_prefix_cache_for_sleep(err), err.c_str());
        EXTENSA_ASSERT(eng.engine_state() == EngineState::Dirty);

        // Next prefill_cached() auto-resets Dirty state, hits the clean 16-token Root checkpoint (NOT ExactLive
        // or corrupted live KV), and produces bit-exact logits matching a fresh cold engine.
        uint32_t cached_b = 0u;
        EXTENSA_ASSERT_MSG(eng.prefill_cached(prompt_b, cached_b, err, /*sys_prefix_hint=*/16u), err.c_str());
        EXTENSA_ASSERT(eng.engine_state() == EngineState::Clean);
        EXTENSA_ASSERT(cached_b == 16u);
        EXTENSA_ASSERT(eng.radix_lcp() == 16);

        std::vector<float> got_b;
        EXTENSA_ASSERT_MSG(eng.copy_logits_to_host(got_b, err), err.c_str());
        EXTENSA_ASSERT(count_f32_bit_diffs(got_b.data(), gold_b.data(), gold_b.size()) == 0u);

        // Post-decode guardrail RAM pressure flush MUST note updated live history (49 tokens, not stale 48)
        // so restoring from disk matches post-decode GDP state bit-exactly.
        EXTENSA_ASSERT_MSG(eng.forward_token(88, true, err), err.c_str());
        EXTENSA_ASSERT_MSG(eng.apply_guardrails_pressure(gd_flush, err), err.c_str());
    }
    {
        Mistral5Engine woke;
        woke.set_deterministic_prefill(true);
        EXTENSA_ASSERT_MSG(woke.init(dir.string(), opt, err), err.c_str());
        std::vector<int32_t> prompt_b_ext = prompt_b;
        prompt_b_ext.push_back(88);
        prompt_b_ext.push_back(99);
        uint32_t cached_ext = 0u;
        std::vector<float> got_post_decode;
        EXTENSA_ASSERT_MSG(woke.prefill_cached(prompt_b_ext, cached_ext, err) &&
                               woke.copy_logits_to_host(got_post_decode, err),
                           err.c_str());
        EXTENSA_ASSERT(cached_ext == 49u);
        EXTENSA_ASSERT(count_f32_bit_diffs(got_post_decode.data(), gold_b_post_decode.data(),
                                           gold_b_post_decode.size()) == 0u);
    }
    std::printf("[PASS] M5 EngineState/MutationGuard dirty cancel containment, Root & guardrail post-decode recovery (0 bit diffs)\n");
}

void write_synthetic_pixtral_shard(const fs::path& shard_path, uint32_t text_dim) {
    constexpr uint32_t kD = 128u, kF = 256u, kL = 1u, kP = 4u, kM = 2u;
    struct TensorSpec {
        std::string name;
        std::vector<int64_t> shape;
        std::vector<uint16_t> data;
    };
    std::vector<TensorSpec> specs;
    auto add_tensor = [&](const std::string& name, std::vector<int64_t> shape, float scale, uint32_t seed) {
        int64_t n = 1;
        for (int64_t d : shape)
            n *= d;
        std::vector<uint16_t> vals(static_cast<size_t>(n));
        uint64_t st = 0x9E3779B97F4A7C15ull ^ seed;
        for (int64_t i = 0; i < n; ++i) {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            const float u = static_cast<float>((st * 0x2545F4914F6CDD1Dull) >> 40) / 16777216.0f;
            vals[static_cast<size_t>(i)] = round_f32_to_bf16((2.0f * u - 1.0f) * scale);
        }
        specs.push_back({name, std::move(shape), std::move(vals)});
    };

    add_tensor("vision_encoder.patch_conv.weight", {kD, 3, kP, kP}, 0.08f, 1u);
    add_tensor("vision_encoder.ln_pre.weight", {kD}, 0.2f, 2u);
    for (uint32_t l = 0u; l < kL; ++l) {
        const std::string pfx = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        add_tensor(pfx + "attention_norm.weight", {kD}, 0.2f, 10u + l * 20u);
        add_tensor(pfx + "attention.wq.weight", {kD, kD}, 0.06f, 11u + l * 20u);
        add_tensor(pfx + "attention.wk.weight", {kD, kD}, 0.06f, 12u + l * 20u);
        add_tensor(pfx + "attention.wv.weight", {kD, kD}, 0.06f, 13u + l * 20u);
        add_tensor(pfx + "attention.wo.weight", {kD, kD}, 0.06f, 14u + l * 20u);
        add_tensor(pfx + "ffn_norm.weight", {kD}, 0.2f, 15u + l * 20u);
        add_tensor(pfx + "feed_forward.w1.weight", {kF, kD}, 0.05f, 16u + l * 20u);
        add_tensor(pfx + "feed_forward.w2.weight", {kD, kF}, 0.05f, 17u + l * 20u);
        add_tensor(pfx + "feed_forward.w3.weight", {kF, kD}, 0.05f, 18u + l * 20u);
    }
    add_tensor("pre_mm_projector_norm.weight", {kD}, 0.2f, 90u);
    add_tensor("patch_merger.merging_layer.weight", {kD, kD * kM * kM}, 0.04f, 91u);
    add_tensor("vision_language_adapter.w_in.weight", {text_dim, kD}, 0.05f, 92u);
    add_tensor("vision_language_adapter.w_out.weight", {text_dim, text_dim}, 0.05f, 93u);

    std::string header = "{";
    uint64_t off = 0u;
    for (size_t i = 0; i < specs.size(); ++i) {
        if (i)
            header += ",";
        const uint64_t nbytes = specs[i].data.size() * sizeof(uint16_t);
        header += "\"" + specs[i].name + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t j = 0; j < specs[i].shape.size(); ++j) {
            if (j)
                header += ",";
            header += std::to_string(specs[i].shape[j]);
        }
        header += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nbytes) + "]}";
        off += nbytes;
    }
    header += "}";
    while (header.size() % 8)
        header += " ";
    const uint64_t hlen = header.size();
    std::ofstream sf(shard_path, std::ios::binary);
    sf.write(reinterpret_cast<const char*>(&hlen), 8);
    sf.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& sp : specs) {
        sf.write(reinterpret_cast<const char*>(sp.data.data()),
                 static_cast<std::streamsize>(sp.data.size() * sizeof(uint16_t)));
    }
    sf.close();
    EXTENSA_ASSERT(sf);
}

void multimodal_root_checkpoint_test(const fs::path& s2_dir) {
    Env serial("EXTENSA_M5_SERIAL_MOE"), dma("EXTENSA_CPU_OFF_ON_FAST_LINK"),
        bulk("EXTENSA_M5_BULK_PREFILL"), graph("EXTENSA_DECODE_GRAPH");
    compat::set_env(serial.key, "0");
    compat::set_env(dma.key, "1");
    compat::set_env(bulk.key, "0");
    compat::set_env(graph.key, "0");

    const fs::path mm_dir = s2_dir / "mm-root-ckpt";
    EXTENSA_ASSERT(fs::create_directories(mm_dir));
    fs::copy_file(s2_dir / "consolidated-00001-of-00001.safetensors",
                  mm_dir / "consolidated-00001-of-00001.safetensors");
    write_synthetic_pixtral_shard(mm_dir / "vision-00002.safetensors", /*text_dim=*/1024u);
    {
        std::string params_str(s2_suite_params);
        const size_t pos = params_str.rfind('}');
        EXTENSA_ASSERT(pos != std::string::npos);
        params_str.insert(pos, R"(,"vision_encoder":{"hidden_size":128,"intermediate_size":256,)"
                               R"("num_hidden_layers":1,"num_attention_heads":2,"num_channels":3,)"
                               R"("patch_size":4,"spatial_merge_size":2,"max_image_size":64,)"
                               R"("rope_theta":10000.0,"add_pre_mm_projector_layer_norm":true,)"
                               R"("projector_gelu_tanh_approximate":true,"image_token_id":10,)"
                               R"("image_break_token_id":12,"image_end_token_id":13})");
        std::ofstream pf(mm_dir / "params.json", std::ios::binary);
        pf << params_str;
        EXTENSA_ASSERT(pf);
    }

    auto make_image = [](uint32_t seed) {
        RgbImage img;
        img.width = 16u;
        img.height = 16u;
        img.pixels.resize(16u * 16u * 3u);
        for (size_t i = 0; i < img.pixels.size(); ++i)
            img.pixels[i] = static_cast<uint8_t>((i * (37u + seed * 13u) + seed * 71u) & 0xFFu);
        return img;
    };
    const RgbImage img_a = make_image(1u);
    const RgbImage img_b = make_image(2u);

    // 16-token pure-text system prefix (matches chunk_tokens=16 for bit-exact parity; avoids vision IDs 10/12/13).
    const std::vector<int32_t> sys_toks{21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36};
    std::vector<int32_t> mm_prompt_a = sys_toks;
    mm_prompt_a.insert(mm_prompt_a.end(), {10, 101, 102, 103, 104});
    std::vector<int32_t> text_prompt_b = sys_toks;
    text_prompt_b.insert(text_prompt_b.end(), {201, 202, 203, 204, 205, 206});
    std::vector<int32_t> mm_prompt_c = sys_toks;
    mm_prompt_c.insert(mm_prompt_c.end(), {10, 301, 302, 303, 304});
    std::vector<int32_t> mm_prompt_d = sys_toks;
    mm_prompt_d.insert(mm_prompt_d.end(), {10, 401, 402, 403, 404});

    std::string err;
    EngineOptions opt;
    opt.ctx_tokens = 256;
    opt.chunk_tokens = 16;
    opt.draft_k = 0;
    opt.dense_mode = DenseQuantMode::SelectiveS2;
    opt.elastic_kv = true;
    opt.cache_slots = 60;
    opt.prefix_cache_ram_bytes = 64ull << 20;

    // Cold ground-truth logits for pure-text Turn 2, img_b Turn 3, and img_a Turn 4.
    std::vector<float> gold_text_b, gold_mm_c, gold_mm_d;
    {
        Mistral5Engine ref;
        ref.set_deterministic_prefill(true);
        EXTENSA_ASSERT_MSG(ref.init(mm_dir.string(), opt, err), err.c_str());
        EXTENSA_ASSERT_MSG(ref.init_vision(mm_dir.string(), err), err.c_str());
        EXTENSA_ASSERT_MSG(ref.prefill(text_prompt_b, err) && ref.copy_logits_to_host(gold_text_b, err), err.c_str());

        std::vector<int32_t> exp;
        uint32_t cached = 0u;
        EXTENSA_ASSERT_MSG(ref.reset(err) && ref.clear_prefix_cache(false, &err), err.c_str());
        EXTENSA_ASSERT_MSG(ref.prefill_multimodal_cached(mm_prompt_c, {img_b}, exp, cached, err, 0u) &&
                               ref.copy_logits_to_host(gold_mm_c, err),
                           err.c_str());

        EXTENSA_ASSERT_MSG(ref.reset(err) && ref.clear_prefix_cache(false, &err), err.c_str());
        EXTENSA_ASSERT_MSG(ref.prefill_multimodal_cached(mm_prompt_d, {img_a}, exp, cached, err, 0u) &&
                               ref.copy_logits_to_host(gold_mm_d, err),
                           err.c_str());
    }

    Mistral5Engine eng;
    eng.set_deterministic_prefill(true);
    EXTENSA_ASSERT_MSG(eng.init(mm_dir.string(), opt, err), err.c_str());
    EXTENSA_ASSERT_MSG(eng.init_vision(mm_dir.string(), err), err.c_str());

    // Turn 1: Multimodal prompt A with sys_prefix_hint = 16 -> must capture pure-text Root at pos=16.
    std::vector<int32_t> exp_a;
    uint32_t cached_a = 0u;
    EXTENSA_ASSERT_MSG(eng.prefill_multimodal_cached(mm_prompt_a, {img_a}, exp_a, cached_a, err,
                                                     /*sys_prefix_hint=*/16u),
                       err.c_str());
    EXTENSA_ASSERT(cached_a == 0u && eng.engine_state() == EngineState::Clean);

    // Turn 2: Pure-text prompt B sharing sys_toks[0..16) MUST hit the Root checkpoint bit-exactly.
    uint32_t cached_b = 0u;
    std::vector<float> got_text_b;
    EXTENSA_ASSERT_MSG(eng.prefill_cached(text_prompt_b, cached_b, err, /*sys_prefix_hint=*/16u) &&
                           eng.copy_logits_to_host(got_text_b, err),
                       err.c_str());
    EXTENSA_ASSERT(cached_b == 16u && eng.radix_lcp() == 16);
    EXTENSA_ASSERT(count_f32_bit_diffs(got_text_b.data(), gold_text_b.data(), gold_text_b.size()) == 0u);

    // Turn 3: Multimodal prompt C with DIFFERENT image B MUST hit the pure-text Root bit-exactly.
    std::vector<int32_t> exp_c;
    uint32_t cached_c = 0u;
    std::vector<float> got_mm_c;
    EXTENSA_ASSERT_MSG(eng.prefill_multimodal_cached(mm_prompt_c, {img_b}, exp_c, cached_c, err,
                                                     /*sys_prefix_hint=*/16u) &&
                           eng.copy_logits_to_host(got_mm_c, err),
                       err.c_str());
    EXTENSA_ASSERT(cached_c == 16u && eng.radix_lcp() == 16);
    EXTENSA_ASSERT(count_f32_bit_diffs(got_mm_c.data(), gold_mm_c.data(), gold_mm_c.size()) == 0u);

    // Turn 4: Multimodal prompt D with SAME image A + sys_prefix_hint > first_vision_idx (clamped to 0)
    //         still hits the pure-text Root and matches cold gold bit-exactly.
    std::vector<int32_t> exp_d;
    uint32_t cached_d = 0u;
    std::vector<float> got_mm_d;
    EXTENSA_ASSERT_MSG(eng.prefill_multimodal_cached(mm_prompt_d, {img_a}, exp_d, cached_d, err,
                                                     /*sys_prefix_hint=*/20u) &&
                           eng.copy_logits_to_host(got_mm_d, err),
                       err.c_str());
    EXTENSA_ASSERT(cached_d == 16u);
    EXTENSA_ASSERT(count_f32_bit_diffs(got_mm_d.data(), gold_mm_d.data(), gold_mm_d.size()) == 0u);

    // Turn 5: Mid-multimodal cancellation marks engine Dirty and next multimodal turn auto-recovers cleanly.
    struct MmCancel {
        int calls{0};
    } mc{};
    CancelCheck mm_cancel{[](void* raw) -> bool {
        auto* c = static_cast<MmCancel*>(raw);
        return (++c->calls) >= 2;  // allow entry check, cancel during image encode / chunk loop
    }, &mc};
    std::vector<int32_t> exp_cancel;
    uint32_t cached_cancel = 0u;
    bool mm_was_cancelled = false;
    EXTENSA_ASSERT(!eng.prefill_multimodal_cached(mm_prompt_c, {img_b}, exp_cancel, cached_cancel, err,
                                                  /*sys_prefix_hint=*/16u, mm_cancel, &mm_was_cancelled));
    EXTENSA_ASSERT(mm_was_cancelled && eng.engine_state() == EngineState::Dirty);
    EXTENSA_ASSERT(!eng.forward_token(7, true, err));

    std::vector<float> got_recover;
    EXTENSA_ASSERT_MSG(eng.prefill_multimodal_cached(mm_prompt_c, {img_b}, exp_c, cached_c, err,
                                                     /*sys_prefix_hint=*/16u) &&
                           eng.copy_logits_to_host(got_recover, err),
                       err.c_str());
    EXTENSA_ASSERT(eng.engine_state() == EngineState::Clean && cached_c == 16u);
    EXTENSA_ASSERT(count_f32_bit_diffs(got_recover.data(), gold_mm_c.data(), gold_mm_c.size()) == 0u);

    // Turn 6: RAM guardrail flush after a multimodal turn MUST reset live engine state so a subsequent
    // pure-text prompt sharing expanded token IDs cannot reuse or materialize multimodal GDP/KV as text.
    GuardrailDecision gd_flush{};
    gd_flush.flush_radix_to_disk = true;
    EXTENSA_ASSERT_MSG(eng.apply_guardrails_pressure(gd_flush, err), err.c_str());
    EXTENSA_ASSERT(eng.engine_state() == EngineState::Clean && eng.current_pos() == 0);
    {
        // Even if a pure-text prompt repeats the exact expanded multimodal token IDs from Turn 5,
        // it must only hit the pure-text 16-token Root (never ExactLive or a text-labeled multimodal node).
        uint32_t cached_text_same_ids = 0u;
        EXTENSA_ASSERT_MSG(eng.prefill_cached(exp_c, cached_text_same_ids, err, /*sys_prefix_hint=*/16u), err.c_str());
        EXTENSA_ASSERT(cached_text_same_ids == 16u);
    }

    std::printf("[PASS] M5 multimodal Root checkpoint bit-exact parity & dirty recovery (text, imgB, imgA: 0 bit diffs)\n");
}
} // namespace

void test_mistral5_engine() {
    Env serial("EXTENSA_M5_SERIAL_MOE"), dma("EXTENSA_CPU_OFF_ON_FAST_LINK"), graph("EXTENSA_DECODE_GRAPH");
    compat::set_env(dma.key, "0");
    auto dir = fs::temp_directory_path() /
               ("extensa-m5-engine-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    EXTENSA_ASSERT(fs::create_directory(dir));
    checkpoint(dir);
    spec_test(dir);
    lora_test(dir);
    EngineOptions opt;
    opt.ctx_tokens = 64;
    opt.draft_k = 0;
    opt.elastic_kv = false;
    for (uint32_t slots : {16, 8}) {
        opt.cache_slots = slots;
        auto a = exercise(dir, opt, false), b = exercise(dir, opt, true);
        float diff = 0;
        for (size_t j = 0; j < a.size(); j++)
            for (size_t k = 0; k < a[j].size(); k++)
                diff = std::max(diff, std::abs(a[j][k] - b[j][k]));
        std::printf("M5 slots=%u overlap vs serial max_abs=%.9g\n", slots, diff);
        EXTENSA_ASSERT(diff < 1e-5f);
    }
    // Runtime LRU admission over DMA: the resident set changes, the decoded logits must not.
    compat::set_env(dma.key, "1");
    for (uint32_t slots : {8, 12}) {
        opt.cache_slots = slots;
        auto a = exercise(dir, opt, false), b = exercise(dir, opt, true);
        // Graph replay and eager launches of the same kernels must agree exactly, including on misses.
        compat::set_env(graph.key, "0");
        EXTENSA_ASSERT(exercise(dir, opt, false) == a);
        compat::set_env(graph.key, "1");
        EXTENSA_ASSERT(exercise(dir, opt, false) == a);
        opt.cache_slots = 16;
        auto full = exercise(dir, opt, true);
        float diff = 0;
        for (size_t j = 0; j < a.size(); j++)
            for (size_t k = 0; k < a[j].size(); k++)
                diff = std::max({diff, std::abs(a[j][k] - b[j][k]), std::abs(a[j][k] - full[j][k])});
        std::printf("M5 LRU slots=%u vs serial and fully resident max_abs=%.9g\n", slots, diff);
        EXTENSA_ASSERT(diff < 1e-5f);
    }
    // A saved profile restores the resident set; a damaged one is ignored. Neither changes logits.
    opt.cache_slots = 8;
    auto cold = exercise(dir, opt, false);
    auto profile = dir / "warm.bin";
    opt.warm_profile_in = opt.warm_profile_out = profile.string();
    EXTENSA_ASSERT(exercise(dir, opt, false) == cold && fs::file_size(profile) == 4 * (2 + 8));
    auto saved = [&] {
        std::vector<uint32_t> v(10);
        std::ifstream(profile, std::ios::binary).read(reinterpret_cast<char*>(v.data()), 40);
        return v;
    };
    auto ids = saved();
    {
        Mistral5Engine restored;
        std::string err;
        EXTENSA_ASSERT_MSG(restored.init(dir.string(), opt, err), err.c_str());
    }
    EXTENSA_ASSERT(saved() == ids && exercise(dir, opt, false) == cold);
    std::ofstream(profile, std::ios::binary) << "damaged";
    EXTENSA_ASSERT(exercise(dir, opt, false) == cold);
    opt.warm_profile_in.clear();
    opt.warm_profile_out.clear();
    opt.bf16_kv = true;
    opt.chunk_tokens = 5;
    opt.dense_mode = DenseQuantMode::CheckpointNative;
#ifndef _WIN32
    opt.expert_store = {ExpertStoreMode::Mmap, (dir / "experts.bin").string()};
#endif
    compat::set_env(dma.key, "1");
    exercise(dir, opt, false);
    // Also cover the 1024-column Q6 path, including the screened greedy head.
    auto wide = dir / "wide";
    EXTENSA_ASSERT(fs::create_directory(wide));
    checkpoint(wide, true);
    {
        Mistral5Engine engine;
        std::string err;
        EngineOptions hybrid;
        hybrid.ctx_tokens = 64;
        hybrid.dense_mode = DenseQuantMode::HybridQ6MxFp8;
        hybrid.elastic_kv = false;
        EXTENSA_ASSERT_MSG(engine.init(wide.string(), hybrid, err), err.c_str());
        std::vector<int32_t> wide_ids{7, 20, 33};
        int32_t screened = -1, full = -1;
        EXTENSA_ASSERT_MSG(engine.prefill(wide_ids, err) && engine.forward_token_and_sample(46, {}, wide_ids, screened, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(engine.prefill(wide_ids, err) && engine.forward_token(46, true, err) &&
                               engine.sample_next({}, wide_ids, full, err),
                           err.c_str());
        EXTENSA_ASSERT(screened == full);
        EXTENSA_ASSERT(engine.has_drafter());
        std::vector<int32_t> step;
        EXTENSA_ASSERT_MSG(engine.speculative_step(full, 3, {}, wide_ids, step, err) && !step.empty(), err.c_str());
        std::printf("M5 Q6 screened/full top=%d/%d\n", screened, full);
    }
    // Synthetic S2/RHT-128/Q6_256, Elastic KV paging, Radix prefix cache, Hot-K Q2 MTP, and tlwu DFlash2 suite.
    auto s2_dir = dir / "s2-suite";
    EXTENSA_ASSERT(fs::create_directory(s2_dir));
    write_s2_suite_checkpoint(s2_dir);
    s2_rht_q6_256_parity_test(s2_dir);
    run_prepared_wsw_canary_test(s2_dir);
    elastic_kv_paging_test(s2_dir);
    radix_prefix_cache_test(s2_dir);
    engine_state_dirty_recovery_test(s2_dir);
    multimodal_root_checkpoint_test(s2_dir);
    hot_k_q2_mtp_parity_test(s2_dir);
    dflash2_tlwu_parity_test(s2_dir);
    fs::remove_all(dir);
}

void run_mistral5_prefill_wsw_canary_standalone() {
    auto dir = fs::temp_directory_path() /
               ("extensa-m5-wsw-canary-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    EXTENSA_ASSERT(fs::create_directory(dir));
    write_s2_suite_checkpoint(dir);
    run_prepared_wsw_canary_test(dir);
    fs::remove_all(dir);
}
