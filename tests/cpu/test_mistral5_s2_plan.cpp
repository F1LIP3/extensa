// CPU-only tests for Mistral 5 S2/S3 selective dense quantization, elastic/host-mapped KV
// memory planning across 8/12/16/32 GiB GPUs, RHT-128 host orthogonality, and split FP8 KV layout.

#include "extensa/core/assert.hpp"
#include "extensa/models/mistral5/config.hpp"
#include "extensa/models/mistral5/ops_dsa.hpp"
#include "extensa/models/mistral5/weights.hpp"
#include "extensa/ops/rht128.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

namespace m5 = extensa::models::mistral5;
namespace dsa = extensa::models::mistral5::kernels;
namespace ops = extensa::ops;

constexpr const char* kNanoConfigJson = R"json(
{
  "dim": 3072,
  "n_layers": 72,
  "head_dim": 256,
  "hidden_dim": 12288,
  "n_heads": 16,
  "n_kv_heads": 1,
  "rope_theta": 10000.0,
  "norm_eps": 1e-05,
  "vocab_size": 262144,
  "tied_embeddings": false,
  "max_position_embeddings": 1048576,
  "ragged_attention": null,
  "nope": "nope",
  "softmax_tanh_gating": null,
  "llama_4_scaling": null,
  "dsa": {
    "topk": 2048,
    "n_heads": 4,
    "head_dim": 128,
    "norm_eps": 1e-06,
    "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off",
    "fp8_indexer": true,
    "fp8_kv_cache": true
  },
  "yarn": null,
  "kv_sharing": null,
  "moe": {
    "num_experts": 512,
    "num_experts_per_tok": 10,
    "routed_scale": 3.16,
    "expert_hidden_dim": 4096,
    "num_shared_experts": 1,
    "expert_latent_dim": 768,
    "expert_latent_rms_norm": true,
    "shortcut_moe_pos1": true,
    "experts_fake_quant": "mxfp4",
    "renorm_strategy": "NORMALIZED_SIGMOID",
    "use_load_balancing_bias": true,
    "router_bias_space": "score"
  },
  "mtp": {
    "n_layers": 1,
    "depth": 3,
    "is_moe": true,
    "shortcut_moe": true,
    "dsa": {
      "topk": 2048,
      "n_heads": 4,
      "head_dim": 128,
      "fp8_indexer": true,
      "fp8_kv_cache": false
    }
  },
  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
  "layer_naming_convention": "megatron",
  "ffn_type": "squared_relu",
  "squared_relu_tanh_clamp_scale": 16.0,
  "unemb_logits_in_fp32": true,
  "gdp": {
    "n_qk_heads": 24,
    "n_v_heads": 24,
    "qk_head_dim": 128,
    "v_head_dim": 64,
    "conv_kernel_size": 4,
    "output_gate": "mamba2",
    "decay": {
      "activation": "softplus",
      "lower_bound": null
    },
    "num_householder": 3
  },
  "residual": {
    "wide_residual": {
      "num_residuals": 3,
      "wide_embedding": false,
      "write_init_scale": 0.01,
      "retention": {
        "init": 0.999,
        "max_forget": 0.1
      }
    }
  },
  "quantization": {
    "qscheme_weight": "BLOCK",
    "qformat_weight": "fp8_e4m3",
    "use_ue8m0_for_qscales": true,
    "block_size_out": 1,
    "block_size_in": 32,
    "quantize_attn_projections": true,
    "quantize_indexer_q_projection": true
  }
})json";

void set_env_var(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
#endif
}

struct EnvRestore {
    const char* name;
    bool had_old{false};
    std::string old_val;

    explicit EnvRestore(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) {
            had_old = true;
            old_val = v;
        }
    }
    ~EnvRestore() { set_env_var(name, had_old ? old_val.c_str() : nullptr); }
};

void check_format_selection_rules() {
    using F = m5::DenseFormat;
    using M = m5::DenseQuantMode;
    using R = m5::DenseRole;

    // S2 default: RHT-128 NVFP4 on input-side RMSNorm-fed projections; moe.down_proj protected in Q6Block1024!
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS2, "layers.0.attention.wq.weight", R::Projection, 3072, false) ==
                   F::Rht128Nvfp4);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS2, "layers.0.attention.wk.weight", R::Projection, 3072, false) ==
                   F::Rht128Nvfp4);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS2, "layers.0.attention.wv.weight", R::Projection, 3072, false) ==
                   F::Rht128Nvfp4);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS2, "layers.0.attention.wo_gate.weight", R::Projection, 3072, false) ==
                   F::Rht128Nvfp4);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS2, "layers.5.attention.wq.weight", R::Projection, 3072, true) ==
                   F::Rht128Nvfp4);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS2, "layers.5.shared_experts.w1.weight", R::Projection, 3072, true) ==
                   F::Rht128Nvfp4);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS2, "layers.1.ffn.ffn.w1.weight", R::Projection, 3072, true) ==
                   F::Rht128Nvfp4);

    // S2 protected tensors:
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS2, "layers.5.routed_expert_down_proj.weight", R::Projection, 3072, false) ==
                   F::Q6Block1024);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS2, "layers.5.routed_expert_up_proj.weight", R::Projection, 768, false) ==
                   F::Q6Block256);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS2, "layers.0.attention.wo.weight", R::Projection, 1536, false) ==
                   F::Q6Block256);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS2, "layers.5.attention.wo.weight", R::Projection, 4096, true) ==
                   F::Q6Block1024);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS2, "layers.5.shared_experts.w2.weight", R::Projection, 4096, true) ==
                   F::Q6Block1024);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS2, "layers.1.ffn.ffn.w2.weight", R::Projection, 12288, true) ==
                   F::Q6Block1024);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS2, "layers.5.attention.indexer.wq_b.weight", R::Projection, 3072, true) ==
                   F::Q6Block1024);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS2, "layers.5.attention.indexer.wk.weight", R::Projection, 3072, false) ==
                   F::Q6Block1024);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS2, "output.weight", R::Projection, 3072, false) == F::Q6Block1024);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS2, "layers.5.gate.weight", R::RouterGate, 3072, false) == F::Bf16);

    // S3 opt-in: unrotated NVFP4-4/6 on {shared.w2, dense.w2, gdp.wo};
    // moe.down_proj stays protected in Q6Block1024 by default unless explicitly opted in via "down_proj"!
    // DSA wo, indexer, lm_head, moe.up_proj, and router gate always stay protected!
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS3, "layers.5.shared_experts.w2.weight", R::Projection, 4096, true) ==
                   F::Nvfp4);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS3, "layers.1.ffn.ffn.w2.weight", R::Projection, 12288, true) ==
                   F::Nvfp4);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS3, "layers.5.routed_expert_down_proj.weight", R::Projection, 3072, false) ==
                   F::Q6Block1024);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS3, "layers.0.attention.wo.weight", R::Projection, 1536, false) ==
                   F::Nvfp4);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS3, "layers.5.attention.wo.weight", R::Projection, 4096, true) ==
                   F::Q6Block1024);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS3, "layers.5.routed_expert_up_proj.weight", R::Projection, 768, false) ==
                   F::Q6Block256);
    EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS3, "output.weight", R::Projection, 3072, false) == F::Q6Block1024);

    // Env toggle: EXTENSA_M5_DENSE_S3 defaults off (S2); =1 promotes to default S3 ({shared_w2, dense_w2, gdp_wo});
    // comma-separated per-tensor tokens enable solo KLD gating (including explicit "down_proj").
    {
        EnvRestore guard("EXTENSA_M5_DENSE_S3");
        set_env_var("EXTENSA_M5_DENSE_S3", nullptr);
        EXTENSA_ASSERT(!m5::m5_dense_s3_enabled());
        EXTENSA_ASSERT(m5::m5_dense_s3_mask() == 0u);
        EXTENSA_ASSERT(m5::default_s2_dense_mode() == M::SelectiveS2);

        set_env_var("EXTENSA_M5_DENSE_S3", "1");
        EXTENSA_ASSERT(m5::m5_dense_s3_enabled());
        EXTENSA_ASSERT(m5::m5_dense_s3_mask() == static_cast<uint32_t>(m5::DenseS3Mask::DefaultS3));
        EXTENSA_ASSERT(m5::default_s2_dense_mode() == M::SelectiveS3);

        set_env_var("EXTENSA_M5_DENSE_S3", "shared_w2");
        EXTENSA_ASSERT(m5::m5_dense_s3_enabled());
        EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS3, "layers.5.shared_experts.w2.weight", R::Projection, 4096, true) ==
                       F::Nvfp4);
        EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS3, "layers.1.ffn.ffn.w2.weight", R::Projection, 12288, true) ==
                       F::Q6Block1024);
        EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS3, "layers.0.attention.wo.weight", R::Projection, 1536, false) ==
                       F::Q6Block256);

        set_env_var("EXTENSA_M5_DENSE_S3", "gdp_wo,down_proj");
        EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS3, "layers.0.attention.wo.weight", R::Projection, 1536, false) ==
                       F::Nvfp4);
        EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS3, "layers.5.routed_expert_down_proj.weight", R::Projection, 3072, false) ==
                       F::Rht128Nvfp4);
        EXTENSA_ASSERT(m5::select_dense_format(M::SelectiveS3, "layers.5.shared_experts.w2.weight", R::Projection, 4096, true) ==
                       F::Q6Block1024);

        set_env_var("EXTENSA_M5_DENSE_S3", "0");
        EXTENSA_ASSERT(!m5::m5_dense_s3_enabled());
        EXTENSA_ASSERT(m5::default_s2_dense_mode() == M::SelectiveS2);
    }
}

void check_s2_and_elastic_vram_budgets(const m5::Mistral5Config& cfg) {
    EnvRestore guard("EXTENSA_M5_DENSE_S3");
    set_env_var("EXTENSA_M5_DENSE_S3", nullptr);

    const uint64_t hyb_bytes = m5::dense_vram_bytes(cfg, m5::DenseQuantMode::HybridQ6MxFp8, false);
    const uint64_t s2_bytes = m5::dense_vram_bytes(cfg, m5::DenseQuantMode::SelectiveS2, false);
    const uint64_t s3_bytes = m5::dense_vram_bytes(cfg, m5::DenseQuantMode::SelectiveS3, false);

    const double hyb_mib = static_cast<double>(hyb_bytes) / (1024.0 * 1024.0);
    const double s2_mib = static_cast<double>(s2_bytes) / (1024.0 * 1024.0);
    const double s3_mib = static_cast<double>(s3_bytes) / (1024.0 * 1024.0);
    const double saved_s2_mib = hyb_mib - s2_mib;

    std::printf("[mistral5_s2_plan] dense+head VRAM: Hybrid=%.1f MiB, S2=%.1f MiB (-%.1f MiB), S3=%.1f MiB (-%.1f MiB)\n",
                hyb_mib, s2_mib, saved_s2_mib, s3_mib, hyb_mib - s3_mib);

    EXTENSA_ASSERT(s2_bytes < hyb_bytes);
    EXTENSA_ASSERT(s3_bytes < s2_bytes);
    EXTENSA_ASSERT(saved_s2_mib >= 550.0 && saved_s2_mib <= 620.0);
    EXTENSA_ASSERT(s2_mib >= 2630.0 && s2_mib <= 2720.0);
    EXTENSA_ASSERT(s3_mib >= 2460.0 && s3_mib <= 2580.0);

    struct TierSpec {
        const char* name;
        uint64_t vram_gib;
        uint32_t expected_hot_pages;
        m5::DenseQuantMode expected_dense_mode;
    };
    constexpr TierSpec kTiers[] = {
        {"RTX 5060 8GB", 8, 8, m5::DenseQuantMode::SelectiveS2},
        {"RTX 4070 12GB", 12, 16, m5::DenseQuantMode::SelectiveS2},
        {"RTX 5070 Ti 16GB", 16, 32, m5::DenseQuantMode::SelectiveS2},
        {"RTX 4000 Ada 20GB", 20, 32, m5::DenseQuantMode::HybridQ6MxFp8},
        {"RTX 4090 24GB", 24, 64, m5::DenseQuantMode::HybridQ6MxFp8},
        {"RTX 5090 32GB", 32, 64, m5::DenseQuantMode::HybridQ6MxFp8},
    };

    for (const auto& t : kTiers) {
        extensa::DeviceInfo dev;
        dev.name = t.name;
        dev.vram_total_bytes = t.vram_gib << 30;
        dev.vram_free_bytes = 0;

        m5::MemoryPlanOptions legacy_opts;
        legacy_opts.ctx_tokens = 131072;
        legacy_opts.host_ram_bytes = 96ull << 30;
        const auto legacy = m5::compute_memory_plan(cfg, dev, legacy_opts);

        m5::MemoryPlanOptions elastic_opts;
        elastic_opts.ctx_tokens = 131072;
        elastic_opts.host_ram_bytes = 96ull << 30;
        elastic_opts.elastic_kv = true;
        elastic_opts.host_mapped_kv = true;
        const auto elastic = m5::compute_memory_plan(cfg, dev, elastic_opts);

        EXTENSA_ASSERT(elastic.fits);
        EXTENSA_ASSERT(elastic.dense_mode == t.expected_dense_mode);
        EXTENSA_ASSERT(!elastic.gdp_state_fp16);  // FP32 GDP state default under elastic KV
        EXTENSA_ASSERT(elastic.hot_kv_pages == t.expected_hot_pages);
        EXTENSA_ASSERT(elastic.kv_pages == 128u);
        EXTENSA_ASSERT(elastic.kv_vram_bytes < legacy.kv_vram_bytes);
        EXTENSA_ASSERT(elastic.host_kv_bytes > 0u);
        if (t.expected_dense_mode == m5::DenseQuantMode::SelectiveS2) {
            EXTENSA_ASSERT(elastic.expert_cache_slots > legacy.expert_cache_slots + 180u);
        } else {
            // Hybrid on >= 20 GiB still recovers VRAM slots from elastic host-mapped KV pages.
            EXTENSA_ASSERT(elastic.expert_cache_slots > legacy.expert_cache_slots + 70u);
        }

        std::printf("[mistral5_s2_plan] %s @128K: mode=%s dense=%.1f MiB, hot_kv=%u/%u pg (%.1f MiB VRAM + %.1f MiB HostKV), "
                    "slots=%u (+%u vs legacy %u)\n",
                    t.name, m5::dense_quant_mode_name(elastic.dense_mode),
                    static_cast<double>(elastic.dense_vram_bytes) / (1024.0 * 1024.0),
                    elastic.hot_kv_pages, elastic.kv_pages,
                    static_cast<double>(elastic.kv_vram_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(elastic.host_kv_bytes) / (1024.0 * 1024.0),
                    elastic.expert_cache_slots,
                    elastic.expert_cache_slots - legacy.expert_cache_slots,
                    legacy.expert_cache_slots);
    }

    // Verify 20 GiB boundary (both default_auto_dense_mode AND full compute_memory_plan fits()!),
    // explicit dense-mode overrides, and EXTENSA_M5_DENSE_S3 opt-in on 8 & 32 GiB.
    EXTENSA_ASSERT(m5::default_auto_dense_mode(19ull << 30) == m5::DenseQuantMode::SelectiveS2);
    EXTENSA_ASSERT(m5::default_auto_dense_mode(20ull << 30) == m5::DenseQuantMode::HybridQ6MxFp8);
    {
        extensa::DeviceInfo dev19;
        dev19.name = "Synthetic 19GB";
        dev19.vram_total_bytes = 19ull << 30;
        m5::MemoryPlanOptions o19;
        o19.ctx_tokens = 131072;
        o19.host_ram_bytes = 96ull << 30;
        o19.elastic_kv = true;
        o19.host_mapped_kv = true;
        const auto p19 = m5::compute_memory_plan(cfg, dev19, o19);
        EXTENSA_ASSERT(p19.fits && p19.dense_mode == m5::DenseQuantMode::SelectiveS2);

        extensa::DeviceInfo dev20;
        dev20.name = "Exact 20GB Boundary";
        dev20.vram_total_bytes = 20ull << 30;
        const auto p20 = m5::compute_memory_plan(cfg, dev20, o19);
        EXTENSA_ASSERT(p20.fits && p20.dense_mode == m5::DenseQuantMode::HybridQ6MxFp8);
        EXTENSA_ASSERT(p20.hot_kv_pages == 32u && p20.expert_cache_slots > 0u);
    }
    {
        extensa::DeviceInfo dev32;
        dev32.name = "RTX 5090 32GB";
        dev32.vram_total_bytes = 32ull << 30;
        m5::MemoryPlanOptions o;
        o.ctx_tokens = 131072;
        o.host_ram_bytes = 96ull << 30;
        o.elastic_kv = true;
        o.host_mapped_kv = true;

        o.dense_mode = m5::DenseQuantMode::SelectiveS2;
        EXTENSA_ASSERT(m5::compute_memory_plan(cfg, dev32, o).dense_mode == m5::DenseQuantMode::SelectiveS2);
        o.dense_mode = m5::DenseQuantMode::CheckpointNative;
        EXTENSA_ASSERT(m5::compute_memory_plan(cfg, dev32, o).dense_mode == m5::DenseQuantMode::CheckpointNative);
        o.dense_mode = m5::DenseQuantMode::HybridQ6MxFp8;
        EXTENSA_ASSERT(m5::compute_memory_plan(cfg, dev32, o).dense_mode == m5::DenseQuantMode::HybridQ6MxFp8);

        o.dense_mode.reset();
        set_env_var("EXTENSA_M5_DENSE_S3", "1");
        EXTENSA_ASSERT(m5::default_auto_dense_mode(8ull << 30) == m5::DenseQuantMode::SelectiveS3);
        EXTENSA_ASSERT(m5::default_auto_dense_mode(32ull << 30) == m5::DenseQuantMode::SelectiveS3);
        EXTENSA_ASSERT(m5::compute_memory_plan(cfg, dev32, o).dense_mode == m5::DenseQuantMode::SelectiveS3);
        set_env_var("EXTENSA_M5_DENSE_S3", nullptr);
    }
}

void check_rht128_host_orthogonality_and_split_kv_layout() {
    static_assert(sizeof(dsa::DsaFp8KvRow) == 528u);
    static_assert(sizeof(dsa::DsaFp8KvCodes) == 512u);
    static_assert(sizeof(dsa::DsaFp8KvScales) == 16u);
    static_assert(sizeof(dsa::DsaFp8KvCodes) + sizeof(dsa::DsaFp8KvScales) == sizeof(dsa::DsaFp8KvRow));

    constexpr uint32_t kDim = 3072u;
    std::mt19937 rng(42u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x(kDim), w(kDim), rx(kDim), rw(kDim), rr(kDim);
    for (uint32_t i = 0u; i < kDim; ++i) {
        x[i] = dist(rng);
        w[i] = dist(rng);
    }
    x[17] = 42.5f;   // Inject strong activation outlier to verify energy spreading
    w[1029] = -31.0f;

    ops::rht128_rotate_host(x.data(), rx.data(), kDim);
    ops::rht128_rotate_host(w.data(), rw.data(), kDim);

    double dot_orig = 0.0, dot_rot = 0.0, norm_x = 0.0, norm_rx = 0.0;
    float max_rx = 0.0f;
    for (uint32_t i = 0u; i < kDim; ++i) {
        dot_orig += static_cast<double>(w[i]) * static_cast<double>(x[i]);
        dot_rot += static_cast<double>(rw[i]) * static_cast<double>(rx[i]);
        norm_x += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        norm_rx += static_cast<double>(rx[i]) * static_cast<double>(rx[i]);
        max_rx = std::fmax(max_rx, std::fabs(rx[i]));
    }
    EXTENSA_ASSERT(std::fabs(dot_orig - dot_rot) < 1e-3);
    EXTENSA_ASSERT(std::fabs(norm_x - norm_rx) / norm_x < 1e-5);
    EXTENSA_ASSERT(max_rx < 10.0f);  // 42.5 / sqrt(128) ~= 3.76; confirms outlier spreading

    // Verify exact inverse: H_128 is symmetric orthogonal -> Q^T (Q x) == D (H_128 (H_128 (D x))) == x.
    std::vector<float> tmp(kDim);
    for (uint32_t i = 0u; i < kDim; ++i) tmp[i] = rx[i];
    // Apply un-signed H_128 then sign D:
    for (uint32_t base = 0u; base < kDim; base += ops::kRht128Block) {
        float buf[ops::kRht128Block];
        for (uint32_t i = 0u; i < ops::kRht128Block; ++i) buf[i] = tmp[base + i];
        for (uint32_t step = 1u; step < ops::kRht128Block; step <<= 1) {
            for (uint32_t i = 0u; i < ops::kRht128Block; i += (step << 1)) {
                for (uint32_t j = 0u; j < step; ++j) {
                    const float a = buf[i + j];
                    const float b = buf[i + j + step];
                    buf[i + j] = a + b;
                    buf[i + j + step] = a - b;
                }
            }
        }
        for (uint32_t i = 0u; i < ops::kRht128Block; ++i) {
            rr[base + i] = buf[i] * ops::kRht128InvSqrt * ops::rht128_sign(base + i);
        }
    }
    float max_inv_err = 0.0f;
    for (uint32_t i = 0u; i < kDim; ++i) {
        max_inv_err = std::fmax(max_inv_err, std::fabs(rr[i] - x[i]));
    }
    EXTENSA_ASSERT(max_inv_err < 1e-4f);
}

}  // namespace

void test_mistral5_s2_plan() {
    m5::Mistral5Config cfg;
    std::string err;
    EXTENSA_ASSERT_MSG(m5::parse_config(kNanoConfigJson, cfg, err), err.c_str());

    check_format_selection_rules();
    check_s2_and_elastic_vram_budgets(cfg);
    check_rht128_host_orthogonality_and_split_kv_layout();
    std::printf("PASS: test_mistral5_s2_plan\n");
}
