#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/core/safetensors.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace extensa::models::mistral5 {

// Everything here is driven by params.json, so Nano (95B-A7B) and Flash (422B-A24B) share one code path.
// Header is CUDA-free: only plain structs from core/memory.hpp are used.

enum class SublayerKind : uint8_t {
    Gdp,       // 'M': Gated DeltaProduct mixer
    Dsa,       // '*': sparse-MQA attention mixer
    DenseFfn,  // '-': dense squared-ReLU FFN, stored under its own sublayer index
    Moe,       // 'E': shortcut MoE, stored under the preceding mixer's sublayer index
};

enum class FfnKind : uint8_t { None, Dense, Moe };
enum class DsaSharing : uint8_t { Off, Full, Shared };
enum class RouterBiasSpace : uint8_t { Score, Logit };

inline constexpr uint32_t kNoIndex = UINT32_MAX;

// One character of hybrid_layer_pattern.
struct SublayerDescriptor {
    SublayerKind kind{SublayerKind::Gdp};
    uint32_t sublayer{0};          // position in the pattern
    uint32_t checkpoint_index{0};  // N in "layers.N.*" that holds this sublayer's tensors
    uint32_t block{0};             // folded block this sublayer belongs to
    uint32_t kind_index{0};        // GDP, DSA, dense FFN or MoE ordinal, depending on `kind`
};

// One mixer plus the FFN or MoE folded into it.
struct BlockDescriptor {
    SublayerKind mixer{SublayerKind::Gdp};
    FfnKind ffn{FfnKind::None};
    uint32_t mixer_checkpoint_index{0};
    uint32_t ffn_checkpoint_index{kNoIndex};  // equals mixer_checkpoint_index for MoE
    uint32_t gdp_index{kNoIndex};
    uint32_t dsa_index{kNoIndex};
    uint32_t dense_index{kNoIndex};
    uint32_t moe_index{kNoIndex};
};

struct GdpConfig {
    uint32_t n_qk_heads{0};
    uint32_t n_v_heads{0};
    uint32_t qk_head_dim{0};
    uint32_t v_head_dim{0};
    uint32_t num_householder{0};
    uint32_t conv_kernel{0};
    std::string output_gate;
    std::optional<float> decay_lower_bound;  // null on Nano, -20 on Flash

    uint32_t q_rows() const { return n_qk_heads * qk_head_dim; }
    uint32_t k_rows() const { return n_qk_heads * num_householder * qk_head_dim; }
    uint32_t v_rows() const { return n_v_heads * num_householder * v_head_dim; }
    uint32_t o_rows() const { return n_v_heads * v_head_dim; }
    uint32_t beta_rows() const { return n_qk_heads * num_householder; }
    uint32_t conv_channels() const { return q_rows() + k_rows() + v_rows(); }
};

struct DsaConfig {
    uint32_t n_heads{0};
    uint32_t n_kv_heads{0};
    uint32_t head_dim{0};
    uint32_t topk{0};
    uint32_t indexer_heads{0};
    uint32_t indexer_dim{0};
    float indexer_eps{1e-6f};
    std::vector<DsaSharing> sharing;  // one entry per sublayer
    bool fp8_indexer{false};
    bool fp8_kv_cache{false};
};

struct MoeConfig {
    uint32_t num_experts{0};
    uint32_t top_k{0};
    uint32_t expert_latent_dim{0};
    uint32_t expert_hidden_dim{0};
    uint32_t num_shared_experts{0};
    float routed_scale{1.0f};
    RouterBiasSpace router_bias_space{RouterBiasSpace::Score};
    bool shortcut_moe_pos1{false};
};

struct WideResidualConfig {
    uint32_t num_residuals{0};
    bool wide_embedding{false};
    float write_init_scale{0.0f};
    float retention_init{0.0f};
    float retention_max_forget{0.0f};
    bool residual_in_fp32{false};
};

struct MtpConfig {
    uint32_t n_layers{0};  // 0 when the checkpoint has no MTP module
    uint32_t depth{0};
    bool is_moe{false};
    bool shortcut_moe{false};  // absent in Flash's params.json, which means false
    uint32_t topk{0};
    uint32_t indexer_heads{0};
    uint32_t indexer_dim{0};
    bool fp8_indexer{false};
    bool fp8_kv_cache{false};
};

// Byte layout of one packed MXFP4 expert: w1.weight, w1.weight_scale, w2.weight, w2.weight_scale.
// There is no weight_scale_2 and no ExpertMeta.
struct ExpertSlotLayout {
    uint64_t w1_data_off{0};
    uint64_t w1_data_bytes{0};
    uint64_t w1_scale_off{0};
    uint64_t w1_scale_bytes{0};
    uint64_t w2_data_off{0};
    uint64_t w2_data_bytes{0};
    uint64_t w2_scale_off{0};
    uint64_t w2_scale_bytes{0};
    uint64_t slot_bytes{0};
};

struct Mistral5Config {
    uint32_t dim{0};
    uint32_t hidden_dim{0};
    uint32_t n_layers{0};
    uint32_t vocab_size{0};
    uint32_t max_position_embeddings{0};
    float norm_eps{1e-5f};
    std::string nope;
    bool unemb_logits_in_fp32{false};
    std::string hybrid_layer_pattern;
    std::string ffn_type;
    float squared_relu_tanh_clamp_scale{0.0f};
    bool has_vision{false};
    // params.json `quantization` block: dense linears ship with F32 qscale_weight (Nano only).
    bool has_checkpoint_qscales{false};

    GdpConfig gdp;
    DsaConfig dsa;
    MoeConfig moe;
    WideResidualConfig wide_residual;
    MtpConfig mtp;

    // Derived from hybrid_layer_pattern by parse_config().
    std::vector<SublayerDescriptor> sublayers;
    std::vector<BlockDescriptor> blocks;
    uint32_t num_gdp_layers{0};
    uint32_t num_dsa_layers{0};
    uint32_t num_dense_ffn_layers{0};
    uint32_t num_moe_layers{0};

    uint32_t num_blocks() const { return static_cast<uint32_t>(blocks.size()); }
    // Distinct "layers.N" indices that hold tensors (44 on Nano).
    uint32_t num_checkpoint_layers() const { return num_blocks() + num_dense_ffn_layers; }
    // Block that owns the tensors stored under "layers.<index>", or kNoIndex when that index is empty.
    uint32_t block_for_checkpoint_index(uint32_t index) const;
    // Block holding the i-th layer of a kind, or kNoIndex.
    uint32_t block_for_kind_index(SublayerKind kind, uint32_t kind_index) const;

    ExpertSlotLayout expert_slot_layout() const;
    uint64_t expert_slot_bytes() const { return expert_slot_layout().slot_bytes; }
    uint32_t main_routed_slots() const { return num_moe_layers * moe.num_experts; }
    uint32_t mtp_routed_slots() const { return mtp.is_moe ? mtp.n_layers * moe.num_experts : 0u; }
    uint32_t total_routed_slots(bool include_mtp = false) const {
        return main_routed_slots() + (include_mtp ? mtp_routed_slots() : 0u);
    }
    // Global expert id. MTP experts follow the main ones.
    uint32_t expert_slot_id(uint32_t moe_index, uint32_t expert) const { return moe_index * moe.num_experts + expert; }

    // Per layer and token. FP8 KV carries one F32 scale per 128-wide block.
    uint64_t dsa_fp8_kv_bytes_per_tok() const;
    uint64_t dsa_bf16_kv_bytes_per_tok() const;
    uint64_t dsa_idx_k_bytes_per_tok() const;
    uint64_t mtp_bf16_kv_bytes_per_tok() const { return dsa_bf16_kv_bytes_per_tok(); }
    uint64_t gdp_state_bytes(bool fp16_state) const;  // all GDP layers: recurrent state plus F32 conv ring
};

// Fails closed: a missing field, an unknown architecture option or an inconsistent layer pattern is an error.
bool parse_config(std::string_view params_json, Mistral5Config& out, std::string& err);
bool load_config(const std::string& model_dir, Mistral5Config& out, std::string& err);

// ---------------------------------------------------------------------------------------------------------------
// Dense tensor inventory: single source of truth for both the key map (weights.cpp) and the VRAM budget.

enum class DenseRole : uint8_t {
    Projection,     // 2-D weight that may be packed to MXFP8 or Q6
    RouterGate,     // MoE router: exact BF16 except under AllMxFp8
    ExactBf16,      // norms, conv1d, w_beta, w_decay, indexer weights_proj
    CastF32,        // A_log, dt_bias, router_biases, wide-residual logits
    HostEmbedding,  // tok_embeddings: stays in host RAM
};

struct DenseTensorSpec {
    std::string name;
    DType dtype{DType::BF16};
    uint32_t rows{0};
    uint32_t cols{0};  // 0 for a 1-D tensor
    DenseRole role{DenseRole::Projection};
    bool has_qscale{false};  // sibling "<base>.qscale_weight" F32 [rows, cols / 32]
    bool mtp{false};

    uint64_t numel() const { return static_cast<uint64_t>(rows) * (cols == 0 ? 1u : cols); }
};

// "a.b.weight" -> "a.b.qscale_weight".
std::string qscale_name(std::string_view weight_name);

// Every non-expert, non-vision tensor except the qscale_weight siblings.
std::vector<DenseTensorSpec> dense_tensor_specs(const Mistral5Config& cfg);

enum class DenseQuantMode : uint8_t {
    CheckpointNative,  // MXFP8 where the checkpoint has qscale_weight, BF16 elsewhere
    AllMxFp8,          // every 2-D projection, router included, as MXFP8
    HybridQ6MxFp8,     // Q6Block1024 when cols % 1024 == 0, MXFP8 otherwise, router in BF16
    SelectiveS2,       // S2 default: RHT-128 NVFP4 on {gdp.wqkvg, dsa.wqkv, shared.w1, dense.w1}; Q6_1024/Q6_256 elsewhere (moe.down_proj protected in Q6_1024)
    SelectiveS3,       // S3 opt-in (EXTENSA_M5_DENSE_S3=1|<mask>): S2 + unrotated NVFP4-4/6 on {shared.w2, dense.w2, gdp.wo}; moe.down_proj stays protected in Q6_32 unless opted in via down_proj
};

enum class DenseS3Mask : uint32_t {
    None = 0u,
    SharedDown = 1u << 0,   // shared_experts.w2.weight -> unrotated NVFP4-4/6 (preserves ReLU^2 sparsity)
    DenseDown = 1u << 1,    // ffn.ffn.w2.weight        -> unrotated NVFP4-4/6 (preserves ReLU^2 sparsity)
    GdpWo = 1u << 2,        // GDP attention.wo.weight  -> unrotated NVFP4-4/6 (zero extra RHT launch)
    MoeDownProj = 1u << 3,  // routed_expert_down_proj  -> RHT-128 NVFP4 (explicit solo-gate opt-in only)
    DefaultS3 = SharedDown | DenseDown | GdpWo,
};

enum class DenseFormat : uint8_t {
    Bf16,
    F32,
    MxFp8,
    Q6Block1024,
    Q6Block256,
    Nvfp4,
    Rht128Nvfp4,
};

const char* dense_quant_mode_name(DenseQuantMode mode);
// Parses EXTENSA_M5_DENSE_S3 spec: "0"/"off" -> None, "1"/"all"/"default" -> DefaultS3 ({shared_w2, dense_w2, gdp_wo}),
// or comma-separated tensor tokens ("shared_w2", "dense_w2", "gdp_wo", "down_proj").
uint32_t parse_dense_s3_mask(std::string_view spec);
// Reads EXTENSA_M5_DENSE_S3 (default off). When non-zero, default_s2_dense_mode() promotes to SelectiveS3.
uint32_t m5_dense_s3_mask();
bool m5_dense_s3_enabled();
DenseQuantMode default_s2_dense_mode();
// VRAM-gated `--dense-mode auto` selector (when elastic_kv is enabled):
// - Explicit EXTENSA_M5_DENSE_S3 opt-in selects SelectiveS3 on any GPU.
// - total_vram_bytes >= kAutoHybridMinVramBytes (20 GiB; e.g. 24-32 GB GPUs): HybridQ6MxFp8 (KLD <= 0.025 vs BF16).
// - Sub-VRAM GPUs (< 20 GiB; e.g. 8/12/16 GB): SelectiveS2 (-558 MiB / +174 VRAM expert slots).
DenseQuantMode default_auto_dense_mode(uint64_t total_vram_bytes);

DenseFormat select_dense_format(DenseQuantMode mode, DenseRole role, uint32_t cols, bool has_qscale);
DenseFormat select_dense_format(DenseQuantMode mode,
                                std::string_view tensor_name,
                                DenseRole role,
                                uint32_t cols,
                                bool has_qscale);
DenseFormat select_dense_format(DenseQuantMode mode,
                                std::string_view tensor_name,
                                DenseRole role,
                                uint32_t cols,
                                bool has_qscale,
                                uint32_t s3_mask);
// Bytes of a [rows, cols] tensor in `format`, including block and row scales.
uint64_t dense_format_bytes(DenseFormat format, uint64_t rows, uint32_t cols);
// 256-byte-aligned sum over all dense tensors that live in VRAM.
uint64_t dense_vram_bytes(const Mistral5Config& cfg, DenseQuantMode mode, bool mtp);

// ---------------------------------------------------------------------------------------------------------------

enum class HostExpertTier : uint8_t {
    TwoTierRamPinned,   // VRAM + every expert in pinned/THP host RAM
    ThreeTierMmapNvme,  // VRAM + page cache + NVMe-backed expert store
};

inline constexpr uint64_t kSmallVramBytes = 12ull << 30;          // at or below: Hybrid Q6 and FP16 GDP state by default
inline constexpr uint64_t kAutoHybridMinVramBytes = 20ull << 30;  // at or above: auto dense mode selects Hybrid (KLD <= 0.025)
inline constexpr uint32_t kKvPageTokens = 1024;

struct MemoryPlanOptions {
    uint32_t ctx_tokens{32768};
    std::optional<DenseQuantMode> dense_mode;  // unset: Hybrid (legacy or >= 20 GiB) or S2/S3 (elastic_kv & < 20 GiB)
    std::optional<bool> gdp_state_fp16;        // unset: FP16 at or below 12 GiB (legacy); FP32 when elastic_kv is set
    bool enable_mtp{false};                    // adds MTP dense weights, MTP KV and 512 expert slots to the pool
    uint64_t host_ram_bytes{0};                // total host RAM; 0 selects the three-tier store
    uint64_t host_headroom_bytes{6ull << 30};  // OS, prefix cache and process
    uint64_t vram_headroom_bytes{256ull << 20};
    // Elastic demand-paged + host-mapped KV planning (opt-in; defaults keep legacy static full-ctx planning):
    bool elastic_kv{false};                    // cap VRAM KV at hot_kv_pages; keep indexer K in VRAM for full ctx_tokens
    uint32_t hot_kv_pages{0};                  // 0 = auto by VRAM tier (8/16/32/64 for <=8/<=12/<=16/>16 GiB)
    bool host_mapped_kv{false};                // overflow KV pages above hot_kv_pages reside in pinned host RAM
};

struct Mistral5MemoryPlan {
    DenseQuantMode dense_mode{DenseQuantMode::HybridQ6MxFp8};
    HostExpertTier host_tier{HostExpertTier::ThreeTierMmapNvme};
    bool gdp_state_fp16{true};
    bool mtp_enabled{false};
    bool fits{false};  // false when the fixed budget leaves no room for one token's top-k experts
    uint32_t ctx_tokens{0};

    uint64_t context_vram_bytes{0};  // estimated driver/CUDA reserve, only when free VRAM is unknown
    uint64_t headroom_vram_bytes{0};
    uint64_t dense_vram_bytes{0};
    uint64_t mtp_dense_vram_bytes{0};
    uint64_t gdp_state_vram_bytes{0};
    uint64_t workspace_vram_bytes{0};  // estimate until the engine allocates for real

    // Demand-paged KV + indexer keys, budgeted for ctx_tokens. Unused pages can go back to the expert cache.
    uint64_t kv_page_bytes{0};
    uint32_t kv_pages{0};
    uint64_t kv_vram_bytes{0};

    uint64_t expert_slot_bytes{0};
    uint32_t total_expert_slots{0};
    uint32_t expert_cache_slots{0};
    uint64_t expert_cache_vram_bytes{0};

    uint64_t host_experts_bytes{0};
    uint64_t host_embed_bytes{0};

    // Elastic / host-mapped KV breakdown:
    uint32_t hot_kv_pages{0};          // KV data pages kept hot in VRAM (== kv_pages for static plans)
    uint64_t kv_indexer_vram_bytes{0}; // VRAM-resident indexer K for full ctx_tokens
    uint64_t host_kv_bytes{0};         // overflow KV data pages mapped in pinned host RAM (0 when !host_mapped_kv)

    uint64_t fixed_vram_bytes() const {
        return context_vram_bytes + headroom_vram_bytes + dense_vram_bytes + mtp_dense_vram_bytes +
               gdp_state_vram_bytes + workspace_vram_bytes + kv_vram_bytes;
    }
};

Mistral5MemoryPlan compute_memory_plan(const Mistral5Config& cfg, const DeviceInfo& dev, const MemoryPlanOptions& opts);
void print_memory_plan(const Mistral5MemoryPlan& plan, const DeviceInfo& dev);

}  // namespace extensa::models::mistral5
