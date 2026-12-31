#pragma once

#include "extensa/core/expert_store.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/models/mistral5/config.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace extensa::models::mistral5 {

// CPU-side checkpoint mapping and packing. Nothing here calls CUDA: the engine uploads the packed buffers and runs
// ops::quantize_bf16_to_q6_32 / quantize_bf16_to_mxfp8_block32 on buffers that are still BF16.

// ---------------------------------------------------------------------------------------------------------------
// Key classification

enum class TensorClass : uint8_t { Dense, QScale, MxFp4Expert, Mtp, Vision, Unmapped };

// Every text tensor the model needs, keyed by exact name, with its expected dtype and shape.
class CheckpointKeyMap {
public:
    struct Entry {
        TensorClass cls{TensorClass::Unmapped};
        DType dtype{DType::UNKNOWN};
        uint32_t rows{0};
        uint32_t cols{0};  // 0 for a 1-D tensor
        uint32_t id{0};    // dense index in [0, size())
    };

    explicit CheckpointKeyMap(const Mistral5Config& cfg);

    const Entry* find(std::string_view name) const;
    // Name-only classification. Vision tensors are recognised by prefix and are not checked further.
    TensorClass classify(std::string_view name) const;
    size_t size() const { return entries_.size(); }
    const std::unordered_map<std::string, Entry>& entries() const { return entries_; }

private:
    void add(std::string name, TensorClass cls, DType dtype, uint32_t rows, uint32_t cols);
    std::unordered_map<std::string, Entry> entries_;
};

bool is_vision_tensor(std::string_view name);

// True for ReLU^2-fed dense output projections eligible for coalesced col-major sparse-W2 packing
// (shared_experts.w2.weight and ffn.ffn.w2.weight).
bool is_relu2_down_proj_tensor(std::string_view name);

// Reads EXTENSA_M5_SPARSE_W2 (default off). Opt-in toggle for coalesced col-major ReLU^2 sparse-W2
// GPU kernels (A/B/B/A gated against >= +8% on B=1).
bool m5_sparse_down_enabled();

// The first six counts partition the archive: they add up to `total`.
struct CheckpointInventory {
    uint64_t total{0};
    uint64_t dense{0};        // main-model BF16/F32 tensors, without qscale_weight and experts
    uint64_t qscale{0};       // main-model qscale_weight
    uint64_t mxfp4_expert{0}; // main-model expert tensors (4 per expert)
    uint64_t mtp{0};          // every MTP tensor, experts and qscale_weight included
    uint64_t vision{0};       // skipped in text-only mode
    uint64_t unmapped{0};     // unknown name, duplicate, or a known name with the wrong dtype or shape

    uint64_t mtp_expert{0};   // subset of `mtp`
    uint64_t mtp_qscale{0};   // subset of `mtp`
    uint64_t missing{0};      // expected by the config, absent from the archive
    uint64_t vision_bytes{0};
    uint64_t text_bytes{0};
    std::vector<std::string> problems;  // the first few unmapped or missing tensors, with the reason

    uint64_t mapped_text() const { return dense + qscale + mxfp4_expert + mtp; }
    bool ok() const { return unmapped == 0 && missing == 0; }
};

CheckpointInventory validate_checkpoint_tensors(std::span<const TensorInfo> tensors, const Mistral5Config& cfg);
CheckpointInventory validate_checkpoint_tensors(const SafeTensorsArchive& ar, const Mistral5Config& cfg);

// ---------------------------------------------------------------------------------------------------------------
// Structured view of the dense tensors. Pointers stay valid while the archive is open.

struct DenseRef {
    const TensorInfo* weight{nullptr};
    const TensorInfo* qscale{nullptr};  // null for BF16-only layers
};

struct ConnectionRefs {
    const TensorInfo* read_logit{nullptr};
    const TensorInfo* write_logit{nullptr};
    const TensorInfo* retention_logit{nullptr};
};

struct GdpRefs {
    DenseRef wq, wk, wv, wo_gate, wo;
    const TensorInfo* w_decay{nullptr};
    const TensorInfo* w_beta{nullptr};
    const TensorInfo* q_conv1d{nullptr};
    const TensorInfo* k_conv1d{nullptr};
    const TensorInfo* v_conv1d{nullptr};
    const TensorInfo* o_norm{nullptr};
    const TensorInfo* a_log{nullptr};
    const TensorInfo* dt_bias{nullptr};
};

struct DsaRefs {
    DenseRef wq, wk, wv, wo, idx_wq_b, idx_wk;
    const TensorInfo* idx_weights_proj{nullptr};
    const TensorInfo* idx_q_norm_weight{nullptr};
    const TensorInfo* idx_q_norm_bias{nullptr};
    const TensorInfo* idx_k_norm_weight{nullptr};
    const TensorInfo* idx_k_norm_bias{nullptr};
};

struct MoeRefs {
    DenseRef gate, down_proj, up_proj, shared_w1, shared_w2;
    const TensorInfo* router_biases{nullptr};
    const TensorInfo* routed_expert_norm{nullptr};
    const TensorInfo* shortcut_pre_norm{nullptr};    // null on Flash's MTP layer
    const TensorInfo* shortcut_read_logit{nullptr};  // null on MTP layers
};

struct BlockRefs {
    const TensorInfo* mixer_norm{nullptr};
    ConnectionRefs mixer_connection;
    GdpRefs gdp;  // when the mixer is GDP
    DsaRefs dsa;  // when the mixer is DSA
    const TensorInfo* ffn_norm{nullptr};
    ConnectionRefs ffn_connection;
    DenseRef dense_w1, dense_w2;  // when ffn == Dense
    MoeRefs moe;                  // when ffn == Moe
};

struct MtpLayerRefs {
    const TensorInfo* attention_norm{nullptr};
    const TensorInfo* ffn_norm{nullptr};
    DsaRefs dsa;
    MoeRefs moe;
};

struct WeightMap {
    const TensorInfo* tok_embeddings{nullptr};
    const TensorInfo* final_norm{nullptr};
    const TensorInfo* readout_logit{nullptr};
    DenseRef lm_head;
    std::vector<BlockRefs> blocks;  // parallel to Mistral5Config::blocks
    std::vector<MtpLayerRefs> mtp_layers;
    DenseRef mtp_linear;
    const TensorInfo* mtp_norm{nullptr};
    const TensorInfo* mtp_norm_e{nullptr};
    const TensorInfo* mtp_norm_h{nullptr};
    uint32_t num_tensors{0};  // tensors referenced above, qscale_weight included
};

// Checks dtype and shape of every referenced tensor.
bool build_weight_map(const SafeTensorsArchive& ar, const Mistral5Config& cfg, WeightMap& out, std::string& err);

// ---------------------------------------------------------------------------------------------------------------
// Numeric transforms

float bf16_to_f32(uint16_t bits);
void bf16_to_f32(std::span<const uint16_t> src, std::span<float> dst);

// Round-to-nearest-even with saturation at 448, like __nv_cvt_float_to_fp8(__NV_SATFINITE, __NV_E4M3).
uint8_t f32_to_e4m3(float v);
float e4m3_to_f32(uint8_t bits);
float ue8m0_to_f32(uint8_t e);

// Checkpoint path: E8M0 = (f32_bits >> 23) & 0xFF and q = clamp(w / scale, -448, 448).
// Fails if a scale is not a positive normal power of two.
bool convert_checkpoint_mxfp8(std::span<const uint16_t> bf16, std::span<const float> qscale, uint32_t rows, uint32_t cols,
                              uint8_t* dst_e4m3, uint8_t* dst_ue8m0, std::string& err);

// Dynamic path for BF16-only layers and for layers changed by a LoRA merge. Same rule as the GPU kernel
// ops::quantize_bf16_to_mxfp8_block32.
bool quantize_bf16_to_mxfp8_block32_host(std::span<const uint16_t> bf16, uint32_t rows, uint32_t cols,
                                         uint8_t* dst_e4m3, uint8_t* dst_ue8m0, std::string& err);

// Checkpoint head-major [heads, updates, d] rows -> update-major [updates, heads, d] rows, `cols` values per row.
// d == 1 covers w_beta; cols == conv_kernel covers conv1d. src and dst must not overlap.
void head_to_update_major(const uint16_t* src, uint16_t* dst, uint32_t heads, uint32_t updates, uint32_t d, uint32_t cols);

// Row offsets inside the fused GDP matrices. k, v and beta rows are update-major.
struct GdpPackedLayout {
    uint32_t q_row{0}, k_row{0}, v_row{0}, gate_row{0}, wqkv_gate_rows{0};  // [wq, wk, wv, wo_gate]
    uint32_t decay_row{0}, beta_row{0}, decay_beta_rows{0};                 // [w_decay, w_beta]
    uint32_t conv_q_row{0}, conv_k_row{0}, conv_v_row{0}, conv_rows{0};     // [q_conv1d, k_conv1d, v_conv1d]
};
GdpPackedLayout gdp_packed_layout(const GdpConfig& g);

// ---------------------------------------------------------------------------------------------------------------
// Host loaders

// A dense matrix in host memory. When `needs_gpu_quant` is set, `bf16` holds the source and the caller runs the
// quantizer for `format` on the device; otherwise the payload is already in `format`.
struct HostDenseMatrix {
    DenseFormat format{DenseFormat::Bf16};
    bool needs_gpu_quant{false};
    uint32_t rows{0};
    uint32_t cols{0};
    std::vector<uint16_t> bf16;
    std::vector<uint8_t> e4m3;   // [rows, cols]
    std::vector<uint8_t> ue8m0;  // [rows, cols / 32]
};

enum class DynamicQuantSite : uint8_t { Gpu, Host };

// Optional map from TensorInfo* -> already-read raw tensor bytes (used by batched O_DIRECT loaders).
using PreloadedTensorMap = std::unordered_map<const TensorInfo*, const uint8_t*>;

// Applies select_dense_format(). Checkpoint qscale_weight is converted on the host; Q6 always needs the GPU.
bool load_dense_matrix(const SafeTensorsArchive& ar, const DenseRef& ref, DenseRole role, DenseQuantMode mode,
                       DynamicQuantSite site, HostDenseMatrix& out, std::string& err,
                       const PreloadedTensorMap* preloaded = nullptr);

bool load_bf16_tensor(const SafeTensorsArchive& ar, const TensorInfo& t, std::vector<uint16_t>& out, std::string& err,
                      const PreloadedTensorMap* preloaded = nullptr);
// Reads a BF16 or F32 tensor as F32 (A_log, dt_bias, router_biases, wide-residual logits).
bool load_f32_tensor(const SafeTensorsArchive& ar, const TensorInfo& t, std::vector<float>& out, std::string& err,
                     const PreloadedTensorMap* preloaded = nullptr);

struct GdpHostWeights {
    GdpPackedLayout layout;
    HostDenseMatrix wqkv_gate;           // [layout.wqkv_gate_rows, dim]
    HostDenseMatrix wo;                  // [dim, o_rows]
    std::vector<uint16_t> w_decay_beta;  // BF16 [layout.decay_beta_rows, dim]
    std::vector<uint16_t> conv1d;        // BF16 [layout.conv_rows, conv_kernel]
    std::vector<uint16_t> o_norm;        // BF16 [o_rows]
    std::vector<float> a_log;            // F32 [heads]
    std::vector<float> dt_bias;          // F32 [heads]
};
bool load_gdp_host(const SafeTensorsArchive& ar, const Mistral5Config& cfg, const GdpRefs& refs, DenseQuantMode mode,
                   DynamicQuantSite site, GdpHostWeights& out, std::string& err,
                   const PreloadedTensorMap* preloaded = nullptr);

// ---------------------------------------------------------------------------------------------------------------
// Routed experts

// Slot s = expert_slot_id(moe_index, expert); MTP experts follow when include_mtp is set.
// Slots must be whole 4 KiB pages so the store can be read with O_DIRECT.
bool build_expert_store_spec(const SafeTensorsArchive& ar, const Mistral5Config& cfg, bool include_mtp,
                             ExpertStoreSpec& spec, std::string& err);

// Two-tier path: fills an arena of spec.payload_bytes() with the bytes expert_store_build() would write.
// Source ranges are dropped from the page cache as they are consumed.
bool pack_expert_slots(const SafeTensorsArchive& ar, const ExpertStoreSpec& spec, uint8_t* dst, uint64_t dst_bytes,
                       uint32_t num_threads, std::string& err);

}  // namespace extensa::models::mistral5
