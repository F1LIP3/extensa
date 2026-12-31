#pragma once

// Dual-mode Pixtral 1.67B Vision encoder for Mistral 5 (0 MiB permanent VRAM).
// - Path 2 (Borrowed-VRAM GPU): temporarily borrows unpinned expert slots, streams BF16 weights
//   straight from raw HF safetensors (with POSIX_FADV_DONTNEED on <=32 GB hosts), restores slots in 4-7 ms.
// - Path 1 (Zero-VRAM CPU): AVX-512 BF16 (vdpbf16ps) / portable AVX2 FMA fallback.
// - 8-entry 64 MiB vision embedding LRU cache + Tekken [IMG]/[IMG_BREAK]/[IMG_END] + ImageSpanKey builder.

#include "extensa/core/guardrails.hpp"
#include "extensa/core/image_codec.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/core/safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace extensa::ops {
class BlasContext;
}

namespace extensa::models::mistral5 {

enum class VisionDeviceMode : uint8_t {
    Auto = 0,
    Gpu = 1,
    Cpu = 2,
};

inline const char* vision_device_mode_name(VisionDeviceMode m) noexcept {
    switch (m) {
        case VisionDeviceMode::Auto: return "auto";
        case VisionDeviceMode::Gpu: return "gpu";
        case VisionDeviceMode::Cpu: return "cpu";
    }
    return "auto";
}

struct PixtralVisionConfig {
    bool has_vision{false};
    uint32_t hidden_size{2048};
    uint32_t intermediate_size{6144};
    uint32_t num_hidden_layers{30};
    uint32_t num_attention_heads{16};
    uint32_t head_dim{128};
    uint32_t num_channels{3};
    uint32_t patch_size{14};
    uint32_t spatial_merge_size{2};
    uint32_t max_image_size{1540};
    uint32_t text_hidden_size{3072};
    double rope_theta{10000.0};
    float norm_eps{1e-5f};
    bool pre_mm_projector_norm{true};
    bool gelu_tanh_approximate{true};

    // Tekken special image token IDs from params.json
    int32_t image_token_id{10};
    int32_t image_break_token_id{12};
    int32_t image_end_token_id{13};

    // CLIP / Pixtral RGB normalization constants
    float image_mean[3]{0.48145466f, 0.4578275f, 0.40821073f};
    float image_std[3]{0.26862954f, 0.26130258f, 0.27577711f};

    uint32_t patch_dim() const noexcept {
        return num_channels * patch_size * patch_size;
    }
    uint32_t merge_input_dim() const noexcept {
        return hidden_size * spatial_merge_size * spatial_merge_size;
    }
};

struct PixtralImageGrid {
    uint32_t patch_h{0};
    uint32_t patch_w{0};
    uint32_t merge_size{2};

    uint32_t num_patches() const noexcept { return patch_h * patch_w; }
    uint32_t merged_h() const noexcept { return merge_size > 0 ? patch_h / merge_size : 0u; }
    uint32_t merged_w() const noexcept { return merge_size > 0 ? patch_w / merge_size : 0u; }
    uint32_t merged_tokens() const noexcept { return merged_h() * merged_w(); }
    // Tekken grid: merged_h rows of (merged_w [IMG] + 1 [IMG_BREAK]/[IMG_END]).
    uint32_t expanded_tokens() const noexcept { return merged_h() * (merged_w() + 1u); }
};

struct PixtralPreprocessedImage {
    PixtralImageGrid grid{};
    // [num_patches, num_channels * patch_size * patch_size] normalized FP32 patches in row-major order.
    std::vector<float> patches;
    uint64_t hash_lo{0};
    uint64_t hash_hi{0};
};

struct PixtralEncodedImage {
    PixtralImageGrid grid{};
    // [merged_tokens, text_hidden_size] BF16 embeddings ready for [IMG] token substitution.
    std::vector<uint16_t> embeddings_bf16;
    uint64_t hash_lo{0};
    uint64_t hash_hi{0};

    uint64_t byte_size() const noexcept {
        return static_cast<uint64_t>(embeddings_bf16.size()) * sizeof(uint16_t);
    }
};

struct PixtralVisionStats {
    bool enabled{false};
    VisionDeviceMode configured_mode{VisionDeviceMode::Auto};
    std::string last_device{"none"};
    uint64_t images_encoded{0};
    uint64_t cache_hits{0};
    double last_encode_ms{0.0};
    uint32_t lru_entries{0};
    uint64_t lru_bytes{0};
};

// Parse EXTENSA_M5_VISION_DEVICE (auto|gpu|cpu, default auto).
VisionDeviceMode resolve_vision_device_mode() noexcept;

// Load Pixtral vision config from params.json (or infer from safetensors headers if present).
bool load_pixtral_vision_config(const std::string& model_dir,
                                uint32_t text_hidden_size,
                                PixtralVisionConfig& out,
                                std::string& err);

// Resize (bicubic, preserving aspect ratio, snapped to patch_size * merge_size), normalize,
// extract [S, C*P*P] patches, and compute deterministic 128-bit FastHash64 content key.
bool preprocess_pixtral_image(const RgbImage& img,
                              const PixtralVisionConfig& cfg,
                              PixtralPreprocessedImage& out,
                              std::string& err);

// Expand each single [IMG] placeholder in `token_ids` into Tekken's 2D grid of
// [IMG], [IMG_BREAK], and [IMG_END], and emit matching ImageSpanKey entries for Radix prefix caching.
bool expand_pixtral_image_tokens(std::vector<int32_t>& token_ids,
                                 const std::vector<PixtralPreprocessedImage>& images,
                                 const PixtralVisionConfig& cfg,
                                 std::vector<ImageSpanKey>& out_spans,
                                 std::string& err);

// 8-entry / 64 MiB LRU cache for encoded Pixtral vision embeddings.
class VisionEmbeddingLru {
public:
    static constexpr uint32_t kDefaultMaxEntries = 8u;
    static constexpr uint64_t kDefaultMaxBytes = 64ull << 20;

    explicit VisionEmbeddingLru(uint32_t max_entries = kDefaultMaxEntries,
                                uint64_t max_bytes = kDefaultMaxBytes) noexcept
        : max_entries_(max_entries), max_bytes_(max_bytes) {}

    bool lookup(uint64_t hash_lo, uint64_t hash_hi, PixtralEncodedImage& out);
    void insert(const PixtralEncodedImage& encoded);
    void trim_to(uint32_t keep_entries);
    void clear();

    uint32_t entries() const noexcept;
    uint64_t bytes() const noexcept;

private:
    struct Key {
        uint64_t lo{0};
        uint64_t hi{0};
        bool operator==(const Key& o) const noexcept { return lo == o.lo && hi == o.hi; }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            return static_cast<size_t>(k.lo ^ (k.hi * 0x9E3779B97F4A7C15ull));
        }
    };
    struct Entry {
        Key key{};
        PixtralEncodedImage image{};
        uint64_t bytes{0};
    };

    void evict_locked(uint32_t entry_limit, uint64_t byte_limit);

    uint32_t max_entries_{kDefaultMaxEntries};
    uint64_t max_bytes_{kDefaultMaxBytes};
    mutable std::mutex mu_;
    std::list<Entry> lru_;
    std::unordered_map<Key, std::list<Entry>::iterator, KeyHash> index_;
    uint64_t total_bytes_{0};
};

// Dual-mode Pixtral 1.67B encoder reading raw HF safetensors directly with 0 permanent VRAM.
class PixtralVisionEncoder {
public:
    PixtralVisionEncoder();
    ~PixtralVisionEncoder();

    PixtralVisionEncoder(const PixtralVisionEncoder&) = delete;
    PixtralVisionEncoder& operator=(const PixtralVisionEncoder&) = delete;

    // Metadata-only initialization (0 weight bytes loaded, 0 VRAM allocated).
    bool init(const std::string& model_dir, uint32_t text_hidden_size, std::string& err);
    // Fast-path init reusing already-parsed vision tensor metadata from engine startup (0 JSON re-parse).
    bool init_preindexed(const std::string& model_dir,
                         uint32_t text_hidden_size,
                         const std::vector<std::string>& shard_paths,
                         std::vector<TensorInfo> vision_tensors,
                         std::string& err);
    bool is_available() const noexcept { return cfg_.has_vision && archive_open_; }
    const PixtralVisionConfig& config() const noexcept { return cfg_; }
    VisionEmbeddingLru& cache() noexcept { return cache_; }
    const VisionEmbeddingLru& cache() const noexcept { return cache_; }
    PixtralVisionStats stats() const;

    void set_device_mode(VisionDeviceMode mode) noexcept { device_mode_ = mode; }
    VisionDeviceMode device_mode() const noexcept { return device_mode_; }

    // Decide GPU (Path 2) vs CPU (Path 1) based on configured mode, guardrails, and unpinned slot availability.
    VisionDeviceMode select_device(uint32_t unpinned_slots,
                                   bool ram_backed_restore,
                                   const GuardrailDecision& gd,
                                   uint32_t needed_slots) const noexcept;

    // Estimate borrowed VRAM bytes needed for Path 2 GPU encoding of `num_patches`.
    uint64_t estimate_gpu_workspace_bytes(uint32_t num_patches) const noexcept;

    // Path 1: Zero-VRAM CPU forward pass (AVX-512 BF16 / AVX2 FMA), streaming per block from raw safetensors.
    bool encode_image_cpu(const PixtralPreprocessedImage& img,
                          PixtralEncodedImage& out,
                          uint32_t num_threads,
                          std::string& err);

    // Path 2: Borrowed-VRAM GPU forward pass (0 cudaMalloc; runs strictly inside borrowed_vram).
    // Callers owning an idle pre-allocated pinned staging buffer (e.g. engine bulk_compact_stage_)
    // may pass it via external_host_ring to avoid any runtime cudaHostAlloc compaction stall.
    bool encode_image_gpu(const PixtralPreprocessedImage& img,
                          PixtralEncodedImage& out,
                          ::extensa::ops::BlasContext* blas,
                          void* stream,
                          void* copy_stream,
                          uint8_t* borrowed_vram,
                          uint64_t borrowed_vram_bytes,
                          std::string& err,
                          uint8_t* external_host_ring = nullptr,
                          uint64_t external_host_ring_bytes = 0);

    void record_cache_hit() noexcept;
    void record_encode(const char* device_label, double elapsed_ms) noexcept;

private:
    bool read_tensor_bf16_raw(const std::string& name,
                              uint64_t expected_elems,
                              uint16_t* dst,
                              bool advise_dontneed,
                              std::string& err) const;

    struct GpuHostRing;

    std::string model_dir_;
    PixtralVisionConfig cfg_{};
    SafeTensorsArchive archive_;
    bool archive_open_{false};
    VisionDeviceMode device_mode_{VisionDeviceMode::Auto};
    std::unique_ptr<GpuHostRing> gpu_host_ring_;
    VisionEmbeddingLru cache_{};

    mutable std::mutex stats_mu_;
    std::string last_device_{"none"};
    uint64_t images_encoded_{0};
    uint64_t cache_hits_{0};
    double last_encode_ms_{0.0};
};

// Optional AVX-512 BF16 CPU GEMM kernel (compiled in vision_cpu_avx512.cpp with runtime CPUID dispatch).
namespace cpu_vision {
bool avx512_bf16_compiled() noexcept;
// Computes C[m_rows, n_cols] (+= if accumulate) = A_bf16[m_rows, k_dim] @ B_bf16[n_cols, k_dim]^T.
void bf16_gemm_rows_avx512(const uint16_t* a_bf16,
                           const uint16_t* b_bf16,
                           float* c_f32,
                           uint32_t m_start,
                           uint32_t m_end,
                           uint32_t n_cols,
                           uint32_t k_dim,
                           bool accumulate) noexcept;
}  // namespace cpu_vision

// Zero-spill CUDA kernels for Path 2 Borrowed-VRAM Pixtral GPU execution (vision_ops.cu).
namespace vision_ops {

bool rmsnorm_bf16w_to_bf16(const float* x_f32,
                           const uint16_t* w_bf16,
                           uint16_t* out_bf16,
                           uint32_t rows,
                           uint32_t dim,
                           float eps,
                           void* stream,
                           std::string& err);

bool rmsnorm_bf16w_inplace_f32(float* x_f32,
                               const uint16_t* w_bf16,
                               uint32_t rows,
                               uint32_t dim,
                               float eps,
                               void* stream,
                               std::string& err);

bool f32_to_bf16_vec(const float* in_f32,
                     uint16_t* out_bf16,
                     uint64_t numel,
                     void* stream,
                     std::string& err);

bool apply_rope_2d_pack_q_bf16(const float* q_f32,
                               uint16_t* q_h_bf16,
                               uint32_t row_offset,
                               uint32_t row_count,
                               uint32_t total_rows,
                               uint32_t grid_w,
                               uint32_t num_heads,
                               uint32_t head_dim,
                               float rope_theta,
                               float inv_sqrt_d,
                               void* stream,
                               std::string& err);

bool apply_rope_2d_pack_k_bf16(const float* k_f32,
                               uint16_t* k_h_bf16,
                               uint32_t row_offset,
                               uint32_t row_count,
                               uint32_t total_rows,
                               uint32_t grid_w,
                               uint32_t num_heads,
                               uint32_t head_dim,
                               float rope_theta,
                               void* stream,
                               std::string& err);

bool pack_v_head_transposed_bf16(const float* v_f32,
                                 uint16_t* v_ht_bf16,
                                 uint32_t row_offset,
                                 uint32_t row_count,
                                 uint32_t total_rows,
                                 uint32_t num_heads,
                                 uint32_t head_dim,
                                 void* stream,
                                 std::string& err);

bool softmax_rows_f32_to_bf16(const float* scores_f32,
                              uint16_t* probs_bf16,
                              uint32_t rows,
                              uint32_t cols,
                              void* stream,
                              std::string& err);

bool scatter_head_out_bf16(const float* head_tile_f32,
                           uint16_t* out_bf16,
                           uint32_t q0,
                           uint32_t bq,
                           uint32_t head_idx,
                           uint32_t num_heads,
                           uint32_t head_dim,
                           void* stream,
                           std::string& err);

bool add_residual_f32(float* dst_f32,
                      const float* src_f32,
                      uint64_t numel,
                      void* stream,
                      std::string& err);

bool swiglu_f32_to_bf16(const float* gate_f32,
                        const float* up_f32,
                        uint16_t* out_bf16,
                        uint64_t numel,
                        void* stream,
                        std::string& err);

bool patch_merge_unfold_bf16(const float* x_f32,
                             uint16_t* out_bf16,
                             uint32_t grid_h,
                             uint32_t grid_w,
                             uint32_t merge_size,
                             uint32_t dim,
                             void* stream,
                             std::string& err);

bool gelu_tanh_f32_to_bf16(const float* in_f32,
                           uint16_t* out_bf16,
                           uint64_t numel,
                           void* stream,
                           std::string& err);

}  // namespace vision_ops

}  // namespace extensa::models::mistral5
