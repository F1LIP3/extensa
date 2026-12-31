#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <sched.h>
#endif

namespace extensa::ops {

enum class CpuMxfp4Isa : uint8_t {
    Auto = 0,
    Scalar = 1,
    Avx2Fma = 2,
    AvxVnni = 3,
    Avx512Vnni = 4,
};

inline constexpr uint32_t kCpuMxfp4MaxExperts = 16;
inline constexpr uint32_t kCpuMxfp4MaxGroupedExperts = 256;
inline constexpr uint32_t kCpuMxfp4MaxVerifyBatch = 32;
inline constexpr uint32_t kCompactMxfp4Magic = 0x3243584Du;  // "MXC2"
inline constexpr uint16_t kCompactMxfp4Version = 1u;

// 64-byte header for a 100% lossless compact MXFP4 routed expert record:
//   - Dead hidden units (entire W2 column == +0/-0) pruned from both W1 rows and W2 columns.
//   - W1 nibbles stored in SIMD-tiled 16-row groups (paired 2x16 tiles for simultaneous ZMM/YMM loads).
//   - W2 nibbles stored COLUMN-MAJOR (latent_dim/2 bytes per live hidden unit) so squared-ReLU zeros
//     skip ~75-80% of W2 DRAM traffic completely.
//   - UE8M0 scales palette-compressed per unit (w in {0, 1, 2, 3, 4, 8} bits/index).
struct CompactMxfp4Header {
    uint32_t magic{0u};
    uint16_t version{0u};
    uint16_t header_bytes{64u};
    uint32_t latent_dim{0u};
    uint32_t inter_dim{0u};
    uint32_t total_bytes{0u};
    uint16_t n_live{0u};
    uint16_t n_dead{0u};
    uint32_t mask_off{0u};
    uint32_t prefix_off{0u};
    uint32_t soff_off{0u};
    uint32_t w1_off{0u};
    uint32_t w2_off{0u};
    uint32_t scales_off{0u};
    uint32_t scale_bytes{0u};
    uint32_t reserved[3]{0u, 0u, 0u};
};
static_assert(sizeof(CompactMxfp4Header) == 64u);

struct CompactMxfp4EncodeInfo {
    uint32_t n_live{0u};
    uint32_t n_dead{0u};
    size_t scale_bytes{0u};
    size_t total_bytes{0u};
    uint32_t w1_units{0u};
    uint32_t w2_units{0u};
    uint32_t w1_width_hist[9]{};
    uint32_t w2_width_hist[9]{};
};

const char* cpu_mxfp4_isa_name(CpuMxfp4Isa isa);
bool cpu_mxfp4_isa_supported(CpuMxfp4Isa isa);
CpuMxfp4Isa cpu_mxfp4_best_isa();
size_t cpu_mxfp4_expert_slot_bytes(uint32_t latent_dim, uint32_t inter_dim);
float cpu_mxfp4_ue8m0_to_f32(uint8_t exponent);
float cpu_mxfp4_clamped_relu2(float value, float tanh_clamp_scale = 16.0f);

// Worst-case encoded compact record size (guaranteed sufficient buffer size for any valid expert).
size_t compact_mxfp4_max_bytes(uint32_t latent_dim, uint32_t inter_dim);

// Lossless encode from 4 raw Hugging Face safetensors tensors (row-major W1/W2 + UE8M0 scales)
// into a 64-byte-aligned compact MXC2 record. Returns exact encoded byte count, or 0 on error.
size_t compact_mxfp4_encode_parts(const uint8_t* w1_nib,
                                  const uint8_t* w1_scale,
                                  const uint8_t* w2_nib,
                                  const uint8_t* w2_scale,
                                  uint32_t latent_dim,
                                  uint32_t inter_dim,
                                  uint8_t* dst,
                                  size_t dst_capacity,
                                  CompactMxfp4EncodeInfo* info = nullptr);

// Lossless encode from a canonical contiguous slot [w1_nib, w1_scale, w2_nib, w2_scale].
size_t compact_mxfp4_encode(const uint8_t* raw_canonical_slot,
                            uint32_t latent_dim,
                            uint32_t inter_dim,
                            uint8_t* dst,
                            size_t dst_capacity,
                            CompactMxfp4EncodeInfo* info = nullptr);

// Bit-exact lossless decode from a compact MXC2 record back to canonical GPU slot layout.
bool compact_mxfp4_decode_canonical(const uint8_t* compact_record,
                                    uint8_t* dst_canonical,
                                    size_t dst_capacity);

// Fast structural integrity check of a compact MXC2 record (~2-3 us).
bool compact_mxfp4_validate(const uint8_t* compact_record, size_t buffer_bytes);

class CpuMxfp4Pool {
public:
    explicit CpuMxfp4Pool(CpuMxfp4Isa isa = CpuMxfp4Isa::Auto) : requested_isa_(isa) {}
    ~CpuMxfp4Pool();

    CpuMxfp4Pool(const CpuMxfp4Pool&) = delete;
    CpuMxfp4Pool& operator=(const CpuMxfp4Pool&) = delete;

    // A zero thread count selects the discovered physical P+E topology (excluding LP-E cores).
    // An uninitialized pool computes single-threaded on the caller thread.
    void init(uint32_t num_threads = 0, CpuMxfp4Isa isa = CpuMxfp4Isa::Auto);
    void shutdown();

    // Legacy canonical slot API (100% backwards-compatible):
    // Expert slot order: w1 E2M1, w1 UE8M0, w2 E2M1, w2 UE8M0 (row-major).
    void submit(const uint8_t* const* expert_ptrs,
                size_t slot_bytes,
                const float* weights,
                uint32_t count,
                const float* x_batch,
                float* y_batch,
                uint32_t batch,
                uint32_t latent_dim,
                uint32_t inter_dim,
                float tanh_clamp_scale = 16.0f);
    void submit_bf16(const uint8_t* const* expert_ptrs,
                     size_t slot_bytes,
                     const float* weights,
                     uint32_t count,
                     const uint16_t* x_batch_bf16,
                     float* y_batch,
                     uint32_t batch,
                     uint32_t latent_dim,
                     uint32_t inter_dim,
                     float tanh_clamp_scale = 16.0f);
    void wait();

    void compute_experts(const uint8_t* const* expert_ptrs,
                         size_t slot_bytes,
                         const float* weights,
                         uint32_t count,
                         const float* x_batch,
                         float* y_batch,
                         uint32_t batch,
                         uint32_t latent_dim,
                         uint32_t inter_dim,
                         float tanh_clamp_scale = 16.0f);
    void compute_experts_bf16(const uint8_t* const* expert_ptrs,
                              size_t slot_bytes,
                              const float* weights,
                              uint32_t count,
                              const uint16_t* x_batch_bf16,
                              float* y_batch,
                              uint32_t batch,
                              uint32_t latent_dim,
                              uint32_t inter_dim,
                              float tanh_clamp_scale = 16.0f);

    // Compact MXC2 weighted-sum API (64-task fine-grained parallelism, column-major W2 ReLU^2 skip).
    // Evaluates `count` compact records against `batch` input rows:
    //   y_batch[b, :] = sum_{e=0..count-1} weights[e] * Expert_e(x_batch[b, :])
    void submit_compact(const uint8_t* const* compact_records,
                        const float* weights,
                        uint32_t count,
                        const float* x_batch,
                        float* y_batch,
                        uint32_t batch,
                        uint32_t latent_dim,
                        uint32_t inter_dim,
                        float tanh_clamp_scale = 16.0f);
    void compute_compact(const uint8_t* const* compact_records,
                         const float* weights,
                         uint32_t count,
                         const float* x_batch,
                         float* y_batch,
                         uint32_t batch,
                         uint32_t latent_dim,
                         uint32_t inter_dim,
                         float tanh_clamp_scale = 16.0f);

    // Deduplicated grouped verify API for B=1..32 speculative decode / prefill chunks:
    // Each unique compact record `u in [0, num_unique)` is streamed ONCE from DDR5 across all
    // tokens routed to it (`pair_tok[unique_off[u] .. unique_off[u] + unique_cnt[u])`), using
    // fused multi-token W2 active-column union (`hm_all`) and accumulating weighted outputs into
    // `y_batch[tok, :]` (zeroed at entry).
    void submit_grouped_compact(const uint8_t* const* unique_records,
                                const uint32_t* unique_off,
                                const uint32_t* unique_cnt,
                                uint32_t num_unique,
                                const uint32_t* pair_tok,
                                const float* pair_w,
                                const float* x_batch,
                                float* y_batch,
                                uint32_t batch,
                                uint32_t latent_dim,
                                uint32_t inter_dim,
                                float tanh_clamp_scale = 16.0f);
    void compute_grouped_compact(const uint8_t* const* unique_records,
                                 const uint32_t* unique_off,
                                 const uint32_t* unique_cnt,
                                 uint32_t num_unique,
                                 const uint32_t* pair_tok,
                                 const float* pair_w,
                                 const float* x_batch,
                                 float* y_batch,
                                 uint32_t batch,
                                 uint32_t latent_dim,
                                 uint32_t inter_dim,
                                 float tanh_clamp_scale = 16.0f);

    // Optional L3 cache pre-warming list of predicted next-layer compact RAM records (B<=2).
    // Idle workers stride-load W1+scales into L3 during inter-layer spin gaps before WaitPkg sleep.
    void set_warm_list(const uint8_t* const* compact_records, uint32_t count);
    void clear_warm_list();

    CpuMxfp4Isa isa() const { return isa_; }
    uint32_t num_threads() const { return total_threads_; }
    uint32_t p_core_count() const { return num_pcores_; }
    bool uses_waitpkg() const { return use_waitpkg_; }

private:
    enum class JobKind : uint8_t {
        None = 0,
        RawWeighted = 1,
        CompactWeighted = 2,
        CompactGrouped = 3,
    };

    struct AlignedScratch;

    void ensure_initialized();
    void worker_loop(uint32_t tid);
    void execute_tasks(uint32_t tid);
    void reduce_expert_partials(uint32_t e_idx);
    void reduce_job_outputs();
    void touch_warm_list_step(uint32_t tid, uint64_t seen_epoch);
    void dispatch_job(bool sync_on_caller);
    void prepare_inputs(const float* x_batch, const uint16_t* x_batch_bf16,
                        uint32_t batch, uint32_t latent_dim);
    void submit_raw_impl(const uint8_t* const* expert_ptrs,
                         size_t slot_bytes,
                         const float* weights,
                         uint32_t count,
                         const float* x_batch,
                         const uint16_t* x_batch_bf16,
                         float* y_batch,
                         uint32_t batch,
                         uint32_t latent_dim,
                         uint32_t inter_dim,
                         float tanh_clamp_scale,
                         bool sync_on_caller);
    void submit_compact_impl(const uint8_t* const* compact_records,
                             const float* weights,
                             uint32_t count,
                             const float* x_batch,
                             float* y_batch,
                             uint32_t batch,
                             uint32_t latent_dim,
                             uint32_t inter_dim,
                             float tanh_clamp_scale,
                             bool sync_on_caller);
    void submit_grouped_compact_impl(const uint8_t* const* unique_records,
                                     const uint32_t* unique_off,
                                     const uint32_t* unique_cnt,
                                     uint32_t num_unique,
                                     const uint32_t* pair_tok,
                                     const float* pair_w,
                                     const float* x_batch,
                                     float* y_batch,
                                     uint32_t batch,
                                     uint32_t latent_dim,
                                     uint32_t inter_dim,
                                     float tanh_clamp_scale,
                                     bool sync_on_caller);

    CpuMxfp4Isa requested_isa_{CpuMxfp4Isa::Auto};
    CpuMxfp4Isa isa_{CpuMxfp4Isa::Scalar};
    bool exact_w1_{false};
    bool use_waitpkg_{false};
    bool use_hybrid_spin_{true};
    uint32_t pcore_spin_us_{35u};
    uint64_t tsc_per_us_{3000ull};
    uint32_t total_threads_{0u};
    uint32_t num_pcores_{0u};
    std::vector<uint32_t> worker_cpus_;
    std::vector<std::thread> workers_;

    // Per-worker cache-line-aligned scratch allocated once in init() (zero hot-path malloc!).
    AlignedScratch* scratch_pool_{nullptr};
    uint32_t scratch_count_{0u};

    // Job description buffers (pre-sized, reused across calls).
    JobKind job_kind_{JobKind::None};
    std::vector<const uint8_t*> job_experts_;
    std::vector<float> job_weights_;
    std::vector<uint32_t> job_u_off_;
    std::vector<uint32_t> job_u_cnt_;
    std::vector<uint32_t> job_u_partial_base_;
    std::vector<uint32_t> job_pair_tok_;
    std::vector<float> job_pair_w_;
    std::vector<float> owned_input_;
    std::vector<int8_t> input_q8_;
    std::vector<float> input_scale_;
    std::vector<int32_t> input_corr_;
    std::vector<float> task_partials_;   // Canonical deterministic per-task partials (0-ULP 1T==NT & B=1==B=2..32)
    std::vector<float> expert_outputs_;  // Parallel lock-free `edone_` per-expert/pair reduced outputs
    std::vector<uint8_t> task_dirty_;
    size_t total_partial_slots_{0u};
    uint32_t total_pairs_{0u};
    uint32_t max_u_cnt_{0u};
    static constexpr uint32_t kPartialRing = 4u;
    std::array<std::atomic<uint32_t>, kCpuMxfp4MaxGroupedExperts> edone_{};
    std::array<std::atomic<uint32_t>, kPartialRing> ring_ready_{};
    std::thread::id init_thread_id_{};
    bool has_saved_affinity_{false};
#ifndef _WIN32
    cpu_set_t saved_caller_affinity_{};
#else
    uintptr_t saved_win_affinity_{0u};
#endif

    const float* input_{nullptr};
    float* output_{nullptr};
    size_t slot_bytes_{0u};
    uint32_t count_{0u};
    uint32_t batch_{0u};
    uint32_t latent_dim_{0u};
    uint32_t inter_dim_{0u};
    uint32_t tasks_per_expert_{0u};
    uint32_t total_tasks_{0u};
    uint32_t tail_guard_{0u};
    float tanh_clamp_scale_{16.0f};

    // Lock-free synchronization (WaitPkg + futex fallback).
    alignas(64) std::atomic<uint64_t> epoch_{0ull};
    alignas(64) std::atomic<uint32_t> next_task_{0u};
    alignas(64) std::atomic<uint32_t> done_workers_{0u};
    alignas(64) std::atomic<uint32_t> sleeping_{0u};
    alignas(64) std::atomic<bool> stop_{false};
    bool pending_{false};
    std::mutex cv_mu_;
    std::condition_variable cv_;

    // Lock-free WarmList (next-layer L3 pre-warming while spinning).
    static constexpr uint32_t kMaxWarmRecords = 16u;
    std::atomic<const uint8_t*> warm_ptrs_[kMaxWarmRecords]{};
    std::atomic<uint32_t> warm_count_{0u};
    std::atomic<uint64_t> warm_gen_{0ull};
    alignas(64) std::atomic<uint32_t> warm_active_{0u};
};

}  // namespace extensa::ops
