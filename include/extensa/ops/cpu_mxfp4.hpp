#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace extensa::ops {

enum class CpuMxfp4Isa : uint8_t {
    Auto = 0,
    Scalar = 1,
    Avx2Fma = 2,
    AvxVnni = 3,
    Avx512Vnni = 4,
};

inline constexpr uint32_t kCpuMxfp4MaxExperts = 16;

const char* cpu_mxfp4_isa_name(CpuMxfp4Isa isa);
bool cpu_mxfp4_isa_supported(CpuMxfp4Isa isa);
CpuMxfp4Isa cpu_mxfp4_best_isa();
size_t cpu_mxfp4_expert_slot_bytes(uint32_t latent_dim, uint32_t inter_dim);
float cpu_mxfp4_ue8m0_to_f32(uint8_t exponent);
float cpu_mxfp4_clamped_relu2(float value, float tanh_clamp_scale = 16.0f);

class CpuMxfp4Pool {
public:
    explicit CpuMxfp4Pool(CpuMxfp4Isa isa = CpuMxfp4Isa::Auto) : requested_isa_(isa) {}
    ~CpuMxfp4Pool();

    CpuMxfp4Pool(const CpuMxfp4Pool&) = delete;
    CpuMxfp4Pool& operator=(const CpuMxfp4Pool&) = delete;

    // A zero thread count selects up to 16 workers; an uninitialized pool computes single-threaded.
    void init(uint32_t num_threads = 0, CpuMxfp4Isa isa = CpuMxfp4Isa::Auto);
    void shutdown();

    // Expert slot order: w1 E2M1, w1 UE8M0, w2 E2M1, w2 UE8M0.
    // Slots contain row-major matrices; each scale byte covers 32 consecutive K weights.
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

    CpuMxfp4Isa isa() const { return isa_; }
    uint32_t num_threads() const { return static_cast<uint32_t>(workers_.size()); }

private:
    struct WorkerScratch {
        std::vector<int8_t> hidden_q8;
        std::vector<float> hidden_scale;
        std::vector<float> hidden_f32;
        std::vector<float> expert_output;
    };

    void ensure_initialized();
    void worker_loop(uint32_t tid);
    void execute_worker(uint32_t tid);
    void submit_impl(const uint8_t* const* expert_ptrs,
                     size_t slot_bytes,
                     const float* weights,
                     uint32_t count,
                     const float* x_batch,
                     const uint16_t* x_batch_bf16,
                     float* y_batch,
                     uint32_t batch,
                     uint32_t latent_dim,
                     uint32_t inter_dim,
                     float tanh_clamp_scale);

    CpuMxfp4Isa requested_isa_{CpuMxfp4Isa::Auto};
    CpuMxfp4Isa isa_{CpuMxfp4Isa::Scalar};
    std::vector<std::thread> workers_;
    std::vector<WorkerScratch> scratch_;
    std::vector<const uint8_t*> job_experts_;
    std::vector<float> job_weights_;
    std::vector<float> owned_input_;
    std::vector<float> partial_output_;
    std::vector<int8_t> input_q8_;
    std::vector<float> input_scale_;
    const float* input_{nullptr};
    float* output_{nullptr};
    size_t slot_bytes_{0};
    uint32_t count_{0};
    uint32_t batch_{0};
    uint32_t latent_dim_{0};
    uint32_t inter_dim_{0};
    float tanh_clamp_scale_{16.0f};

    std::mutex mutex_;
    std::condition_variable cv_;
    uint64_t generation_{0};
    uint32_t done_{0};
    bool pending_{false};
    bool stopping_{false};
};

}  // namespace extensa::ops
