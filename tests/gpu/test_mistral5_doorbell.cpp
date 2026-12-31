#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/kit/moe_mailbox.hpp"
#include "extensa/models/mistral5/ops_doorbell.hpp"
#include "extensa/ops/moe_routing.hpp"
#include "extensa/ops/norms.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace extensa;
using namespace extensa::models::mistral5::kernels;

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

void check_router_and_plan_parity() {
    std::string err;
    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    constexpr uint32_t E = 512u;
    constexpr uint32_t k = 10u;
    constexpr uint32_t L = 768u;
    constexpr uint32_t kMaxB = 32u;
    constexpr float kScale = 3.16f;

    DoorbellGraphState db;
    EXTENSA_ASSERT_MSG(db.init_doorbell(1u, kMaxB, k, L, stream, err), err.c_str());

    VramArena vram;
    EXTENSA_ASSERT_MSG(vram.init(32ull << 20, err), err.c_str());

    auto* d_logits = static_cast<float*>(vram.alloc(sizeof(float) * kMaxB * E, 256));
    auto* d_bias = static_cast<float*>(vram.alloc(sizeof(float) * E, 256));
    auto* d_latent = static_cast<float*>(vram.alloc(sizeof(float) * kMaxB * L, 256));
    auto* d_slots = static_cast<const uint8_t**>(vram.alloc(sizeof(const uint8_t*) * E, 256));
    auto* d_ref_ids = static_cast<int32_t*>(vram.alloc(sizeof(int32_t) * kMaxB * k, 256));
    auto* d_ref_w = static_cast<float*>(vram.alloc(sizeof(float) * kMaxB * k, 256));
    auto* d_out_ids = static_cast<int32_t*>(vram.alloc(sizeof(int32_t) * kMaxB * k, 256));
    auto* d_out_w = static_cast<float*>(vram.alloc(sizeof(float) * kMaxB * k, 256));
    auto* d_u_slots = static_cast<const uint8_t**>(vram.alloc(sizeof(const uint8_t*) * E, 256));
    auto* d_u_off = static_cast<uint32_t*>(vram.alloc(sizeof(uint32_t) * E, 256));
    auto* d_u_cnt = static_cast<uint32_t*>(vram.alloc(sizeof(uint32_t) * E, 256));
    auto* d_p_tok = static_cast<uint32_t*>(vram.alloc(sizeof(uint32_t) * kMaxB * k, 256));
    auto* d_p_pos = static_cast<uint32_t*>(vram.alloc(sizeof(uint32_t) * kMaxB * k, 256));
    auto* d_num_u = static_cast<uint32_t*>(vram.alloc(sizeof(uint32_t), 256));

    std::mt19937 rng(424242u);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<float> h_logits(kMaxB * E);
    std::vector<float> h_bias(E);
    std::vector<float> h_latent(kMaxB * L);
    for (float& v : h_logits) v = dist(rng);
    for (float& v : h_bias) v = dist(rng) * 0.25f;
    for (float& v : h_latent) v = dist(rng);

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_logits, h_logits.data(), sizeof(float) * h_logits.size(), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bias, h_bias.data(), sizeof(float) * h_bias.size(), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_latent, h_latent.data(), sizeof(float) * h_latent.size(), err), err.c_str());

    // Test partial-hit, all-hit, and all-miss slot masks across B in {1, 4, 8, 16, 32} and Score/Logit space.
    for (int mode = 0; mode < 3; ++mode) {
        std::vector<const uint8_t*> h_slots(E, nullptr);
        for (uint32_t e = 0u; e < E; ++e) {
            const bool resident = (mode == 1) ? true : (mode == 2 ? false : ((e % 3u) == 0u));
            if (resident) {
                h_slots[e] = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(0x100000ull + e * 4096ull));
            }
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_slots, h_slots.data(), sizeof(const uint8_t*) * E, err), err.c_str());

        for (uint32_t batch : {1u, 4u, 8u, 16u, 32u}) {
            const bool score_space = ((batch + static_cast<uint32_t>(mode)) & 1u) == 0u;
            const auto space = score_space ? ops::RouterBiasSpace::Score : ops::RouterBiasSpace::Logit;

            EXTENSA_ASSERT_MSG(ops::router_topk_sigmoid_bias(
                                   d_logits, d_bias, d_ref_ids, d_ref_w, batch, E, k, space, kScale, stream, err),
                               err.c_str());

            uint32_t gen = 0u;
            EXTENSA_ASSERT_MSG(db.advance_step_gen(stream, gen, err), err.c_str());
            EXTENSA_ASSERT_MSG(moe_router_and_plan_e512(
                                   d_logits, d_bias, d_slots, d_latent, db.dev_step_gen(), db.dev_slot_base(0u),
                                   db.slot_layout(), batch, E, k, L, score_space, kScale, d_out_ids, d_out_w,
                                   d_u_slots, d_u_off, d_u_cnt, d_p_tok, d_p_pos, db.dev_hit_weights(), d_num_u,
                                   db.dev_has_miss(0u), db.dev_has_gpu_hits(0u), stream, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            const uint32_t pairs = batch * k;
            std::vector<int32_t> ref_ids(pairs), out_ids(pairs);
            std::vector<float> ref_w(pairs), out_w(pairs), hit_w(pairs);
            std::vector<uint32_t> p_pos(pairs), p_tok(pairs);
            uint32_t num_u = 0u, has_miss = 0u, has_gpu = 0u;

            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_ids.data(), d_ref_ids, sizeof(int32_t) * pairs, err) &&
                                   cuda_copy_d2h(ref_w.data(), d_ref_w, sizeof(float) * pairs, err) &&
                                   cuda_copy_d2h(out_ids.data(), d_out_ids, sizeof(int32_t) * pairs, err) &&
                                   cuda_copy_d2h(out_w.data(), d_out_w, sizeof(float) * pairs, err) &&
                                   cuda_copy_d2h(hit_w.data(), db.dev_hit_weights(), sizeof(float) * pairs, err) &&
                                   cuda_copy_d2h(p_pos.data(), d_p_pos, sizeof(uint32_t) * pairs, err) &&
                                   cuda_copy_d2h(p_tok.data(), d_p_tok, sizeof(uint32_t) * pairs, err) &&
                                   cuda_copy_d2h(&num_u, d_num_u, sizeof(uint32_t), err) &&
                                   cuda_copy_d2h(&has_miss, db.dev_has_miss(0u), sizeof(uint32_t), err) &&
                                   cuda_copy_d2h(&has_gpu, db.dev_has_gpu_hits(0u), sizeof(uint32_t), err),
                               err.c_str());

            // 0-ULP bit-exact router parity against moe_routing.cu.
            const auto* hdr = db.host_route_hdr(0u);
            EXTENSA_ASSERT(hdr->route_seq == gen);
            EXTENSA_ASSERT(hdr->batch_rows == batch);
            EXTENSA_ASSERT(hdr->gpu_unique_count == num_u);

            uint32_t expected_misses = 0u;
            uint32_t expected_hits = 0u;
            for (uint32_t p = 0u; p < pairs; ++p) {
                EXTENSA_ASSERT(out_ids[p] == ref_ids[p]);
                EXTENSA_ASSERT(std::memcmp(&out_w[p], &ref_w[p], sizeof(float)) == 0);
                EXTENSA_ASSERT(db.host_ids(0u)[p] == ref_ids[p]);
                EXTENSA_ASSERT(std::memcmp(&db.host_weights(0u)[p], &ref_w[p], sizeof(float)) == 0);
                if (h_slots[static_cast<size_t>(ref_ids[p])] != nullptr) {
                    ++expected_hits;
                    EXTENSA_ASSERT(std::memcmp(&hit_w[p], &ref_w[p], sizeof(float)) == 0);
                    EXTENSA_ASSERT(p_tok[p_pos[p]] == (p / k));
                } else {
                    ++expected_misses;
                    EXTENSA_ASSERT(hit_w[p] == 0.0f);
                    EXTENSA_ASSERT(p_pos[p] == 0u);
                }
            }
            EXTENSA_ASSERT(hdr->miss_pair_count == expected_misses);
            EXTENSA_ASSERT(has_miss == (expected_misses > 0u ? 1u : 0u));
            EXTENSA_ASSERT(has_gpu == (expected_hits > 0u ? 1u : 0u));
            if (expected_misses > 0u) {
                EXTENSA_ASSERT(std::memcmp(db.host_latent_in(0u), h_latent.data(),
                                           sizeof(float) * batch * L) == 0);
            }
        }
    }

    db.release();
    vram.release();
    cuda_stream_destroy(stream);
}

void check_doorbell_graph_replay_and_fault_injection() {
    std::string err;
    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    constexpr uint32_t kLayers = 6u;
    constexpr uint32_t E = 64u;
    constexpr uint32_t k = 4u;
    constexpr uint32_t L = 768u;
    constexpr uint32_t kBatch = 8u;
    constexpr float kEps = 1e-5f;

    DoorbellGraphState db;
    EXTENSA_ASSERT_MSG(db.init_doorbell(kLayers, kBatch, k, L, stream, err), err.c_str());

    VramArena vram;
    EXTENSA_ASSERT_MSG(vram.init(32ull << 20, err), err.c_str());

    auto* d_logits = static_cast<float*>(vram.alloc(sizeof(float) * kBatch * E, 256));
    auto* d_latent = static_cast<float*>(vram.alloc(sizeof(float) * kBatch * L, 256));
    auto* d_gpu_lat = static_cast<float*>(vram.alloc(sizeof(float) * kBatch * L, 256));
    auto* d_cpu_ref = static_cast<float*>(vram.alloc(sizeof(float) * kBatch * L, 256));
    auto* d_norm_bf16 = static_cast<uint16_t*>(vram.alloc(sizeof(uint16_t) * L, 256));
    auto* d_y_out = static_cast<float*>(vram.alloc(sizeof(float) * kBatch * L, 256));
    auto* d_y_ref = static_cast<float*>(vram.alloc(sizeof(float) * kBatch * L, 256));
    auto* d_ahead_buf = static_cast<uint8_t*>(vram.alloc(512ull << 10, 256));
    auto* d_slots = static_cast<const uint8_t**>(vram.alloc(sizeof(const uint8_t*) * kLayers * E, 256));
    auto* d_u_slots = static_cast<const uint8_t**>(vram.alloc(sizeof(const uint8_t*) * E, 256));
    auto* d_u_off = static_cast<uint32_t*>(vram.alloc(sizeof(uint32_t) * E, 256));
    auto* d_u_cnt = static_cast<uint32_t*>(vram.alloc(sizeof(uint32_t) * E, 256));
    auto* d_p_tok = static_cast<uint32_t*>(vram.alloc(sizeof(uint32_t) * kBatch * k, 256));
    auto* d_p_pos = static_cast<uint32_t*>(vram.alloc(sizeof(uint32_t) * kBatch * k, 256));
    auto* d_num_u = static_cast<uint32_t*>(vram.alloc(sizeof(uint32_t), 256));

    std::mt19937 rng(777u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> h_logits(kBatch * E), h_latent(kBatch * L), h_gpu_lat(kBatch * L);
    std::vector<uint16_t> h_norm(L);
    for (float& v : h_logits) v = dist(rng);
    for (float& v : h_latent) v = dist(rng);
    for (float& v : h_gpu_lat) v = dist(rng);
    for (uint16_t& g : h_norm) g = f32_to_bf16(0.5f + std::fabs(dist(rng)));

    // Layer 1: 100% VRAM hit (bypass wait). Layer 2: 0% VRAM hit (all-miss NaN safety!). Others: partial hits.
    std::vector<const uint8_t*> h_slots(kLayers * E, nullptr);
    for (uint32_t l = 0u; l < kLayers; ++l) {
        for (uint32_t e = 0u; e < E; ++e) {
            bool res = false;
            if (l == 1u) res = true;
            else if (l == 2u) res = false;
            else res = ((e & 1u) == 0u);
            if (res) h_slots[l * E + e] = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(0x200000ull + e * 64ull));
        }
    }
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_logits, h_logits.data(), sizeof(float) * h_logits.size(), err) &&
                           cuda_copy_h2d(d_latent, h_latent.data(), sizeof(float) * h_latent.size(), err) &&
                           cuda_copy_h2d(d_gpu_lat, h_gpu_lat.data(), sizeof(float) * h_gpu_lat.size(), err) &&
                           cuda_copy_h2d(d_norm_bf16, h_norm.data(), sizeof(uint16_t) * h_norm.size(), err) &&
                           cuda_copy_h2d(d_slots, h_slots.data(), sizeof(const uint8_t*) * h_slots.size(), err),
                       err.c_str());

    // Capture a 6-layer doorbell graph with short 15 ms timeout (generous for healthy CPU, fast for fault test).
    constexpr uint64_t kTestTimeoutUs = 15000ull;
    void* graph_exec = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_begin_capture(stream, err), err.c_str());
    EXTENSA_ASSERT(doorbell_stream_is_capturing(stream));
    for (uint32_t l = 0u; l < kLayers; ++l) {
        EXTENSA_ASSERT_MSG(moe_router_and_plan_e512(
                               d_logits, nullptr, d_slots + l * E, d_latent, db.dev_step_gen(), db.dev_slot_base(l),
                               db.slot_layout(), kBatch, E, k, L, true, 1.0f, nullptr, nullptr, d_u_slots, d_u_off,
                               d_u_cnt, d_p_tok, d_p_pos, db.dev_hit_weights(), d_num_u, db.dev_has_miss(l),
                               db.dev_has_gpu_hits(l), stream, err),
                           err.c_str());
        DoorbellAheadArg ahead{d_ahead_buf, 256u << 10};
        EXTENSA_ASSERT_MSG(moe_sum_rmsnorm_doorbell(
                               d_gpu_lat, db.dev_y_cpu_out(l), nullptr, d_norm_bf16, d_y_out, db.dev_bell_ptr(l),
                               db.dev_ctrl(), db.dev_step_gen(), db.dev_has_miss(l), db.dev_has_gpu_hits(l), ahead, l,
                               kBatch, L, kEps, kTestTimeoutUs, stream, err),
                           err.c_str());
    }
    EXTENSA_ASSERT_MSG(cuda_stream_end_capture_instantiate(stream, graph_exec, err), err.c_str());
    EXTENSA_ASSERT(!doorbell_stream_is_capturing(stream));

    // Part A: Replay the captured graph for 8 consecutive generations without recapture; verify 0-ULP parity!
    std::vector<float> h_y_cpu(kBatch * L), h_y_out(kBatch * L), h_y_ref(kBatch * L);
    for (uint32_t rep = 0u; rep < 8u; ++rep) {
        db.reset_control_flags();
        uint32_t gen = 0u;
        EXTENSA_ASSERT_MSG(db.advance_step_gen(stream, gen, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_graph_launch(graph_exec, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(doorbell_flush_stream(stream, err), err.c_str());

        for (uint32_t l = 0u; l < kLayers; ++l) {
            auto* rhdr = db.host_route_hdr(l);
            while (std::atomic_ref<uint32_t>(rhdr->route_seq).load(std::memory_order_acquire) != gen) {
                extensa::kit::cpu_spin_pause();
            }
            if (rhdr->miss_pair_count == 0u) {
                EXTENSA_ASSERT(l == 1u);
                continue;
            }
            float* dst = db.host_y_cpu_out(l);
            for (size_t i = 0u; i < h_y_cpu.size(); ++i) {
                const float v = static_cast<float>((rep + 1u) * (l + 1u)) * 0.01f + static_cast<float>(i & 31u) * 0.005f;
                dst[i] = v;
                if (l == kLayers - 1u) h_y_cpu[i] = v;
            }
            std::atomic_ref<uint32_t>(db.host_bell_hdr(l)->bell_seq).store(gen, std::memory_order_release);
        }

        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT(std::atomic_ref<uint32_t>(db.host_ctrl()->gpu_timeout).load(std::memory_order_acquire) == 0u);

        // Compare last layer's output (partial hit + CPU payload) bit-for-bit against moe_latent_sum_rmsnorm.
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cpu_ref, h_y_cpu.data(), sizeof(float) * h_y_cpu.size(), err) &&
                               ops::moe_latent_sum_rmsnorm(d_gpu_lat, d_cpu_ref, nullptr, d_norm_bf16, d_y_ref,
                                                           kBatch, L, kEps, stream, err) &&
                               cuda_stream_sync(stream, err) &&
                               cuda_copy_d2h(h_y_out.data(), d_y_out, sizeof(float) * h_y_out.size(), err) &&
                               cuda_copy_d2h(h_y_ref.data(), d_y_ref, sizeof(float) * h_y_ref.size(), err),
                           err.c_str());
        for (size_t i = 0u; i < h_y_out.size(); ++i) {
            EXTENSA_ASSERT(std::memcmp(&h_y_out[i], &h_y_ref[i], sizeof(float)) == 0);
        }
    }

    // Part B: Deterministic timeout fault-injection on layer 3 (withhold bell_seq); verify fast exit + recovery!
    {
        db.reset_control_flags();
        uint32_t gen = 0u;
        EXTENSA_ASSERT_MSG(db.advance_step_gen(stream, gen, err), err.c_str());
        const auto t0 = std::chrono::steady_clock::now();
        EXTENSA_ASSERT_MSG(cuda_graph_launch(graph_exec, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(doorbell_flush_stream(stream, err), err.c_str());

        for (uint32_t l = 0u; l < 3u; ++l) {
            auto* rhdr = db.host_route_hdr(l);
            while (std::atomic_ref<uint32_t>(rhdr->route_seq).load(std::memory_order_acquire) != gen) {
                extensa::kit::cpu_spin_pause();
            }
            if (rhdr->miss_pair_count == 0u) continue;
            std::fill_n(db.host_y_cpu_out(l), kBatch * L, 0.25f);
            std::atomic_ref<uint32_t>(db.host_bell_hdr(l)->bell_seq).store(gen, std::memory_order_release);
        }
        // Intentionally withhold bell_seq on layer 3 (and layers 4..5 must fast-exit once gpu_timeout==1!).
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();

        EXTENSA_ASSERT(std::atomic_ref<uint32_t>(db.host_ctrl()->gpu_timeout).load(std::memory_order_acquire) == 1u);
        EXTENSA_ASSERT(db.host_ctrl()->timeout_layer == 3u);
        // Must NOT cascade 3x timeouts or wedge the GPU.
        EXTENSA_ASSERT(elapsed_ms < 500);
    }

    // Part C: Host abort unblocks a waiting GPU doorbell immediately and cleanly.
    {
        db.reset_control_flags();
        uint32_t gen = 0u;
        EXTENSA_ASSERT_MSG(db.advance_step_gen(stream, gen, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_graph_launch(graph_exec, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(doorbell_flush_stream(stream, err), err.c_str());
        auto* rhdr0 = db.host_route_hdr(0u);
        while (std::atomic_ref<uint32_t>(rhdr0->route_seq).load(std::memory_order_acquire) != gen) {
            extensa::kit::cpu_spin_pause();
        }
        db.abort_and_reset(stream, nullptr);
        EXTENSA_ASSERT(std::atomic_ref<uint32_t>(db.host_ctrl()->host_abort).load(std::memory_order_acquire) == 0u);
        EXTENSA_ASSERT(std::atomic_ref<uint32_t>(db.host_ctrl()->gpu_timeout).load(std::memory_order_acquire) == 0u);
    }

    // Part D: Post-timeout & post-abort healthy replay succeeds cleanly with 0-ULP parity!
    {
        uint32_t gen = 0u;
        EXTENSA_ASSERT_MSG(db.advance_step_gen(stream, gen, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_graph_launch(graph_exec, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(doorbell_flush_stream(stream, err), err.c_str());
        for (uint32_t l = 0u; l < kLayers; ++l) {
            auto* rhdr = db.host_route_hdr(l);
            while (std::atomic_ref<uint32_t>(rhdr->route_seq).load(std::memory_order_acquire) != gen) {
                extensa::kit::cpu_spin_pause();
            }
            if (rhdr->miss_pair_count == 0u) continue;
            float* dst = db.host_y_cpu_out(l);
            for (size_t i = 0u; i < h_y_cpu.size(); ++i) {
                dst[i] = h_y_cpu[i];
            }
            std::atomic_ref<uint32_t>(db.host_bell_hdr(l)->bell_seq).store(gen, std::memory_order_release);
        }
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT(std::atomic_ref<uint32_t>(db.host_ctrl()->gpu_timeout).load(std::memory_order_acquire) == 0u);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_y_out.data(), d_y_out, sizeof(float) * h_y_out.size(), err), err.c_str());
        for (size_t i = 0u; i < h_y_out.size(); ++i) {
            EXTENSA_ASSERT(std::memcmp(&h_y_out[i], &h_y_ref[i], sizeof(float)) == 0);
        }
    }

    // Part E: All-miss layer (has_gpu_hits == 0) ignores NaN in gpu_latent!
    {
        uint32_t nan_bits = 0x7FC00000u;
        float nan_val = 0.0f;
        std::memcpy(&nan_val, &nan_bits, sizeof(nan_val));
        std::vector<float> h_nan(kBatch * L, nan_val);
        std::vector<float> h_zero(kBatch * L, 0.0f);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gpu_lat, h_nan.data(), sizeof(float) * h_nan.size(), err), err.c_str());

        db.reset_control_flags();
        uint32_t gen = 0u;
        EXTENSA_ASSERT_MSG(db.advance_step_gen(stream, gen, err), err.c_str());
        EXTENSA_ASSERT_MSG(moe_router_and_plan_e512(
                               d_logits, nullptr, d_slots + 2u * E, d_latent, db.dev_step_gen(), db.dev_slot_base(2u),
                               db.slot_layout(), kBatch, E, k, L, true, 1.0f, nullptr, nullptr, d_u_slots, d_u_off,
                               d_u_cnt, d_p_tok, d_p_pos, db.dev_hit_weights(), d_num_u, db.dev_has_miss(2u),
                               db.dev_has_gpu_hits(2u), stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(moe_sum_rmsnorm_doorbell(
                               d_gpu_lat, db.dev_y_cpu_out(2u), nullptr, d_norm_bf16, d_y_out, db.dev_bell_ptr(2u),
                               db.dev_ctrl(), db.dev_step_gen(), db.dev_has_miss(2u), db.dev_has_gpu_hits(2u), {}, 2u,
                               kBatch, L, kEps, kTestTimeoutUs, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(doorbell_flush_stream(stream, err), err.c_str());
        auto* rhdr2 = db.host_route_hdr(2u);
        while (std::atomic_ref<uint32_t>(rhdr2->route_seq).load(std::memory_order_acquire) != gen) {
            extensa::kit::cpu_spin_pause();
        }
        std::memcpy(db.host_y_cpu_out(2u), h_y_cpu.data(), sizeof(float) * h_y_cpu.size());
        std::atomic_ref<uint32_t>(db.host_bell_hdr(2u)->bell_seq).store(gen, std::memory_order_release);
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gpu_lat, h_zero.data(), sizeof(float) * h_zero.size(), err) &&
                               ops::moe_latent_sum_rmsnorm(d_gpu_lat, d_cpu_ref, nullptr, d_norm_bf16, d_y_ref,
                                                           kBatch, L, kEps, stream, err) &&
                               cuda_stream_sync(stream, err) &&
                               cuda_copy_d2h(h_y_out.data(), d_y_out, sizeof(float) * h_y_out.size(), err) &&
                               cuda_copy_d2h(h_y_ref.data(), d_y_ref, sizeof(float) * h_y_ref.size(), err),
                           err.c_str());
        for (size_t i = 0u; i < h_y_out.size(); ++i) {
            EXTENSA_ASSERT(std::isfinite(h_y_out[i]));
            EXTENSA_ASSERT(std::memcmp(&h_y_out[i], &h_y_ref[i], sizeof(float)) == 0);
        }
    }

    cuda_graph_exec_destroy(graph_exec);
    db.release();
    vram.release();
    cuda_stream_destroy(stream);
}

}  // namespace

void test_mistral5_doorbell_gpu() {
    check_router_and_plan_parity();
    check_doorbell_graph_replay_and_fault_injection();
    std::printf("[PASS] test_mistral5_doorbell_gpu\n");
}
