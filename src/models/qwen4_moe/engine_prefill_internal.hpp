// Private implementation state for one GPU prefill chunk.

#pragma once

#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/ops/gemv.hpp"

#include <thread>
#include <type_traits>

namespace extensa::models::qwen4_moe {

struct PrefillWorkspaceView {
    uint32_t T;
    uint32_t n_stage_bufs;
    uint32_t keep_taps;
    uint32_t total_pairs_cap;
    bool need_sparse_qsa;
    uint32_t sparse_scores_stride;
    uint32_t idx_score_rows;
    uint64_t meta_total_bytes;

    // Aliases used by the wide dense and packed expert paths.
    uint64_t mixed_bytes;
    uint64_t moe_inter_bytes;
    uint64_t weight_extra_bytes;
    uint64_t packed_capacity;
    uint64_t taps_offset;  // Offset from the expert cache base for overlapping restore.
    uint8_t* d_blas_ws;

    uint16_t* h_emb_bufs[2];
    uint8_t* h_ple_bufs[2];
    int32_t* h_ids;
    float* h_w;
    uint8_t* h_meta;
    const uint8_t** h_all_slots;
    uint32_t* h_all_uoff;
    uint32_t* h_all_ucnt;
    uint32_t* h_all_ptok;
    float* h_all_pw;

    uint8_t* d_stage[PrefillMegaBatchPlan::kMaxStageBufs];
    float* d_m_R;
    float* d_m_mixed;
    uint16_t* d_m_mixed_bf16;
    uint16_t* d_m_mixed_f16;  // Same storage as BF16, with a disjoint lifetime.
    float* d_m_block_out;
    float* d_m_shared_out;
    float* d_m_moe_acc;
    float* d_m_shared_gate;
    float* d_m_hc_inject;
    int32_t* d_m_router_ids;
    float* d_m_router_w;
    float* d_m_moe_inter;
    uint8_t* d_m_g_meta;
    const uint8_t** d_all_slots;
    uint32_t* d_all_uoff;
    uint32_t* d_all_ucnt;
    uint32_t* d_all_ptok;
    float* d_all_pw;
    float* d_m_taps;
    float* d_route_hits;
    float* h_route_hits;

    uint16_t* d_t_emb;
    uint8_t* d_t_ple;
    float* d_t_xn;
    float* d_t_hc_lo;
    float* d_t_hc_gate;
    float* d_t_tmp8192;
    float* d_t_tmp4096;
    float* d_t_tmp2048;
    float* d_t_tmp512;
    float* d_t_tmp512_b;
    float* d_t_tmp512_c;
    float* d_t_small_a;
    float* d_t_small_b;
    uint16_t* d_t_x_bf16;
    uint16_t* d_w_bf16_primary;
    uint16_t* d_w_bf16_extra;
    float* d_w_f32_primary;
    float* d_w_f32_extra;
    float* d_w_small_f32;
    uint8_t* d_m_x_q8;
    float* d_m_x_sc;
    uint8_t* d_m_inter_q8;
    float* d_m_inter_sc;
    float* d_t_idx_scores;
    int32_t* d_t_idx_cells;
};

static_assert(std::is_trivial_v<PrefillWorkspaceView> && std::is_standard_layout_v<PrefillWorkspaceView>);

struct ExpertSlotLayout;
struct LayerWeights;

struct Qwen4Engine::PrefillChunk {
    using S = Qwen4A3BShape;
    using Clock = std::chrono::steady_clock;
    static constexpr uint32_t kStageHalf = PrefillMegaBatchPlan::kStageHalf;
    static constexpr uint32_t kMaxStageBufs = PrefillMegaBatchPlan::kMaxStageBufs;
    static constexpr uint32_t kMaxWavePairs = PrefillMegaBatchPlan::kMaxWavePairs;
    static constexpr size_t hit_bytes = S::kTotalExperts * sizeof(float);

    Qwen4Engine& engine;
    std::string& err;
    const ExpertSlotLayout& el;
    const int32_t* token_ids;
    uint32_t batch;
    bool compute_last_logits;
    CancelCheck cancel;
    bool* out_cancelled;
    const uint16_t* vision_embs_bf16;
    uint32_t* vision_cursor;
    uint32_t vision_emb_count;
    const int32_t* d_mrope_pos3d_all;
    bool defer_restore;
    bool pf_f32;
    uint32_t NT;
    uint32_t drafter_win;
    bool host_released;
    float env_cpu_share;
    bool experts_pinned;
    bool has_sc6_outliers;
    bool hybrid_cpu_enabled;
    uint32_t n_slots;

    PrefillWorkspaceView ws{};
    uint8_t* cache_base{};
    const uint8_t* host_base{};
    bool file_backed_experts{};
    uint32_t n_borrow{};
    uint32_t active_slots{};
    uint32_t eff_borrow{};
    uint32_t tap_start{};
    float eps{};
    int32_t base_pos{};
    int32_t budget{};

    // The background jobs may use this chunk's state until joined.
    std::vector<uint64_t> ple_rows{};
    int32_t next_prev_tok1{};
    int32_t next_prev_tok2{};
    bool ple_fetch_ok{};
    std::string ple_fetch_err{};
    PleFetchStatsDelta ple_fetch_stats{};
    std::thread ple_fetch_thread{};
    std::thread bounce_pref_thread{};
    bool bounce_pref_ok{true};
    std::string bounce_pref_err{};
    void* ev_tile_h2d[2]{};

    bool use_fp8_tc{};
    bool use_l2_discard{};
    bool large_tiles{};
    bool use_qmma{};
    uint32_t gdn_idx{};
    uint32_t qsa_idx{};
    bool pending_mlp_post_res{};

    struct MoeWave {
        uint32_t u0{0};
        uint32_t nu{0};
        uint32_t p0{0};
        uint32_t np{0};
        uint32_t max_cnt{0u};
        uint32_t stage_buf{0};
        bool prefetched{false};
        bool first_for_buf{true};
        bool last_for_buf{true};
        bool h2d_enqueued{false};
        std::array<uint32_t, kStageHalf> gids{};
    };
    struct LayerPrefetchPlan {
        bool layer_pinned{false};
        bool layer_hybrid_cpu{false};
        bool use_bounce{false};
        uint32_t layer_pref_bufs{0u};
        uint32_t pref_gids[kMaxStageBufs][kStageHalf]{};
        uint32_t pref_n[kMaxStageBufs]{};
        int8_t pref_buf_of_e[S::kNumExperts]{};
    };

    // Reused for all layers in the chunk.
    std::vector<MoeWave> res_waves{};
    std::vector<MoeWave> miss_waves{};
    std::vector<const uint8_t*> cpu_slots{};
    std::vector<uint32_t> cpu_uoff{};
    std::vector<uint32_t> cpu_ucnt{};
    std::array<uint8_t, S::kNumLayers> layer_has_cpu_only{};
    void* ev_h2d[kMaxStageBufs]{};
    void* ev_comp[kMaxStageBufs]{};
    void* ev_bounce[2]{};
    int cur_cuda_dev{};
    uint64_t total_streamed_bytes{};
    double pf_cpu_moe_ms{};
    uint64_t total_cpu_miss_exps{};
    uint64_t total_gpu_miss_exps{};
    PrefillS57Pacer s57_pacer{};
    bool s57_probe_pending{};
    double s57_pending_cpu_ms{};
    bool use_fp4_opt{};
    uint32_t fallback_wave_cap{};
    uint64_t packed_x{};
    uint64_t packed_inter{};
    bool full_wave_fits{};
    bool enable_expert_prefetch{};
    bool can_unpinned_bounce{};
    LayerPrefetchPlan cur_plan{};
    LayerPrefetchPlan next_plan{};
    bool cur_buf_prefetched[kMaxStageBufs]{};
    bool next_buf_prefetched[kMaxStageBufs]{};
    bool resident_map{};
    std::vector<float> prompt_hits{};
    std::array<bool, S::kNumLayers> gpu_routed{};
    bool have_gpu_hits{};

    bool moe_subprofile{};
    bool qsa_subprofile{};
    double pf_setup_ms{}, pf_pref_ms{};
    double pf_ple_ms{}, pf_hc_ms{}, pf_gdn_ms{}, pf_qsa_ms{}, pf_moe_ms{}, pf_rest_ms{};
    double sub_ple_wait_ms{}, sub_ple_gpu_ms{}, sub_moe_group_ms{}, sub_moe_waves_ms{};
    uint32_t sub_unpinned_bounce_layers{};
    uint32_t sub_cross_layer_bufs{};
    double qsa_sub_deq_ms{}, qsa_sub_proj_ms{}, qsa_sub_kv_ms{};
    double qsa_sub_idx_score_ms{}, qsa_sub_idx_topk_ms{};
    double qsa_sub_attn_dense_ms{}, qsa_sub_attn_sparse_ms{}, qsa_sub_out_ms{};

    ~PrefillChunk();
    bool run(const PrefillMegaBatchPlan& plan, Clock::time_point pf_setup_t0);
    bool fail();
    void flush_ignore();
    void print_profile() const;

    bool start_ple_async();
    bool bind_workspace(const PrefillMegaBatchPlan& plan);
    bool upload_embeddings();
    bool run_ple();

    void configure_dense();
    bool run_attention(uint32_t l, const LayerWeights& lw);
    bool run_gdn(const LayerWeights& lw, bool attn_fp8_prequant,
                 uint8_t* d_m_attn_fp8, float* d_m_attn_sc);
    bool run_qsa(const LayerWeights& lw, bool attn_fp8_prequant,
                 uint8_t* d_m_attn_fp8, float* d_m_attn_sc);
    bool read_mlp_input(const LayerWeights& lw, uint8_t*& d_m_mlp_fp8, float*& d_m_mlp_sc);
    bool write_mlp_residual(uint32_t l, bool has_next_layer);
    bool record_final_tap(uint32_t l);
    bool run_hc_tiled(const HyperConnWeights& hc, bool has_inject, bool post_res_from_block_out,
                      uint16_t* mixed_bf16_out, uint8_t* mixed_fp8_out,
                      float* mixed_scales_out, bool write_mixed_f32);

    void init_prompt_hits();
    void collect_gpu_hits();
    bool restore_borrowed_slots(std::string& rerr, bool apply_prompt_seed);
    void init_moe();
    void configure_moe_dispatch();
    void build_layer_prefetch_plan(uint32_t layer_idx, LayerPrefetchPlan& out);
    bool prefetch_layer_experts(uint32_t l, bool has_next_layer);
    bool enqueue_gids_h2d(const uint32_t* gids, uint32_t count, uint32_t stage_buf);
    bool enqueue_gids_bounced(const uint32_t* gids, uint32_t count, uint32_t stage_buf);
    bool run_moe(uint32_t l, const LayerWeights& lw, bool has_next_layer,
                 const uint8_t* d_m_mlp_fp8, const float* d_m_mlp_sc);
    bool finish();

    static Clock::time_point pf_t0() { return Clock::now(); }

    void pf_add(Clock::time_point t0, double& acc) {
        if (engine.profile_) {
            std::string te;
            (void) cuda_stream_sync(engine.dev_.stream, te);
            acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    }
    void qsa_sub_add(Clock::time_point t0, double& acc) {
        if (qsa_subprofile) {
            std::string te;
            (void) cuda_stream_sync(engine.dev_.stream, te);
            acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    }

    template <typename Out>
    bool dense_fp8(const uint8_t* w, const float* ws_scales, const uint8_t* x, const float* xs,
                   Out* y, uint32_t m, uint32_t n, uint32_t k, float alpha,
                   void* stream, std::string& error) {
        constexpr bool bf16 = std::is_same_v<Out, uint16_t>;
        // Route to Blackwell QMMA.SF only on shapes proven faster than cuBLASLt in [w2-bench]:
        //   - small-K fusion wins (hc.up [N=8192,K=256] 2.60x, shared_down [N=2048,K=512] 1.45x)
        //   - large high-M/N BF16 projections (M>=4096, N>=4096: gdn_qkv/qsa_q/gdn_z 1.13-1.20x)
        // Keep M<=2048 gdn/qsa and small-N/large-K F32 (gdn_out, qsa_o, shared_gate/up) on cuBLASLt.
        ops::Fp8Nvfp4Desc nvfp4_desc{};
        const bool packed_non_fp8 = ops::fp8_nvfp4_has_any() && ops::fp8_nvfp4_lookup(w, nvfp4_desc);
        const bool qmma_wins = (k <= 512u && n >= 2048u) || (bf16 && m >= 4096u && n >= 4096u);
        if (use_qmma && !packed_non_fp8 && qmma_wins && m >= 256u && n >= 512u && (k & 63u) == 0u) {
            return ops::gemm_fp8_qmma_sf_dense(w, ws_scales, x, xs, y, bf16, m, n, k, alpha, stream, error);
        }
        if constexpr (bf16) {
            return engine.dev_.blas.gemm_fp8_raw_to_bf16(w, ws_scales, x, xs, y, m, n, k, alpha, stream, error);
        } else {
            return engine.dev_.blas.gemm_fp8_raw(w, ws_scales, x, xs, y, m, n, k, alpha, stream, error);
        }
    }
};

}  // namespace extensa::models::qwen4_moe
