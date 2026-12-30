#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#if defined(__CUDACC__)
#define EXTENSA_TREE_HD __host__ __device__ __forceinline__
#else
#define EXTENSA_TREE_HD inline
#endif

namespace extensa::kit {

// Per-position draft proposal distribution (used by stochastic drafting and on-GPU verification).
struct DraftPosDist {
    static constexpr uint32_t kMaxK = 64u;
    int32_t ids[kMaxK]{};
    float probs[kMaxK]{};
    int32_t raw_ids[kMaxK]{};
    float raw_scores[kMaxK]{};
    uint32_t count{0};
    uint32_t raw_count{0};
    float entropy{0.0f};
    uint32_t pad{0};
};

struct alignas(16) DraftStochParams {
    uint64_t seed{42ull};
    int32_t base_pos{0};
    float target_temp{0.7f};
    float top_p{0.95f};
    uint32_t eff_k{40u};
    float rep_penalty{1.0f};
    uint32_t n_pen{0u};
    float beta_low_h{0.75f};
    float beta_high_h{0.85f};
    float fixed_mult{0.0f};
    float beta_low_h_p1{0.75f};
    float beta_high_h_p1{0.85f};
    uint32_t flags{0u};
    float top_p_p0_high_h{0.0f};
    uint32_t eff_k_p0{0u};
};
static_assert(sizeof(DraftStochParams) == 64u, "DraftStochParams must remain 64 bytes");

// Device metadata for graph-fused commit+draft (zero loose commit launches).
struct alignas(16) DFlashCommitMeta {
    uint32_t count{0u};
    int32_t pos0{0};
    uint64_t path_packed{0ull};
    uint32_t branch_b_start{0u};
    uint32_t pad[3]{};
};

// On-GPU speculative verification result payload (pinned 256-byte staging slot).
struct alignas(16) VerifyAcceptResult {
    uint32_t matched_drafts{0};
    uint32_t accepted{1};
    int32_t bonus_tok{-1};
    uint32_t stopped_on_eos{0};

    uint32_t win_branch{0};
    uint32_t win_leaf{0};
    uint64_t win_path_packed{0};
    int32_t win_tokens[8]{};

    float pos0_entropy{0.0f};
    float pos1_entropy{0.0f};
    uint32_t has_ov_grid{0};
    uint32_t has_ov_grid_p1{0};
    float ov_grid[7]{};
    float ov_grid_p1[7]{};

    int32_t rej_tok{-1};
    uint32_t rej_count{0};
    int32_t rej_top_ids[8]{};
    float rej_top_probs[8]{};
};
static_assert(sizeof(VerifyAcceptResult) <= 256u, "VerifyAcceptResult must fit in 256-byte pinned slot");

// Default causal-trim survival threshold.
float causal_trim_tau(bool greedy);

// Zero-extra-V budget-matched causal decision for lossless T>0 2nd-candidate Branch B (V_A + V_B == V_chosen).
inline uint32_t choose_stoch_alt_branch_width(uint32_t V_chosen,
                                              float h0,
                                              float res_mass0,
                                              float top1_nom0,
                                              const float* sigma,
                                              const uint32_t* slot_obs,
                                              uint32_t max_slots,
                                              bool has_b1,
                                              float tree_margin = 0.015f) {
    if (V_chosen < 4u || V_chosen > 8u) return 0u;
    if (h0 < 0.70f || top1_nom0 >= 0.78f) return 0u;

    const float alpha_h0 = fminf(0.96f, fmaxf(0.22f, 1.0f - 0.16f * h0));
    const float s0 = (sigma != nullptr && slot_obs != nullptr && max_slots > 0u && slot_obs[0] >= 4u)
                         ? fminf(0.96f, fmaxf(0.18f, 0.55f * alpha_h0 + 0.45f * sigma[0]))
                         : alpha_h0;
    const uint32_t n_drafts = V_chosen - 1u;
    float reach[8]{};
    reach[0] = s0;
    for (uint32_t j = 1u; j < n_drafts; ++j) {
        const float sj = (sigma != nullptr && slot_obs != nullptr && j < max_slots && slot_obs[j] >= 4u)
                             ? fminf(0.96f, fmaxf(0.15f, sigma[j]))
                             : fminf(0.85f, fmaxf(0.20f, s0 * 0.95f));
        reach[j] = reach[j - 1u] * sj;
    }

    const float loss_1 = reach[n_drafts - 1u];
    const float res_factor = fminf(1.00f, fmaxf(0.35f, 0.40f + 2.50f * res_mass0));
    const float gain_b0 = (1.0f - s0) * 0.45f * res_factor;
    const float net_1 = gain_b0 - loss_1;

    float net_2 = -1.0f;
    if (has_b1 && V_chosen >= 5u && n_drafts >= 4u) {
        const float s1 = (sigma != nullptr && slot_obs != nullptr && max_slots > 1u && slot_obs[1] >= 4u)
                             ? fminf(0.96f, fmaxf(0.15f, sigma[1]))
                             : fminf(0.85f, fmaxf(0.20f, s0 * 0.95f));
        const float gain_b1 = gain_b0 * fminf(0.85f, fmaxf(0.20f, s1 * 0.90f));
        const float loss_2 = reach[n_drafts - 2u] + reach[n_drafts - 1u];
        net_2 = gain_b0 + gain_b1 - loss_2;
    }

    if (net_2 > tree_margin && net_2 > net_1) return 2u;
    if (net_1 > tree_margin) return 1u;
    return 0u;
}

// Zero-extra-V budget-matched break-even decision for lossless T=0.0 2-branch greedy tree (6+1 / 5+2 / 4+3).
// Trades V_B tail slots from Branch A for V_B Markov continuation tokens off pos-0's runner-up strictly inside
// V_chosen <= 8 (V_A = V_chosen - V_B, max 3 branch_split graph keys).
inline uint32_t choose_greedy_alt_branch_width(uint32_t V_chosen,
                                               float p0_sel,
                                               float p2_sel,
                                               const float* b_cont_sel,
                                               uint32_t avail_b,
                                               const float* sigma,
                                               const uint32_t* slot_obs,
                                               uint32_t max_slots,
                                               float tree_margin = 0.025f) {
    if (V_chosen < 4u || V_chosen > 8u || avail_b == 0u) return 0u;
    if (p0_sel >= 0.84f || p2_sel < 0.08f) return 0u;

    const float p0_c = fminf(0.98f, fmaxf(0.10f, p0_sel));
    const float s0 = (sigma != nullptr && slot_obs != nullptr && max_slots > 0u && slot_obs[0] >= 4u)
                         ? fminf(0.98f, fmaxf(0.10f, 0.75f * p0_c + 0.25f * sigma[0]))
                         : p0_c;
    const uint32_t n_drafts = V_chosen - 1u;
    float reach[8]{};
    reach[0] = s0;
    float s_slot[8]{};
    s_slot[0] = s0;
    for (uint32_t j = 1u; j < n_drafts; ++j) {
        const float sj = (sigma != nullptr && slot_obs != nullptr && j < max_slots && slot_obs[j] >= 4u)
                             ? fminf(0.96f, fmaxf(0.15f, sigma[j]))
                             : fminf(0.85f, fmaxf(0.20f, s0 * 0.95f));
        s_slot[j] = sj;
        reach[j] = reach[j - 1u] * sj;
    }

    const float g0 = fminf(fmaxf(0.0f, 1.0f - s0), 0.90f * fminf(0.95f, fmaxf(0.0f, p2_sel)));
    const float net_1 = g0 - reach[n_drafts - 1u];

    float g1 = 0.0f;
    float net_2 = -1.0f;
    if (avail_b >= 2u && V_chosen >= 6u && n_drafts >= 5u) {
        const float b1_p = (b_cont_sel != nullptr && b_cont_sel[0] > 0.0f)
                               ? fminf(0.92f, fmaxf(0.15f, 0.65f * b_cont_sel[0] + 0.35f * s_slot[1]))
                               : fminf(0.85f, fmaxf(0.20f, s_slot[1] * 0.90f));
        g1 = g0 * b1_p * 0.92f;
        net_2 = (g0 + g1) - (reach[n_drafts - 2u] + reach[n_drafts - 1u]);
    }

    float net_3 = -1.0f;
    if (avail_b >= 3u && V_chosen >= 8u && n_drafts >= 7u && g1 > 0.0f) {
        const float b2_p = (b_cont_sel != nullptr && b_cont_sel[1] > 0.0f)
                               ? fminf(0.92f, fmaxf(0.15f, 0.65f * b_cont_sel[1] + 0.35f * s_slot[2]))
                               : fminf(0.85f, fmaxf(0.20f, s_slot[2] * 0.90f));
        const float g2 = g1 * b2_p * 0.92f;
        net_3 = (g0 + g1 + g2) - (reach[n_drafts - 3u] + reach[n_drafts - 2u] + reach[n_drafts - 1u]);
    }

    uint32_t best_vb = 0u;
    float best_net = tree_margin;
    if (net_1 > best_net) { best_net = net_1; best_vb = 1u; }
    if (net_2 > best_net) { best_net = net_2; best_vb = 2u; }
    if (net_3 > best_net) { best_net = net_3; best_vb = 3u; }
    return best_vb;
}

uint32_t compute_causal_trim_window(const float* conf,
                                    const float* conf_expected,
                                    uint32_t max_V,
                                    bool greedy,
                                    float tau_override = -1.0f,
                                    uint32_t kmin_override = 0u);

// Opt-in FLy entropy-gated relaxed speculation (EXTENSA_SPEC_RELAXED=0 / --spec-relaxed, STRICTLY OFF by default).
struct SpecRelaxedConfig {
    float tau{0.0f};
    float min_entropy{1.2f};
    bool enabled() const { return tau > 0.0f; }
};
bool parse_spec_relaxed_spec(const char* raw, SpecRelaxedConfig& out);
SpecRelaxedConfig spec_relaxed_from_env();

// 7-warp counterfactual draft temperature multiplier grid.
inline constexpr uint32_t kStochBetaGridSize = 7u;
inline constexpr float kStochBetaGrid[kStochBetaGridSize] = {
    0.55f, 0.65f, 0.75f, 0.85f, 0.95f, 1.05f, 1.15f
};

// Strictly causal online EMA controller adapting T>0 draft temperature multipliers (beta) from the
// 7-warp counterfactual overlap telemetry (ov_grid / ov_grid_p1) already computed by verify_accept_stochastic_kernel.
// Preserves 100% lossless rejection sampling (depends strictly on prior rounds).
struct StochBetaController {
    struct Stratum {
        float ov_ema[kStochBetaGridSize]{};
        uint32_t obs{0u};
        float beta{0.80f};
        float default_beta{0.80f};

        void reset(float def_b) {
            default_beta = def_b;
            beta = def_b;
            obs = 0u;
            for (uint32_t m = 0u; m < kStochBetaGridSize; ++m) ov_ema[m] = 0.0f;
        }

        void observe(const float* ov) {
            if (ov == nullptr) return;
            const float alpha = (obs < 8u) ? (1.0f / static_cast<float>(obs + 1u)) : 0.10f;
            for (uint32_t m = 0u; m < kStochBetaGridSize; ++m) {
                const float v = fminf(1.0f, fmaxf(0.0f, ov[m]));
                ov_ema[m] = (obs == 0u) ? v : ((1.0f - alpha) * ov_ema[m] + alpha * v);
            }
            ++obs;
            if (obs < 2u) return;

            uint32_t best_m = 0u;
            float best_ov = ov_ema[0];
            for (uint32_t m = 1u; m < kStochBetaGridSize; ++m) {
                if (ov_ema[m] > best_ov) {
                    best_ov = ov_ema[m];
                    best_m = m;
                }
            }
            // Local parabolic refinement around best_m for smooth interpolation between grid points.
            float target_b = kStochBetaGrid[best_m];
            if (best_m > 0u && best_m + 1u < kStochBetaGridSize) {
                const float y_l = ov_ema[best_m - 1u];
                const float y_c = ov_ema[best_m];
                const float y_r = ov_ema[best_m + 1u];
                const float denom = y_l - 2.0f * y_c + y_r;
                if (denom < -1e-6f) {
                    const float delta = fminf(0.5f, fmaxf(-0.5f, 0.5f * (y_l - y_r) / denom));
                    target_b += delta * 0.10f;
                }
            }
            target_b = fminf(kStochBetaGrid[kStochBetaGridSize - 1u], fmaxf(kStochBetaGrid[0], target_b));
            beta = fminf(1.15f, fmaxf(0.55f, 0.70f * beta + 0.30f * target_b));
        }
    };

    Stratum p0_lo{};
    Stratum p0_hi{};
    Stratum p1_lo{};
    Stratum p1_hi{};

    StochBetaController() { reset(); }

    void reset() {
        p0_lo.reset(0.75f);
        p0_hi.reset(0.85f);
        p1_lo.reset(0.75f);
        p1_hi.reset(0.85f);
    }

    void observe_round(bool has_p0, float h0, const float* ov0,
                       bool has_p1, float h1, const float* ov1) {
        if (has_p0 && ov0 != nullptr) {
            if (h0 < 1.2f) p0_lo.observe(ov0);
            else p0_hi.observe(ov0);
        }
        if (has_p1 && ov1 != nullptr) {
            if (h1 < 1.2f) p1_lo.observe(ov1);
            else p1_hi.observe(ov1);
        }
    }

    float beta_low_h() const { return p0_lo.beta; }
    float beta_high_h() const { return p0_hi.beta; }
    float beta_low_h_p1() const { return p1_lo.beta; }
    float beta_high_h_p1() const { return p1_hi.beta; }
};

// Compact 64-byte by-value V<=8 speculative tree descriptor passed directly to CUDA kernels.
struct alignas(8) TreeSpecDesc {
    static constexpr uint32_t kMaxNodes = 8u;
    static constexpr uint32_t kNumTemplates = 6u;

    uint8_t n_nodes{1u};
    uint8_t root_fork_mask{0u};
    uint8_t save_slot0_mask{0u};
    uint8_t save_slot1_mask{0u};
    uint8_t load_slot0_mask{0u};
    uint8_t load_slot1_mask{0u};
    uint8_t det_mask{0u};
    uint8_t flags{0u};  // bit 0: active non-linear tree, bit 1: uses slot 1, bit 2: final root branch is SAM
    uint8_t parent[8]{};
    uint8_t depth[8]{};
    uint8_t child_mask[8]{};
    uint32_t anc_packed[8]{};

    EXTENSA_TREE_HD uint32_t anc(uint32_t node, uint32_t d) const {
        return (anc_packed[node] >> (4u * d)) & 0xFu;
    }

    EXTENSA_TREE_HD bool is_linear() const {
        return (load_slot0_mask == 0u && load_slot1_mask == 0u);
    }

    EXTENSA_TREE_HD bool has_branch() const {
        return (n_nodes > 1u) && !is_linear();
    }

    EXTENSA_TREE_HD bool has_slot1() const {
        return (load_slot1_mask != 0u);
    }

    EXTENSA_TREE_HD bool has_sam_branch() const {
        return (flags & 4u) != 0u;
    }

    EXTENSA_TREE_HD bool is_det(uint32_t node) const {
        return ((det_mask >> node) & 1u) != 0u;
    }

    EXTENSA_TREE_HD uint64_t pack_path_to(uint32_t leaf) const {
        if (leaf >= n_nodes) return 0ull;
        const uint32_t d = depth[leaf];
        bool linear_prefix = true;
        uint64_t packed = 0ull;
        for (uint32_t k = 0u; k <= d; ++k) {
            const uint32_t r = anc(leaf, k);
            if (r != k) linear_prefix = false;
            packed |= (static_cast<uint64_t>(r & 0xFFu) << (8u * k));
        }
        return linear_prefix ? 0ull : packed;
    }

    EXTENSA_TREE_HD uint64_t pack_path_to_always(uint32_t leaf) const {
        if (leaf >= n_nodes) return 0ull;
        const uint32_t d = depth[leaf];
        uint64_t packed = 0ull;
        for (uint32_t k = 0u; k <= d; ++k) {
            packed |= (static_cast<uint64_t>(anc(leaf, k) & 0xFFu) << (8u * k));
        }
        return packed;
    }

    EXTENSA_TREE_HD static uint64_t pack_path_nibbles(uint64_t byte_packed, uint32_t count) {
        if (byte_packed == 0ull || count == 0u) return 0ull;
        const uint32_t lim = (count > 8u) ? 8u : count;
        uint64_t nib = 0ull;
        for (uint32_t k = 0u; k < lim; ++k) {
            const uint64_t r = (byte_packed >> (8u * k)) & 0xFull;
            nib |= (r << (4u * k));
        }
        return nib;
    }

    EXTENSA_TREE_HD static TreeSpecDesc from_parents(uint32_t n, const uint8_t* parents, uint8_t det_m = 0u) {
        TreeSpecDesc d{};
        if (n < 1u) n = 1u;
        if (n > kMaxNodes) n = kMaxNodes;
        d.n_nodes = static_cast<uint8_t>(n);
        d.det_mask = static_cast<uint8_t>(det_m & ((1u << n) - 1u) & ~1u);
        d.parent[0] = 0u;
        d.depth[0] = 0u;
        d.anc_packed[0] = 0u;

        uint8_t child_cnt[8]{};
        for (uint32_t t = 1u; t < n; ++t) {
            uint8_t p = parents[t];
            if (p >= t) p = 0u;
            d.parent[t] = p;
            const uint8_t dep = static_cast<uint8_t>(d.depth[p] + 1u);
            d.depth[t] = dep;
            d.child_mask[p] |= static_cast<uint8_t>(1u << t);
            ++child_cnt[p];
            d.anc_packed[t] = d.anc_packed[p] | (static_cast<uint32_t>(t) << (4u * dep));
            if (p == 0u && t > 1u) {
                d.root_fork_mask |= static_cast<uint8_t>(1u << t);
            }
        }

        bool any_branch = false;
        bool any_slot1 = false;
        for (uint32_t t = 1u; t < n; ++t) {
            const uint8_t p = d.parent[t];
            if (p != static_cast<uint8_t>(t - 1u)) {
                any_branch = true;
                if (p == 0u) {
                    d.save_slot0_mask |= 1u;
                    d.load_slot0_mask |= static_cast<uint8_t>(1u << t);
                } else {
                    d.save_slot1_mask |= static_cast<uint8_t>(1u << p);
                    d.load_slot1_mask |= static_cast<uint8_t>(1u << t);
                    any_slot1 = true;
                }
            }
        }
        d.flags = static_cast<uint8_t>((any_branch ? 1u : 0u) | (any_slot1 ? 2u : 0u));
        return d;
    }

    EXTENSA_TREE_HD static TreeSpecDesc make_linear(uint32_t n) {
        uint8_t p[8] = {0, 0, 1, 2, 3, 4, 5, 6};
        return from_parents(n, p, 0u);
    }

    EXTENSA_TREE_HD static TreeSpecDesc make_two_branch(uint32_t V_A, uint32_t V_B) {
        if (V_A < 1u) V_A = 1u;
        if (V_A + V_B > kMaxNodes) {
            if (V_A >= kMaxNodes) { V_A = kMaxNodes; V_B = 0u; }
            else { V_B = kMaxNodes - V_A; }
        }
        uint8_t p[8]{};
        for (uint32_t i = 1u; i < V_A; ++i) p[i] = static_cast<uint8_t>(i - 1u);
        for (uint32_t j = 0u; j < V_B; ++j) {
            p[V_A + j] = (j == 0u) ? 0u : static_cast<uint8_t>(V_A + j - 1u);
        }
        return from_parents(V_A + V_B, p, 0u);
    }

    EXTENSA_TREE_HD static TreeSpecDesc make_template(uint32_t tpl_id, uint32_t max_nodes = 8u) {
        if (max_nodes < 1u) max_nodes = 1u;
        if (max_nodes > kMaxNodes) max_nodes = kMaxNodes;
        static constexpr uint8_t kTemplates[kNumTemplates][8] = {
            {0, 0, 1, 2, 3, 4, 5, 6},
            {0, 0, 1, 2, 3, 4, 0, 6},
            {0, 0, 1, 2, 3, 1, 0, 6},
            {0, 0, 1, 2, 1, 0, 5, 0},
            {0, 0, 1, 2, 0, 4, 0, 6},
            {0, 0, 1, 1, 0, 4, 0, 0},
        };
        const uint32_t id = (tpl_id < kNumTemplates) ? tpl_id : 0u;
        return from_parents(max_nodes, kTemplates[id], 0u);
    }
};
static_assert(sizeof(TreeSpecDesc) == 64u, "TreeSpecDesc must be exactly 64 bytes");

struct alignas(16) DraftTreeConfig {
    uint32_t max_nodes{8u};
    uint32_t tree_enabled{1u};
    uint32_t sam_alt_len{0u};
    int32_t sam_alt_ids[3]{-1, -1, -1};
    float draft_overhead_ms{2.8f};
    float verify_fixed_ms{14.0f};
    float verify_var_unit_ms{2.2f};
    float sibling_discount{0.72f};
    float sigma[8]{0.70f, 0.65f, 0.60f, 0.55f, 0.50f, 0.45f, 0.40f, 0.35f};
    uint32_t min_nodes{3u};
    float gpu_var_ms_per_tok{0.0f};
    float slot_cal[8]{1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
};
static_assert(sizeof(DraftTreeConfig) <= 256u, "DraftTreeConfig must fit in 256-byte pinned staging slot");

// MoE-aware 6-template Pareto topology DP (identical on GPU and CPU).
EXTENSA_TREE_HD TreeSpecDesc select_optimal_tree_topology(const DraftTreeConfig& cfg,
                                                          float H0,
                                                          const float* root_top_probs,
                                                          uint32_t root_top_cnt,
                                                          uint32_t max_nodes_override = 0u,
                                                          const float* slot_probs = nullptr,
                                                          uint32_t slot_probs_cnt = 0u) {
    const uint32_t raw_max = (max_nodes_override > 0u && max_nodes_override < cfg.max_nodes)
                                 ? max_nodes_override
                                 : cfg.max_nodes;
    const uint32_t max_n = (raw_max > TreeSpecDesc::kMaxNodes)
                               ? TreeSpecDesc::kMaxNodes
                               : ((raw_max < 2u) ? 2u : raw_max);
    const uint32_t min_n = (cfg.min_nodes < 2u) ? 2u : ((cfg.min_nodes > max_n) ? max_n : cfg.min_nodes);
    if (!cfg.tree_enabled || max_n <= 2u) {
        return TreeSpecDesc::make_linear(max_n);
    }

    float cal_p[8]{};
    const bool has_slot_p = (slot_probs != nullptr && slot_probs_cnt > 0u);
    for (uint32_t d = 0u; d < 8u; ++d) {
        if (has_slot_p && d < slot_probs_cnt) {
            const float rp_d = fminf(0.99f, fmaxf(0.01f, slot_probs[d]));
            const float sc_d = (cfg.slot_cal[d] > 0.0f) ? cfg.slot_cal[d] : 1.0f;
            cal_p[d] = fminf(0.99f, fmaxf(0.02f, rp_d * sc_d));
        } else {
            cal_p[d] = fminf(0.95f, fmaxf(0.15f, cfg.sigma[d]));
        }
    }

    const float alpha_h0 = fminf(0.98f, fmaxf(0.22f, 1.0f - 0.16f * H0));
    const float a0_base = has_slot_p
                              ? fminf(0.98f, fmaxf(0.20f, 0.70f * cal_p[0] + 0.30f * alpha_h0))
                              : fminf(0.98f, fmaxf(0.20f, 0.55f * alpha_h0 + 0.45f * cfg.sigma[0]));

    float rp[4] = {0.50f, 0.20f, 0.10f, 0.06f};
    if (root_top_probs != nullptr && root_top_cnt > 0u) {
        for (uint32_t i = 0u; i < 4u; ++i) {
            rp[i] = (i < root_top_cnt) ? fmaxf(0.0f, root_top_probs[i]) : 0.0f;
        }
    } else {
        rp[0] = fminf(0.95f, fmaxf(0.20f, expf(-0.45f * H0)));
        const float rem = 1.0f - rp[0];
        rp[1] = rem * 0.45f;
        rp[2] = rem * 0.25f;
        rp[3] = rem * 0.15f;
    }

    float root_sib_cap[4]{};
    root_sib_cap[0] = a0_base;
    const float cal_ratio = fminf(0.85f, fmaxf(0.35f, a0_base / fmaxf(rp[0], 0.25f)));
    static constexpr float kSibRankDecay[4] = {1.0f, 0.62f, 0.45f, 0.32f};
    float rem_mass = fmaxf(0.0f, 0.85f - root_sib_cap[0]);
    for (uint32_t j = 1u; j < 4u; ++j) {
        const float cap = fminf(rem_mass, rp[j] * cal_ratio * kSibRankDecay[j]);
        root_sib_cap[j] = cap;
        rem_mass = fmaxf(0.0f, rem_mass - cap);
    }

    float cont_p[8]{};
    for (uint32_t d = 0u; d < 8u; ++d) {
        cont_p[d] = cal_p[d];
    }
    const float d2_fork_gain = fminf(0.35f, fmaxf(0.03f, (1.0f - cont_p[1]) * (0.20f + 0.10f * H0)));

    const float fixed_ov = fmaxf(0.1f, cfg.draft_overhead_ms + cfg.verify_fixed_ms);
    const float var_unit = fmaxf(0.0f, cfg.verify_var_unit_ms);
    const float gpu_slope = fmaxf(0.0f, cfg.gpu_var_ms_per_tok);
    const float sib_disc = fminf(1.0f, fmaxf(0.50f, cfg.sibling_discount));

    auto eval_tree = [&](const TreeSpecDesc& t) -> float {
        float reach[8]{};
        reach[0] = 1.0f;
        uint8_t sib_rank_seen[8]{};
        float exp_tok = 1.0f;
        float w_eff = 1.0f;
        for (uint32_t v = 1u; v < t.n_nodes; ++v) {
            const uint32_t p = t.parent[v];
            const uint32_t dep = t.depth[v];
            const uint32_t rank = sib_rank_seen[p]++;
            float edge_p = 0.0f;
            if (p == 0u) {
                edge_p = (rank < 4u) ? root_sib_cap[rank] : (rem_mass * 0.20f);
            } else if (rank == 0u) {
                const float branch_disc = (t.anc(v, 1u) == 1u) ? 1.0f : 0.85f;
                edge_p = cont_p[(dep - 1u) < 8u ? (dep - 1u) : 7u] * branch_disc;
            } else {
                edge_p = d2_fork_gain;
            }
            reach[v] = reach[p] * edge_p;
            exp_tok += reach[v];
            w_eff += (rank == 0u) ? 1.0f : sib_disc;
        }
        float step_ms = 0.1f;
        if (gpu_slope > 0.0f && var_unit < 0.05f) {
            const float gpu_base = fmaxf(0.50f * cfg.verify_fixed_ms, cfg.verify_fixed_ms - 4.5f * gpu_slope);
            step_ms = fmaxf(0.1f, cfg.draft_overhead_ms + gpu_base + gpu_slope * w_eff);
        } else {
            const float gpu_lin = 0.015f * cfg.verify_fixed_ms * static_cast<float>(t.n_nodes > 2u ? (t.n_nodes - 2u) : 0u);
            const float cpu_var = var_unit * powf(w_eff, 0.75f);
            step_ms = fmaxf(0.1f, fixed_ov + gpu_lin + cpu_var);
        }
        return exp_tok / step_ms;
    };

    TreeSpecDesc best = TreeSpecDesc::make_linear(min_n);
    float best_rate = eval_tree(best);

    for (uint32_t n = min_n; n <= max_n; ++n) {
        const TreeSpecDesc cand = TreeSpecDesc::make_linear(n);
        const float r = eval_tree(cand);
        if (r > best_rate) {
            best_rate = r;
            best = cand;
        }
    }

    if (H0 >= 0.95f && rp[0] < 0.68f && max_n >= 4u) {
        const float branch_thresh = best_rate * 1.005f;
        const uint32_t v_lo = (min_n > 4u) ? min_n : 4u;
        for (uint32_t n = v_lo; n <= max_n; ++n) {
            for (uint32_t vb = 1u; vb <= 2u; ++vb) {
                if (n <= vb + 1u) continue;
                const TreeSpecDesc cand = TreeSpecDesc::make_two_branch(n - vb, vb);
                const float r = eval_tree(cand);
                if (r > best_rate && r > branch_thresh) {
                    best_rate = r;
                    best = cand;
                }
            }
            for (uint32_t tpl = 1u; tpl < TreeSpecDesc::kNumTemplates; ++tpl) {
                const TreeSpecDesc cand = TreeSpecDesc::make_template(tpl, n);
                if (!cand.has_branch()) continue;
                const float r = eval_tree(cand);
                if (r > best_rate && r > branch_thresh) {
                    best_rate = r;
                    best = cand;
                }
            }
        }
    }
    return best;
}

// Host-side reference implementation of exact Sequoia + SpecTr-GBV Traversal Verification on any V<=8 tree.
struct TreeVerifyHostResult {
    uint32_t matched_drafts{0u};
    uint32_t accepted{1u};
    uint32_t win_leaf{0u};
    uint64_t win_path_packed{0ull};
    int32_t win_tokens[8]{};
    int32_t bonus_tok{-1};
    uint32_t stopped_on_eos{0u};
};

TreeVerifyHostResult verify_tree_spectr_gbv_host(const TreeSpecDesc& tree,
                                                 const int32_t* node_toks,
                                                 const int32_t* target_ids,
                                                 const float* target_probs,
                                                 const uint32_t* target_cnts,
                                                 uint32_t target_stride,
                                                 const DraftPosDist* draft_dists,
                                                 bool use_block_verify,
                                                 uint64_t seed,
                                                 int32_t base_pos,
                                                 int32_t eos_id,
                                                 int32_t eot_id);

// Shadow-View Suffix Automaton helpers & class (JSON-escaped, Unified Diff, Newton Poly-Prog).
std::string json_unescape_view(std::string_view src);
std::string json_escape_for_string(std::string_view src);
std::string diff_strip_prefix_view(std::string_view src, char* out_active_prefix = nullptr);
std::string diff_reapply_prefix(std::string_view src, char prefix);
bool predict_poly_progression(const int64_t* vals, size_t n, int64_t& out_next, uint32_t& out_degree);

class ShadowViewSam {
public:
    enum class MatchKind : uint8_t {
        None = 0,
        JsonEscaped = 1,
        UnifiedDiff = 2,
        NumericProg = 3,
    };

    struct Proposal {
        MatchKind kind{MatchKind::None};
        uint32_t count{0u};
        uint32_t match_bytes{0u};
        uint32_t poly_degree{0u};
        bool from_prompt{true};
    };

    static constexpr size_t kMaxRawBytes = 65536u;

    ShadowViewSam();
    void reset();
    void extend_raw_text(std::string_view text);
    void sync_tokens(const int32_t* history,
                     size_t count,
                     const std::function<std::string(int32_t)>& decode_tok);

    Proposal propose_text(std::string_view anchor_text,
                          std::string& out_continuation,
                          uint32_t max_bytes = 96u,
                          size_t prompt_bytes = 0u) const;

    Proposal propose_tokens(const int32_t* history,
                            size_t history_len,
                            int32_t anchor_tok,
                            int32_t* out_tokens,
                            uint32_t max_tokens,
                            const std::function<std::string(int32_t)>& decode_tok,
                            const std::function<std::vector<int32_t>(std::string_view)>& encode_text,
                            int32_t eos_id = -1,
                            int32_t eot_id = -1,
                            size_t prompt_tokens = 0u);

    size_t indexed_tokens() const { return indexed_tokens_; }
    size_t raw_bytes() const { return raw_text_.size(); }
    size_t canonical_bytes() const { return canon_text_.size(); }

private:
    struct ByteSamNode {
        int32_t link{-1};
        int32_t len{0};
        int32_t last_pos{-1};
        int32_t prev_pos{-1};
        uint8_t n_inline{0};
        uint8_t keys[4]{};
        int32_t dsts[4]{};
        int32_t overflow{-1};
    };

    int32_t find_edge(int32_t st, uint8_t ch) const;
    void set_edge(int32_t st, uint8_t ch, int32_t dst);
    void sam_extend_byte(uint8_t ch, int32_t pos);
    bool query_canon_suffix(std::string_view query,
                            int32_t max_valid_end_pos,
                            int32_t& out_end_pos,
                            uint32_t& out_match_len) const;
    void rebuild_canon_sam();

    std::string raw_text_;
    std::string canon_text_;
    std::vector<uint32_t> token_raw_end_;
    std::vector<ByteSamNode> nodes_;
    std::vector<std::vector<std::pair<uint8_t, int32_t>>> overflow_;
    int32_t last_{0};
    size_t indexed_tokens_{0u};
    bool has_diff_lines_{false};
    bool prev_at_line_start_{true};
    bool prev_escape_pending_{false};
};

}  // namespace extensa::kit
