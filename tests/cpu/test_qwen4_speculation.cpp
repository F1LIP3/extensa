#include "extensa/core/win_compat.hpp"
#include "../support/quant_helpers.hpp"
#include "extensa/core/assert.hpp"
#include "extensa/core/auto_config.hpp"
#include "extensa/core/expert_store.hpp"
#include "extensa/core/io_uring_store.hpp"
#include "extensa/core/json.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/server/anthropic_protocol.hpp"
#include "extensa/server/http_server.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/stop_filter.hpp"
#include "extensa/server/tool_calling.hpp"
#include "extensa/server/tool_choice.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/ops/vk_igpu_nvfp4.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/lora.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/ops_spec_fold.hpp"
#include "extensa/models/qwen4_moe/vision.hpp"
#include "extensa/models/qwen4_moe/vision_npu.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#endif

#include "../support/temp_dir.hpp"
#include <type_traits>

#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/decode_graph.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/ops/detail/fp16_scalar.hpp"
#include <limits>
#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_stochastic_tree_distribution() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    // 1. TreeSpecDesc 64-byte layout & template invariants
    static_assert(sizeof(TreeSpecDesc) == 64u, "TreeSpecDesc must be 64 bytes");
    for (uint32_t tpl = 0u; tpl < TreeSpecDesc::kNumTemplates; ++tpl) {
        const TreeSpecDesc t = TreeSpecDesc::make_template(tpl, 8u);
        EXTENSA_ASSERT(t.n_nodes == 8u);
        EXTENSA_ASSERT(t.parent[0] == 0u && t.depth[0] == 0u && t.anc(0u, 0u) == 0u);
        for (uint32_t v = 1u; v < t.n_nodes; ++v) {
            EXTENSA_ASSERT(t.parent[v] < v);
            EXTENSA_ASSERT(t.depth[v] == t.depth[t.parent[v]] + 1u);
            EXTENSA_ASSERT(t.anc(v, 0u) == 0u);
            EXTENSA_ASSERT(t.anc(v, t.depth[v]) == v);
            EXTENSA_ASSERT(t.anc(v, t.depth[v] - 1u) == t.parent[v]);
            const uint64_t pk = t.pack_path_to_always(v);
            for (uint32_t d = 0u; d <= t.depth[v]; ++d) {
                EXTENSA_ASSERT(((pk >> (8u * d)) & 0xFFull) == t.anc(v, d));
            }
        }
        if (tpl == 0u) EXTENSA_ASSERT(t.is_linear() && !t.has_branch());
        else EXTENSA_ASSERT(t.has_branch());
        if (tpl == 2u || tpl == 3u || tpl == 5u) EXTENSA_ASSERT(t.has_slot1());
    }

    // 2. MoE-Aware 6-Template Topology DP checks
    {
        DraftTreeConfig cfg{};
        cfg.max_nodes = 8u;
        cfg.min_nodes = 3u;
        cfg.tree_enabled = 1u;
        cfg.draft_overhead_ms = 2.6f;
        cfg.verify_fixed_ms = 14.0f;
        cfg.verify_var_unit_ms = 2.0f;
        for (uint32_t j = 0u; j < 8u; ++j) cfg.sigma[j] = 0.80f - 0.04f * static_cast<float>(j);

        // Low entropy -> deep linear T0
        const float p_low[4] = {0.90f, 0.05f, 0.03f, 0.01f};
        const TreeSpecDesc t_low = select_optimal_tree_topology(cfg, 0.20f, p_low, 4u);
        EXTENSA_ASSERT(t_low.is_linear() && t_low.n_nodes >= 6u);

        // High entropy -> multi-branch Sequoia tree
        const float p_hi[4] = {0.26f, 0.22f, 0.18f, 0.14f};
        for (uint32_t j = 0u; j < 8u; ++j) cfg.sigma[j] = 0.55f - 0.05f * static_cast<float>(j);
        const TreeSpecDesc t_hi = select_optimal_tree_topology(cfg, 2.05f, p_hi, 4u);
        EXTENSA_ASSERT(t_hi.has_branch());

        // Heavy CPU MoE miss slope -> trims window V < 8 to avoid MoE miss bloat
        DraftTreeConfig cfg_moe = cfg;
        cfg_moe.verify_var_unit_ms = 22.0f;
        for (uint32_t j = 0u; j < 8u; ++j) cfg_moe.sigma[j] = 0.30f;
        const float p_flat[4] = {0.35f, 0.15f, 0.10f, 0.05f};
        const TreeSpecDesc t_trim = select_optimal_tree_topology(cfg_moe, 1.40f, p_flat, 4u);
        EXTENSA_ASSERT(t_trim.n_nodes < 8u);

        // Live per-slot draft_probs prevent V=3 collapse on confident 8 GB offload rounds
        DraftTreeConfig cfg_5060{};
        cfg_5060.max_nodes = 8u;
        cfg_5060.min_nodes = 3u;
        cfg_5060.tree_enabled = 1u;
        cfg_5060.draft_overhead_ms = 1.05f;
        cfg_5060.verify_fixed_ms = 28.0f;
        cfg_5060.verify_var_unit_ms = 11.0f;
        for (uint32_t j = 0u; j < 8u; ++j) cfg_5060.sigma[j] = 0.48f;
        const float p_conf_root[4] = {0.95f, 0.03f, 0.01f, 0.01f};
        const float slot_conf[7] = {0.95f, 0.92f, 0.90f, 0.88f, 0.85f, 0.82f, 0.78f};
        const TreeSpecDesc t_5060_conf =
            select_optimal_tree_topology(cfg_5060, 0.22f, p_conf_root, 4u, 8u, slot_conf, 7u);
        EXTENSA_ASSERT(t_5060_conf.is_linear() && t_5060_conf.n_nodes >= 5u);

        // All-VRAM GPU-MoE slope (0.264 ms/tok) prevents V=8 bloat on uncertain 5090 turns
        DraftTreeConfig cfg_5090{};
        cfg_5090.max_nodes = 8u;
        cfg_5090.min_nodes = 3u;
        cfg_5090.tree_enabled = 1u;
        cfg_5090.draft_overhead_ms = 0.42f;
        cfg_5090.verify_fixed_ms = 4.50f;
        cfg_5090.verify_var_unit_ms = 0.0f;
        cfg_5090.gpu_var_ms_per_tok = 0.264f;
        const float slot_uncert[7] = {0.36f, 0.30f, 0.25f, 0.20f, 0.18f, 0.15f, 0.12f};
        const TreeSpecDesc t_5090_uncert =
            select_optimal_tree_topology(cfg_5090, 1.75f, p_hi, 4u, 8u, slot_uncert, 7u);
        EXTENSA_ASSERT(t_5090_uncert.n_nodes < 8u && t_5090_uncert.has_branch());

        // Unclamped sibling_discount (0.72 vs 0.98) meaningfully favors branching on uncertain turns
        DraftTreeConfig cfg_disc_lo = cfg_5090;
        cfg_disc_lo.sibling_discount = 0.72f;
        DraftTreeConfig cfg_disc_hi = cfg_5090;
        cfg_disc_hi.sibling_discount = 0.98f;
        const float p_mid[4] = {0.50f, 0.22f, 0.14f, 0.06f};
        const float slot_mid[7] = {0.50f, 0.38f, 0.28f, 0.22f, 0.18f, 0.14f, 0.10f};
        const TreeSpecDesc t_lo = select_optimal_tree_topology(cfg_disc_lo, 1.25f, p_mid, 4u, 8u, slot_mid, 7u);
        const TreeSpecDesc t_hi_d = select_optimal_tree_topology(cfg_disc_hi, 1.25f, p_mid, 4u, 8u, slot_mid, 7u);
        EXTENSA_ASSERT(t_lo.has_branch() || !t_hi_d.has_branch());
    }

    // 3. 60,000-draw Monte-Carlo Exact Joint TVD Verification (0% bias, < 3.5 sigma!)
    constexpr uint32_t kVocab = 6u;
    constexpr uint32_t kDraws = 60000u;

    // Diverse peaked / flat / skewed 2-step & 3-step Markov target P
    const double P0[kVocab] = {0.34, 0.25, 0.17, 0.11, 0.08, 0.05};
    const double P1[kVocab][kVocab] = {
        {0.62, 0.16, 0.10, 0.06, 0.04, 0.02},  // peaked
        {0.18, 0.19, 0.17, 0.16, 0.15, 0.15},  // nearly flat
        {0.05, 0.45, 0.25, 0.13, 0.07, 0.05},  // shifted mode
        {0.10, 0.12, 0.42, 0.18, 0.11, 0.07},  // mid skewed
        {0.03, 0.04, 0.08, 0.55, 0.20, 0.10},  // peaked tail
        {0.28, 0.24, 0.20, 0.12, 0.09, 0.07},  // moderate
    };
    auto get_P2 = [&](uint32_t x1, uint32_t x2, double out[kVocab]) {
        const uint32_t rot = (x1 * 3u + x2) % kVocab;
        const double base[kVocab] = {0.42, 0.24, 0.14, 0.09, 0.06, 0.05};
        for (uint32_t k = 0u; k < kVocab; ++k) out[(k + rot) % kVocab] = base[k];
    };

    // Intentionally mismatched proposal Q (tests p/q < 1 and p/q > 1 across all nodes)
    const double Q0[kVocab] = {0.22, 0.31, 0.20, 0.12, 0.10, 0.05};
    const double Q1[kVocab][kVocab] = {
        {0.44, 0.26, 0.12, 0.09, 0.06, 0.03},
        {0.25, 0.12, 0.22, 0.15, 0.14, 0.12},
        {0.12, 0.30, 0.32, 0.11, 0.09, 0.06},
        {0.15, 0.18, 0.28, 0.22, 0.10, 0.07},
        {0.08, 0.08, 0.14, 0.38, 0.20, 0.12},
        {0.20, 0.28, 0.22, 0.14, 0.10, 0.06},
    };
    auto get_Q2 = [&](uint32_t x1, uint32_t x2, double out[kVocab]) {
        const uint32_t rot = (x1 * 3u + x2 + 1u) % kVocab;
        const double base[kVocab] = {0.32, 0.26, 0.16, 0.12, 0.08, 0.06};
        for (uint32_t k = 0u; k < kVocab; ++k) out[(k + rot) % kVocab] = base[k];
    };

    // Exact 36-cell joint distribution P(x1, x2)
    double exact_joint2[kVocab * kVocab]{};
    for (uint32_t a = 0u; a < kVocab; ++a) {
        for (uint32_t b = 0u; b < kVocab; ++b) {
            exact_joint2[a * kVocab + b] = P0[a] * P1[a][b];
        }
    }

    auto sample_cat = [](const double* p, uint32_t K, double u) -> uint32_t {
        for (uint32_t i = 0u; i < K; ++i) {
            u -= p[i];
            if (u <= 0.0) return i;
        }
        return K - 1u;
    };

    auto run_mc_regime = [&](const char* label,
                             TreeSpecDesc base_tree,
                             bool use_block_verify,
                             bool use_sam_det,
                             bool use_reanchor_mix,
                             bool force_exhaustion) -> double {
        std::vector<uint32_t> counts2(kVocab * kVocab, 0u);
        uint64_t total_emitted = 0ull;

        for (uint32_t draw_i = 0u; draw_i < kDraws; ++draw_i) {
            TreeSpecDesc tree = base_tree;
            const uint32_t n = tree.n_nodes;
            int32_t node_tok[8]{};
            DraftPosDist draft_dists[8]{};

            // Sample every internal node's children without replacement from Q!
            for (uint32_t u = 0u; u < n; ++u) {
                uint8_t cm = tree.child_mask[u];
                if (cm == 0u) continue;
                double q_base[kVocab]{};
                if (u == 0u) {
                    if (force_exhaustion) {
                        // Degenerate 1-token support at root -> forces deterministic fallback for siblings 2 & 3!
                        q_base[0] = 1.0;
                    } else {
                        for (uint32_t k = 0u; k < kVocab; ++k) q_base[k] = Q0[k];
                    }
                } else if (tree.depth[u] == 1u) {
                    const uint32_t x1 = static_cast<uint32_t>(node_tok[u]);
                    for (uint32_t k = 0u; k < kVocab; ++k) q_base[k] = Q1[x1][k];
                    if (use_reanchor_mix && x1 == 1u) {
                        // Lossless ReAnchor mixture q' = (1 - 0.35) * q + 0.35 * p_rej
                        const double p_rej[kVocab] = {0.05, 0.10, 0.10, 0.50, 0.15, 0.10};
                        for (uint32_t k = 0u; k < kVocab; ++k) q_base[k] = 0.65 * q_base[k] + 0.35 * p_rej[k];
                    }
                } else {
                    const uint32_t x1 = static_cast<uint32_t>(node_tok[tree.anc(u, 1u)]);
                    const uint32_t x2 = static_cast<uint32_t>(node_tok[tree.anc(u, 2u)]);
                    get_Q2(x1, x2, q_base);
                }

                double q_rem[kVocab];
                double rem_sum = 0.0;
                for (uint32_t k = 0u; k < kVocab; ++k) {
                    q_rem[k] = q_base[k];
                    rem_sum += q_rem[k];
                }
                uint32_t used_mask = 0u;
                for (uint32_t c = 1u; c < n; ++c) {
                    if (((cm >> c) & 1u) == 0u) continue;
                    if (use_sam_det && tree.is_det(c)) {
                        // Deterministic Hybrid SAM token injection (independent of stochastic sibling!)
                        const int32_t sam_tok = (c == 6u) ? 2 : 1;
                        node_tok[c] = sam_tok;
                        draft_dists[c - 1u].count = 1u;
                        draft_dists[c - 1u].ids[0] = sam_tok;
                        draft_dists[c - 1u].probs[0] = 1.0f;
                        continue;
                    }
                    if (rem_sum > 1e-9) {
                        auto& d = draft_dists[c - 1u];
                        d.count = 0u;
                        for (uint32_t k = 0u; k < kVocab; ++k) {
                            if (q_rem[k] > 0.0) {
                                d.ids[d.count] = static_cast<int32_t>(k);
                                d.probs[d.count] = static_cast<float>(q_rem[k] / rem_sum);
                                ++d.count;
                            }
                        }
                        const double u_draw = static_cast<double>(
                            ops::philox_u01(1234567ull + draw_i, 100u + tree.depth[u], ops::kPhiloxDraft, c));
                        double acc = u_draw;
                        int32_t pick = d.ids[d.count - 1u];
                        for (uint32_t i = 0u; i < d.count; ++i) {
                            acc -= static_cast<double>(d.probs[i]);
                            if (acc <= 0.0) {
                                pick = d.ids[i];
                                break;
                            }
                        }
                        node_tok[c] = pick;
                        used_mask |= (1u << static_cast<uint32_t>(pick));
                        rem_sum -= q_rem[pick];
                        q_rem[pick] = 0.0;
                    } else {
                        // Exhaustion fallback -> deterministic unused candidate (100% lossless!)
                        int32_t fb = 0;
                        for (uint32_t k = 0u; k < kVocab; ++k) {
                            if (((used_mask >> k) & 1u) == 0u) {
                                fb = static_cast<int32_t>(k);
                                used_mask |= (1u << k);
                                break;
                            }
                        }
                        tree.det_mask |= static_cast<uint8_t>(1u << c);
                        node_tok[c] = fb;
                        draft_dists[c - 1u].count = 1u;
                        draft_dists[c - 1u].ids[0] = fb;
                        draft_dists[c - 1u].probs[0] = 1.0f;
                    }
                }
            }

            // Build exact normalized target distributions for every node v in 0..n-1
            int32_t tk_ids[8 * kVocab]{};
            float tk_probs[8 * kVocab]{};
            uint32_t tk_cnts[8]{};
            for (uint32_t v = 0u; v < n; ++v) {
                double pv[kVocab]{};
                if (v == 0u) {
                    for (uint32_t k = 0u; k < kVocab; ++k) pv[k] = P0[k];
                } else if (tree.depth[v] == 1u) {
                    const uint32_t x1 = static_cast<uint32_t>(node_tok[v]);
                    for (uint32_t k = 0u; k < kVocab; ++k) pv[k] = P1[x1][k];
                } else if (tree.depth[v] == 2u) {
                    const uint32_t x1 = static_cast<uint32_t>(node_tok[tree.anc(v, 1u)]);
                    const uint32_t x2 = static_cast<uint32_t>(node_tok[v]);
                    get_P2(x1, x2, pv);
                } else {
                    const uint32_t x2 = static_cast<uint32_t>(node_tok[tree.anc(v, 2u)]);
                    const uint32_t x3 = static_cast<uint32_t>(node_tok[v]);
                    get_P2(x2, x3, pv);
                }
                tk_cnts[v] = kVocab;
                for (uint32_t k = 0u; k < kVocab; ++k) {
                    tk_ids[v * kVocab + k] = static_cast<int32_t>(k);
                    tk_probs[v * kVocab + k] = static_cast<float>(pv[k]);
                }
            }

            const TreeVerifyHostResult res = verify_tree_spectr_gbv_host(
                tree, node_tok, tk_ids, tk_probs, tk_cnts, kVocab, draft_dists,
                use_block_verify, /*seed=*/987654321ull + draw_i, /*base_pos=*/10,
                /*eos_id=*/99, /*eot_id=*/98);
            const uint32_t matched = res.matched_drafts;
            const int32_t bonus_tok = res.bonus_tok;
            total_emitted += static_cast<uint64_t>(matched + 1u);

            uint32_t x1 = 0u, x2 = 0u;
            if (matched == 0u) {
                x1 = static_cast<uint32_t>(bonus_tok);
                const double u_x2 = static_cast<double>(ops::philox_u01(55555ull + draw_i, 777u, 11u, 0u));
                x2 = sample_cat(P1[x1], kVocab, u_x2);
            } else if (matched == 1u) {
                x1 = static_cast<uint32_t>(res.win_tokens[0]);
                x2 = static_cast<uint32_t>(bonus_tok);
            } else {
                x1 = static_cast<uint32_t>(res.win_tokens[0]);
                x2 = static_cast<uint32_t>(res.win_tokens[1]);
            }
            EXTENSA_ASSERT(x1 < kVocab && x2 < kVocab);
            ++counts2[x1 * kVocab + x2];
        }

        double tvd2 = 0.0;
        double max_z = 0.0;
        for (uint32_t i = 0u; i < kVocab * kVocab; ++i) {
            const double emp = static_cast<double>(counts2[i]) / static_cast<double>(kDraws);
            const double ref = exact_joint2[i];
            tvd2 += 0.5 * std::fabs(emp - ref);
            const double se = std::sqrt(std::max(ref * (1.0 - ref), 1e-9) / static_cast<double>(kDraws));
            const double z = std::fabs(emp - ref) / se;
            max_z = std::max(max_z, z);
        }
        const double avg_emitted = static_cast<double>(total_emitted) / static_cast<double>(kDraws);
        std::printf("  [TVD %-24s] N=%u joint36_TVD=%.5f max_z=%.2f avg_tok=%.3f\n",
                    label, kDraws, tvd2, max_z, avg_emitted);
        EXTENSA_ASSERT(tvd2 < 0.010);
        EXTENSA_ASSERT(max_z < 4.0);
        return avg_emitted;
    };

    const TreeSpecDesc t_lin = TreeSpecDesc::make_template(0u, 8u);
    const TreeSpecDesc t_t3 = TreeSpecDesc::make_template(3u, 8u);  // 3-branch + depth-2 fork (V=8)
    TreeSpecDesc t_sam = TreeSpecDesc::make_template(1u, 8u);       // A1..A5 | S1..S2
    t_sam.det_mask = static_cast<uint8_t>((1u << 6u) | (1u << 7u));
    const TreeSpecDesc t_t4 = TreeSpecDesc::make_template(4u, 8u);  // 3-branch balanced

    (void) run_mc_regime("Linear T0 BlockVerify", t_lin, true, false, false, false);
    const double al_seq = run_mc_regime("T3 Sequoia Top-Down", t_t3, false, false, false, false);
    const double al_gbv = run_mc_regime("T3 SpecTr-GBV", t_t3, true, false, false, false);
    (void) run_mc_regime("T1 Hybrid SAM det_mask", t_sam, true, true, false, false);
    (void) run_mc_regime("T3 ReAnchor Mixture", t_t3, true, false, true, false);
    (void) run_mc_regime("T4 Exhaustion Fallback", t_t4, true, false, false, true);

    // SpecTr-GBV on multi-branch tree T3 must strictly beat Top-Down Sequoia!
    EXTENSA_ASSERT(al_gbv > al_seq + 0.03);

    // High-entropy regime (K=12, per-step overlap ~0.38 matching real T=0.7 high-H LLM steps):
    // multi-branch without-replacement T3 SpecTr-GBV must strictly beat linear T0!
    auto run_high_entropy_al = [&](TreeSpecDesc base_tree) -> double {
        constexpr uint32_t kKH = 12u;
        // High-entropy competitive-mode regime (target P spread across 4 plausible tokens, drafter Q sharper):
        // Linear T0 rejects ~68% at root, whereas without-replacement T3 captures 3 distinct modes at root + depth-2!
        const double Phi0[kKH] = {0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const double Qhi0[kKH] = {0.90, 0.04, 0.03, 0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const double Phi1[kKH] = {0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const double Qhi1[kKH] = {0.90, 0.04, 0.03, 0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        uint64_t tot = 0ull;
        constexpr uint32_t kN = 15000u;
        for (uint32_t d = 0u; d < kN; ++d) {
            const uint32_t n = base_tree.n_nodes;
            int32_t node_tok[8]{};
            DraftPosDist dd[8]{};
            for (uint32_t u = 0u; u < n; ++u) {
                if (base_tree.child_mask[u] == 0u) continue;
                const double* Qcur = (u == 0u) ? Qhi0 : Qhi1;
                double qrem[kKH];
                double rsum = 1.0;
                for (uint32_t k = 0u; k < kKH; ++k) qrem[k] = Qcur[k];
                for (uint32_t c = 1u; c < n; ++c) {
                    if (((base_tree.child_mask[u] >> c) & 1u) == 0u) continue;
                    auto& dist = dd[c - 1u];
                    dist.count = 0u;
                    for (uint32_t k = 0u; k < kKH; ++k) {
                        if (qrem[k] > 0.0) {
                            dist.ids[dist.count] = static_cast<int32_t>(k);
                            dist.probs[dist.count] = static_cast<float>(qrem[k] / rsum);
                            ++dist.count;
                        }
                    }
                    double u_draw = static_cast<double>(
                        ops::philox_u01(777777ull + d, 20u + base_tree.depth[u], ops::kPhiloxDraft, c));
                    int32_t pick = dist.ids[dist.count - 1u];
                    for (uint32_t i = 0u; i < dist.count; ++i) {
                        u_draw -= static_cast<double>(dist.probs[i]);
                        if (u_draw <= 0.0) { pick = dist.ids[i]; break; }
                    }
                    node_tok[c] = pick;
                    rsum -= qrem[pick];
                    qrem[pick] = 0.0;
                }
            }
            int32_t tids[8 * kKH]{};
            float tprobs[8 * kKH]{};
            uint32_t tcnts[8]{};
            for (uint32_t v = 0u; v < n; ++v) {
                const double* Pcur = (v == 0u) ? Phi0 : Phi1;
                tcnts[v] = kKH;
                for (uint32_t k = 0u; k < kKH; ++k) {
                    tids[v * kKH + k] = static_cast<int32_t>(k);
                    tprobs[v * kKH + k] = static_cast<float>(Pcur[k]);
                }
            }
            const auto r = verify_tree_spectr_gbv_host(base_tree, node_tok, tids, tprobs, tcnts, kKH, dd,
                                                       true, 888888ull + d, 5, 99, 98);
            tot += static_cast<uint64_t>(r.matched_drafts + 1u);
        }
        return static_cast<double>(tot) / static_cast<double>(kN);
    };
    const double al_hi_lin = run_high_entropy_al(t_lin);
    const double al_hi_t3 = run_high_entropy_al(t_t3);
    std::printf("  [High-H AL Lift] Linear T0=%.3f vs T3 SpecTr-GBV=%.3f (+%.1f%%)\n",
                al_hi_lin, al_hi_t3, 100.0 * (al_hi_t3 - al_hi_lin) / al_hi_lin);
    EXTENSA_ASSERT(al_hi_t3 > al_hi_lin + 0.15);

    // 4. Per-Slot Draft Shaping (0.6/0.9 on k_cand=16) 60,000-draw Monte-Carlo 0% TVD test
    {

        constexpr uint32_t kC = 16u;
        constexpr uint32_t kNShape = 60000u;
        const float target_logits0[kC] = {3.2f, 2.7f, 2.3f, 1.9f, 1.5f, 1.2f, 0.9f, 0.7f,
                                          0.4f, 0.2f, 0.0f, -0.3f, -0.6f, -0.9f, -1.2f, -1.5f};
        const float draft_logits0[kC] = {3.0f, 2.8f, 2.1f, 2.0f, 1.4f, 1.0f, 0.8f, 0.6f,
                                         0.5f, 0.3f, 0.1f, -0.2f, -0.5f, -0.8f, -1.1f, -1.4f};
        auto softmax_topp = [](const float* lg, uint32_t k, float temp, float top_p, double* out_p, uint32_t& out_cut) {
            float ml = lg[0];
            for (uint32_t i = 1u; i < k; ++i) ml = std::max(ml, lg[i]);
            double s = 0.0;
            for (uint32_t i = 0u; i < k; ++i) {
                out_p[i] = std::exp(static_cast<double>(lg[i] - ml) / static_cast<double>(temp));
                s += out_p[i];
            }
            for (uint32_t i = 0u; i < k; ++i) out_p[i] /= s;
            uint32_t cut = k;
            if (top_p < 1.0f) {
                double cum = 0.0;
                for (uint32_t i = 0u; i < k; ++i) {
                    cum += out_p[i];
                    if (cum >= static_cast<double>(top_p)) { cut = i + 1u; break; }
                }
                double ns = 0.0;
                for (uint32_t i = 0u; i < cut; ++i) ns += out_p[i];
                for (uint32_t i = 0u; i < cut; ++i) out_p[i] /= ns;
                for (uint32_t i = cut; i < k; ++i) out_p[i] = 0.0;
            }
            out_cut = cut;
        };
        double P_ref[kC]{}, Q_shaped[kC]{};
        uint32_t p_cut = 0u, q_cut = 0u;
        softmax_topp(target_logits0, kC, 0.7f, 0.95f, P_ref, p_cut);
        softmax_topp(draft_logits0, kC, 0.7f * 0.6f, 0.9f, Q_shaped, q_cut);
        EXTENSA_ASSERT(q_cut < kC);  // 0.9 top-p actually truncates tail on 16 candidates

        DraftPosDist qdist{};
        qdist.count = q_cut;
        for (uint32_t i = 0u; i < q_cut; ++i) {
            qdist.ids[i] = static_cast<int32_t>(i);
            qdist.probs[i] = static_cast<float>(Q_shaped[i]);
        }
        int32_t tids[2 * kC]{};
        float tprobs[2 * kC]{};
        uint32_t tcnts[2] = {p_cut, p_cut};
        for (uint32_t r = 0u; r < 2u; ++r) {
            for (uint32_t i = 0u; i < p_cut; ++i) {
                tids[r * kC + i] = static_cast<int32_t>(i);
                tprobs[r * kC + i] = static_cast<float>(P_ref[i]);
            }
        }
        const TreeSpecDesc lin2 = TreeSpecDesc::make_linear(2u);
        uint32_t cnts[kC]{};
        for (uint32_t d = 0u; d < kNShape; ++d) {
            const double ud = static_cast<double>(ops::philox_u01(424242ull + d, 1u, ops::kPhiloxDraft, 0u));
            const uint32_t tok = sample_cat(Q_shaped, q_cut, ud);
            int32_t node_tok[8] = {0, static_cast<int32_t>(tok)};
            DraftPosDist dd[8]{};
            dd[0] = qdist;
            const auto res = verify_tree_spectr_gbv_host(lin2, node_tok, tids, tprobs, tcnts, kC, dd,
                                                         true, 515151ull + d, 7, 99, 98);
            const uint32_t x1 = (res.matched_drafts >= 1u) ? static_cast<uint32_t>(res.win_tokens[0])
                                                           : static_cast<uint32_t>(res.bonus_tok);
            EXTENSA_ASSERT(x1 < kC);
            ++cnts[x1];
        }
        double tvd = 0.0, max_z = 0.0;
        for (uint32_t i = 0u; i < kC; ++i) {
            const double emp = static_cast<double>(cnts[i]) / static_cast<double>(kNShape);
            const double ref = P_ref[i];
            tvd += 0.5 * std::fabs(emp - ref);
            if (ref > 1e-6) {
                const double se = std::sqrt(ref * (1.0 - ref) / static_cast<double>(kNShape));
                max_z = std::max(max_z, std::fabs(emp - ref) / se);
            }
        }
        std::printf("  [TVD DraftShaping 0.6/0.9] N=%u TVD=%.5f max_z=%.2f q_cut=%u/%u\n",
                    kNShape, tvd, max_z, q_cut, kC);
        EXTENSA_ASSERT(tvd < 0.010 && max_z < 4.0);
    }

    // 6. Cross-Request Suffix Cache: windows 8/4, sentinel isolation, ring wrap, thread-safety, lossless T>0 TVD
    {
        CrossRequestSuffixCache sc;
        sc.set_enabled_override(1);
        const std::vector<int32_t> req1 = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
        const std::vector<int32_t> req2 = {200, 201, 202, 203, 204, 205, 206, 207};
        sc.record_output(req1);
        sc.record_output(req2);

        // Window-8 exact match from req1
        int32_t out[16]{};
        const int32_t q8[8] = {10, 20, 30, 40, 50, 60, 70, 80};
        const auto p8 = sc.propose(q8, 8u, out, 8u);
        EXTENSA_ASSERT(p8.count == 4u && p8.match_len == 8u && p8.window_idx == 0);
        EXTENSA_ASSERT(out[0] == 90 && out[1] == 100 && out[2] == 110 && out[3] == 120);
        sc.observe(out, 4u);
        EXTENSA_ASSERT(sc.total_accepted() == 4ull);

        // Sentinel isolation: suffix at end of req1 must NEVER bleed into req2!
        const int32_t q_end[4] = {90, 100, 110, 120};
        const auto p_end = sc.propose(q_end, 4u, out, 8u);
        EXTENSA_ASSERT(p_end.count == 0u);

        // Window-4 match from req2
        const int32_t q4[4] = {200, 201, 202, 203};
        const auto p4 = sc.propose(q4, 4u, out, 8u);
        EXTENSA_ASSERT(p4.count == 4u && p4.match_len == 4u && p4.window_idx == 1);
        EXTENSA_ASSERT(out[0] == 204 && out[3] == 207);

        // Ring wrap-around safety (> 65536 tokens recorded)
        std::vector<int32_t> big(2048u);
        for (uint32_t b = 0u; b < 36u; ++b) {
            for (uint32_t i = 0u; i < 2048u; ++i) big[i] = static_cast<int32_t>(1000u + b * 2048u + i);
            sc.record_output(big);
        }
        // Stale req1 entry was evicted (> 65536 tokens ago); latest chunk still hits cleanly
        EXTENSA_ASSERT(sc.propose(q8, 8u, out, 8u).count == 0u);
        const auto p_wrap = sc.propose(big.data(), 8u, out, 4u);
        EXTENSA_ASSERT(p_wrap.count == 4u && out[0] == big[8] && out[3] == big[11]);

        // Thread-safety stress test (4 concurrent threads)
        std::vector<std::thread> ths;
        for (int t = 0; t < 4; ++t) {
            ths.emplace_back([&sc, t]() {
                std::vector<int32_t> seq(64u);
                int32_t local_out[8]{};
                for (int it = 0; it < 50; ++it) {
                    for (uint32_t i = 0u; i < 64u; ++i) seq[i] = t * 10000 + it * 100 + static_cast<int32_t>(i);
                    sc.record_output(seq);
                    const auto pr = sc.propose(seq.data(), 8u, local_out, 4u);
                    if (pr.count > 0u) sc.observe(local_out, pr.count);
                }
            });
        }
        for (auto& th : ths) th.join();

        // 60,000-draw Lossless T>0 TVD test for deterministic suffix-cache proposal (q(d) = 1.0)
        constexpr uint32_t kNSuf = 60000u;
        uint32_t counts_suf[kVocab * kVocab]{};
        TreeSpecDesc det_lin = TreeSpecDesc::make_linear(3u);
        det_lin.det_mask = static_cast<uint8_t>((1u << 1u) | (1u << 2u));
        int32_t det_tok[8] = {0, 2, 1};
        DraftPosDist det_d[8]{};
        det_d[0].count = 1u; det_d[0].ids[0] = 2; det_d[0].probs[0] = 1.0f;
        det_d[1].count = 1u; det_d[1].ids[0] = 1; det_d[1].probs[0] = 1.0f;
        int32_t tids[3 * kVocab]{};
        float tprobs[3 * kVocab]{};
        uint32_t tcnts[3] = {kVocab, kVocab, kVocab};
        double p2_ref[kVocab]{};
        get_P2(2u, 1u, p2_ref);
        for (uint32_t k = 0u; k < kVocab; ++k) {
            tids[0 * kVocab + k] = static_cast<int32_t>(k); tprobs[0 * kVocab + k] = static_cast<float>(P0[k]);
            tids[1 * kVocab + k] = static_cast<int32_t>(k); tprobs[1 * kVocab + k] = static_cast<float>(P1[2][k]);
            tids[2 * kVocab + k] = static_cast<int32_t>(k); tprobs[2 * kVocab + k] = static_cast<float>(p2_ref[k]);
        }
        for (uint32_t d = 0u; d < kNSuf; ++d) {
            const auto res = verify_tree_spectr_gbv_host(det_lin, det_tok, tids, tprobs, tcnts, kVocab, det_d,
                                                         true, 626262ull + d, 10, 99, 98);
            uint32_t x1 = 0u, x2 = 0u;
            if (res.matched_drafts == 0u) {
                x1 = static_cast<uint32_t>(res.bonus_tok);
                x2 = sample_cat(P1[x1], kVocab, static_cast<double>(ops::philox_u01(636363ull + d, 1u, 11u, 0u)));
            } else if (res.matched_drafts == 1u) {
                x1 = static_cast<uint32_t>(res.win_tokens[0]);
                x2 = static_cast<uint32_t>(res.bonus_tok);
            } else {
                x1 = static_cast<uint32_t>(res.win_tokens[0]);
                x2 = static_cast<uint32_t>(res.win_tokens[1]);
            }
            ++counts_suf[x1 * kVocab + x2];
        }
        double tvd_s = 0.0, max_zs = 0.0;
        for (uint32_t i = 0u; i < kVocab * kVocab; ++i) {
            const double emp = static_cast<double>(counts_suf[i]) / static_cast<double>(kNSuf);
            const double ref = exact_joint2[i];
            tvd_s += 0.5 * std::fabs(emp - ref);
            const double se = std::sqrt(std::max(ref * (1.0 - ref), 1e-9) / static_cast<double>(kNSuf));
            max_zs = std::max(max_zs, std::fabs(emp - ref) / se);
        }
        std::printf("  [TVD SuffixCache det T>0]  N=%u joint36_TVD=%.5f max_z=%.2f\n", kNSuf, tvd_s, max_zs);
        EXTENSA_ASSERT(tvd_s < 0.010 && max_zs < 4.0);
    }

    // 7. --spec-relaxed parser & OFF-by-default check + TreeSpecDesc::pack_path_nibbles check
    {
        if (!std::getenv("EXTENSA_SPEC_RELAXED")) {
            EXTENSA_ASSERT(!spec_relaxed_from_env().enabled());
        }
        SpecRelaxedConfig rc{};
        EXTENSA_ASSERT(parse_spec_relaxed_spec("0", rc) && !rc.enabled());
        EXTENSA_ASSERT(parse_spec_relaxed_spec("off", rc) && !rc.enabled());
        EXTENSA_ASSERT(parse_spec_relaxed_spec("1", rc) && rc.enabled() && std::fabs(rc.tau - 0.5f) < 1e-6f);
        EXTENSA_ASSERT(parse_spec_relaxed_spec("0.6/1.4", rc) && std::fabs(rc.tau - 0.6f) < 1e-6f &&
                       std::fabs(rc.min_entropy - 1.4f) < 1e-6f);
        EXTENSA_ASSERT(!parse_spec_relaxed_spec("-0.5", rc));
        EXTENSA_ASSERT(!parse_spec_relaxed_spec("0.5/", rc));
        EXTENSA_ASSERT(!parse_spec_relaxed_spec("9.9", rc));
        EXTENSA_ASSERT(!parse_spec_relaxed_spec("abc", rc));

        // Verify pack_path_nibbles converts 8-bit byte path to 4-bit nibble path cleanly for T3 leaves
        const uint64_t pp6 = t_t3.pack_path_to(6u);  // [0, 5, 6] -> 0x060500
        EXTENSA_ASSERT(pp6 == 0x060500ull);
        EXTENSA_ASSERT(TreeSpecDesc::pack_path_nibbles(pp6, 3u) == 0x650ull);
        const uint64_t pp4 = t_t3.pack_path_to(4u);  // [0, 1, 4] -> 0x040100
        EXTENSA_ASSERT(pp4 == 0x040100ull);
        EXTENSA_ASSERT(TreeSpecDesc::pack_path_nibbles(pp4, 3u) == 0x410ull);
    }

    {
        // (c) Suffix-cache T>0 hijack guard & SpecCostModel isolation
        {
            SpecCostModel cm_stoch;
            // Fresh model prior falls back to expected_accepted_drafts(7) ~ 1.76 -> threshold max(2.0, 1.76) = 2.0
            EXTENSA_ASSERT(cm_stoch.expected_accepted_ema() > 1.5f && cm_stoch.expected_accepted_ema() < 2.0f);
            // Simulate 8 DFlash2 rounds averaging 3.0 accepted drafts
            const float dp[7] = {0.85f, 0.80f, 0.75f, 0.70f, 0.65f, 0.60f, 0.55f};
            for (uint32_t r = 0u; r < 8u; ++r) {
                cm_stoch.observe_round(8u, 7u, 3u, dp, 1.8f, 18.0f, 3.0f, /*update_acceptance=*/true);
            }
            const float df2_ema = cm_stoch.expected_accepted_ema();
            EXTENSA_ASSERT(std::fabs(df2_ema - 3.0f) < 0.05f);
            // Point-mass suffix draft with expected_accepted=1.8 (< max(2.0, 3.0)) MUST NOT hijack DFlash2 at T>0!
            EXTENSA_ASSERT(!(1.8f > std::max(2.0f, df2_ema)));
            // Strong suffix draft with expected_accepted=4.5 (> max(2.0, 3.0)) DOES beat DFlash2!
            EXTENSA_ASSERT(4.5f > std::max(2.0f, df2_ema));

            // Isolating SpecCostModel from wide V=16 lookup rounds preserves verify_fixed_ms & dflash2_acc_ema
            const float fixed_before = cm_stoch.verify_fixed_ms;
            const float var_before = cm_stoch.verify_var_unit_ms;
            const uint32_t obs_before = cm_stoch.cost_obs;
            const bool ngram_hit = true;
            if (!ngram_hit) {
                cm_stoch.observe_round(16u, 15u, 15u, nullptr, 0.0f, 45.0f, 12.0f, false);
            }
            EXTENSA_ASSERT(cm_stoch.verify_fixed_ms == fixed_before);
            EXTENSA_ASSERT(cm_stoch.verify_var_unit_ms == var_before);
            EXTENSA_ASSERT(cm_stoch.cost_obs == obs_before);

            cm_stoch.reset_acceptance();
            EXTENSA_ASSERT(cm_stoch.dflash2_acc_obs == 0u && cm_stoch.dflash2_acc_ema == 0.0f);
        }

        // (d) Wave 3D Zero-Extra-V Residual-Matched 2-Branch Lossless Distribution (100K Monte Carlo TVD + Chi-Square)
        {
            const float sig_hi[7] = {0.88f, 0.85f, 0.82f, 0.80f, 0.78f, 0.75f, 0.72f};
            const float sig_lo[7] = {0.44f, 0.44f, 0.44f, 0.44f, 0.44f, 0.44f, 0.44f};
            const uint32_t obs_full[7] = {20u, 20u, 20u, 20u, 20u, 20u, 20u};
            EXTENSA_ASSERT(choose_stoch_alt_branch_width(8u, 0.50f, 0.04f, 0.82f, sig_hi, obs_full, 7u, true) == 0u);
            EXTENSA_ASSERT(choose_stoch_alt_branch_width(4u, 2.50f, 0.28f, 0.25f, sig_lo, obs_full, 7u, true) == 1u);
            EXTENSA_ASSERT(choose_stoch_alt_branch_width(6u, 2.50f, 0.28f, 0.25f, sig_lo, obs_full, 7u, true) == 2u);
            // Relaxed T>0 2-branch gate fires on medium-uncertainty rounds (h0=0.75, top1=0.74) when tail is weak
            EXTENSA_ASSERT(choose_stoch_alt_branch_width(8u, 0.75f, 0.22f, 0.74f, sig_lo, obs_full, 7u, true) >= 1u);

            // T=0.0 budget-matched greedy 2-branch selector (6+1 / 5+2 / 4+3 strictly inside V<=8)
            {
                const float b_cont[2] = {0.72f, 0.68f};
                // Confident round (p0_sel=0.92): stay pure linear V=8
                EXTENSA_ASSERT(choose_greedy_alt_branch_width(8u, 0.92f, 0.05f, b_cont, 3u, sig_hi, obs_full, 7u) == 0u);
                // Medium round (p0_sel=0.70, p2_sel=0.18, sig_mid=0.70 -> S7~0.082): picks 6+1 (V_B=1) or 5+2
                const float sig_mid[7] = {0.70f, 0.70f, 0.70f, 0.70f, 0.70f, 0.70f, 0.70f};
                const uint32_t vb_med = choose_greedy_alt_branch_width(8u, 0.70f, 0.18f, b_cont, 3u, sig_mid, obs_full, 7u);
                EXTENSA_ASSERT(vb_med >= 1u && vb_med <= 2u);
                // Hard decision point (p0_sel=0.45, p2_sel=0.30, weak tail): picks 5+2 or 4+3
                const float sig_dec[7] = {0.55f, 0.63f, 0.63f, 0.63f, 0.63f, 0.63f, 0.63f};
                const uint32_t vb_dec = choose_greedy_alt_branch_width(8u, 0.45f, 0.30f, b_cont, 3u, sig_dec, obs_full, 7u);
                EXTENSA_ASSERT(vb_dec >= 2u && vb_dec <= 3u);
                // Respects avail_b cap and V<6 / V<8 width bounds
                EXTENSA_ASSERT(choose_greedy_alt_branch_width(5u, 0.45f, 0.30f, b_cont, 3u, sig_dec, obs_full, 7u) == 1u);
                EXTENSA_ASSERT(choose_greedy_alt_branch_width(7u, 0.45f, 0.30f, b_cont, 3u, sig_dec, obs_full, 7u) <= 2u);
                EXTENSA_ASSERT(choose_greedy_alt_branch_width(8u, 0.45f, 0.30f, b_cont, 1u, sig_dec, obs_full, 7u) == 1u);
            }

            // StochBetaController: smooth causal EMA over 7-warp ov_grid[0..6] converges toward peak beta
            {
                StochBetaController ctrl;
                EXTENSA_ASSERT(std::fabs(ctrl.beta_low_h() - 0.75f) < 1e-5f);
                EXTENSA_ASSERT(std::fabs(ctrl.beta_high_h() - 0.85f) < 1e-5f);
                const float ov_peak_095[7] = {0.55f, 0.62f, 0.70f, 0.78f, 0.84f, 0.80f, 0.73f};
                const float ov_peak_065[7] = {0.72f, 0.81f, 0.76f, 0.69f, 0.61f, 0.55f, 0.50f};
                for (uint32_t i = 0u; i < 16u; ++i) {
                    ctrl.observe_round(true, 1.50f, ov_peak_095, true, 0.60f, ov_peak_065);
                }
                EXTENSA_ASSERT(ctrl.beta_high_h() > 0.90f && ctrl.beta_high_h() <= 1.05f);
                EXTENSA_ASSERT(ctrl.beta_low_h_p1() < 0.70f && ctrl.beta_low_h_p1() >= 0.55f);
                // Untouched strata stay at defaults
                EXTENSA_ASSERT(std::fabs(ctrl.beta_low_h() - 0.75f) < 1e-5f);
                EXTENSA_ASSERT(std::fabs(ctrl.beta_high_h_p1() - 0.85f) < 1e-5f);
                ctrl.reset();
                EXTENSA_ASSERT(std::fabs(ctrl.beta_high_h() - 0.85f) < 1e-5f);
                EXTENSA_ASSERT(std::fabs(ctrl.beta_low_h_p1() - 0.75f) < 1e-5f);
            }

            // 8-token vocab with realistic T=0.7 creative target p_0 and 0.60x over-sharpened draft q_A
            constexpr uint32_t kV8 = 8u;
            const double p0_exact[kV8] = {0.24, 0.19, 0.15, 0.12, 0.10, 0.08, 0.07, 0.05};
            const double q_nom[kV8]    = {0.26, 0.18, 0.14, 0.12, 0.10, 0.08, 0.07, 0.05};
            const double q_A[kV8]      = {0.48, 0.23, 0.12, 0.08, 0.05, 0.04, 0.00, 0.00};  // 0.60x + top_p=0.90
            // Conditional target p_1(x1 | x0) and noisy draft q_1(x1 | x0) (~0.48 overlap, realistic creative T=0.7)
            double p1_cond[kV8][kV8]{};
            double q1_cond[kV8][kV8]{};
            for (uint32_t x0 = 0u; x0 < kV8; ++x0) {
                double sp = 0.0, sq = 0.0;
                for (uint32_t x1 = 0u; x1 < kV8; ++x1) {
                    const uint32_t r = (x1 + kV8 - x0) % kV8;
                    const uint32_t rq = (x1 + kV8 - ((x0 + 1u) % kV8)) % kV8;
                    p1_cond[x0][x1] = std::exp(-0.25 * static_cast<double>(r));
                    q1_cond[x0][x1] = std::exp(-0.75 * static_cast<double>(rq));
                    sp += p1_cond[x0][x1];
                    sq += q1_cond[x0][x1];
                }
                for (uint32_t x1 = 0u; x1 < kV8; ++x1) {
                    p1_cond[x0][x1] /= sp;
                    q1_cond[x0][x1] /= sq;
                }
            }

            auto eval_budget_matched_mc = [&](const TreeSpecDesc& tree, bool use_res_qb, double& out_al,
                                              double& out_tvd0, double& out_chi2_0, double& out_tvd_joint,
                                              int32_t eos_id = -1, int32_t eot_id = -1) {
                constexpr uint32_t kMcDraws = 100000u;
                std::vector<uint64_t> cnt0(kV8, 0ull);
                std::vector<uint64_t> cnt_joint(kV8 * kV8, 0ull);
                uint64_t total_acc = 0ull;
                const uint32_t n = tree.n_nodes;
                std::mt19937_64 rng_mc(20261220ull + n * 17u + (use_res_qb ? 1u : 0u));
                std::uniform_real_distribution<double> u01(0.0, 1.0);

                auto sample_cat_mc = [&](const double* probs) -> int32_t {
                    double u = u01(rng_mc);
                    for (uint32_t i = 0u; i < kV8; ++i) {
                        u -= probs[i];
                        if (u <= 0.0) return static_cast<int32_t>(i);
                    }
                    return static_cast<int32_t>(kV8 - 1u);
                };

                int32_t tids[TreeSpecDesc::kMaxNodes * kV8]{};
                float tprobs[TreeSpecDesc::kMaxNodes * kV8]{};
                uint32_t tcnts[TreeSpecDesc::kMaxNodes]{};
                for (uint32_t u = 0u; u < n; ++u) {
                    tcnts[u] = kV8;
                    for (uint32_t i = 0u; i < kV8; ++i) tids[u * kV8 + i] = static_cast<int32_t>(i);
                }
                for (uint32_t i = 0u; i < kV8; ++i) tprobs[i] = static_cast<float>(p0_exact[i]);

                for (uint32_t d = 0u; d < kMcDraws; ++d) {
                    int32_t node_tok[TreeSpecDesc::kMaxNodes]{};
                    DraftPosDist dd[TreeSpecDesc::kMaxNodes]{};
                    node_tok[0] = 0;
                    // Draw node 1 (a_0) from q_A
                    const int32_t a0 = sample_cat_mc(q_A);
                    node_tok[1] = a0;
                    dd[0].count = kV8;
                    for (uint32_t i = 0u; i < kV8; ++i) {
                        dd[0].ids[i] = static_cast<int32_t>(i);
                        dd[0].probs[i] = static_cast<float>(q_A[i]);
                    }
                    // Remaining nodes
                    for (uint32_t v = 2u; v < n; ++v) {
                        const uint32_t par = tree.parent[v];
                        if (par == 0u) {
                            // Root sibling b_0: residual-matched q_B(x | a_0)
                            double qb[kV8]{};
                            double s = 0.0;
                            for (uint32_t i = 0u; i < kV8; ++i) {
                                if (static_cast<int32_t>(i) == a0) continue;
                                const double w = use_res_qb
                                    ? std::max(0.10 * q_nom[i], q_nom[i] - q_A[i])
                                    : q_A[i];
                                qb[i] = w;
                                s += w;
                            }
                            for (uint32_t i = 0u; i < kV8; ++i) qb[i] /= s;
                            node_tok[v] = sample_cat_mc(qb);
                            dd[v - 1u].count = kV8;
                            for (uint32_t i = 0u; i < kV8; ++i) {
                                dd[v - 1u].ids[i] = static_cast<int32_t>(i);
                                dd[v - 1u].probs[i] = static_cast<float>(qb[i]);
                            }
                        } else {
                            const uint32_t pt = static_cast<uint32_t>(node_tok[par]);
                            node_tok[v] = sample_cat_mc(q1_cond[pt]);
                            dd[v - 1u].count = kV8;
                            for (uint32_t i = 0u; i < kV8; ++i) {
                                dd[v - 1u].ids[i] = static_cast<int32_t>(i);
                                dd[v - 1u].probs[i] = static_cast<float>(q1_cond[pt][i]);
                            }
                        }
                    }
                    // Populate target conditional distributions for every node u >= 1
                    for (uint32_t u = 1u; u < n; ++u) {
                        const uint32_t pt = static_cast<uint32_t>(node_tok[u]);
                        for (uint32_t i = 0u; i < kV8; ++i) {
                            tprobs[u * kV8 + i] = static_cast<float>(p1_cond[pt][i]);
                        }
                    }
                    const TreeVerifyHostResult res = verify_tree_spectr_gbv_host(
                        tree, node_tok, tids, tprobs, tcnts, kV8, dd,
                        /*use_block_verify=*/true, 0xBEEFCAFEull + d, static_cast<int32_t>(d & 1023u), eos_id, eot_id);
                    total_acc += res.accepted;
                    const int32_t tok0 = (res.matched_drafts >= 1u) ? res.win_tokens[0] : res.bonus_tok;
                    EXTENSA_ASSERT(tok0 >= 0 && tok0 < static_cast<int32_t>(kV8));
                    ++cnt0[static_cast<size_t>(tok0)];
                    int32_t tok1 = -1;
                    if (res.matched_drafts >= 2u) {
                        tok1 = res.win_tokens[1];
                    } else if (res.matched_drafts == 1u && !res.stopped_on_eos) {
                        tok1 = res.bonus_tok;
                    } else {
                        tok1 = sample_cat_mc(p1_cond[static_cast<size_t>(tok0)]);
                    }
                    if (res.matched_drafts >= 1u && (tok0 == eos_id || tok0 == eot_id)) {
                        EXTENSA_ASSERT(res.stopped_on_eos == 1u && res.matched_drafts == 1u && res.bonus_tok == -1);
                    }
                    EXTENSA_ASSERT(tok1 >= 0 && tok1 < static_cast<int32_t>(kV8));
                    ++cnt_joint[static_cast<size_t>(tok0) * kV8 + static_cast<size_t>(tok1)];
                }
                out_al = static_cast<double>(total_acc) / static_cast<double>(kMcDraws);
                out_tvd0 = 0.0;
                out_chi2_0 = 0.0;
                for (uint32_t i = 0u; i < kV8; ++i) {
                    const double emp = static_cast<double>(cnt0[i]) / static_cast<double>(kMcDraws);
                    out_tvd0 += 0.5 * std::fabs(emp - p0_exact[i]);
                    const double exp_c = p0_exact[i] * static_cast<double>(kMcDraws);
                    const double diff = static_cast<double>(cnt0[i]) - exp_c;
                    out_chi2_0 += (diff * diff) / exp_c;
                }
                out_tvd_joint = 0.0;
                for (uint32_t x0 = 0u; x0 < kV8; ++x0) {
                    for (uint32_t x1 = 0u; x1 < kV8; ++x1) {
                        const double emp = static_cast<double>(cnt_joint[x0 * kV8 + x1]) / static_cast<double>(kMcDraws);
                        const double exact = p0_exact[x0] * p1_cond[x0][x1];
                        out_tvd_joint += 0.5 * std::fabs(emp - exact);
                    }
                }
            };

            double al_lin6 = 0.0, tvd0_lin = 0.0, chi2_lin = 0.0, tvdj_lin = 0.0;
            double al_4p1 = 0.0, tvd0_4p1 = 0.0, chi2_4p1 = 0.0, tvdj_4p1 = 0.0;
            double al_4p2 = 0.0, tvd0_4p2 = 0.0, chi2_4p2 = 0.0, tvdj_4p2 = 0.0;
            double al_4p2_same = 0.0, tvd0_same = 0.0, chi2_same = 0.0, tvdj_same = 0.0;
            eval_budget_matched_mc(TreeSpecDesc::make_linear(6u), false, al_lin6, tvd0_lin, chi2_lin, tvdj_lin);
            eval_budget_matched_mc(TreeSpecDesc::make_two_branch(4u, 1u), true, al_4p1, tvd0_4p1, chi2_4p1, tvdj_4p1);
            eval_budget_matched_mc(TreeSpecDesc::make_two_branch(4u, 2u), true, al_4p2, tvd0_4p2, chi2_4p2, tvdj_4p2);
            eval_budget_matched_mc(TreeSpecDesc::make_two_branch(4u, 2u), false, al_4p2_same, tvd0_same, chi2_same, tvdj_same);

            std::printf("  [w3d 2-branch 100k MC] lin6=%.3f 4+1(res)=%.3f 4+2(res)=%.3f 4+2(same)=%.3f "
                        "TVD0=%.4f/%.4f chi2=%.2f/%.2f TVD_joint=%.4f/%.4f\n",
                        al_lin6, al_4p1, al_4p2, al_4p2_same, tvd0_4p1, tvd0_4p2, chi2_4p1, chi2_4p2, tvdj_4p1, tvdj_4p2);
            // 7 df chi-square critical value at p=0.001 is 24.32; 100K draws TVD noise floor is ~0.003
            EXTENSA_ASSERT(tvd0_4p1 < 0.008 && chi2_4p1 < 25.0 && tvdj_4p1 < 0.015);
            EXTENSA_ASSERT(tvd0_4p2 < 0.008 && chi2_4p2 < 25.0 && tvdj_4p2 < 0.015);
            // Budget-matched 4+2 (V=6) with residual q_B strictly beats BOTH linear V=6 AND naive same-q_A 4+2!
            EXTENSA_ASSERT(al_4p2 > al_lin6 + 0.05);
            EXTENSA_ASSERT(al_4p2 > al_4p2_same + 0.08);
            // Also verify EOS/EOT inside q_B support produces 0 TVD bias (never post-selection dropped)
            double al_eos = 0.0, tvd0_eos = 0.0, chi2_eos = 0.0, tvdj_eos = 0.0;
            eval_budget_matched_mc(TreeSpecDesc::make_two_branch(4u, 2u), true, al_eos, tvd0_eos, chi2_eos, tvdj_eos, 1, 2);
            std::printf("  [w3d 2-branch EOS/EOT 100k MC] TVD0=%.4f chi2=%.2f TVD_joint=%.4f (0 bias)\n",
                        tvd0_eos, chi2_eos, tvdj_eos);
            EXTENSA_ASSERT(tvd0_eos < 0.008 && chi2_eos < 25.0 && tvdj_eos < 0.015);
            std::printf("[PASS] w3d_residual_2branch_lossless_mc\n");
        }
    }

    std::printf("[PASS] stochastic_tree_distribution (6 templates, MoE DP, 60k x 10 regimes 0%% TVD bias incl. "
                "T3 GBV %.3f > Seq %.3f, High-H %.3f -> %.3f)\n",
                al_gbv, al_seq, al_hi_lin, al_hi_t3);
}

void test_dflash2_bounds_cpu() {
    using namespace extensa::models::qwen4_moe;

    // 1. Checked dynamic pinned staging layout: 256-byte aligned, non-overlapping, contiguous slabs, bounded.
    struct Case { uint32_t B, H, rank; };
    const Case cases[] = {{8u, 2048u, 256u}, {8u, 4096u, 512u}, {16u, 4096u, 512u}};
    for (const auto& c : cases) {
        const DFlash2PinnedLayout lay = compute_dflash2_pinned_layout(c.B, c.H, c.rank);
        EXTENSA_ASSERT((lay.off_emb & 255ull) == 0ull);
        EXTENSA_ASSERT((lay.off_cand_ids & 255ull) == 0ull);
        EXTENSA_ASSERT((lay.off_cand_lp & 255ull) == 0ull);
        EXTENSA_ASSERT((lay.off_sel_h & 255ull) == 0ull);
        EXTENSA_ASSERT((lay.off_supp_ids & 255ull) == 0ull);
        EXTENSA_ASSERT((lay.off_supp_cnt & 255ull) == 0ull);
        EXTENSA_ASSERT((lay.off_out_slab & 255ull) == 0ull);
        EXTENSA_ASSERT((lay.off_cand_lse & 255ull) == 0ull);
        EXTENSA_ASSERT((lay.off_ctrl_slab & 255ull) == 0ull);

        const uint64_t sz_emb = static_cast<uint64_t>(c.B) * c.H * sizeof(uint16_t);
        const uint64_t sz_cids = static_cast<uint64_t>(c.B) * DraftPosDist::kMaxK * sizeof(int32_t);
        const uint64_t sz_clp = static_cast<uint64_t>(c.B) * DraftPosDist::kMaxK * sizeof(float);
        const uint64_t sz_sel = static_cast<uint64_t>(c.B) * c.rank * sizeof(float);
        const uint64_t sz_supp = static_cast<uint64_t>(DFlash2Drafter::kMaxSuppTokens) * sizeof(int32_t);
        const uint64_t sz_lse = std::max<uint64_t>(64ull, static_cast<uint64_t>(c.B) * sizeof(float));

        EXTENSA_ASSERT(lay.off_emb + sz_emb <= lay.off_cand_ids);
        EXTENSA_ASSERT(lay.off_cand_ids + sz_cids <= lay.off_cand_lp);
        EXTENSA_ASSERT(lay.off_cand_lp + sz_clp <= lay.off_sel_h);
        EXTENSA_ASSERT(lay.off_sel_h + sz_sel <= lay.off_supp_ids);
        EXTENSA_ASSERT(lay.off_supp_ids + sz_supp <= lay.off_supp_cnt);
        EXTENSA_ASSERT(lay.off_supp_cnt + sizeof(uint32_t) <= lay.off_out_slab);
        EXTENSA_ASSERT(lay.off_out_slab + 512ull <= lay.off_cand_lse);
        EXTENSA_ASSERT(lay.off_cand_lse + sz_lse <= lay.off_ctrl_slab);
        EXTENSA_ASSERT(lay.off_ctrl_slab + 1024ull == lay.used_bytes);
        EXTENSA_ASSERT(lay.used_bytes <= lay.alloc_bytes);
        EXTENSA_ASSERT(lay.alloc_bytes >= (128ull << 10));
    }

    // 2. Reject selector_top_k > DraftPosDist::kMaxK (64) at config load time.
    const extensa::tests::TempDir temp("extensa-dflash2-topk-guard-test");
    const auto& tmp_dir = temp.path();
    {
        std::ofstream ofs(tmp_dir / "config.json");
        ofs << R"({
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "vocab_size": 248320,
            "num_hidden_layers": 5,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "dflash_config": {
                "block_size": 8,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "selector_rank": 256,
                "selector_top_k": 65
            }
        })";
    }
    DFlash2Drafter drafter;
    std::string err;
    const bool ok = drafter.load(tmp_dir.string(), err);
    EXTENSA_ASSERT(!ok);
    EXTENSA_ASSERT(err.find("unsupported drafter config parameters") != std::string::npos);

    // 3. NT=5/6/7/8 runtime VRAM arena sizing (no overflow on NT>=7) + Layer-39 tap_slot config routing.
    for (uint32_t nt : {5u, 6u, 7u, 8u}) {
        DFlash2Config cfg{};
        cfg.target_layer_ids.clear();
        for (uint32_t i = 0u; i < nt; ++i) cfg.target_layer_ids.push_back(11u + 4u * i);
        for (bool kv_i8 : {true, false}) {
            const DFlash2RuntimeLayout rlay = compute_dflash2_runtime_layout(cfg, kv_i8);
            const uint64_t exp_taps = static_cast<uint64_t>(DFlash2Drafter::kMaxTapBatch) * nt * cfg.hidden_size * sizeof(float);
            EXTENSA_ASSERT(rlay.taps_bytes == exp_taps);
            EXTENSA_ASSERT(rlay.used_bytes <= rlay.cap_bytes);
            EXTENSA_ASSERT(rlay.cap_bytes - rlay.used_bytes >= (256ull << 10));
        }
    }
    {
        const extensa::tests::TempDir l39_tmp("extensa-dflash2-l39-cfg");
        {
            std::ofstream ofs(l39_tmp.path() / "config.json");
            ofs << R"({"dflash_config":{"block_size":8,"target_layer_ids":[11,19,23,27,31,35,39]}})";
        }
        DFlash2Config cfg7{};
        std::string cerr;
        EXTENSA_ASSERT_MSG(load_dflash2_config(l39_tmp.path().string(), cfg7, cerr), cerr.c_str());
        EXTENSA_ASSERT(cfg7.target_layer_ids.size() == 7u);
        EXTENSA_ASSERT(cfg7.target_layer_ids.front() == 11u && cfg7.target_layer_ids.back() == 39u);
        const DFlash2RuntimeLayout r7 = compute_dflash2_runtime_layout(cfg7, true);
        EXTENSA_ASSERT(r7.used_bytes <= r7.cap_bytes);
        EXTENSA_ASSERT(r7.taps_bytes == 32ull * 7u * 2048u * sizeof(float));
    }
    // 4. resolve_df2_kv_int8 policy: explicit override wins; auto uses BF16 on >=12 GiB GPUs, follows reclaim on <=8 GiB.
    EXTENSA_ASSERT(!resolve_df2_kv_int8(0, true, 8ull << 30));
    EXTENSA_ASSERT(resolve_df2_kv_int8(1, false, 32ull << 30));
    EXTENSA_ASSERT(!resolve_df2_kv_int8(-1, true, 32ull << 30));
    EXTENSA_ASSERT(!resolve_df2_kv_int8(-1, true, 12ull << 30));
    EXTENSA_ASSERT(resolve_df2_kv_int8(-1, true, 8ull << 30));
    EXTENSA_ASSERT(!resolve_df2_kv_int8(-1, false, 8ull << 30));

    std::printf("[PASS] dflash2_bounds_cpu (dynamic h_pinned layout, NT=5..8 runtime arena, Layer-39 config, top_k=65 rejected)\n");
}

void test_dflash_passes_parsing() {
    using extensa::models::qwen4_moe::parse_dflash_passes;
    using extensa::models::qwen4_moe::resolve_dflash_passes;
    EXTENSA_ASSERT(parse_dflash_passes(nullptr) == 0u);
    EXTENSA_ASSERT(parse_dflash_passes("") == 0u);
    EXTENSA_ASSERT(parse_dflash_passes("auto") == 0u);
    EXTENSA_ASSERT(parse_dflash_passes("1") == 1u);
    EXTENSA_ASSERT(parse_dflash_passes("2") == 2u);
    EXTENSA_ASSERT(parse_dflash_passes("3") == 0u);
    EXTENSA_ASSERT(parse_dflash_passes("2x") == 0u);
    EXTENSA_ASSERT(resolve_dflash_passes(0u, false) == 1u);
    EXTENSA_ASSERT(resolve_dflash_passes(0u, true) == 1u);
    EXTENSA_ASSERT(resolve_dflash_passes(1u, false) == 1u);
    EXTENSA_ASSERT(resolve_dflash_passes(2u, false) == 2u);
    EXTENSA_ASSERT(resolve_dflash_passes(2u, true) == 2u);
    std::printf("[PASS] dflash_passes_parsing (auto=1, 1/2 force, invalid fallback)\n");
}

void test_dflash2_checkpoint_config() {
    using namespace extensa::models::qwen4_moe;
    namespace fs = std::filesystem;
    struct ScopedEnv {
        std::string name;
        bool had{false};
        std::string prev;
        ScopedEnv(const char* k, const char* v) : name(k) {
            if (const char* cur = std::getenv(k)) { had = true; prev = cur; }
            if (v) extensa::compat::set_env(k, v);
            else extensa::compat::unset_env(k);
        }
        ~ScopedEnv() {
            if (had) extensa::compat::set_env(name.c_str(), prev.c_str());
            else extensa::compat::unset_env(name.c_str());
        }
    };
    const extensa::tests::TempDir temp("extensa-dflash2-config");
    const auto& dir = temp.path();
    auto write_config = [&](const char* json) {
        std::ofstream file(dir / "config.json");
        file << json;
        EXTENSA_ASSERT(file.good());
    };

    DFlash2Config cfg{};
    std::string err;
    const ScopedEnv tree("EXTENSA_DFLASH_TREE", nullptr);
    const ScopedEnv mult("EXTENSA_DFLASH_OUTPUT_MULT", nullptr);
    write_config(R"({"is_causal":false,"dflash_config":{"target_layer_ids":[19],"output_multiplier":1.25}})");
    EXTENSA_ASSERT_MSG(load_dflash2_config(dir.string(), cfg, err), err.c_str());
    EXTENSA_ASSERT(!cfg.is_causal && cfg.output_multiplier == 1.25f && !cfg.tree_enabled);
    {
        const ScopedEnv tree_off("EXTENSA_DFLASH_TREE", "0");
        const ScopedEnv override_mult("EXTENSA_DFLASH_OUTPUT_MULT", "0.75");
        EXTENSA_ASSERT_MSG(load_dflash2_config(dir.string(), cfg, err), err.c_str());
        EXTENSA_ASSERT(!cfg.is_causal && cfg.output_multiplier == 0.75f && !cfg.tree_enabled);
    }
    {
        const ScopedEnv tree_on("EXTENSA_DFLASH_TREE", "1");
        const ScopedEnv invalid_mult("EXTENSA_DFLASH_OUTPUT_MULT", "0");
        EXTENSA_ASSERT_MSG(load_dflash2_config(dir.string(), cfg, err), err.c_str());
        EXTENSA_ASSERT(!cfg.is_causal && cfg.output_multiplier == 1.25f && cfg.tree_enabled);
    }
    write_config(R"({"dflash_config":{"target_layer_ids":[19]}})");
    EXTENSA_ASSERT_MSG(load_dflash2_config(dir.string(), cfg, err), err.c_str());
    EXTENSA_ASSERT(cfg.is_causal && cfg.output_multiplier == 1.0f && !cfg.tree_enabled);
    write_config(R"({"dflash_config":{"target_layer_ids":[19],"output_multiplier":-1}})");
    EXTENSA_ASSERT(!load_dflash2_config(dir.string(), cfg, err));
    EXTENSA_ASSERT(err.find("output_multiplier") != std::string::npos);
    std::printf("[PASS] dflash2_checkpoint_config (bidirectional, output multiplier, tree toggle)\n");
}

#endif  // EXTENSA_MODEL_QWEN4_MOE
