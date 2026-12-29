// Shared on-GPU speculative verification kernel: exact linear (Leviathan-Chen / Sun et al. Block
// Verification), arbitrary V<=8 multi-branch trees (Sequoia without-replacement + SpecTr-GBV),
// 7-warp parallel counterfactual overlap telemetry, stochastic ReAnchor capture, and opt-in FLy relaxed mode.

#include "extensa/kit/spec_verify.hpp"

#include "extensa/core/pdl.cuh"
#include "extensa/ops/philox.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace extensa::kit {
namespace {

inline bool check_launch(const char* name, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string(name) + " launch: " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

__global__ void test_philox_u01_kernel(uint64_t seed,
                                       const uint32_t* __restrict__ pos,
                                       const uint32_t* __restrict__ purpose,
                                       uint32_t count,
                                       float* __restrict__ out_u01) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    out_u01[idx] = ops::philox_u01(seed, pos[idx], purpose[idx]);
}

__device__ __forceinline__ double lookup_q_sum_dev(const DraftPosDist* __restrict__ draft_dists,
                                                   const int32_t* __restrict__ draft_ids,
                                                   bool has_stoch_draft,
                                                   uint32_t r,
                                                   int32_t tok_id) {
    if (!has_stoch_draft || draft_dists == nullptr) return (tok_id == draft_ids[r]) ? 1.0 : 0.0;
    const DraftPosDist& qd = draft_dists[r];
    const uint32_t cnt = min(qd.count, DraftPosDist::kMaxK);
    if (cnt == 0u) return (tok_id == draft_ids[r]) ? 1.0 : 0.0;
    double sum_all = 0.0;
    double s = 0.0;
    for (uint32_t i = 0u; i < cnt; ++i) {
        const double p = static_cast<double>(qd.probs[i]);
        sum_all += p;
        if (qd.ids[i] == tok_id) s += p;
    }
    return (sum_all > 0.0) ? (s / sum_all) : 0.0;
}

__global__ void verify_accept_stochastic_kernel(const int32_t* __restrict__ tk_ids,
                                                const float* __restrict__ tk_vals,
                                                uint32_t V,
                                                uint32_t eff_k,
                                                const int32_t* __restrict__ draft_ids,
                                                const DraftPosDist* __restrict__ draft_dists,
                                                bool has_stoch_draft,
                                                bool use_block_verify,
                                                float temperature,
                                                float top_p,
                                                uint64_t seed,
                                                int32_t base_pos,
                                                int32_t eos_id,
                                                int32_t eot_id,
                                                VerifyAcceptResult* __restrict__ out_res,
                                                TreeSpecDesc tree,
                                                float spec_relaxed_tau,
                                                float spec_relaxed_entropy,
                                                bool greedy_relaxed) {
    constexpr uint32_t kMaxV = 16u;
    constexpr uint32_t kMaxK = 64u;
    __shared__ int32_t s_p_ids[kMaxV][kMaxK];
    __shared__ float s_p_probs[kMaxV][kMaxK];
    __shared__ uint32_t s_p_cnt[kMaxV];
    __shared__ double s_w[TreeSpecDesc::kMaxNodes][kMaxK];

    const uint32_t tid = threadIdx.x;  // 0..255
    const uint32_t wid = tid >> 5;     // 0..7
    const uint32_t lane = tid & 31u;   // 0..31
    const float inv_t = greedy_relaxed ? 1.0f : (1.0f / fmaxf(temperature, 1e-6f));
    const float eff_top_p = greedy_relaxed ? 1.0f : top_p;

    ::extensa::pdl_wait();

    // 1. All 8 warps build exact normalized target distributions p_0 .. p_{V-1} in parallel
    for (uint32_t r = wid; r < V; r += 8u) {
        if (lane == 0u) {
            const size_t base = static_cast<size_t>(r) * eff_k;
            const float ml = tk_vals[base];
            float sum = 0.0f;
            for (uint32_t i = 0u; i < eff_k; ++i) {
                s_p_ids[r][i] = tk_ids[base + i];
                const float ex = expf((tk_vals[base + i] - ml) * inv_t);
                s_p_probs[r][i] = ex;
                sum += ex;
            }
            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(eff_k));
            for (uint32_t i = 0u; i < eff_k; ++i) s_p_probs[r][i] *= inv_sum;

            uint32_t cut = eff_k;
            if (eff_top_p < 1.0f) {
                float cum = 0.0f;
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    cum += s_p_probs[r][i];
                    if (cum >= eff_top_p) {
                        cut = i + 1u;
                        break;
                    }
                }
                float nsum = 0.0f;
                for (uint32_t i = 0u; i < cut; ++i) nsum += s_p_probs[r][i];
                if (nsum > 0.0f) {
                    const float inv_n = 1.0f / nsum;
                    for (uint32_t i = 0u; i < cut; ++i) s_p_probs[r][i] *= inv_n;
                }
            }
            s_p_cnt[r] = cut;
        }
    }
    __syncthreads();

    const uint32_t n_draft = (V > 0u) ? (V - 1u) : 0u;
    const bool is_tree_mode = (tree.n_nodes > 1u && tree.n_nodes <= TreeSpecDesc::kMaxNodes && tree.has_branch());

    // 2. Warps 1..7 compute 7-grid counterfactual overlap for both p=0 and p>=1 in parallel with Warp 0
    if (wid >= 1u && wid <= 7u && lane == 0u) {
        const uint32_t m = wid - 1u;
        constexpr float kLegacyBetaGrid[7] = {0.55f, 0.65f, 0.75f, 0.85f, 0.95f, 1.05f, 1.15f};
        const float beta_m = kLegacyBetaGrid[m];
        const float inv_dt = 1.0f / fmaxf(beta_m * temperature, 1e-4f);

        auto compute_ov = [&](uint32_t target_row, uint32_t dist_idx) -> float {
            if (!has_stoch_draft || draft_dists == nullptr || target_row >= V || dist_idx >= n_draft) return 0.0f;
            const DraftPosDist& qd = draft_dists[dist_idx];
            const uint32_t rk = min(qd.raw_count, kMaxK);
            if (rk == 0u) return 0.0f;
            const float max_s = qd.raw_scores[0];
            float qp[kMaxK];
            float qsum = 0.0f;
            for (uint32_t i = 0u; i < rk; ++i) {
                qp[i] = expf((qd.raw_scores[i] - max_s) * inv_dt);
                qsum += qp[i];
            }
            const float inv_qs = (qsum > 0.0f) ? (1.0f / qsum) : (1.0f / static_cast<float>(rk));
            for (uint32_t i = 0u; i < rk; ++i) qp[i] *= inv_qs;
            uint32_t qcut = rk;
            if (top_p < 1.0f) {
                float cum = 0.0f;
                for (uint32_t i = 0u; i < rk; ++i) {
                    cum += qp[i];
                    if (cum >= top_p) {
                        qcut = i + 1u;
                        break;
                    }
                }
                float nsum = 0.0f;
                for (uint32_t i = 0u; i < qcut; ++i) nsum += qp[i];
                if (nsum > 0.0f) {
                    const float inv_n = 1.0f / nsum;
                    for (uint32_t i = 0u; i < qcut; ++i) qp[i] *= inv_n;
                }
            }
            const uint32_t pc = s_p_cnt[target_row];
            float ov = 0.0f;
            for (uint32_t i = 0u; i < pc; ++i) {
                const int32_t pid = s_p_ids[target_row][i];
                float qx = 0.0f;
                for (uint32_t j = 0u; j < qcut; ++j) {
                    if (qd.raw_ids[j] == pid) qx += qp[j];
                }
                ov += fminf(s_p_probs[target_row][i], qx);
            }
            return ov;
        };

        out_res->ov_grid[m] = compute_ov(0u, 0u);
        const bool p1_valid = (V >= 3u) && (!is_tree_mode || (tree.parent[2] == 1u && !tree.is_det(2u)));
        out_res->ov_grid_p1[m] = p1_valid ? compute_ov(1u, 1u) : 0.0f;
    }

    // 3. Thread 0 runs exact Token-Level / Block Verify (linear) OR Sequoia + SpecTr-GBV Traversal Verify (tree) in FP64
    if (tid == 0u) {
        auto lookup_p = [&](uint32_t r, int32_t tok_id) -> double {
            const uint32_t pc = s_p_cnt[r];
            for (uint32_t i = 0u; i < pc; ++i) {
                if (s_p_ids[r][i] == tok_id) return static_cast<double>(s_p_probs[r][i]);
            }
            return 0.0;
        };

        auto row_entropy = [&](uint32_t r) -> float {
            const uint32_t pc = s_p_cnt[r];
            float H = 0.0f;
            for (uint32_t i = 0u; i < pc; ++i) {
                const float pj = s_p_probs[r][i];
                if (pj > 1e-12f) H -= pj * __logf(pj);
            }
            return H;
        };
        const bool relaxed = (spec_relaxed_tau > 0.0f);
        const double relax_boost = relaxed ? exp(static_cast<double>(spec_relaxed_tau)) : 1.0;
        const float greedy_ratio_min = relaxed ? expf(-spec_relaxed_tau) : 1.0f;

        auto sample_from_p = [&](uint32_t r, uint32_t sample_pos, uint32_t purpose, uint32_t sub_seq = 0u) -> int32_t {
            const uint32_t pc = s_p_cnt[r];
            double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, purpose, sub_seq));
            int32_t pick = s_p_ids[r][pc - 1u];
            for (uint32_t i = 0u; i < pc; ++i) {
                draw -= static_cast<double>(s_p_probs[r][i]);
                if (draw <= 0.0) {
                    pick = s_p_ids[r][i];
                    break;
                }
            }
            return pick;
        };

        auto sample_from_w = [&](uint32_t r, double total_w, uint32_t sample_pos, uint32_t purpose, uint32_t sub_seq) -> int32_t {
            const uint32_t pc = s_p_cnt[r];
            if (total_w <= 1e-15) return sample_from_p(r, sample_pos, purpose, sub_seq);
            double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, purpose, sub_seq)) * total_w;
            int32_t chosen = s_p_ids[r][0];
            for (uint32_t i = 0u; i < pc; ++i) {
                if (s_w[r][i] <= 0.0) continue;
                chosen = s_p_ids[r][i];
                draw -= s_w[r][i];
                if (draw <= 0.0) break;
            }
            return chosen;
        };

        auto sample_residual = [&](uint32_t r, double rho_scale, int32_t fallback_tok, uint32_t sample_pos) -> int32_t {
            const uint32_t pc = s_p_cnt[r];
            double rem = 0.0;
            for (uint32_t i = 0u; i < pc; ++i) {
                const double qx = lookup_q_sum_dev(draft_dists, draft_ids, has_stoch_draft, r, s_p_ids[r][i]);
                const double diff = rho_scale * static_cast<double>(s_p_probs[r][i]) - qx;
                if (diff > 0.0) rem += diff;
            }
            if (rem <= 0.0) return fallback_tok;
            double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, ops::kPhiloxCorrect)) * rem;
            int32_t chosen = fallback_tok;
            for (uint32_t i = 0u; i < pc; ++i) {
                const double qx = lookup_q_sum_dev(draft_dists, draft_ids, has_stoch_draft, r, s_p_ids[r][i]);
                const double diff = rho_scale * static_cast<double>(s_p_probs[r][i]) - qx;
                if (diff <= 0.0) continue;
                chosen = s_p_ids[r][i];
                draw -= diff;
                if (draw <= 0.0) break;
            }
            return chosen;
        };

        uint32_t matched = 0u;
        uint32_t accepted = 1u;
        int32_t bonus_tok = -1;
        uint32_t stopped_on_eos = 0u;
        uint32_t win_leaf = 0u;
        uint32_t win_branch = 0u;
        uint64_t win_path_packed = 0ull;
        int32_t win_tokens[8]{};
        int32_t rej_tok = -1;
        uint32_t rej_row = 0u;

        if (n_draft == 0u) {
            bonus_tok = greedy_relaxed
                            ? s_p_ids[0][0]
                            : sample_from_p(0u, static_cast<uint32_t>(base_pos + 1), ops::kPhiloxBonus);
        } else if (greedy_relaxed) {
            if (is_tree_mode) {
                const uint32_t n = min(static_cast<uint32_t>(tree.n_nodes), V);
                uint32_t u = 0u;
                for (;;) {
                    uint8_t cm = tree.child_mask[u] & static_cast<uint8_t>((1u << n) - 1u);
                    const int32_t top1 = s_p_ids[u][0];
                    uint32_t chosen_c = 0u;
                    for (uint8_t m = cm; m != 0u;) {
                        const uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                        m &= static_cast<uint8_t>(~(1u << c));
                        if (draft_ids[c - 1u] == top1) {
                            chosen_c = c;
                            break;
                        }
                    }
                    if (chosen_c == 0u && relaxed && cm != 0u && row_entropy(u) >= spec_relaxed_entropy) {
                        const float min_p = s_p_probs[u][0] * greedy_ratio_min;
                        for (uint8_t m = cm; m != 0u;) {
                            const uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                            m &= static_cast<uint8_t>(~(1u << c));
                            const float pd = static_cast<float>(lookup_p(u, draft_ids[c - 1u]));
                            if (pd > 0.0f && pd >= min_p) {
                                chosen_c = c;
                                break;
                            }
                        }
                    }
                    if (chosen_c != 0u) {
                        u = chosen_c;
                    } else {
                        win_leaf = u;
                        bonus_tok = top1;
                        break;
                    }
                }
                const uint32_t d = tree.depth[win_leaf];
                matched = d;
                accepted = d + 1u;
                for (uint32_t k = 1u; k <= d; ++k) {
                    const uint32_t node = tree.anc(win_leaf, k);
                    const int32_t dt = draft_ids[node - 1u];
                    win_tokens[k - 1u] = dt;
                    if (dt == eos_id || dt == eot_id) {
                        matched = k;
                        accepted = k;
                        win_leaf = tree.anc(win_leaf, k - 1u);
                        stopped_on_eos = 1u;
                        bonus_tok = -1;
                        break;
                    }
                }
                win_path_packed = tree.pack_path_to(win_leaf);
                win_branch = (win_path_packed != 0ull) ? 1u : 0u;
            } else {
                for (uint32_t r = 0u; r < n_draft; ++r) {
                    const int32_t d = draft_ids[r];
                    const int32_t top1 = s_p_ids[r][0];
                    if (d == top1) {
                        ++matched;
                        continue;
                    }
                    if (relaxed && row_entropy(r) >= spec_relaxed_entropy) {
                        const float pd = static_cast<float>(lookup_p(r, d));
                        if (pd > 0.0f && pd >= s_p_probs[r][0] * greedy_ratio_min) {
                            ++matched;
                            continue;
                        }
                    }
                    bonus_tok = top1;
                    break;
                }
                if (bonus_tok < 0) bonus_tok = s_p_ids[n_draft][0];
                accepted = matched + 1u;
                win_leaf = matched;
                for (uint32_t i = 0u; i < matched; ++i) {
                    const int32_t dt = draft_ids[i];
                    if (i < 8u) win_tokens[i] = dt;
                    if (dt == eos_id || dt == eot_id) {
                        matched = i + 1u;
                        accepted = i + 1u;
                        win_leaf = i;
                        stopped_on_eos = 1u;
                        bonus_tok = -1;
                        break;
                    }
                }
            }
        } else if (is_tree_mode) {
            const uint32_t n = min(static_cast<uint32_t>(tree.n_nodes), V);
            double cur_W[TreeSpecDesc::kMaxNodes]{};
            uint8_t rem_children[TreeSpecDesc::kMaxNodes]{};

            auto lookup_tree_q = [&](uint32_t child_node, int32_t tok_id) -> double {
                if (child_node == 0u || child_node >= n) return 0.0;
                const uint32_t r = child_node - 1u;
                if (tree.is_det(child_node) || !has_stoch_draft || draft_dists == nullptr) {
                    return (tok_id == draft_ids[r]) ? 1.0 : 0.0;
                }
                return lookup_q_sum_dev(draft_dists, draft_ids, true, r, tok_id);
            };

            auto init_node = [&](uint32_t u, double r_u) {
                const uint32_t pc = s_p_cnt[u];
                double sum = 0.0;
                for (uint32_t i = 0u; i < pc; ++i) {
                    s_w[u][i] = r_u * static_cast<double>(s_p_probs[u][i]);
                    sum += s_w[u][i];
                }
                cur_W[u] = sum;
                rem_children[u] = tree.child_mask[u] & static_cast<uint8_t>((1u << n) - 1u);
            };

            auto apply_child_reject = [&](uint32_t u, uint32_t c) {
                const uint32_t pc = s_p_cnt[u];
                double Z = 0.0;
                for (uint32_t i = 0u; i < pc; ++i) {
                    const double qx = lookup_tree_q(c, s_p_ids[u][i]);
                    const double diff = s_w[u][i] - qx;
                    s_w[u][i] = (diff > 0.0) ? diff : 0.0;
                    Z += s_w[u][i];
                }
                const double Zbar = (1.0 - cur_W[u]) + Z;
                if (Zbar > 1e-15 && Z > 0.0) {
                    const double inv_zb = 1.0 / Zbar;
                    for (uint32_t i = 0u; i < pc; ++i) s_w[u][i] *= inv_zb;
                    cur_W[u] = Z * inv_zb;
                } else {
                    for (uint32_t i = 0u; i < pc; ++i) s_w[u][i] = 0.0;
                    cur_W[u] = 0.0;
                }
            };

            if (use_block_verify && !relaxed) {
                init_node(0u, 1.0);
                uint32_t u = 0u;
                for (;;) {
                    if (rem_children[u] != 0u) {
                        const uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(rem_children[u])) - 1);
                        rem_children[u] &= static_cast<uint8_t>(~(1u << c));
                        const int32_t xc = draft_ids[c - 1u];
                        const uint32_t pc = s_p_cnt[u];
                        double wc = 0.0;
                        for (uint32_t i = 0u; i < pc; ++i) {
                            if (s_p_ids[u][i] == xc) { wc = s_w[u][i]; break; }
                        }
                        const double qc = lookup_tree_q(c, xc);
                        const double r_c = (qc > 0.0) ? fmin(1.0, wc / qc) : 0.0;
                        if (r_c <= 0.0) {
                            apply_child_reject(u, c);
                            continue;
                        }
                        init_node(c, r_c);
                        u = c;
                    } else {
                        const double Wu = cur_W[u];
                        const double U = static_cast<double>(
                            ops::philox_u01(seed, static_cast<uint32_t>(base_pos + static_cast<int32_t>(tree.depth[u])),
                                            ops::kPhiloxTreeAccept, u));
                        if (u == 0u || U < Wu) {
                            win_leaf = u;
                            bonus_tok = sample_from_w(
                                u, Wu,
                                static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(tree.depth[u])),
                                ops::kPhiloxTreeCorrect, u);
                            break;
                        }
                        const uint32_t c = u;
                        u = tree.parent[c];
                        apply_child_reject(u, c);
                    }
                }
            } else {
                uint32_t u = 0u;
                for (;;) {
                    init_node(u, 1.0);
                    uint8_t cm = tree.child_mask[u] & static_cast<uint8_t>((1u << n) - 1u);
                    bool acc_child = false;
                    while (cm != 0u) {
                        const uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(cm)) - 1);
                        cm &= static_cast<uint8_t>(~(1u << c));
                        const int32_t xc = draft_ids[c - 1u];
                        const uint32_t pc = s_p_cnt[u];
                        double wc = 0.0;
                        for (uint32_t i = 0u; i < pc; ++i) {
                            if (s_p_ids[u][i] == xc) { wc = s_w[u][i]; break; }
                        }
                        const double qc = lookup_tree_q(c, xc);
                        double accept_scale = 1.0;
                        if (relaxed && wc > 0.0 && row_entropy(u) >= spec_relaxed_entropy) {
                            accept_scale = relax_boost;
                        }
                        const double a = (qc > 0.0) ? fmin(1.0, (wc * accept_scale) / qc) : 0.0;
                        const double U = static_cast<double>(
                            ops::philox_u01(seed, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(tree.depth[u])),
                                            ops::kPhiloxTreeAccept, c));
                        if (U < a) {
                            u = c;
                            acc_child = true;
                            break;
                        }
                        apply_child_reject(u, c);
                    }
                    if (!acc_child) {
                        win_leaf = u;
                        bonus_tok = sample_from_w(
                            u, cur_W[u],
                            static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(tree.depth[u])),
                            ops::kPhiloxTreeCorrect, u);
                        break;
                    }
                }
            }

            const uint32_t d = tree.depth[win_leaf];
            matched = d;
            accepted = d + 1u;
            for (uint32_t k = 1u; k <= d; ++k) {
                const uint32_t node = tree.anc(win_leaf, k);
                const int32_t dt = draft_ids[node - 1u];
                win_tokens[k - 1u] = dt;
                if (dt == eos_id || dt == eot_id) {
                    matched = k;
                    accepted = k;
                    win_leaf = tree.anc(win_leaf, k - 1u);
                    stopped_on_eos = 1u;
                    bonus_tok = -1;
                    break;
                }
            }
            win_path_packed = tree.pack_path_to(win_leaf);
            win_branch = (win_path_packed != 0ull) ? 1u : 0u;

            const uint8_t rej_cm = tree.child_mask[win_leaf] & static_cast<uint8_t>((1u << n) - 1u);
            if (!stopped_on_eos && rej_cm != 0u) {
                const uint32_t rc = static_cast<uint32_t>(__ffs(static_cast<int>(rej_cm)) - 1);
                rej_row = rc;
                rej_tok = draft_ids[rc - 1u];
            }
        } else {
            if (use_block_verify && has_stoch_draft && !relaxed) {
                double rho[kMaxV + 1u];
                rho[0] = 1.0;
                for (uint32_t j = 0u; j < n_draft; ++j) {
                    const int32_t d = draft_ids[j];
                    const double pd = lookup_p(j, d);
                    const double qd = lookup_q_sum_dev(draft_dists, draft_ids, true, j, d);
                    rho[j + 1u] = (qd > 0.0) ? fmin(1.0, rho[j] * (pd / qd)) : 0.0;
                }

                bool resolved = false;
                const double u_full = static_cast<double>(
                    ops::philox_u01(seed, static_cast<uint32_t>(base_pos + static_cast<int32_t>(n_draft)),
                                    ops::kPhiloxAccept, 1u));
                if (u_full < rho[n_draft]) {
                    matched = n_draft;
                    bonus_tok = sample_from_p(n_draft, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(n_draft)),
                                              ops::kPhiloxBonus);
                    resolved = true;
                }

                if (!resolved) {
                    for (int i = static_cast<int>(n_draft) - 1; i >= 1; --i) {
                        const uint32_t iu = static_cast<uint32_t>(i);
                        const double ri = rho[iu];
                        if (ri <= 0.0) continue;
                        const uint32_t pc = s_p_cnt[iu];
                        double z = 0.0;
                        for (uint32_t k = 0u; k < pc; ++k) {
                            const double qx = lookup_q_sum_dev(draft_dists, draft_ids, true, iu, s_p_ids[iu][k]);
                            const double diff = ri * static_cast<double>(s_p_probs[iu][k]) - qx;
                            if (diff > 0.0) z += diff;
                        }
                        const double zbar = z + (1.0 - ri);
                        const double u_i = static_cast<double>(
                            ops::philox_u01(seed, static_cast<uint32_t>(base_pos + i), ops::kPhiloxAccept, 1u));
                        if (z > 0.0 && (zbar <= 0.0 || u_i < (z / zbar))) {
                            matched = iu;
                            bonus_tok = sample_residual(iu, ri, draft_ids[iu],
                                                        static_cast<uint32_t>(base_pos + 1 + i));
                            resolved = true;
                            break;
                        }
                    }
                }

                if (!resolved) {
                    matched = 0u;
                    bonus_tok = sample_residual(0u, 1.0, draft_ids[0], static_cast<uint32_t>(base_pos + 1));
                }
            } else {
                for (uint32_t r = 0u; r < n_draft; ++r) {
                    const uint32_t sample_pos = static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(r));
                    const int32_t d = draft_ids[r];
                    const double pd = lookup_p(r, d);
                    const double qd = lookup_q_sum_dev(draft_dists, draft_ids, has_stoch_draft, r, d);
                    double accept_scale = 1.0;
                    if (relaxed && pd > 0.0 && row_entropy(r) >= spec_relaxed_entropy) {
                        accept_scale = relax_boost;
                    }
                    const double accept_prob = (qd > 0.0) ? fmin(1.0, (pd * accept_scale) / qd)
                                                          : fmin(1.0, pd * accept_scale);
                    if (static_cast<double>(ops::philox_u01(seed, sample_pos, ops::kPhiloxAccept)) < accept_prob) {
                        ++matched;
                    } else {
                        bonus_tok = sample_residual(r, 1.0, d, sample_pos);
                        break;
                    }
                }
                if (bonus_tok < 0) {
                    bonus_tok = sample_from_p(n_draft, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(n_draft)),
                                              ops::kPhiloxBonus);
                }
            }

            accepted = matched + 1u;
            win_leaf = matched;
            for (uint32_t i = 0u; i < matched; ++i) {
                const int32_t dt = draft_ids[i];
                if (i < 8u) win_tokens[i] = dt;
                if (dt == eos_id || dt == eot_id) {
                    matched = i + 1u;
                    accepted = i + 1u;
                    win_leaf = i;
                    stopped_on_eos = 1u;
                    bonus_tok = -1;
                    break;
                }
            }
            if (!stopped_on_eos && matched < n_draft) {
                rej_row = matched + 1u;
                rej_tok = draft_ids[matched];
            }
        }

        out_res->matched_drafts = matched;
        out_res->accepted = accepted;
        out_res->bonus_tok = bonus_tok;
        out_res->stopped_on_eos = stopped_on_eos;
        out_res->win_branch = win_branch;
        out_res->win_leaf = win_leaf;
        out_res->win_path_packed = win_path_packed;
        for (uint32_t i = 0u; i < 8u; ++i) out_res->win_tokens[i] = win_tokens[i];
        out_res->pos0_entropy = (has_stoch_draft && n_draft > 0u && draft_dists != nullptr)
                                    ? draft_dists[0].entropy
                                    : 0.0f;
        const bool p1_has = (has_stoch_draft && V >= 3u && draft_dists != nullptr && draft_dists[1].raw_count > 0u &&
                             (!is_tree_mode || (tree.parent[2] == 1u && !tree.is_det(2u))));
        out_res->pos1_entropy = p1_has ? draft_dists[1].entropy : 0.0f;
        out_res->has_ov_grid = (has_stoch_draft && n_draft > 0u && draft_dists != nullptr &&
                                draft_dists[0].raw_count > 0u)
                                   ? 1u
                                   : 0u;
        out_res->has_ov_grid_p1 = p1_has ? 1u : 0u;

        out_res->rej_tok = -1;
        out_res->rej_count = 0u;
        if (!stopped_on_eos && rej_row > 0u && rej_row < V && bonus_tok >= 0 &&
            bonus_tok != eos_id && bonus_tok != eot_id) {
            const uint32_t pc = min(s_p_cnt[rej_row], 8u);
            float rsum = 0.0f;
            for (uint32_t i = 0u; i < pc; ++i) rsum += s_p_probs[rej_row][i];
            if (pc > 0u && rsum > 0.0f) {
                const float inv_r = 1.0f / rsum;
                out_res->rej_tok = rej_tok;
                out_res->rej_count = pc;
                for (uint32_t i = 0u; i < pc; ++i) {
                    out_res->rej_top_ids[i] = s_p_ids[rej_row][i];
                    out_res->rej_top_probs[i] = s_p_probs[rej_row][i] * inv_r;
                }
            }
        }
    }
    ::extensa::pdl_trigger();
}

}  // namespace

bool verify_accept_stochastic_batch_ex(const int32_t* tk_ids_dev,
                                       const float* tk_vals_dev,
                                       uint32_t V,
                                       uint32_t eff_k,
                                       const int32_t* draft_ids_dev,
                                       const DraftPosDist* draft_dists_dev,
                                       bool has_stoch_draft,
                                       bool use_block_verify,
                                       float temperature,
                                       float top_p,
                                       uint64_t seed,
                                       int32_t base_pos,
                                       int32_t eos_id,
                                       int32_t eot_id,
                                       VerifyAcceptResult* out_res_dev,
                                       void* stream,
                                       std::string& err,
                                       TreeSpecDesc tree,
                                       float spec_relaxed_tau,
                                       float spec_relaxed_entropy,
                                       bool greedy_relaxed) {
    if (V == 0u || V > 16u || eff_k == 0u || eff_k > 64u) {
        err = "verify_accept_stochastic_batch requires 1 <= V <= 16 and 1 <= eff_k <= 64";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    return ::extensa::pdl_launch("verify_accept_stochastic_batch", err, verify_accept_stochastic_kernel,
                                 dim3(1u), dim3(256u), 0, cs,
                                 tk_ids_dev, tk_vals_dev, V, eff_k, draft_ids_dev, draft_dists_dev,
                                 has_stoch_draft, use_block_verify, temperature, top_p, seed, base_pos,
                                 eos_id, eot_id, out_res_dev, tree, spec_relaxed_tau, spec_relaxed_entropy,
                                 greedy_relaxed);
}

bool verify_accept_stochastic_batch(const int32_t* tk_ids_dev,
                                    const float* tk_vals_dev,
                                    uint32_t V,
                                    uint32_t eff_k,
                                    const int32_t* draft_ids_dev,
                                    const DraftPosDist* draft_dists_dev,
                                    bool has_stoch_draft,
                                    bool use_block_verify,
                                    float temperature,
                                    float top_p,
                                    uint64_t seed,
                                    int32_t base_pos,
                                    int32_t eos_id,
                                    int32_t eot_id,
                                    VerifyAcceptResult* out_res_dev,
                                    void* stream,
                                    std::string& err,
                                    TreeSpecDesc tree) {
    return verify_accept_stochastic_batch_ex(
        tk_ids_dev, tk_vals_dev, V, eff_k, draft_ids_dev, draft_dists_dev,
        has_stoch_draft, use_block_verify, temperature, top_p, seed, base_pos,
        eos_id, eot_id, out_res_dev, stream, err, tree, 0.0f, 1.2f, false);
}

bool test_philox_u01_gpu(uint64_t seed,
                         const uint32_t* pos_dev,
                         const uint32_t* purpose_dev,
                         uint32_t count,
                         float* out_u01_dev,
                         void* stream,
                         std::string& err) {
    if (count == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    test_philox_u01_kernel<<<(count + 255u) / 256u, 256u, 0, cs>>>(seed, pos_dev, purpose_dev, count, out_u01_dev);
    return check_launch("test_philox_u01_gpu", err);
}

}  // namespace extensa::kit
