#include "extensa/core/radix_prefix_cache.hpp"

namespace extensa {

int32_t RadixPrefixCache::common_prefix(const std::vector<int32_t>& ids) const {
    if (!root_ || (!root_->ckpt && root_->children.empty())) return -1;
    const Node* node = root_.get();
    size_t i = 0;
    while (i < ids.size()) {
        const auto child = std::find_if(node->children.begin(), node->children.end(),
                                        [&](const auto& n) { return n->edge.front() == ids[i]; });
        if (child == node->children.end()) break;
        node = child->get();
        for (auto id : node->edge) {
            if (i == ids.size() || ids[i] != id) return static_cast<int32_t>(i);
            ++i;
        }
    }
    return static_cast<int32_t>(i);
}

// Count the union of immutable page buffers, including those held by a pending
// insertion. A system boundary can itself be the previous turn's prompt.
static uint64_t retained_bytes(const PrefixCheckpoint& pending, const PrefixCheckpoint* first = nullptr,
                               const PrefixCheckpoint* second = nullptr,
                               const PrefixCheckpoint* third = nullptr) {
    std::unordered_set<const void*> pages;
    uint64_t bytes = 0;
    auto charge = [&](const PrefixCheckpoint& entry) {
        bytes += entry.metadata_bytes();
        for (const auto& pg : entry.kv_page_data)
            if (pg && pages.insert(pg.get()).second) bytes += pg->size();
    };
    charge(pending);
    if (first && first != &pending) charge(*first);
    if (second && second != first && second != &pending) charge(*second);
    if (third && third != second && third != first && third != &pending) charge(*third);
    return bytes;
}

void RadixPrefixCache::ReserveGuard::rollback() noexcept {
    if (!active_ || !cache_) return;
    for (size_t i = 0; i < saved_pins_.size(); ++i) {
        if (!saved_pins_[i].expired()) {
            cache_->pins_[i] = saved_pins_[i];
        }
    }
    active_ = false;
    cache_ = nullptr;
}

const PrefixCheckpoint* RadixPrefixCache::pinned(Role role) const {
    if (role == Role::Optional) return nullptr;
    const auto sp = pins_[static_cast<size_t>(role)].lock();
    return sp.get();
}

std::shared_ptr<PrefixCheckpoint> RadixPrefixCache::find_exact_shared(const std::vector<int32_t>& tokens) const {
    if (!root_ || tokens.empty()) return nullptr;
    const Node* cur = root_.get();
    size_t pos = 0;
    while (pos < tokens.size()) {
        const Node* next = nullptr;
        for (const auto& ch : cur->children) {
            if (!ch->edge.empty() && ch->edge[0] == tokens[pos]) {
                next = ch.get();
                break;
            }
        }
        if (!next || pos + next->edge.size() > tokens.size()) return nullptr;
        if (!std::equal(next->edge.begin(), next->edge.end(), tokens.begin() + static_cast<ptrdiff_t>(pos))) {
            return nullptr;
        }
        pos += next->edge.size();
        cur = next;
    }
    return cur->ckpt;
}

void RadixPrefixCache::protect(Role role, const PrefixCheckpoint* cp, uint64_t protect_cap) {
    if (role == Role::Optional || !cp) return;
    const auto sp = find_exact_shared(cp->tokens);
    if (!sp || sp.get() != cp) return;
    const size_t slot = static_cast<size_t>(role);
    const auto other = pins_[1 - slot].lock();
    if (retained_bytes(*cp, other.get()) <= protect_cap) {
        pins_[slot] = sp;
    } else {
        std::fprintf(stderr, "[extensa] prefix-cache: cannot protect %s at %zu tokens within %.0f MiB\n",
                     role == Role::System ? "system" : "prompt", cp->tokens.size(),
                     static_cast<double>(protect_cap) / (1024.0 * 1024.0));
    }
}

bool RadixPrefixCache::reserve_impl(const PrefixCheckpoint& pending, uint64_t unallocated, Role role,
                                    uint32_t max_ckpts, uint64_t cap, const EvictCallback& on_evict,
                                    std::array<std::weak_ptr<const PrefixCheckpoint>, 2>* out_prev_pins,
                                    const PrefixCheckpoint* extra_protect) {
    if (!max_ckpts || unallocated > cap) return false;
    const auto prev_pins = pins_;
    auto keep = prev_pins;
    if (keep[0].expired()) keep[0].reset();
    if (keep[1].expired()) keep[1].reset();

    const uint64_t protect_cap = protect_cap_for(cap);
    if (role != Role::Optional) {
        const size_t slot = static_cast<size_t>(role);
        const auto other = keep[1 - slot].lock();
        if (unallocated <= protect_cap &&
            retained_bytes(pending, other.get()) <= protect_cap - unallocated)
            keep[slot].reset();  // supersede only when the replacement fits the floor
    }
    const auto k0 = keep[0].lock();
    const auto k1 = keep[1].lock();
    const bool has_extra = (extra_protect != nullptr && extra_protect != k0.get() && extra_protect != k1.get());
    const uint32_t retained = static_cast<uint32_t>(k0 != nullptr) +
                              static_cast<uint32_t>(k1 != nullptr && k1 != k0) +
                              static_cast<uint32_t>(has_extra);
    if (retained >= max_ckpts || retained_bytes(pending, k0.get(), k1.get(), extra_protect) > cap - unallocated)
        return false;
    const uint64_t needed = retained_bytes(pending);
    if (!trim(max_ckpts - 1, cap - unallocated - needed, {k0.get(), k1.get(), extra_protect, nullptr},
              on_evict, &pending)) {
        return false;
    }
    if (out_prev_pins) *out_prev_pins = prev_pins;
    pins_ = keep;
    return true;
}

bool RadixPrefixCache::reserve(const PrefixCheckpoint& pending, uint64_t unallocated, Role role,
                               uint32_t max_ckpts, uint64_t cap, const EvictCallback& on_evict) {
    return reserve_impl(pending, unallocated, role, max_ckpts, cap, on_evict, nullptr, nullptr);
}

RadixPrefixCache::ReserveGuard RadixPrefixCache::reserve_transaction(const PrefixCheckpoint& pending,
                                                                     uint64_t unallocated, Role role,
                                                                     uint32_t max_ckpts, uint64_t cap,
                                                                     const EvictCallback& on_evict,
                                                                     const PrefixCheckpoint* extra_protect) {
    std::array<std::weak_ptr<const PrefixCheckpoint>, 2> prev_pins{};
    if (!reserve_impl(pending, unallocated, role, max_ckpts, cap, on_evict, &prev_pins, extra_protect)) {
        return ReserveGuard{};
    }
    return ReserveGuard{this, std::move(prev_pins)};
}

void RadixPrefixCache::clear() {
    pins_ = {};
    root_ = std::make_unique<Node>();
    lru_seq_ = 0;
    hits_ = 0;
    misses_ = 0;
    cached_tokens_total_ = 0;
    evictions_ = 0;
}

PrefixCheckpoint* RadixPrefixCache::find_longest_prefix(const std::vector<int32_t>& prompt, bool allow_exact) {
    if (!root_ || prompt.empty()) return nullptr;
    Node* cur = root_.get();
    size_t pos = 0;
    PrefixCheckpoint* best = nullptr;
    while (pos < prompt.size()) {
        Node* next = nullptr;
        for (auto& ch : cur->children) {
            if (!ch->edge.empty() && ch->edge[0] == prompt[pos]) {
                next = ch.get();
                break;
            }
        }
        if (!next) break;
        if (pos + next->edge.size() > prompt.size()) break;
        if (!std::equal(next->edge.begin(), next->edge.end(), prompt.begin() + static_cast<ptrdiff_t>(pos))) {
            break;
        }
        pos += next->edge.size();
        cur = next;
        if (cur->ckpt && (pos < prompt.size() || (allow_exact && pos == prompt.size()))) {
            best = cur->ckpt.get();
            cur->ckpt->last_used_seq = ++lru_seq_;
        }
    }
    return best;
}

std::shared_ptr<PrefixCheckpoint> RadixPrefixCache::find_longest_prefix_valid_shared(
    const std::vector<int32_t>& prompt,
    bool allow_exact,
    uint64_t active_kv_epoch,
    int32_t live_kv_valid_pos,
    const std::vector<ImageSpanKey>* prompt_image_spans) {
    if (!root_ || prompt.empty()) return nullptr;
    Node* cur = root_.get();
    size_t pos = 0;
    std::shared_ptr<PrefixCheckpoint> best;
    while (pos < prompt.size()) {
        Node* next = nullptr;
        for (auto& ch : cur->children) {
            if (!ch->edge.empty() && ch->edge[0] == prompt[pos]) {
                next = ch.get();
                break;
            }
        }
        if (!next) break;
        if (pos + next->edge.size() > prompt.size()) break;
        if (!std::equal(next->edge.begin(), next->edge.end(), prompt.begin() + static_cast<ptrdiff_t>(pos))) {
            break;
        }
        pos += next->edge.size();
        cur = next;
        if (cur->ckpt && (pos < prompt.size() || (allow_exact && pos == prompt.size()))) {
            const bool usable = !cur->ckpt->state_only_live_kv ||
                                (cur->ckpt->live_kv_epoch == active_kv_epoch &&
                                 cur->ckpt->pos <= live_kv_valid_pos);
            const bool spans_ok =
                (prompt_image_spans == nullptr) ||
                image_spans_match_prefix(cur->ckpt->image_spans, *prompt_image_spans, cur->ckpt->tokens.size());
            if (usable && spans_ok) {
                best = cur->ckpt;
                cur->ckpt->last_used_seq = ++lru_seq_;
            }
        }
    }
    return best;
}

PrefixCheckpoint* RadixPrefixCache::find_longest_prefix_valid(const std::vector<int32_t>& prompt,
                                                              bool allow_exact,
                                                              uint64_t active_kv_epoch,
                                                              int32_t live_kv_valid_pos) {
    return find_longest_prefix_valid_shared(prompt, allow_exact, active_kv_epoch, live_kv_valid_pos, nullptr).get();
}

size_t RadixPrefixCache::invalidate_state_only_for_epoch(uint64_t stale_epoch, bool all_epochs) {
    if (!root_) return 0u;
    size_t removed = 0u;
    std::function<void(Node*)> walk = [&](Node* n) {
        if (!n) return;
        if (n->ckpt && n->ckpt->state_only_live_kv && (all_epochs || n->ckpt->live_kv_epoch == stale_epoch)) {
            n->ckpt.reset();
            ++removed;
        }
        for (auto& ch : n->children) walk(ch.get());
    };
    walk(root_.get());
    if (removed > 0u) prune_empty(root_.get());
    return removed;
}

size_t RadixPrefixCache::prune_state_only_not_prefix_of(uint64_t epoch, const std::vector<int32_t>& kept_prefix) {
    if (!root_) return 0u;
    size_t removed = 0u;
    std::function<void(Node*)> walk = [&](Node* n) {
        if (!n) return;
        if (n->ckpt && n->ckpt->state_only_live_kv && n->ckpt->live_kv_epoch == epoch) {
            const auto& toks = n->ckpt->tokens;
            const bool is_prefix =
                toks.size() <= kept_prefix.size() && std::equal(toks.begin(), toks.end(), kept_prefix.begin());
            if (!is_prefix) {
                n->ckpt.reset();
                ++removed;
            }
        }
        for (auto& ch : n->children) walk(ch.get());
    };
    walk(root_.get());
    if (removed > 0u) prune_empty(root_.get());
    return removed;
}

uint32_t RadixPrefixCache::count_state_only_anchors() const {
    if (!root_) return 0u;
    uint32_t count = 0u;
    std::function<void(const Node*)> walk = [&](const Node* n) {
        if (!n) return;
        if (n->ckpt && n->ckpt->state_only_live_kv) ++count;
        for (const auto& ch : n->children) walk(ch.get());
    };
    walk(root_.get());
    return count;
}

bool RadixPrefixCache::evict_oldest_state_only_anchor() {
    if (!root_) return false;
    Node* oldest = nullptr;
    uint64_t oldest_seq = UINT64_MAX;
    std::function<void(Node*)> walk = [&](Node* n) {
        if (!n) return;
        if (n->ckpt && n->ckpt->state_only_live_kv && n->ckpt->last_used_seq < oldest_seq) {
            oldest_seq = n->ckpt->last_used_seq;
            oldest = n;
        }
        for (auto& ch : n->children) walk(ch.get());
    };
    walk(root_.get());
    if (!oldest) return false;
    oldest->ckpt.reset();
    ++evictions_;
    prune_empty(root_.get());
    return true;
}

PrefixCheckpoint* RadixPrefixCache::find_exact(const std::vector<int32_t>& tokens) {
    if (!root_ || tokens.empty()) return nullptr;
    Node* cur = root_.get();
    size_t pos = 0;
    while (pos < tokens.size()) {
        Node* next = nullptr;
        for (auto& ch : cur->children) {
            if (!ch->edge.empty() && ch->edge[0] == tokens[pos]) {
                next = ch.get();
                break;
            }
        }
        if (!next || pos + next->edge.size() > tokens.size()) return nullptr;
        if (!std::equal(next->edge.begin(), next->edge.end(), tokens.begin() + static_cast<ptrdiff_t>(pos))) {
            return nullptr;
        }
        pos += next->edge.size();
        cur = next;
    }
    return cur->ckpt.get();
}

PrefixCheckpoint* RadixPrefixCache::insert(std::unique_ptr<PrefixCheckpoint> cp) {
    if (!cp || cp->tokens.empty()) return nullptr;
    if (!root_) root_ = std::make_unique<Node>();
    std::shared_ptr<PrefixCheckpoint> sp(std::move(cp));
    const auto& toks = sp->tokens;
    Node* cur = root_.get();
    size_t pos = 0;

    while (pos < toks.size()) {
        Node* matched = nullptr;
        for (auto& ch : cur->children) {
            if (!ch->edge.empty() && ch->edge[0] == toks[pos]) {
                matched = ch.get();
                break;
            }
        }
        if (!matched) {
            auto leaf = std::make_unique<Node>();
            leaf->edge.assign(toks.begin() + static_cast<ptrdiff_t>(pos), toks.end());
            leaf->ckpt = std::move(sp);
            PrefixCheckpoint* ret = leaf->ckpt.get();
            cur->children.push_back(std::move(leaf));
            return ret;
        }

        // Find common prefix length between matched->edge and toks[pos..]
        size_t lcp = 0;
        const size_t max_lcp = std::min(matched->edge.size(), toks.size() - pos);
        while (lcp < max_lcp && matched->edge[lcp] == toks[pos + lcp]) ++lcp;

        if (lcp == matched->edge.size()) {
            pos += lcp;
            cur = matched;
            continue;
        }

        // Split `matched` edge at `lcp`!
        auto split_child = std::make_unique<Node>();
        split_child->edge.assign(matched->edge.begin() + static_cast<ptrdiff_t>(lcp), matched->edge.end());
        split_child->ckpt = std::move(matched->ckpt);
        split_child->children = std::move(matched->children);

        matched->edge.resize(lcp);
        matched->children.clear();
        matched->children.push_back(std::move(split_child));

        pos += lcp;
        if (pos == toks.size()) {
            matched->ckpt = std::move(sp);
            return matched->ckpt.get();
        }
        auto new_leaf = std::make_unique<Node>();
        new_leaf->edge.assign(toks.begin() + static_cast<ptrdiff_t>(pos), toks.end());
        new_leaf->ckpt = std::move(sp);
        PrefixCheckpoint* ret = new_leaf->ckpt.get();
        matched->children.push_back(std::move(new_leaf));
        return ret;
    }

    const auto p0 = pins_[0].lock();
    const auto p1 = pins_[1].lock();
    if (cur->ckpt && (cur->ckpt == p0 || cur->ckpt == p1)) return cur->ckpt.get();
    cur->ckpt = std::move(sp);
    return cur->ckpt.get();
}

bool RadixPrefixCache::evict_to_budget(uint32_t max_ckpts, uint64_t max_ram_bytes,
                     const PrefixCheckpoint* transient,
                     const EvictCallback& on_evict,
                     const PrefixCheckpoint* second) {
    const auto p0 = pins_[0].lock();
    const auto p1 = pins_[1].lock();
    return trim(max_ckpts, max_ram_bytes, {p0.get(), p1.get(), transient, second}, on_evict);
}

bool RadixPrefixCache::trim(uint32_t max_ckpts, uint64_t max_ram_bytes, const Protected& protect,
          const EvictCallback& on_evict, const PrefixCheckpoint* pending) {
    while (true) {
        RadixCacheStats st{};
        std::unordered_set<const void*> pages;
        if (pending) for (const auto& pg : pending->kv_page_data) if (pg) pages.insert(pg.get());
        collect_stats(root_.get(), st, pages);
        if (st.checkpoints <= max_ckpts && st.unique_ram_bytes <= max_ram_bytes) return true;

        bool has_special_role = false;
        collect_roles_present(root_.get(), has_special_role);

        Node* victim = nullptr;
        if (!has_special_role) {
            Node* best_leaf = nullptr;
            uint64_t best_leaf_seq = UINT64_MAX;
            Node* best_any = nullptr;
            uint64_t best_any_seq = UINT64_MAX;
            find_victim(root_.get(), protect, best_leaf, best_leaf_seq, best_any, best_any_seq);
            victim = best_leaf ? best_leaf : best_any;
        } else {
            std::array<const PrefixCheckpoint*, kFreshTurnAnchorKeep> fresh_anchors{};
            collect_fresh_turn_anchors(root_.get(), fresh_anchors);

            Node* t0 = nullptr;
            Node* t1 = nullptr;
            Node* t2 = nullptr;
            Node* t3 = nullptr;
            Node* t4 = nullptr;
            Node* t5 = nullptr;
            uint64_t s0 = UINT64_MAX;
            uint64_t s1 = UINT64_MAX;
            uint64_t s2 = UINT64_MAX;
            uint64_t s3 = UINT64_MAX;
            uint64_t s4 = UINT64_MAX;
            uint64_t s5 = UINT64_MAX;
            find_victim_tiered(root_.get(), protect, fresh_anchors,
                               t0, s0, t1, s1, t2, s2, t3, s3, t4, s4, t5, s5);
            victim = t0 ? t0 : (t1 ? t1 : (t2 ? t2 : (t3 ? t3 : (t4 ? t4 : t5))));
        }
        if (!victim) return false;
        if (on_evict && victim->ckpt) {
            const bool victim_is_leaf = victim->ckpt->state_only_live_kv
                                            ? !has_descendant_ckpt(victim)
                                            : !has_descendant_materialized_ckpt(victim);
            on_evict(*victim->ckpt, victim_is_leaf);
        }
        victim->ckpt.reset();
        ++evictions_;
        prune_empty(root_.get());
    }
}

std::vector<const PrefixCheckpoint*> RadixPrefixCache::collect_leaf_checkpoints() const {
    std::vector<const PrefixCheckpoint*> leaves;
    collect_leaves(root_.get(), leaves);
    std::sort(leaves.begin(), leaves.end(), [](const PrefixCheckpoint* a, const PrefixCheckpoint* b) {
        return a->last_used_seq != b->last_used_seq ? a->last_used_seq < b->last_used_seq
                                                    : a->tokens.size() < b->tokens.size();
    });
    return leaves;
}

PrefixCheckpoint* RadixPrefixCache::find_most_recent() {
    PrefixCheckpoint* best = nullptr;
    uint64_t best_seq = 0;
    find_newest(root_.get(), best, best_seq);
    return best;
}

RadixCacheStats RadixPrefixCache::stats() const {
    RadixCacheStats st{};
    st.hits = hits_;
    st.misses = misses_;
    st.cached_tokens_total = cached_tokens_total_;
    st.evictions = evictions_;
    std::unordered_set<const void*> seen_pages;
    collect_stats(root_.get(), st, seen_pages);
    return st;
}

void RadixPrefixCache::find_newest(Node* n, PrefixCheckpoint*& best, uint64_t& best_seq) {
    if (!n) return;
    if (n->ckpt && n->ckpt->last_used_seq >= best_seq) {
        best_seq = n->ckpt->last_used_seq;
        best = n->ckpt.get();
    }
    for (auto& ch : n->children) find_newest(ch.get(), best, best_seq);
}

bool RadixPrefixCache::has_descendant_ckpt(const Node* n) {
    if (!n) return false;
    for (const auto& ch : n->children) {
        if (ch->ckpt || has_descendant_ckpt(ch.get())) return true;
    }
    return false;
}

bool RadixPrefixCache::has_descendant_materialized_ckpt(const Node* n) {
    if (!n) return false;
    for (const auto& ch : n->children) {
        if ((ch->ckpt && !ch->ckpt->state_only_live_kv) || has_descendant_materialized_ckpt(ch.get())) return true;
    }
    return false;
}

void RadixPrefixCache::collect_leaves(const Node* n, std::vector<const PrefixCheckpoint*>& out) {
    if (!n) return;
    if (n->ckpt && !n->ckpt->state_only_live_kv && !has_descendant_materialized_ckpt(n)) {
        out.push_back(n->ckpt.get());
    }
    for (const auto& ch : n->children) {
        collect_leaves(ch.get(), out);
    }
}

void RadixPrefixCache::collect_roles_present(const Node* n, bool& has_special_role) {
    if (!n || has_special_role) return;
    if (n->ckpt && n->ckpt->pin_role != CheckpointPinRole::Normal) {
        has_special_role = true;
        return;
    }
    for (const auto& ch : n->children) {
        collect_roles_present(ch.get(), has_special_role);
        if (has_special_role) return;
    }
}

void RadixPrefixCache::collect_fresh_turn_anchors(
    const Node* n,
    std::array<const PrefixCheckpoint*, kFreshTurnAnchorKeep>& out) {
    if (!n) return;
    if (n->ckpt && n->ckpt->pin_role == CheckpointPinRole::TurnAnchor) {
        const PrefixCheckpoint* cand = n->ckpt.get();
        // Maintain top-k descending by last_used_seq (tie-break by longer token sequence).
        size_t worst = kFreshTurnAnchorKeep;
        for (size_t i = 0; i < kFreshTurnAnchorKeep; ++i) {
            if (out[i] == nullptr) {
                worst = i;
                break;
            }
            if (worst == kFreshTurnAnchorKeep ||
                out[i]->last_used_seq < out[worst]->last_used_seq ||
                (out[i]->last_used_seq == out[worst]->last_used_seq &&
                 out[i]->tokens.size() < out[worst]->tokens.size())) {
                worst = i;
            }
        }
        if (worst < kFreshTurnAnchorKeep) {
            if (out[worst] == nullptr ||
                cand->last_used_seq > out[worst]->last_used_seq ||
                (cand->last_used_seq == out[worst]->last_used_seq &&
                 cand->tokens.size() > out[worst]->tokens.size())) {
                out[worst] = cand;
            }
        }
    }
    for (const auto& ch : n->children) {
        collect_fresh_turn_anchors(ch.get(), out);
    }
}

void RadixPrefixCache::find_victim_tiered(
    Node* n,
    const Protected& protect,
    const std::array<const PrefixCheckpoint*, kFreshTurnAnchorKeep>& fresh_anchors,
    Node*& best_tier0_chain,
    uint64_t& best_tier0_seq,
    Node*& best_tier1_leaf,
    uint64_t& best_tier1_seq,
    Node*& best_tier2_old_anchor,
    uint64_t& best_tier2_seq,
    Node*& best_tier3_fork_or_other,
    uint64_t& best_tier3_seq,
    Node*& best_tier4_fresh_anchor,
    uint64_t& best_tier4_seq,
    Node*& best_tier5_root,
    uint64_t& best_tier5_seq) {
    if (!n) return;
    if (n->ckpt && std::find(protect.begin(), protect.end(), n->ckpt.get()) == protect.end()) {
        const uint64_t seq = n->ckpt->last_used_seq;
        // Volatile state_only_live_kv anchors do not supersede a materialized leaf beneath them.
        const bool is_leaf = n->ckpt->state_only_live_kv ? !has_descendant_ckpt(n)
                                                         : !has_descendant_materialized_ckpt(n);
        const bool is_branch_fork = (n->children.size() > 1u);
        const CheckpointPinRole role = n->ckpt->pin_role;
        const bool is_fresh_anchor =
            (role == CheckpointPinRole::TurnAnchor) &&
            (std::find(fresh_anchors.begin(), fresh_anchors.end(), n->ckpt.get()) != fresh_anchors.end());

        // Assign exact LIFO-safe eviction tier:
        // Tier 0: superseded middle single-child chain nodes (Normal, non-leaf, non-fork)
        // Tier 1: cold Normal leaves
        // Tier 2: stale TurnAnchors beyond top-3 freshest
        // Tier 3: Fork checkpoints / branch-point Normal ancestors
        // Tier 4: top-3 freshest TurnAnchors (only under hard memory emergency)
        // Tier 5: Root checkpoint (absolute last resort if single cap exceeded)
        if (role == CheckpointPinRole::Root) {
            if (seq < best_tier5_seq) {
                best_tier5_seq = seq;
                best_tier5_root = n;
            }
        } else if (is_fresh_anchor) {
            if (seq < best_tier4_seq) {
                best_tier4_seq = seq;
                best_tier4_fresh_anchor = n;
            }
        } else if (role == CheckpointPinRole::TurnAnchor) {
            if (seq < best_tier2_seq) {
                best_tier2_seq = seq;
                best_tier2_old_anchor = n;
            }
        } else if (role == CheckpointPinRole::Fork || is_branch_fork) {
            if (seq < best_tier3_seq) {
                best_tier3_seq = seq;
                best_tier3_fork_or_other = n;
            }
        } else if (!is_leaf && n->children.size() == 1u) {
            if (seq < best_tier0_seq) {
                best_tier0_seq = seq;
                best_tier0_chain = n;
            }
        } else if (is_leaf) {
            if (seq < best_tier1_seq) {
                best_tier1_seq = seq;
                best_tier1_leaf = n;
            }
        } else {
            if (seq < best_tier3_seq) {
                best_tier3_seq = seq;
                best_tier3_fork_or_other = n;
            }
        }
    }
    for (auto& ch : n->children) {
        find_victim_tiered(ch.get(), protect, fresh_anchors,
                           best_tier0_chain, best_tier0_seq,
                           best_tier1_leaf, best_tier1_seq,
                           best_tier2_old_anchor, best_tier2_seq,
                           best_tier3_fork_or_other, best_tier3_seq,
                           best_tier4_fresh_anchor, best_tier4_seq,
                           best_tier5_root, best_tier5_seq);
    }
}

void RadixPrefixCache::find_victim(Node* n,
                        const Protected& protect,
                        Node*& best_leaf,
                        uint64_t& best_leaf_seq,
                        Node*& best_any,
                        uint64_t& best_any_seq) {
    if (!n) return;
    if (n->ckpt && std::find(protect.begin(), protect.end(), n->ckpt.get()) == protect.end()) {
        const uint64_t seq = n->ckpt->last_used_seq;
        const bool is_leaf = n->ckpt->state_only_live_kv ? !has_descendant_ckpt(n)
                                                         : !has_descendant_materialized_ckpt(n);
        if (is_leaf && seq < best_leaf_seq) {
            best_leaf_seq = seq;
            best_leaf = n;
        }
        if (seq < best_any_seq) {
            best_any_seq = seq;
            best_any = n;
        }
    }
    for (auto& ch : n->children) {
        find_victim(ch.get(), protect, best_leaf, best_leaf_seq, best_any, best_any_seq);
    }
}

bool RadixPrefixCache::prune_empty(Node* n) {
    if (!n) return true;
    for (auto it = n->children.begin(); it != n->children.end();) {
        if (prune_empty(it->get())) {
            it = n->children.erase(it);
        } else {
            // Re-merge single-child non-checkpoint child into parent if possible
            ++it;
        }
    }
    if (!n->ckpt && n->children.size() == 1u && !n->edge.empty()) {
        auto only = std::move(n->children[0]);
        n->edge.insert(n->edge.end(), only->edge.begin(), only->edge.end());
        n->ckpt = std::move(only->ckpt);
        n->children = std::move(only->children);
    }
    return (!n->ckpt && n->children.empty() && !n->edge.empty());
}

void RadixPrefixCache::collect_stats(const Node* n, RadixCacheStats& st, std::unordered_set<const void*>& seen_pages) {
    if (!n) return;
    ++st.radix_nodes;
    if (n->ckpt) {
        ++st.checkpoints;
        const uint64_t base_bytes = n->ckpt->metadata_bytes();
        st.unique_ram_bytes += base_bytes;
        st.logical_ram_bytes += base_bytes;
        for (const auto& p : n->ckpt->kv_page_data) {
            if (!p) continue;
            ++st.logical_kv_pages;
            st.logical_ram_bytes += p->size();
            if (seen_pages.insert(p.get()).second) {
                ++st.unique_kv_pages;
                st.unique_ram_bytes += p->size();
            }
        }
    }
    for (const auto& ch : n->children) {
        collect_stats(ch.get(), st, seen_pages);
    }
}

}  // namespace extensa
