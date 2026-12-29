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
                               const PrefixCheckpoint* second = nullptr) {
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
                                    std::array<std::weak_ptr<const PrefixCheckpoint>, 2>* out_prev_pins) {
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
    const uint32_t retained = (k0 != nullptr) + (k1 != nullptr && k1 != k0);
    if (retained >= max_ckpts || retained_bytes(pending, k0.get(), k1.get()) > cap - unallocated)
        return false;
    const uint64_t needed = retained_bytes(pending);
    if (!trim(max_ckpts - 1, cap - unallocated - needed, {k0.get(), k1.get()}, on_evict, &pending)) {
        return false;
    }
    if (out_prev_pins) *out_prev_pins = prev_pins;
    pins_ = keep;
    return true;
}

bool RadixPrefixCache::reserve(const PrefixCheckpoint& pending, uint64_t unallocated, Role role,
                               uint32_t max_ckpts, uint64_t cap, const EvictCallback& on_evict) {
    return reserve_impl(pending, unallocated, role, max_ckpts, cap, on_evict, nullptr);
}

RadixPrefixCache::ReserveGuard RadixPrefixCache::reserve_transaction(const PrefixCheckpoint& pending,
                                                                     uint64_t unallocated, Role role,
                                                                     uint32_t max_ckpts, uint64_t cap,
                                                                     const EvictCallback& on_evict) {
    std::array<std::weak_ptr<const PrefixCheckpoint>, 2> prev_pins{};
    if (!reserve_impl(pending, unallocated, role, max_ckpts, cap, on_evict, &prev_pins)) {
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

        Node* best_leaf = nullptr;
        uint64_t best_leaf_seq = UINT64_MAX;
        Node* best_any = nullptr;
        uint64_t best_any_seq = UINT64_MAX;

        find_victim(root_.get(), protect, best_leaf, best_leaf_seq, best_any, best_any_seq);
        Node* victim = best_leaf ? best_leaf : best_any;
        if (!victim) return false;
        if (on_evict && victim->ckpt) {
            const bool victim_is_leaf = !has_descendant_ckpt(victim);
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

void RadixPrefixCache::collect_leaves(const Node* n, std::vector<const PrefixCheckpoint*>& out) {
    if (!n) return;
    if (n->ckpt && !has_descendant_ckpt(n)) {
        out.push_back(n->ckpt.get());
    }
    for (const auto& ch : n->children) {
        collect_leaves(ch.get(), out);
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
        const bool is_leaf = !has_descendant_ckpt(n);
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
