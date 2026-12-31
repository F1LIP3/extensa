// Unified Exclusive 3-Tier Expert Manager (`VRAM ∩ Compact-RAM ∩ NVMe = ∅`):
// CompactRamArena (16-size-class MXC2), SafetensorsColdReader (4-SQE io_uring O_DIRECT / Win IOCP),
// HotEmbeddingCache (192 MiB pread + POSIX_FADV_DONTNEED), and ExpertTierManager (B7 LRFU + SlotLender).

#include "extensa/kit/expert_tier_manager.hpp"
#include "extensa/core/assert.hpp"
#include "extensa/core/win_compat.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace extensa::kit {

namespace {

inline size_t align_up_sz(size_t x, size_t a) noexcept {
    return (x + (a - 1u)) & ~(a - 1u);
}

inline uint64_t align_down_u64(uint64_t x, uint64_t a) noexcept {
    return x & ~(a - 1ull);
}

inline uint64_t align_up_u64(uint64_t x, uint64_t a) noexcept {
    return (x + (a - 1ull)) & ~(a - 1ull);
}

inline float bf16_to_f32(uint16_t v) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(v) << 16);
}

}  // namespace

// ============================================================================
// 1. CompactRamArena (16-Size-Class Lossless MXC2 Arena)
// ============================================================================

CompactRamArena::~CompactRamArena() {
    release();
}

bool CompactRamArena::init(uint32_t latent_dim,
                           uint32_t inter_dim,
                           uint64_t budget_bytes,
                           std::string& err,
                           uint64_t chunk_bytes) {
    release();
    const size_t max_rec = extensa::ops::compact_mxfp4_max_bytes(latent_dim, inter_dim);
    if (max_rec == 0u) {
        err = "CompactRamArena::init: invalid MXFP4 dimensions (require latent%32==0, inter%64==0)";
        return false;
    }
    latent_dim_ = latent_dim;
    inter_dim_ = inter_dim;
    budget_bytes_ = budget_bytes;
    chunk_bytes_ = std::max<uint64_t>(chunk_bytes, align_up_sz(max_rec, 4096u));

    // Build 16 size classes covering the realistic compact record spectrum:
    //   - Class 0..14 span [0.65 * raw_nibbles .. raw_nibbles + 0.35 * raw_scales] uniformly (64B-aligned)
    //     so typical Mistral 5 Nano records (2.75 MiB .. 3.06 MiB) incur < 0.8% internal padding.
    //   - Class 15 equals `max_rec` (exact worst-case w=8 raw scales) so any valid record always fits.
    const size_t raw_nib = static_cast<size_t>(inter_dim) * latent_dim;  // W1 + W2 nibbles
    const size_t raw_sc = static_cast<size_t>(inter_dim) * (latent_dim / 32u) +
                          static_cast<size_t>(latent_dim) * (inter_dim / 32u);
    const size_t lo = align_up_sz(std::max<size_t>(512u, (raw_nib * 70u) / 100u), 64u);
    const size_t hi = align_up_sz(std::min<size_t>(max_rec, raw_nib + (raw_sc * 40u) / 100u + 2048u), 64u);

    for (uint32_t c = 0u; c + 1u < kNumClasses; ++c) {
        const size_t sz = (hi > lo)
                              ? align_up_sz(lo + ((hi - lo) * c) / (kNumClasses - 2u), 64u)
                              : align_up_sz(max_rec, 64u);
        class_bytes_[c] = std::min(sz, max_rec);
    }
    class_bytes_[kNumClasses - 1u] = max_rec;
    // Guarantee strictly non-decreasing class sizes.
    for (uint32_t c = 1u; c < kNumClasses; ++c) {
        if (class_bytes_[c] < class_bytes_[c - 1u]) class_bytes_[c] = class_bytes_[c - 1u];
    }
    return true;
}

void CompactRamArena::release() {
    for (auto& sc : classes_) {
        for (Chunk& ch : sc.chunks) {
            extensa::compat::aligned_free_bytes(ch.base);
            ch.base = nullptr;
        }
        sc.chunks.clear();
    }
    allocated_bytes_ = 0ull;
    live_payload_bytes_ = 0ull;
    live_count_ = 0u;
    budget_bytes_ = 0ull;
}

uint32_t CompactRamArena::choose_class(size_t record_bytes) const noexcept {
    for (uint32_t c = 0u; c < kNumClasses; ++c) {
        if (record_bytes <= class_bytes_[c]) return c;
    }
    return kNumClasses;
}

size_t CompactRamArena::min_chunk_bytes_for_class(uint32_t cls) const noexcept {
    if (cls >= kNumClasses) return 0u;
    return align_up_sz(class_bytes_[cls], 4096u);
}

bool CompactRamArena::has_capacity_in_or_above(uint32_t min_cls) const noexcept {
    for (uint32_t c = min_cls; c < kNumClasses; ++c) {
        for (const Chunk& ch : classes_[c].chunks) {
            if (ch.base != nullptr && ch.slots > 0u) return true;
        }
    }
    return false;
}

bool CompactRamArena::has_free_capacity() const noexcept {
    if (budget_bytes_ == 0ull || class_bytes_[0] == 0u) return false;
    for (uint32_t c = 0u; c < kNumClasses; ++c) {
        for (const Chunk& ch : classes_[c].chunks) {
            if (ch.base != nullptr && !ch.free_slots.empty()) return true;
        }
    }
    return allocated_bytes_ + min_chunk_bytes_for_class(0u) <= budget_bytes_;
}

uint64_t CompactRamArena::reclaim_empty_chunks(uint64_t min_bytes_needed) noexcept {
    uint64_t freed = 0ull;
    for (uint32_t c = 0u; c < kNumClasses; ++c) {
        for (Chunk& ch : classes_[c].chunks) {
            if (ch.base != nullptr && ch.live_slots == 0u) {
                extensa::compat::aligned_free_bytes(ch.base);
                const uint64_t bytes = ch.bytes;
                EXTENSA_ASSERT(allocated_bytes_ >= bytes);
                allocated_bytes_ -= bytes;
                freed += bytes;
                ch = Chunk{};
                if (freed >= min_bytes_needed) return freed;
            }
        }
    }
    return freed;
}

bool CompactRamArena::plan_warm_preserving_reclaim(uint32_t base_cls,
                                                   float cand_lrfu,
                                                   std::span<const float> expert_lrfu,
                                                   std::span<const uint32_t> gid_last_hit_round,
                                                   uint32_t current_round,
                                                   uint32_t lock_rounds,
                                                   std::span<const uint32_t> protected_gids,
                                                   WarmReclaimPlan& out) const {
    out.src_cls = kNumClasses;
    out.src_chunk = 0u;
    out.same_class_relocate = false;
    out.evict_gids.clear();
    out.keep_gids.clear();
    if (base_cls == 0u || base_cls >= kNumClasses) return false;

    const uint32_t limit = std::min(base_cls, kNumClasses);
    const size_t target_stride = class_bytes_[base_cls];
    if (target_stride == 0u) return false;

    auto is_protected = [&](uint32_t g) -> bool {
        for (uint32_t pg : protected_gids) {
            if (pg == g) return true;
        }
        return false;
    };

    // Classify an occupied resident `g` in `< base_cls`:
    //   0 = 100%-cold never-hit unlocked expert (evict first — zero warm impact)
    //   1 = unlocked stale expert strictly >2x colder than `base_cls`'s coldest victim
    //   2 = warm/locked expert that MUST be preserved (relocated, never evicted)
    const float stale_thresh = cand_lrfu * 0.5f;
    auto classify_gid = [&](uint32_t g) -> uint8_t {
        if (!protected_gids.empty() && is_protected(g)) return 2u;
        const uint32_t last_r = (g < gid_last_hit_round.size()) ? gid_last_hit_round[g] : 0u;
        if (is_slot_victim_locked(last_r, current_round, lock_rounds)) return 2u;
        const float sc = (g < expert_lrfu.size()) ? expert_lrfu[g] : 0.0f;
        if (last_r == 0u && sc <= 0.0f) return 0u;
        if (sc < stale_thresh) return 1u;
        return 2u;
    };

    bool found = false;
    bool best_zero_stale = false;
    bool best_same_class = false;
    uint32_t best_keep = UINT32_MAX;
    uint32_t best_stale = UINT32_MAX;
    uint32_t best_cls = kNumClasses;
    uint32_t best_ci = 0u;

    const uint64_t rem_budget = (budget_bytes_ > allocated_bytes_) ? (budget_bytes_ - allocated_bytes_) : 0ull;

    for (uint32_t c = 0u; c < limit; ++c) {
        const auto& chunks = classes_[c].chunks;
        if (chunks.empty()) continue;

        uint32_t tot_free = 0u;
        uint32_t tot_t0 = 0u;
        uint32_t tot_t1 = 0u;
        // Stack-friendly per-chunk summary (typical <= 64 chunks per class).
        struct ChunkInfo {
            bool live{false};
            bool has_prot{false};
            uint32_t free_cnt{0u};
            uint32_t t0_cnt{0u};
            uint32_t t1_cnt{0u};
            uint32_t keep_cnt{0u};
        };
        std::vector<ChunkInfo> infos(chunks.size());
        for (size_t ci = 0u; ci < chunks.size(); ++ci) {
            const Chunk& ch = chunks[ci];
            if (ch.base == nullptr || ch.slots == 0u) continue;
            auto& inf = infos[ci];
            inf.live = true;
            inf.free_cnt = static_cast<uint32_t>(ch.free_slots.size());
            for (uint32_t owner : ch.owners) {
                if (owner == kInvalidSlot) continue;
                if (!protected_gids.empty() && is_protected(owner)) inf.has_prot = true;
                const uint8_t cls_t = classify_gid(owner);
                if (cls_t == 0u) ++inf.t0_cnt;
                else if (cls_t == 1u) ++inf.t1_cnt;
                else ++inf.keep_cnt;
            }
            tot_free += inf.free_cnt;
            tot_t0 += inf.t0_cnt;
            tot_t1 += inf.t1_cnt;
        }

        for (size_t ci = 0u; ci < chunks.size(); ++ci) {
            const auto& inf = infos[ci];
            if (!inf.live || inf.has_prot) continue;
            const Chunk& ch = chunks[ci];
            if (ch.live_slots == 0u) continue;

            const uint32_t k_keep = inf.keep_cnt;
            const uint32_t other_free = tot_free - inf.free_cnt;
            const uint32_t other_t0 = tot_t0 - inf.t0_cnt;
            const uint32_t other_t1 = tot_t1 - inf.t1_cnt;
            const uint32_t other_avail = other_free + other_t0 + other_t1;

            auto consider = [&](bool same_cls, uint32_t stale_ev) {
                const bool zero_stale = (stale_ev == 0u);
                bool better = !found;
                if (!better) {
                    if (zero_stale != best_zero_stale) better = zero_stale;
                    else if (same_cls != best_same_class) better = same_cls;
                    else if (k_keep != best_keep) better = (k_keep < best_keep);
                    else if (stale_ev != best_stale) better = (stale_ev < best_stale);
                }
                if (better) {
                    found = true;
                    best_zero_stale = zero_stale;
                    best_same_class = same_cls;
                    best_keep = k_keep;
                    best_stale = stale_ev;
                    best_cls = c;
                    best_ci = static_cast<uint32_t>(ci);
                }
            };

            // Method 1: Same-class compaction into other chunks of class `c` (0 size-class inflation!).
            if (other_avail >= k_keep && (inf.t0_cnt + inf.t1_cnt > 0u || other_free >= k_keep)) {
                const uint32_t need_other_ev = (k_keep > other_free) ? (k_keep - other_free) : 0u;
                const uint32_t other_t1_ev = (need_other_ev > other_t0) ? (need_other_ev - other_t0) : 0u;
                const uint32_t total_stale_ev = inf.t1_cnt + other_t1_ev;
                consider(/*same_cls=*/true, total_stale_ev);
                continue;
            }

            // Method 2: Single-chunk up-migration into `base_cls` when class `c` has no room in other
            // chunks and the reclaimed chunk guarantees `(k_keep + 1)` slots in `base_cls` (0 warm loss!).
            if (k_keep <= 3u && (inf.t0_cnt + inf.t1_cnt) > 0u) {
                const uint64_t need_bytes = align_up_sz(static_cast<size_t>(k_keep + 1u) * target_stride, 4096u);
                if (rem_budget + ch.bytes >= need_bytes) {
                    consider(/*same_cls=*/false, inf.t1_cnt);
                }
            }
        }
    }

    if (!found) return false;

    out.src_cls = best_cls;
    out.src_chunk = best_ci;
    out.same_class_relocate = best_same_class;

    const auto& chunks = classes_[best_cls].chunks;
    const Chunk& src_ch = chunks[best_ci];
    for (uint32_t owner : src_ch.owners) {
        if (owner == kInvalidSlot) continue;
        if (classify_gid(owner) < 2u) {
            out.evict_gids.push_back(owner);
        } else {
            out.keep_gids.push_back(owner);
        }
    }

    if (best_same_class && !out.keep_gids.empty()) {
        uint32_t other_free = 0u;
        struct OtherCand {
            uint32_t gid;
            uint8_t tier;
            float score;
        };
        std::vector<OtherCand> other_cands;
        for (size_t ci = 0u; ci < chunks.size(); ++ci) {
            if (ci == best_ci) continue;
            const Chunk& ch = chunks[ci];
            if (ch.base == nullptr || ch.slots == 0u) continue;
            other_free += static_cast<uint32_t>(ch.free_slots.size());
            for (uint32_t owner : ch.owners) {
                if (owner == kInvalidSlot) continue;
                const uint8_t t = classify_gid(owner);
                if (t < 2u) {
                    const float sc = (owner < expert_lrfu.size()) ? expert_lrfu[owner] : 0.0f;
                    other_cands.push_back(OtherCand{owner, t, sc});
                }
            }
        }
        if (other_free < out.keep_gids.size()) {
            const size_t need = out.keep_gids.size() - other_free;
            if (other_cands.size() < need) return false;
            std::partial_sort(other_cands.begin(), other_cands.begin() + static_cast<std::ptrdiff_t>(need),
                              other_cands.end(), [](const OtherCand& a, const OtherCand& b) {
                                  if (a.tier != b.tier) return a.tier < b.tier;
                                  return a.score < b.score;
                              });
            for (size_t i = 0u; i < need; ++i) {
                out.evict_gids.push_back(other_cands[i].gid);
            }
        }
    }
    return true;
}

uint32_t CompactRamArena::relocate_slot_within_class(uint32_t old_handle, uint32_t exclude_chunk) noexcept {
    if (old_handle == kInvalidSlot) return kInvalidSlot;
    const uint32_t cls = handle_class(old_handle);
    const uint32_t src_ci = handle_chunk(old_handle);
    const uint32_t src_slot = handle_slot(old_handle);
    if (cls >= kNumClasses || src_ci >= classes_[cls].chunks.size()) return kInvalidSlot;
    auto& chunks = classes_[cls].chunks;
    Chunk& src_ch = chunks[src_ci];
    if (!src_ch.base || src_slot >= src_ch.slots || src_ch.owners[src_slot] == kInvalidSlot) {
        return kInvalidSlot;
    }

    uint32_t dst_ci = kMaxChunksPerClass;
    for (uint32_t ci = 0u; ci < static_cast<uint32_t>(chunks.size()); ++ci) {
        if (ci == exclude_chunk || ci == src_ci) continue;
        if (chunks[ci].base != nullptr && !chunks[ci].free_slots.empty()) {
            dst_ci = ci;
            break;
        }
    }
    if (dst_ci == kMaxChunksPerClass) return kInvalidSlot;

    Chunk& dst_ch = chunks[dst_ci];
    const uint32_t dst_slot = dst_ch.free_slots.back();
    dst_ch.free_slots.pop_back();

    const uint32_t owner = src_ch.owners[src_slot];
    const uint32_t payload = src_ch.payload_bytes[src_slot];
    const size_t stride = class_bytes_[cls];
    std::memcpy(dst_ch.base + static_cast<size_t>(dst_slot) * stride,
                src_ch.base + static_cast<size_t>(src_slot) * stride,
                payload);
    dst_ch.owners[dst_slot] = owner;
    dst_ch.payload_bytes[dst_slot] = payload;
    ++dst_ch.live_slots;

    src_ch.owners[src_slot] = kInvalidSlot;
    src_ch.payload_bytes[src_slot] = 0u;
    src_ch.free_slots.push_back(src_slot);
    --src_ch.live_slots;
    return pack_handle(cls, dst_ci, dst_slot);
}

bool CompactRamArena::pick_drain_chunk(uint32_t max_cls_exclusive,
                                       std::vector<uint32_t>& out_resident_gids,
                                       std::span<const uint32_t> gid_last_hit_round,
                                       uint32_t current_round,
                                       uint32_t lock_rounds,
                                       std::span<const uint32_t> protected_gids,
                                       bool only_cold_chunks) const {
    out_resident_gids.clear();
    const uint32_t limit = std::min(max_cls_exclusive, kNumClasses);
    uint32_t best_cls = kNumClasses;
    size_t best_chunk = 0u;
    uint32_t best_cur_round = UINT32_MAX;
    uint32_t best_locked = UINT32_MAX;
    uint32_t best_warm = UINT32_MAX;
    uint32_t best_live = UINT32_MAX;

    auto is_protected = [&](uint32_t g) -> bool {
        for (uint32_t pg : protected_gids) {
            if (pg == g) return true;
        }
        return false;
    };

    // Never drain a chunk containing an active-batch protected expert; among remaining chunks,
    // prefer fewest current-round residents, then fewest victim-locked residents, then fewest
    // warm (ever-hit) residents, then fewest live slots. When `only_cold_chunks` is true, accept
    // ONLY 100%-cold never-hit chunks so hot active-prompt experts are never displaced unnecessarily.
    for (uint32_t c = 0u; c < limit; ++c) {
        const auto& chunks = classes_[c].chunks;
        for (size_t ci = 0u; ci < chunks.size(); ++ci) {
            const Chunk& ch = chunks[ci];
            if (ch.base == nullptr || ch.live_slots == 0u) continue;
            bool has_protected = false;
            uint32_t cur_round_cnt = 0u;
            uint32_t locked = 0u;
            uint32_t warm_cnt = 0u;
            for (uint32_t owner : ch.owners) {
                if (owner == kInvalidSlot) continue;
                if (!protected_gids.empty() && is_protected(owner)) {
                    has_protected = true;
                    break;
                }
                if (!gid_last_hit_round.empty() && owner < gid_last_hit_round.size()) {
                    const uint32_t last_r = gid_last_hit_round[owner];
                    if (last_r > 0u) ++warm_cnt;
                    if (current_round > 0u && last_r == current_round) ++cur_round_cnt;
                    if (is_slot_victim_locked(last_r, current_round, lock_rounds)) ++locked;
                }
            }
            if (has_protected) continue;
            if (only_cold_chunks && (cur_round_cnt > 0u || locked > 0u || warm_cnt > 0u)) continue;
            const bool better =
                (cur_round_cnt < best_cur_round) ||
                (cur_round_cnt == best_cur_round && locked < best_locked) ||
                (cur_round_cnt == best_cur_round && locked == best_locked && warm_cnt < best_warm) ||
                (cur_round_cnt == best_cur_round && locked == best_locked && warm_cnt == best_warm &&
                 ch.live_slots < best_live);
            if (better) {
                best_cur_round = cur_round_cnt;
                best_locked = locked;
                best_warm = warm_cnt;
                best_live = ch.live_slots;
                best_cls = c;
                best_chunk = ci;
            }
        }
    }
    if (best_cls >= limit) return false;

    const Chunk& ch = classes_[best_cls].chunks[best_chunk];
    out_resident_gids.reserve(ch.live_slots);
    for (uint32_t owner : ch.owners) {
        if (owner != kInvalidSlot) out_resident_gids.push_back(owner);
    }
    return !out_resident_gids.empty();
}

bool CompactRamArena::grow_class(uint32_t cls) {
    if (cls >= kNumClasses) return false;
    const size_t stride = class_bytes_[cls];
    const size_t min_bytes = min_chunk_bytes_for_class(cls);
    if (stride == 0u || min_bytes == 0u) return false;

    // Reclaim any empty chunks from other classes before declaring budget full!
    if (allocated_bytes_ + min_bytes > budget_bytes_) {
        const uint64_t deficit = (allocated_bytes_ + min_bytes) - budget_bytes_;
        reclaim_empty_chunks(deficit);
    }
    if (allocated_bytes_ + min_bytes > budget_bytes_) return false;

    const uint64_t rem = budget_bytes_ - allocated_bytes_;
    const uint64_t want_bytes = std::min<uint64_t>(rem, std::max<uint64_t>(chunk_bytes_, min_bytes));
    uint32_t n_slots = static_cast<uint32_t>(std::min<uint64_t>(want_bytes / stride, kMaxSlotsPerChunk));
    if (n_slots == 0u) return false;

    size_t alloc_bytes = align_up_sz(static_cast<size_t>(n_slots) * stride, 4096u);
    if (allocated_bytes_ + alloc_bytes > budget_bytes_) {
        const uint64_t rem_4k = rem & ~4095ull;
        n_slots = static_cast<uint32_t>(std::min<uint64_t>(rem_4k / stride, kMaxSlotsPerChunk));
        if (n_slots == 0u) return false;
        alloc_bytes = align_up_sz(static_cast<size_t>(n_slots) * stride, 4096u);
        if (allocated_bytes_ + alloc_bytes > budget_bytes_) return false;
    }

    SizeClass& sc = classes_[cls];
    uint32_t reuse_idx = kMaxChunksPerClass;
    for (uint32_t ci = 0u; ci < static_cast<uint32_t>(sc.chunks.size()); ++ci) {
        if (sc.chunks[ci].base == nullptr) {
            reuse_idx = ci;
            break;
        }
    }
    if (reuse_idx == kMaxChunksPerClass && sc.chunks.size() >= kMaxChunksPerClass) {
        return false;
    }

    void* mem = extensa::compat::aligned_alloc_bytes(4096u, alloc_bytes);
    if (!mem) return false;
    extensa::compat::advise_hugepage(mem, alloc_bytes);

    Chunk ch{};
    ch.base = static_cast<uint8_t*>(mem);
    ch.bytes = alloc_bytes;
    ch.slots = n_slots;
    ch.live_slots = 0u;
    ch.owners.assign(n_slots, kInvalidSlot);
    ch.payload_bytes.assign(n_slots, 0u);
    ch.free_slots.reserve(n_slots);
    for (uint32_t i = n_slots; i > 0u; --i) {
        ch.free_slots.push_back(i - 1u);
    }

    if (reuse_idx < sc.chunks.size()) {
        sc.chunks[reuse_idx] = std::move(ch);
    } else {
        sc.chunks.push_back(std::move(ch));
    }
    allocated_bytes_ += alloc_bytes;
    return true;
}

uint32_t CompactRamArena::allocate_slot_uninitialized(size_t record_bytes,
                                                      uint32_t owner_gid,
                                                      uint8_t** out_dst,
                                                      bool allow_larger_class_borrow) {
    if (out_dst) *out_dst = nullptr;
    if (record_bytes == 0u) return kInvalidSlot;
    const uint32_t base_cls = choose_class(record_bytes);
    if (base_cls >= kNumClasses) return kInvalidSlot;

    auto find_free_chunk = [&](uint32_t cls) -> uint32_t {
        const auto& chunks = classes_[cls].chunks;
        for (uint32_t ci = 0u; ci < static_cast<uint32_t>(chunks.size()); ++ci) {
            if (chunks[ci].base != nullptr && !chunks[ci].free_slots.empty()) return ci;
        }
        return kMaxChunksPerClass;
    };

    // 1. Prefer an existing free slot in `base_cls`.
    uint32_t chosen_cls = base_cls;
    uint32_t chosen_chunk = find_free_chunk(chosen_cls);
    if (chosen_chunk == kMaxChunksPerClass) {
        // 2. Try growing `base_cls` (reclaiming empty chunks from other classes automatically if needed).
        if (grow_class(chosen_cls)) {
            chosen_chunk = find_free_chunk(chosen_cls);
        }
    }
    if (chosen_chunk == kMaxChunksPerClass && allow_larger_class_borrow) {
        // 3. Fallback: borrow a free slot from the next larger class that already has space.
        for (uint32_t c = base_cls + 1u; c < kNumClasses; ++c) {
            const uint32_t ci = find_free_chunk(c);
            if (ci != kMaxChunksPerClass) {
                chosen_cls = c;
                chosen_chunk = ci;
                break;
            }
        }
    }
    if (chosen_chunk == kMaxChunksPerClass) return kInvalidSlot;

    Chunk& ch = classes_[chosen_cls].chunks[chosen_chunk];
    const uint32_t slot = ch.free_slots.back();
    ch.free_slots.pop_back();
    ch.owners[slot] = owner_gid;
    ch.payload_bytes[slot] = static_cast<uint32_t>(record_bytes);
    ++ch.live_slots;

    EXTENSA_ASSERT(chosen_cls < kNumClasses && chosen_chunk < kMaxChunksPerClass && slot < kMaxSlotsPerChunk);
    EXTENSA_ASSERT(record_bytes <= class_bytes_[chosen_cls]);
    if (out_dst) *out_dst = ch.base + static_cast<size_t>(slot) * class_bytes_[chosen_cls];
    live_payload_bytes_ += record_bytes;
    ++live_count_;
    const uint32_t handle = pack_handle(chosen_cls, chosen_chunk, slot);
    EXTENSA_ASSERT(handle != kInvalidSlot);
    return handle;
}

uint32_t CompactRamArena::allocate_and_copy(const uint8_t* src_compact,
                                            size_t record_bytes,
                                            uint32_t owner_gid,
                                            bool allow_larger_class_borrow) {
    if (!src_compact || record_bytes == 0u) return kInvalidSlot;
    uint8_t* dst = nullptr;
    const uint32_t handle = allocate_slot_uninitialized(record_bytes, owner_gid, &dst, allow_larger_class_borrow);
    if (handle == kInvalidSlot) return kInvalidSlot;
    std::memcpy(dst, src_compact, record_bytes);
    return handle;
}

void CompactRamArena::free_slot(uint32_t handle) noexcept {
    if (handle == kInvalidSlot) return;
    const uint32_t cls = handle_class(handle);
    const uint32_t ci = handle_chunk(handle);
    const uint32_t slot = handle_slot(handle);
    if (cls >= kNumClasses || ci >= classes_[cls].chunks.size()) return;
    Chunk& ch = classes_[cls].chunks[ci];
    if (!ch.base || slot >= ch.slots || ch.owners[slot] == kInvalidSlot) return;

    EXTENSA_ASSERT(ch.live_slots > 0u && live_count_ > 0u && ch.free_slots.size() < ch.slots);
    live_payload_bytes_ -= ch.payload_bytes[slot];
    ch.owners[slot] = kInvalidSlot;
    ch.payload_bytes[slot] = 0u;
    ch.free_slots.push_back(slot);
    --ch.live_slots;
    --live_count_;
}

const uint8_t* CompactRamArena::record_ptr(uint32_t handle) const noexcept {
    if (handle == kInvalidSlot) return nullptr;
    const uint32_t cls = handle_class(handle);
    const uint32_t ci = handle_chunk(handle);
    const uint32_t slot = handle_slot(handle);
    if (cls >= kNumClasses || ci >= classes_[cls].chunks.size()) return nullptr;
    const Chunk& ch = classes_[cls].chunks[ci];
    if (!ch.base || slot >= ch.slots) return nullptr;
    return ch.base + static_cast<size_t>(slot) * class_bytes_[cls];
}

uint8_t* CompactRamArena::record_ptr_mut(uint32_t handle) noexcept {
    return const_cast<uint8_t*>(record_ptr(handle));
}

uint32_t CompactRamArena::record_owner(uint32_t handle) const noexcept {
    if (handle == kInvalidSlot) return kInvalidSlot;
    const uint32_t cls = handle_class(handle);
    const uint32_t ci = handle_chunk(handle);
    const uint32_t slot = handle_slot(handle);
    if (cls >= kNumClasses || ci >= classes_[cls].chunks.size()) return kInvalidSlot;
    const Chunk& ch = classes_[cls].chunks[ci];
    if (!ch.base || slot >= ch.slots) return kInvalidSlot;
    return ch.owners[slot];
}

size_t CompactRamArena::record_payload_bytes(uint32_t handle) const noexcept {
    if (handle == kInvalidSlot) return 0u;
    const uint32_t cls = handle_class(handle);
    const uint32_t ci = handle_chunk(handle);
    const uint32_t slot = handle_slot(handle);
    if (cls >= kNumClasses || ci >= classes_[cls].chunks.size()) return 0u;
    const Chunk& ch = classes_[cls].chunks[ci];
    if (!ch.base || slot >= ch.slots || ch.owners[slot] == kInvalidSlot) return 0u;
    return ch.payload_bytes[slot];
}

size_t CompactRamArena::slot_capacity_bytes(uint32_t handle) const noexcept {
    if (handle == kInvalidSlot) return 0u;
    const uint32_t cls = handle_class(handle);
    return (cls < kNumClasses) ? class_bytes_[cls] : 0u;
}

bool CompactRamArena::expand_to_canonical(uint32_t handle, uint8_t* dst_canonical, size_t dst_capacity) const {
    const uint8_t* rec = record_ptr(handle);
    const size_t cap = slot_capacity_bytes(handle);
    if (!rec || cap < sizeof(extensa::ops::CompactMxfp4Header)) return false;
    extensa::ops::CompactMxfp4Header hdr{};
    std::memcpy(&hdr, rec, sizeof(hdr));
    if (hdr.total_bytes > cap) return false;
    return extensa::ops::compact_mxfp4_decode_canonical(rec, dst_canonical, dst_capacity);
}

uint32_t CompactRamArena::estimate_slot_capacity(uint32_t latent_dim, uint32_t inter_dim,
                                                 uint64_t budget_bytes) noexcept {
    if (latent_dim == 0u || inter_dim == 0u || (latent_dim % 32u) != 0u || (inter_dim % 64u) != 0u) return 0u;
    // Empirical Mistral 5 Nano average compact size: ~87.0% of canonical raw slot (~2.77 MiB vs 3.1875 MiB,
    // calibrated from real Nano experts averaging 2.764 MiB + ~1% size-class padding).
    const uint64_t raw = static_cast<uint64_t>(inter_dim) * (latent_dim / 2u)
                       + static_cast<uint64_t>(inter_dim) * (latent_dim / 32u)
                       + static_cast<uint64_t>(latent_dim) * (inter_dim / 2u)
                       + static_cast<uint64_t>(latent_dim) * (inter_dim / 32u);
    const uint64_t avg_compact = std::max<uint64_t>(1024ull, (raw * 870ull) / 1000ull);
    return static_cast<uint32_t>(budget_bytes / avg_compact);
}

// ============================================================================
// 2. SafetensorsColdReader (4-SQE io_uring O_DIRECT / Win32 IOCP + CodecPool)
// ============================================================================

struct SafetensorsColdReader::CodecPool {
    using Fn = void (*)(uint32_t, void*);

    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    Fn fn{nullptr};
    void* ctx{nullptr};
    uint32_t total{0u};
    uint32_t pending_workers{0u};
    uint64_t epoch{0ull};
    bool stop{false};
    bool async_running{false};
    std::atomic<uint32_t> next_idx{0u};

    explicit CodecPool(uint32_t num_workers) {
        workers.reserve(num_workers);
        try {
            for (uint32_t i = 0u; i < num_workers; ++i) {
                workers.emplace_back([this]() { worker_loop(); });
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~CodecPool() {
        shutdown();
    }

    void shutdown() noexcept {
        wait_async();
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            ++epoch;
        }
        cv_work.notify_all();
        for (auto& t : workers) {
            if (t.joinable()) t.join();
        }
        workers.clear();
    }

    void worker_loop() {
        uint64_t seen = 0ull;
        while (true) {
            Fn cur_fn = nullptr;
            void* cur_ctx = nullptr;
            uint32_t cur_total = 0u;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&]() { return stop || epoch != seen; });
                if (stop) return;
                seen = epoch;
                cur_fn = fn;
                cur_ctx = ctx;
                cur_total = total;
            }
            while (true) {
                const uint32_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= cur_total) break;
                cur_fn(idx, cur_ctx);
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                if (pending_workers > 0u) --pending_workers;
                if (pending_workers == 0u) cv_done.notify_one();
            }
        }
    }

    void run_sync(uint32_t count, Fn work_fn, void* work_ctx) {
        if (async_running) wait_async();
        if (count == 0u) return;
        if (count == 1u || workers.empty()) {
            for (uint32_t i = 0u; i < count; ++i) work_fn(i, work_ctx);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            fn = work_fn;
            ctx = work_ctx;
            total = count;
            next_idx.store(0u, std::memory_order_relaxed);
            pending_workers = static_cast<uint32_t>(workers.size());
            ++epoch;
        }
        cv_work.notify_all();
        while (true) {
            const uint32_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= count) break;
            work_fn(idx, work_ctx);
        }
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return pending_workers == 0u; });
    }

    void start_async(uint32_t count, Fn work_fn, void* work_ctx) {
        if (async_running) wait_async();
        if (count == 0u) return;
        if (workers.empty()) {
            for (uint32_t i = 0u; i < count; ++i) work_fn(i, work_ctx);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            fn = work_fn;
            ctx = work_ctx;
            total = count;
            next_idx.store(0u, std::memory_order_relaxed);
            pending_workers = static_cast<uint32_t>(workers.size());
            async_running = true;
            ++epoch;
        }
        cv_work.notify_all();
    }

    void wait_async() {
        if (!async_running) return;
        Fn cur_fn = nullptr;
        void* cur_ctx = nullptr;
        uint32_t cur_total = 0u;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (!async_running) return;
            cur_fn = fn;
            cur_ctx = ctx;
            cur_total = total;
        }
        while (true) {
            const uint32_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= cur_total) break;
            cur_fn(idx, cur_ctx);
        }
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return pending_workers == 0u; });
        async_running = false;
    }
};

struct SafetensorsColdReader::ParallelIoPool {
    static constexpr size_t kChunkBytes = 4ull << 20;  // 4 MiB per O_DIRECT pread
    using WorkerFn = void (*)(uint32_t worker_id, uint8_t* bounce_buf, void* ctx);

    std::vector<std::thread> workers;
    std::vector<uint8_t*> bounce_bufs;  // [num_workers + 1], worker 0 = caller thread
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    WorkerFn fn{nullptr};
    void* ctx{nullptr};
    uint32_t active_workers{0u};
    uint32_t pending_workers{0u};
    uint64_t epoch{0ull};
    bool stop{false};

    explicit ParallelIoPool(uint32_t total_threads) {
        const uint32_t nt = std::clamp<uint32_t>(total_threads, 1u, 6u);
#ifndef _WIN32
        bounce_bufs.resize(nt, nullptr);
        for (uint32_t i = 0u; i < nt; ++i) {
            bounce_bufs[i] = static_cast<uint8_t*>(extensa::compat::aligned_alloc_bytes(kAlign, kChunkBytes));
        }
#else
        bounce_bufs.assign(nt, nullptr);
#endif
        const uint32_t bg = (nt > 1u) ? (nt - 1u) : 0u;
        workers.reserve(bg);
        for (uint32_t w = 0u; w < bg; ++w) {
            const uint32_t wid = w + 1u;
            workers.emplace_back([this, wid]() {
                uint64_t my_epoch = 0ull;
                for (;;) {
                    WorkerFn local_fn = nullptr;
                    void* local_ctx = nullptr;
                    bool should_run = false;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&]() { return stop || epoch != my_epoch; });
                        if (stop) return;
                        my_epoch = epoch;
                        should_run = (wid < active_workers);
                        local_fn = fn;
                        local_ctx = ctx;
                    }
                    if (should_run && local_fn) {
                        local_fn(wid, bounce_bufs[wid], local_ctx);
                    }
                    std::lock_guard<std::mutex> lk(mu);
                    if (pending_workers > 0u && --pending_workers == 0u) {
                        cv_done.notify_one();
                    }
                }
            });
        }
    }

    ~ParallelIoPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (auto& t : workers) {
            if (t.joinable()) t.join();
        }
        for (uint8_t* p : bounce_bufs) {
            extensa::compat::aligned_free_bytes(p);
        }
    }

    uint32_t max_threads() const noexcept { return static_cast<uint32_t>(bounce_bufs.size()); }

    bool buffers_ok() const noexcept {
#ifdef _WIN32
        return true;
#else
        for (uint8_t* p : bounce_bufs) {
            if (!p) return false;
        }
        return !bounce_bufs.empty();
#endif
    }

    void run(uint32_t want_threads, WorkerFn work_fn, void* work_ctx) {
        const uint32_t nt = std::clamp<uint32_t>(want_threads, 1u, max_threads());
        if (nt <= 1u || workers.empty()) {
            work_fn(0u, bounce_bufs[0], work_ctx);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            fn = work_fn;
            ctx = work_ctx;
            active_workers = nt;
            pending_workers = static_cast<uint32_t>(workers.size());
            ++epoch;
        }
        cv_work.notify_all();
        work_fn(0u, bounce_bufs[0], work_ctx);
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return pending_workers == 0u; });
    }
};

SafetensorsColdReader::SafetensorsColdReader() = default;

SafetensorsColdReader::~SafetensorsColdReader() {
    close();
}

bool SafetensorsColdReader::init(const std::vector<std::string>& shard_paths,
                                 uint32_t total_experts,
                                 uint32_t latent_dim,
                                 uint32_t inter_dim,
                                 uint32_t max_batch_experts,
                                 bool use_direct_io,
                                 std::string& err,
                                 uint32_t codec_threads) {
    close();
    if (shard_paths.empty() || total_experts == 0u || max_batch_experts == 0u) {
        err = "SafetensorsColdReader::init: invalid arguments";
        return false;
    }
    const size_t w1_bytes = static_cast<size_t>(inter_dim) * (latent_dim / 2u);
    const size_t w1_sc_bytes = static_cast<size_t>(inter_dim) * (latent_dim / 32u);
    const size_t w2_bytes = static_cast<size_t>(latent_dim) * (inter_dim / 2u);
    const size_t w2_sc_bytes = static_cast<size_t>(latent_dim) * (inter_dim / 32u);

    part_expected_bytes_[0] = w1_bytes;
    part_expected_bytes_[1] = w1_sc_bytes;
    part_expected_bytes_[2] = w2_bytes;
    part_expected_bytes_[3] = w2_sc_bytes;

    // Every part buffer reserves +8192 B (head alignment <= 4095 B + tail rounding <= 4095 B)
    // so arbitrary unaligned safetensors offsets always issue 4 KiB-aligned O_DIRECT DMA!
    part_stride_[0] = align_up_sz(w1_bytes + 2u * kAlign, kAlign);
    part_stride_[1] = align_up_sz(w1_sc_bytes + 2u * kAlign, kAlign);
    part_stride_[2] = align_up_sz(w2_bytes + 2u * kAlign, kAlign);
    part_stride_[3] = align_up_sz(w2_sc_bytes + 2u * kAlign, kAlign);
    scratch_per_expert_ = part_stride_[0] + part_stride_[1] + part_stride_[2] + part_stride_[3];

    // Cap per-call batch at 31 experts (qdepth <= 124 < 128) to stay on IoUringStore's
    // COOP_TASKRUN ring and avoid triggering MtPool's DEFER_TASKRUN (DEAD_ENDS #34).
    const uint32_t eff_batch = std::min<uint32_t>(max_batch_experts, 31u);
    const uint32_t qdepth = std::clamp<uint32_t>(eff_batch * 4u, 32u, 124u);
    if (!store_.init(shard_paths, qdepth, use_direct_io, err)) {
        if (use_direct_io) {
            // Filesystem (e.g., tmpfs in unit tests) may reject O_DIRECT; retry buffered transparently.
            err.clear();
            if (!store_.init(shard_paths, qdepth, false, err)) return false;
        } else {
            return false;
        }
    }

    const size_t total_scratch = scratch_per_expert_ * eff_batch;
    aligned_scratch_ = static_cast<uint8_t*>(extensa::compat::aligned_alloc_bytes(kAlign, total_scratch));
    if (!aligned_scratch_) {
        store_.close();
        err = "SafetensorsColdReader::init: failed to allocate aligned I/O scratch";
        return false;
    }

    // Open buffered file descriptors/handles & stat exact byte sizes so tensors ending near an
    // unpadded non-4K-multiple `.safetensors` EOF never trigger O_DIRECT short reads.
    shard_sizes_.assign(shard_paths.size(), 0ull);
#ifdef _WIN32
    buffered_handles_.assign(shard_paths.size(), nullptr);
    for (size_t s = 0u; s < shard_paths.size(); ++s) {
        HANDLE h = ::CreateFileA(shard_paths[s].c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            err = "SafetensorsColdReader: failed to open buffered handle for " + shard_paths[s];
            close();
            return false;
        }
        LARGE_INTEGER fsz{};
        if (!::GetFileSizeEx(h, &fsz) || fsz.QuadPart < 0) {
            ::CloseHandle(h);
            err = "SafetensorsColdReader: GetFileSizeEx failed for " + shard_paths[s];
            close();
            return false;
        }
        buffered_handles_[s] = h;
        shard_sizes_[s] = static_cast<uint64_t>(fsz.QuadPart);
    }
#else
    buffered_fds_.assign(shard_paths.size(), -1);
    direct_fds_.assign(shard_paths.size(), -1);
    for (size_t s = 0u; s < shard_paths.size(); ++s) {
        const int fd = ::open(shard_paths[s].c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            err = "SafetensorsColdReader: failed to open buffered fd for " + shard_paths[s] +
                  ": " + std::strerror(errno);
            close();
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 0) {
            ::close(fd);
            err = "SafetensorsColdReader: fstat failed for " + shard_paths[s];
            close();
            return false;
        }
        buffered_fds_[s] = fd;
        shard_sizes_[s] = static_cast<uint64_t>(st.st_size);
        if (store_.direct_io()) {
            const int dfd = ::open(shard_paths[s].c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
            if (dfd >= 0) direct_fds_[s] = dfd;
        }
    }
#endif

    shard_paths_ = shard_paths;
    locs_.assign(total_experts, ExpertShardLoc{});
    io_reqs_.reserve(static_cast<size_t>(eff_batch) * 4u);
    eof_reqs_.reserve(static_cast<size_t>(eff_batch) * 4u);
    aligned_spans_.reserve(static_cast<size_t>(eff_batch) * 4u);
    part_ptrs_.reserve(static_cast<size_t>(eff_batch) * 4u);
    raw_dst_ptrs_scratch_.reserve(eff_batch);
    const uint32_t hw = std::thread::hardware_concurrency();
    const uint32_t auto_threads = std::clamp<uint32_t>(hw > 2u ? (hw - 2u) : hw, 1u, 12u);
    const uint32_t total_threads = (codec_threads > 0u) ? std::min<uint32_t>(codec_threads, 16u) : auto_threads;
    const uint32_t n_workers = (total_threads > 1u && eff_batch > 1u) ? (total_threads - 1u) : 0u;
    pool_ = std::make_unique<CodecPool>(n_workers);
    latent_dim_ = latent_dim;
    inter_dim_ = inter_dim;
    max_batch_ = eff_batch;
    bytes_read_ = 0ull;
    experts_read_ = 0ull;
    parallel_bytes_read_.store(0ull, std::memory_order_relaxed);
    parallel_experts_read_.store(0ull, std::memory_order_relaxed);
    coalesced_io_reqs_ = 0ull;
    uncoalesced_io_spans_ = 0ull;
    open_ = true;
    return true;
}

void SafetensorsColdReader::close() {
    {
        std::lock_guard<std::mutex> lk(par_io_mu_);
        par_io_pool_.reset();
    }
    pool_.reset();
    store_.close();
#ifdef _WIN32
    for (void* h : buffered_handles_) {
        if (h != nullptr) ::CloseHandle(static_cast<HANDLE>(h));
    }
    buffered_handles_.clear();
#else
    for (int fd : direct_fds_) {
        if (fd >= 0) ::close(fd);
    }
    direct_fds_.clear();
    for (int fd : buffered_fds_) {
        if (fd >= 0) ::close(fd);
    }
    buffered_fds_.clear();
#endif
    shard_paths_.clear();
    shard_sizes_.clear();
    extensa::compat::aligned_free_bytes(aligned_scratch_);
    aligned_scratch_ = nullptr;
    locs_.clear();
    io_reqs_.clear();
    eof_reqs_.clear();
    aligned_spans_.clear();
    part_ptrs_.clear();
    raw_dst_ptrs_scratch_.clear();
    open_ = false;
}

void SafetensorsColdReader::run_parallel(uint32_t count, void (*fn)(uint32_t, void*), void* ctx) {
    if (count == 0u || !fn) return;
    if (pool_) {
        pool_->run_sync(count, fn, ctx);
    } else {
        for (uint32_t i = 0u; i < count; ++i) fn(i, ctx);
    }
}

void SafetensorsColdReader::start_parallel_async(uint32_t count, void (*fn)(uint32_t, void*), void* ctx) {
    if (count == 0u || !fn) return;
    if (pool_) {
        pool_->start_async(count, fn, ctx);
    } else {
        for (uint32_t i = 0u; i < count; ++i) fn(i, ctx);
    }
}

void SafetensorsColdReader::wait_parallel_async() {
    if (pool_) pool_->wait_async();
}

bool SafetensorsColdReader::read_eof_span_buffered(uint32_t shard_idx, uint64_t offset, uint32_t nbytes,
                                                   uint8_t* dst, std::string& err) {
#ifdef _WIN32
    if (shard_idx >= buffered_handles_.size() || buffered_handles_[shard_idx] == nullptr) {
        err = "SafetensorsColdReader: invalid buffered shard handle";
        return false;
    }
    HANDLE h = static_cast<HANDLE>(buffered_handles_[shard_idx]);
    size_t done = 0u;
    while (done < nbytes) {
        const uint64_t cur_off = offset + done;
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
        DWORD got = 0;
        if (!::ReadFile(h, dst + done, static_cast<DWORD>(nbytes - done), &got, &ov) || got == 0) {
            err = "SafetensorsColdReader: buffered EOF ReadFile failed";
            return false;
        }
        done += got;
    }
    return true;
#else
    if (shard_idx >= buffered_fds_.size() || buffered_fds_[shard_idx] < 0) {
        err = "SafetensorsColdReader: invalid buffered shard fd";
        return false;
    }
    const int fd = buffered_fds_[shard_idx];
    size_t done = 0u;
    while (done < nbytes) {
        const ssize_t r = ::pread(fd, dst + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            err = std::string("SafetensorsColdReader: buffered EOF pread failed: ") + std::strerror(errno);
            return false;
        }
        if (r == 0) {
            err = "SafetensorsColdReader: unexpected EOF on buffered read";
            return false;
        }
        done += static_cast<size_t>(r);
    }
#if defined(POSIX_FADV_DONTNEED)
    (void) ::posix_fadvise(fd, static_cast<off_t>(align_down_u64(offset, kAlign)),
                           static_cast<off_t>(align_up_u64(nbytes + (offset & (kAlign - 1ull)), kAlign)),
                           POSIX_FADV_DONTNEED);
#endif
    return true;
#endif
}

void SafetensorsColdReader::register_expert(uint32_t gid, const ExpertShardLoc& loc) {
    if (gid < locs_.size()) locs_[gid] = loc;
}

uint32_t SafetensorsColdReader::index_mistral5_archive(const SafeTensorsArchive& archive,
                                                       uint32_t num_moe_layers,
                                                       uint32_t experts_per_layer,
                                                       const std::vector<uint32_t>& moe_layer_indices,
                                                       bool include_mtp,
                                                       std::string& err) {
    auto find_span = [&](const std::string& name, TensorSpan& out) -> bool {
        const TensorInfo* ti = archive.find(name);
        if (!ti) return false;
        out.shard_index = ti->shard_index;
        out.file_offset = ti->file_offset;
        out.nbytes = static_cast<uint32_t>(ti->nbytes);
        return true;
    };

    if (moe_layer_indices.size() < num_moe_layers) {
        err = "SafetensorsColdReader::index_mistral5_archive: moe_layer_indices shorter than num_moe_layers";
        return 0u;
    }
    uint32_t indexed = 0u;
    const uint32_t total_layers = num_moe_layers + (include_mtp ? 1u : 0u);
    for (uint32_t ord = 0u; ord < total_layers; ++ord) {
        const bool is_mtp = (ord >= num_moe_layers);
        const std::string layer_prefix =
            is_mtp ? "mtp_layers.0.experts."
                   : ("layers." + std::to_string(moe_layer_indices[ord]) + ".experts.");
        for (uint32_t e = 0u; e < experts_per_layer; ++e) {
            const uint32_t gid = ord * experts_per_layer + e;
            if (gid >= locs_.size()) continue;
            const std::string ep = layer_prefix + std::to_string(e) + ".";
            ExpertShardLoc loc{};
            if (!find_span(ep + "w1.weight", loc.w1_nib) ||
                !find_span(ep + "w1.weight_scale", loc.w1_scale) ||
                !find_span(ep + "w2.weight", loc.w2_nib) ||
                !find_span(ep + "w2.weight_scale", loc.w2_scale)) {
                err = "SafetensorsColdReader: missing tensor for expert " + ep;
                return indexed;
            }
            locs_[gid] = loc;
            ++indexed;
        }
    }
    return indexed;
}

bool SafetensorsColdReader::read_raw_chunk_into_bank(const uint32_t* gids,
                                                     uint32_t chunk,
                                                     uint8_t* bank_base,
                                                     size_t bank_bytes,
                                                     std::vector<const uint8_t*>& out_part_ptrs,
                                                     std::string& err) {
    if (!open_) {
        err = "SafetensorsColdReader not initialized";
        return false;
    }
    if (chunk == 0u) {
        out_part_ptrs.clear();
        return true;
    }
    if (!gids || !bank_base || (reinterpret_cast<uintptr_t>(bank_base) & (kAlign - 1u)) != 0u) {
        err = "SafetensorsColdReader::read_raw_chunk_into_bank: invalid or unaligned bank buffer";
        return false;
    }
    if (chunk > max_batch_ || bank_bytes < static_cast<size_t>(chunk) * scratch_per_expert_) {
        err = "SafetensorsColdReader::read_raw_chunk_into_bank: chunk exceeds bank capacity";
        return false;
    }

    io_reqs_.clear();
    eof_reqs_.clear();
    aligned_spans_.clear();
    out_part_ptrs.assign(static_cast<size_t>(chunk) * 4u, nullptr);

    size_t cursor = 0u;
    uint64_t remaining_unmerged_bytes = 0ull;

    for (uint32_t i = 0u; i < chunk; ++i) {
        const uint32_t gid = gids[i];
        if (gid >= locs_.size() || !locs_[gid].valid()) {
            err = "SafetensorsColdReader: unregistered expert gid " + std::to_string(gid);
            return false;
        }
        const ExpertShardLoc& loc = locs_[gid];
        const TensorSpan spans[4] = {loc.w1_nib, loc.w1_scale, loc.w2_nib, loc.w2_scale};
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t shard_idx = spans[p].shard_index;
            const uint64_t raw_off = spans[p].file_offset;
            const uint32_t nbytes = spans[p].nbytes;
            if (nbytes != part_expected_bytes_[p]) {
                err = "SafetensorsColdReader: unexpected tensor span byte size for gid " + std::to_string(gid);
                return false;
            }
            if (shard_idx >= shard_sizes_.size() || nbytes > shard_sizes_[shard_idx] ||
                raw_off > shard_sizes_[shard_idx] - nbytes) {
                err = "SafetensorsColdReader: tensor span exceeds shard EOF for gid " + std::to_string(gid);
                return false;
            }
            const uint64_t aligned_off = align_down_u64(raw_off, kAlign);
            const uint64_t aligned_end = align_up_u64(raw_off + nbytes, kAlign);

            if (aligned_end <= shard_sizes_[shard_idx]) {
                const uint64_t aligned_len = aligned_end - aligned_off;
                EXTENSA_ASSERT(aligned_len <= part_stride_[p]);
                aligned_spans_.push_back(AlignedSpan{i, p, shard_idx, raw_off, aligned_off, aligned_end, nbytes});
                remaining_unmerged_bytes += aligned_len;
            } else {
                // Span lies within final unpadded <4 KiB tail of shard: use buffered pread/ReadFile
                // instead of O_DIRECT past EOF (avoids short io_uring read on real HF safetensors!).
                const size_t eof_stride = align_up_sz(nbytes, kAlign);
                EXTENSA_ASSERT(cursor + eof_stride <= bank_bytes);
                uint8_t* dst = bank_base + cursor;
                cursor += eof_stride;
                eof_reqs_.push_back(EofReadReq{shard_idx, raw_off, nbytes, dst});
                out_part_ptrs[static_cast<size_t>(i) * 4u + p] = dst;
                bytes_read_ += nbytes;
            }
        }
    }

    // Sort 4 KiB-aligned spans by (shard, offset) and coalesce adjacent/overlapping spans into large
    // sequential O_DIRECT reads (reducing 4-SQE/expert overhead while keeping strict bank_bytes bounds).
    if (!aligned_spans_.empty()) {
        std::sort(aligned_spans_.begin(), aligned_spans_.end(), [](const AlignedSpan& a, const AlignedSpan& b) {
            if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
            if (a.aligned_off != b.aligned_off) return a.aligned_off < b.aligned_off;
            return a.aligned_end < b.aligned_end;
        });

        size_t s_idx = 0u;
        const size_t n_spans = aligned_spans_.size();
        while (s_idx < n_spans) {
            const AlignedSpan& first = aligned_spans_[s_idx];
            const uint32_t run_shard = first.shard_idx;
            const uint64_t run_off = first.aligned_off;
            uint64_t run_end = first.aligned_end;
            const uint64_t first_len = first.aligned_end - first.aligned_off;
            remaining_unmerged_bytes -= first_len;

            size_t run_last = s_idx;
            while (run_last + 1u < n_spans) {
                const AlignedSpan& cand = aligned_spans_[run_last + 1u];
                if (cand.shard_idx != run_shard) break;
                if (cand.aligned_off > run_end + kCoalesceMaxGap) break;
                const uint64_t new_end = std::max(run_end, cand.aligned_end);
                const uint64_t new_len = new_end - run_off;
                if (new_len > kCoalesceMaxReadBytes) break;
                const uint64_t cand_len = cand.aligned_end - cand.aligned_off;
                if (static_cast<uint64_t>(cursor) + new_len + (remaining_unmerged_bytes - cand_len) >
                    static_cast<uint64_t>(bank_bytes)) {
                    break;
                }
                run_end = new_end;
                remaining_unmerged_bytes -= cand_len;
                ++run_last;
            }

            const uint64_t run_len = run_end - run_off;
            EXTENSA_ASSERT((run_len & (kAlign - 1ull)) == 0ull);
            EXTENSA_ASSERT(cursor + static_cast<size_t>(run_len) <= bank_bytes);
            uint8_t* run_dst = bank_base + cursor;
            cursor += static_cast<size_t>(run_len);

            IoReadReq r{};
            r.file_index = run_shard;
            r.file_offset = run_off;
            r.nbytes = static_cast<uint32_t>(run_len);
            r.dst = run_dst;
            io_reqs_.push_back(r);
            bytes_read_ += run_len;

            for (size_t k = s_idx; k <= run_last; ++k) {
                const AlignedSpan& sp = aligned_spans_[k];
                const size_t rel = static_cast<size_t>(sp.raw_off - run_off);
                EXTENSA_ASSERT(rel + sp.nbytes <= run_len);
                out_part_ptrs[static_cast<size_t>(sp.expert_idx) * 4u + sp.part_idx] = run_dst + rel;
            }
            s_idx = run_last + 1u;
        }
        coalesced_io_reqs_ += io_reqs_.size();
        uncoalesced_io_spans_ += n_spans;
    }

    // Submit all coalesced 4K-aligned SQEs in ONE batched io_uring / IOCP call, then finish any EOF tail spans.
    if (!io_reqs_.empty() && !store_.read_batch(io_reqs_.data(), io_reqs_.size(), err)) return false;
    for (const EofReadReq& er : eof_reqs_) {
        if (!read_eof_span_buffered(er.shard_index, er.offset, er.nbytes, er.dst, err)) return false;
    }
    experts_read_ += chunk;
    return true;
}

bool SafetensorsColdReader::read_raw_chunk_to_scratch(const uint32_t* gids, uint32_t chunk, std::string& err) {
    return read_raw_chunk_into_bank(gids, chunk, aligned_scratch_, scratch_bank_bytes(), part_ptrs_, err);
}

bool SafetensorsColdReader::fetch_and_compact_batch(const uint32_t* gids,
                                                    uint32_t count,
                                                    uint8_t* const* out_compact_ptrs,
                                                    size_t out_buf_capacity,
                                                    size_t* out_encoded_bytes,
                                                    std::string& err) {
    if (!open_) {
        err = "SafetensorsColdReader not initialized";
        return false;
    }
    if (count == 0u) return true;
    if (!gids || !out_compact_ptrs || !out_encoded_bytes) {
        err = "SafetensorsColdReader: null batch pointer";
        return false;
    }

    uint32_t done = 0u;
    while (done < count) {
        const uint32_t chunk = std::min<uint32_t>(max_batch_, count - done);
        if (!read_raw_chunk_to_scratch(gids + done, chunk, err)) return false;

        std::atomic<bool> encode_failed{false};
        auto encode_one = [&](uint32_t i) {
            const size_t enc = extensa::ops::compact_mxfp4_encode_parts(
                part_ptrs_[i * 4u + 0u], part_ptrs_[i * 4u + 1u],
                part_ptrs_[i * 4u + 2u], part_ptrs_[i * 4u + 3u],
                latent_dim_, inter_dim_,
                out_compact_ptrs[done + i], out_buf_capacity);
            if (enc == 0u) encode_failed.store(true, std::memory_order_relaxed);
            out_encoded_bytes[done + i] = enc;
        };
        if (chunk > 1u) {
            parallel_for(chunk, encode_one);
        } else {
            encode_one(0u);
        }
        if (encode_failed.load(std::memory_order_relaxed)) {
            err = "SafetensorsColdReader: compact_mxfp4_encode_parts failed";
            return false;
        }
        done += chunk;
    }
    return true;
}

bool SafetensorsColdReader::fetch_raw_canonical_ptrs(const uint32_t* gids,
                                                     uint32_t count,
                                                     uint8_t* const* dst_canon_ptrs,
                                                     size_t slot_bytes,
                                                     std::string& err,
                                                     bool use_parallel_copy) {
    if (!open_) {
        err = "SafetensorsColdReader not initialized";
        return false;
    }
    if (count == 0u) return true;
    if (!gids || !dst_canon_ptrs) {
        err = "SafetensorsColdReader: null batch pointer";
        return false;
    }
    const size_t part_off[4] = {
        0u,
        part_expected_bytes_[0],
        part_expected_bytes_[0] + part_expected_bytes_[1],
        part_expected_bytes_[0] + part_expected_bytes_[1] + part_expected_bytes_[2],
    };
    const size_t total_expected = part_off[3] + part_expected_bytes_[3];
    if (slot_bytes < total_expected) {
        err = "SafetensorsColdReader::fetch_raw_canonical_ptrs: slot_bytes smaller than canonical expert size";
        return false;
    }

    uint32_t done = 0u;
    while (done < count) {
        const uint32_t chunk = std::min<uint32_t>(max_batch_, count - done);
        if (!read_raw_chunk_to_scratch(gids + done, chunk, err)) return false;

        auto copy_one = [&](uint32_t i) {
            uint8_t* dst = dst_canon_ptrs[done + i];
            for (int p = 0; p < 4; ++p) {
                std::memcpy(dst + part_off[p], part_ptrs_[i * 4u + static_cast<uint32_t>(p)],
                            part_expected_bytes_[p]);
            }
            if (slot_bytes > total_expected) {
                std::memset(dst + total_expected, 0, slot_bytes - total_expected);
            }
        };
        if (use_parallel_copy && chunk > 1u) {
            parallel_for(chunk, copy_one);
        } else {
            for (uint32_t i = 0u; i < chunk; ++i) copy_one(i);
        }
        done += chunk;
    }
    return true;
}

bool SafetensorsColdReader::fetch_raw_canonical_batch(const uint32_t* gids,
                                                      uint32_t count,
                                                      uint8_t* dst_canon_slab,
                                                      size_t slot_bytes,
                                                      std::string& err) {
    if (count == 0u) return true;
    if (!dst_canon_slab) {
        err = "SafetensorsColdReader::fetch_raw_canonical_batch: null destination slab";
        return false;
    }
    raw_dst_ptrs_scratch_.resize(count);
    for (uint32_t i = 0u; i < count; ++i) {
        raw_dst_ptrs_scratch_[i] = dst_canon_slab + static_cast<size_t>(i) * slot_bytes;
    }
    return fetch_raw_canonical_ptrs(gids, count, raw_dst_ptrs_scratch_.data(), slot_bytes, err,
                                    /*use_parallel_copy=*/true);
}

bool SafetensorsColdReader::fetch_raw_canonical_parallel(const uint32_t* gids,
                                                         uint32_t count,
                                                         uint8_t* const* dst_canon_ptrs,
                                                         size_t slot_bytes,
                                                         uint32_t num_threads,
                                                         std::string& err,
                                                         const std::atomic<bool>* cancel_flag) const {
    if (!open_) {
        err = "SafetensorsColdReader not initialized";
        return false;
    }
    if (count == 0u) return true;
    if (!gids || !dst_canon_ptrs) {
        err = "SafetensorsColdReader::fetch_raw_canonical_parallel: null batch pointer";
        return false;
    }
    const size_t part_off[4] = {
        0u,
        part_expected_bytes_[0],
        part_expected_bytes_[0] + part_expected_bytes_[1],
        part_expected_bytes_[0] + part_expected_bytes_[1] + part_expected_bytes_[2],
    };
    const size_t total_expected = part_off[3] + part_expected_bytes_[3];
    if (slot_bytes < total_expected) {
        err = "SafetensorsColdReader::fetch_raw_canonical_parallel: slot_bytes smaller than canonical expert size";
        return false;
    }

    struct ParSpan {
        uint32_t shard_idx;
        uint64_t file_off;
        uint32_t nbytes;
        uint8_t* dst;
    };
    std::vector<ParSpan> spans;
    spans.reserve(static_cast<size_t>(count) * 4u);
    for (uint32_t i = 0u; i < count; ++i) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            err = "prefill cancelled";
            return false;
        }
        const uint32_t gid = gids[i];
        uint8_t* dst_base = dst_canon_ptrs[i];
        if (!dst_base || gid >= locs_.size() || !locs_[gid].valid()) {
            err = "SafetensorsColdReader::fetch_raw_canonical_parallel: invalid gid or dst";
            return false;
        }
        const ExpertShardLoc& loc = locs_[gid];
        const TensorSpan parts[4] = {loc.w1_nib, loc.w1_scale, loc.w2_nib, loc.w2_scale};
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t si = parts[p].shard_index;
            const uint64_t off = parts[p].file_offset;
            const uint32_t nb = parts[p].nbytes;
            if (nb != part_expected_bytes_[p]) {
                err = "SafetensorsColdReader::fetch_raw_canonical_parallel: unexpected part size";
                return false;
            }
            if (si >= shard_sizes_.size() || nb > shard_sizes_[si] || off > shard_sizes_[si] - nb) {
                err = "SafetensorsColdReader::fetch_raw_canonical_parallel: span exceeds shard EOF";
                return false;
            }
            spans.push_back(ParSpan{si, off, nb, dst_base + part_off[p]});
        }
        if (slot_bytes > total_expected) {
            std::memset(dst_base + total_expected, 0, slot_bytes - total_expected);
        }
    }

    std::sort(spans.begin(), spans.end(), [](const ParSpan& a, const ParSpan& b) {
        if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
        return a.file_off < b.file_off;
    });

    std::lock_guard<std::mutex> lk(par_io_mu_);
    const uint32_t hw = std::thread::hardware_concurrency();
    const uint32_t default_nt = std::clamp<uint32_t>(hw >= 8u ? 6u : (hw >= 4u ? 4u : 2u), 1u, 6u);
    const uint32_t want_nt = (num_threads > 0u) ? std::clamp<uint32_t>(num_threads, 1u, 6u) : default_nt;
    if (!par_io_pool_) {
        par_io_pool_ = std::make_unique<ParallelIoPool>(std::max(want_nt, default_nt));
    }
    if (!par_io_pool_->buffers_ok()) {
        err = "SafetensorsColdReader::fetch_raw_canonical_parallel: aligned bounce allocation failed";
        return false;
    }

#ifdef _WIN32
    struct WinCtx {
        const SafetensorsColdReader* self;
        const std::vector<ParSpan>* spans;
        const std::atomic<bool>* cancel;
        std::atomic<size_t> next_i{0u};
        std::atomic<uint64_t> bytes_done{0ull};
        std::atomic<bool> failed{false};
        std::atomic<bool> err_taken{false};
        std::string first_err;
    } wctx;
    wctx.self = this;
    wctx.spans = &spans;
    wctx.cancel = cancel_flag;

    auto win_worker = [](uint32_t, uint8_t*, void* raw) {
        auto& c = *static_cast<WinCtx*>(raw);
        std::vector<HANDLE> local_handles(c.self->shard_paths_.size(), INVALID_HANDLE_VALUE);
        struct HandleCloser {
            std::vector<HANDLE>& hs;
            ~HandleCloser() {
                for (HANDLE h : hs) {
                    if (h != INVALID_HANDLE_VALUE) ::CloseHandle(h);
                }
            }
        } closer{local_handles};
        while (!c.failed.load(std::memory_order_relaxed)) {
            if (c.cancel && c.cancel->load(std::memory_order_acquire)) {
                if (!c.err_taken.exchange(true, std::memory_order_acq_rel)) c.first_err = "prefill cancelled";
                c.failed.store(true, std::memory_order_release);
                return;
            }
            const size_t idx = c.next_i.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= c.spans->size()) break;
            const ParSpan& sp = (*c.spans)[idx];
            HANDLE h = local_handles[sp.shard_idx];
            if (h == INVALID_HANDLE_VALUE) {
                h = ::CreateFileA(c.self->shard_paths_[sp.shard_idx].c_str(), GENERIC_READ, FILE_SHARE_READ,
                                  nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
                if (h == INVALID_HANDLE_VALUE) {
                    if (!c.err_taken.exchange(true, std::memory_order_acq_rel)) {
                        c.first_err = "SafetensorsColdReader::fetch_raw_canonical_parallel: CreateFileA failed";
                    }
                    c.failed.store(true, std::memory_order_release);
                    return;
                }
                local_handles[sp.shard_idx] = h;
            }
            size_t done = 0u;
            while (done < sp.nbytes) {
                const uint64_t cur_off = sp.file_off + done;
                OVERLAPPED ov{};
                ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFull);
                ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
                DWORD got = 0;
                if (!::ReadFile(h, sp.dst + done, static_cast<DWORD>(sp.nbytes - done), &got, &ov) || got == 0) {
                    if (!c.err_taken.exchange(true, std::memory_order_acq_rel)) {
                        c.first_err = "SafetensorsColdReader::fetch_raw_canonical_parallel: ReadFile failed";
                    }
                    c.failed.store(true, std::memory_order_release);
                    return;
                }
                done += got;
            }
            c.bytes_done.fetch_add(sp.nbytes, std::memory_order_relaxed);
        }
    };
    const uint32_t run_nt = std::min<uint32_t>(want_nt, static_cast<uint32_t>(spans.size()));
    par_io_pool_->run(run_nt, win_worker, &wctx);
    if (wctx.failed.load(std::memory_order_acquire)) {
        err = wctx.first_err.empty() ? "fetch_raw_canonical_parallel failed on Windows" : wctx.first_err;
        return false;
    }
    parallel_bytes_read_.fetch_add(wctx.bytes_done.load(std::memory_order_relaxed), std::memory_order_relaxed);
    parallel_experts_read_.fetch_add(count, std::memory_order_relaxed);
    return true;
#else
    // Coalesce spans per shard with a 64 KiB merge gap: merges all 4 parts of each expert and
    // back-to-back SSD experts without over-reading RAM-resident experts (3.19 MiB) in between!
    constexpr uint64_t kParMergeGap = 65536ull;
    constexpr uint64_t kChunk = ParallelIoPool::kChunkBytes;

    struct ChunkJob {
        uint32_t shard_idx;
        uint64_t off;
        uint64_t len;
        size_t first_span;
        size_t end_span;
    };
    std::vector<ChunkJob> jobs;
    jobs.reserve(static_cast<size_t>(count) + 8u);

    size_t i = 0u;
    const size_t n_spans = spans.size();
    while (i < n_spans) {
        const uint32_t si = spans[i].shard_idx;
        size_t shard_end = i;
        while (shard_end < n_spans && spans[shard_end].shard_idx == si) ++shard_end;

        const uint64_t fsz = shard_sizes_[si];
        size_t seg_s = i;
        size_t scan = i;
        while (seg_s < shard_end) {
            const uint64_t ss = spans[seg_s].file_off;
            uint64_t se = ss + spans[seg_s].nbytes;
            size_t seg_e = seg_s + 1u;
            while (seg_e < shard_end) {
                const uint64_t ns = spans[seg_e].file_off;
                if (ns > se + kParMergeGap) break;
                const uint64_t ne = ns + spans[seg_e].nbytes;
                if (ne > se) se = ne;
                ++seg_e;
            }
            const uint64_t as = align_down_u64(ss, kAlign);
            const uint64_t ae = std::min<uint64_t>(fsz, align_up_u64(se, kAlign));
            for (uint64_t off = as; off < ae; off += kChunk) {
                const uint64_t len = std::min<uint64_t>(kChunk, ae - off);
                while (scan < seg_e && spans[scan].file_off + spans[scan].nbytes <= off) ++scan;
                jobs.push_back(ChunkJob{si, off, len, scan, seg_e});
            }
            seg_s = seg_e;
        }
        i = shard_end;
    }

    struct PosixCtx {
        const SafetensorsColdReader* self;
        const std::vector<ParSpan>* spans;
        const std::vector<ChunkJob>* jobs;
        const std::atomic<bool>* cancel;
        std::atomic<size_t> next_job{0u};
        std::atomic<uint64_t> bytes_done{0ull};
        std::atomic<bool> failed{false};
        std::atomic<bool> err_taken{false};
        std::string first_err;
    } pctx;
    pctx.self = this;
    pctx.spans = &spans;
    pctx.jobs = &jobs;
    pctx.cancel = cancel_flag;

    auto posix_worker = [](uint32_t, uint8_t* buf, void* raw) {
        auto& c = *static_cast<PosixCtx*>(raw);
        while (!c.failed.load(std::memory_order_relaxed)) {
            if (c.cancel && c.cancel->load(std::memory_order_acquire)) {
                if (!c.err_taken.exchange(true, std::memory_order_acq_rel)) c.first_err = "prefill cancelled";
                c.failed.store(true, std::memory_order_release);
                return;
            }
            const size_t ji = c.next_job.fetch_add(1u, std::memory_order_relaxed);
            if (ji >= c.jobs->size()) break;
            const ChunkJob& job = (*c.jobs)[ji];
            const uint64_t fsz = c.self->shard_sizes_[job.shard_idx];
            const uint64_t expect = std::min<uint64_t>(job.len, fsz - job.off);
            const int dfd = c.self->direct_fds_[job.shard_idx];
            const int bfd = c.self->buffered_fds_[job.shard_idx];

            uint64_t got = 0ull;
            bool ok = false;
            if (dfd >= 0 && (job.off & (kAlign - 1ull)) == 0ull && (expect & (kAlign - 1ull)) == 0ull &&
                job.off + expect <= fsz) {
                ok = true;
                while (got < expect) {
                    const ssize_t n = ::pread(dfd, buf + got, static_cast<size_t>(expect - got),
                                              static_cast<off_t>(job.off + got));
                    if (n > 0) {
                        got += static_cast<uint64_t>(n);
                        continue;
                    }
                    if (n < 0 && errno == EINTR) continue;
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                got = 0ull;
                while (got < expect) {
                    const ssize_t n = ::pread(bfd, buf + got, static_cast<size_t>(expect - got),
                                              static_cast<off_t>(job.off + got));
                    if (n > 0) {
                        got += static_cast<uint64_t>(n);
                        continue;
                    }
                    if (n < 0 && errno == EINTR) continue;
                    if (!c.err_taken.exchange(true, std::memory_order_acq_rel)) {
                        c.first_err = "SafetensorsColdReader::fetch_raw_canonical_parallel: pread failed: " +
                                      std::string(std::strerror(errno));
                    }
                    c.failed.store(true, std::memory_order_release);
                    return;
                }
#if defined(POSIX_FADV_DONTNEED)
                (void) ::posix_fadvise(bfd, static_cast<off_t>(job.off),
                                       static_cast<off_t>(align_up_u64(expect, kAlign)), POSIX_FADV_DONTNEED);
#endif
            }

            c.bytes_done.fetch_add(got, std::memory_order_relaxed);
            const uint64_t got_end = job.off + std::min<uint64_t>(got, expect);
            for (size_t si = job.first_span; si < job.end_span; ++si) {
                const ParSpan& sp = (*c.spans)[si];
                if (sp.file_off >= got_end) break;
                const uint64_t sp_end = sp.file_off + sp.nbytes;
                if (sp_end <= job.off) continue;
                const uint64_t ov_s = std::max<uint64_t>(job.off, sp.file_off);
                const uint64_t ov_e = std::min<uint64_t>(got_end, sp_end);
                std::memcpy(sp.dst + (ov_s - sp.file_off), buf + (ov_s - job.off),
                            static_cast<size_t>(ov_e - ov_s));
            }
        }
    };

    const uint32_t run_nt = std::min<uint32_t>(want_nt, std::max<uint32_t>(1u, static_cast<uint32_t>(jobs.size())));
    par_io_pool_->run(run_nt, posix_worker, &pctx);
    if (pctx.failed.load(std::memory_order_acquire)) {
        err = pctx.first_err.empty() ? "fetch_raw_canonical_parallel failed" : pctx.first_err;
        return false;
    }
    parallel_bytes_read_.fetch_add(pctx.bytes_done.load(std::memory_order_relaxed), std::memory_order_relaxed);
    parallel_experts_read_.fetch_add(count, std::memory_order_relaxed);
    return true;
#endif
}

// ============================================================================
// 3. HotEmbeddingCache (192 MiB Hot-32K `tok_embeddings` Cache)
// ============================================================================

HotEmbeddingCache::~HotEmbeddingCache() {
    close();
}

bool HotEmbeddingCache::init(const std::string& shard_path,
                             uint64_t file_offset,
                             uint32_t vocab_size,
                             uint32_t dim,
                             uint32_t max_cached_rows,
                             std::string& err) {
    close();
    if (shard_path.empty() || vocab_size == 0u || dim == 0u || max_cached_rows == 0u) {
        err = "HotEmbeddingCache::init: invalid arguments";
        return false;
    }
    const uint32_t eff_rows = std::min(vocab_size, max_cached_rows);

#ifdef _WIN32
    HANDLE h = ::CreateFileA(shard_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "HotEmbeddingCache: failed to open " + shard_path + ": " +
              extensa::compat::win32_error_string(::GetLastError());
        return false;
    }
    file_handle_ = h;
#else
    const int fd = ::open(shard_path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "HotEmbeddingCache: failed to open " + shard_path + ": " + std::strerror(errno);
        return false;
    }
    fd_ = fd;
#endif

    const size_t bytes = static_cast<size_t>(eff_rows) * dim * sizeof(uint16_t);
    row_storage_ = static_cast<uint16_t*>(extensa::compat::aligned_alloc_bytes(64u, bytes));
    if (!row_storage_) {
        close();
        err = "HotEmbeddingCache: failed to allocate row storage";
        return false;
    }

    file_offset_ = file_offset;
    vocab_size_ = vocab_size;
    dim_ = dim;
    max_rows_ = eff_rows;
    used_rows_ = 0u;
    clock_hand_ = 0u;
    token_to_slot_.assign(vocab_size, -1);
    slot_to_token_.assign(eff_rows, -1);
    ref_bits_.assign(eff_rows, 0u);
    stats_ = Stats{};
    return true;
}

void HotEmbeddingCache::close() {
#ifdef _WIN32
    if (file_handle_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    extensa::compat::aligned_free_bytes(row_storage_);
    row_storage_ = nullptr;
    token_to_slot_.clear();
    slot_to_token_.clear();
    ref_bits_.clear();
    vocab_size_ = 0u;
    dim_ = 0u;
    max_rows_ = 0u;
    used_rows_ = 0u;
}

bool HotEmbeddingCache::read_row_from_disk(uint32_t token_id, uint16_t* dst_bf16, std::string& err) {
    const size_t row_bytes = static_cast<size_t>(dim_) * sizeof(uint16_t);
    const uint64_t off = file_offset_ + static_cast<uint64_t>(token_id) * row_bytes;
#ifdef _WIN32
    size_t done = 0u;
    uint8_t* out = reinterpret_cast<uint8_t*>(dst_bf16);
    HANDLE h = static_cast<HANDLE>(file_handle_);
    while (done < row_bytes) {
        const uint64_t cur_off = off + done;
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
        DWORD got = 0;
        if (!::ReadFile(h, out + done, static_cast<DWORD>(row_bytes - done), &got, &ov) || got == 0) {
            err = "HotEmbeddingCache: ReadFile failed for token " + std::to_string(token_id) +
                  ": " + extensa::compat::win32_error_string(::GetLastError());
            return false;
        }
        done += got;
    }
#else
    size_t done = 0u;
    uint8_t* out = reinterpret_cast<uint8_t*>(dst_bf16);
    while (done < row_bytes) {
        const ssize_t n = ::pread(fd_, out + done, row_bytes - done, static_cast<off_t>(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            err = "HotEmbeddingCache: pread failed: " + std::string(std::strerror(errno));
            return false;
        }
        if (n == 0) {
            err = "HotEmbeddingCache: unexpected EOF reading token " + std::to_string(token_id);
            return false;
        }
        done += static_cast<size_t>(n);
    }
#if defined(POSIX_FADV_DONTNEED)
    // Drop aligned 4 KiB pages covering this row so cold embeddings never bloat the OS page cache!
    constexpr uint64_t kPage = 4096ull;
    const uint64_t page_off = align_down_u64(off, kPage);
    const uint64_t page_len = align_up_u64(row_bytes + (off & (kPage - 1ull)), kPage);
    (void) ::posix_fadvise(fd_, static_cast<off_t>(page_off), static_cast<off_t>(page_len), POSIX_FADV_DONTNEED);
#endif
#endif
    stats_.bytes_read += row_bytes;
    return true;
}

uint32_t HotEmbeddingCache::select_victim_slot() noexcept {
    if (used_rows_ < max_rows_) {
        return used_rows_++;
    }
    while (true) {
        const uint32_t s = clock_hand_;
        clock_hand_ = (clock_hand_ + 1u < max_rows_) ? (clock_hand_ + 1u) : 0u;
        if (ref_bits_[s] == 0u) {
            ++stats_.evictions;
            return s;
        }
        ref_bits_[s] = 0u;
    }
}

bool HotEmbeddingCache::lookup_bf16(uint32_t token_id, uint16_t* dst_bf16, std::string& err) {
    if (token_id >= vocab_size_ || !dst_bf16) {
        err = "HotEmbeddingCache::lookup_bf16: invalid token_id or dst";
        return false;
    }
    int32_t slot = token_to_slot_[token_id];
    if (slot >= 0) {
        ref_bits_[static_cast<size_t>(slot)] = 1u;
        ++stats_.hits;
        std::memcpy(dst_bf16, row_storage_ + static_cast<size_t>(slot) * dim_,
                    static_cast<size_t>(dim_) * sizeof(uint16_t));
        return true;
    }
    ++stats_.misses;
    const uint32_t s = select_victim_slot();
    const int32_t old_tok = slot_to_token_[s];
    if (old_tok >= 0) {
        token_to_slot_[static_cast<size_t>(old_tok)] = -1;
    }
    uint16_t* slot_ptr = row_storage_ + static_cast<size_t>(s) * dim_;
    if (!read_row_from_disk(token_id, slot_ptr, err)) {
        slot_to_token_[s] = -1;
        return false;
    }
    slot_to_token_[s] = static_cast<int32_t>(token_id);
    token_to_slot_[token_id] = static_cast<int32_t>(s);
    ref_bits_[s] = 1u;
    std::memcpy(dst_bf16, slot_ptr, static_cast<size_t>(dim_) * sizeof(uint16_t));
    return true;
}

bool HotEmbeddingCache::lookup_f32(uint32_t token_id, float* dst_f32, std::string& err) {
    if (token_id >= vocab_size_ || !dst_f32) {
        err = "HotEmbeddingCache::lookup_f32: invalid token_id or dst";
        return false;
    }
    int32_t slot = token_to_slot_[token_id];
    const uint16_t* src = nullptr;
    if (slot >= 0) {
        ref_bits_[static_cast<size_t>(slot)] = 1u;
        ++stats_.hits;
        src = row_storage_ + static_cast<size_t>(slot) * dim_;
    } else {
        ++stats_.misses;
        const uint32_t s = select_victim_slot();
        const int32_t old_tok = slot_to_token_[s];
        if (old_tok >= 0) token_to_slot_[static_cast<size_t>(old_tok)] = -1;
        uint16_t* slot_ptr = row_storage_ + static_cast<size_t>(s) * dim_;
        if (!read_row_from_disk(token_id, slot_ptr, err)) {
            slot_to_token_[s] = -1;
            return false;
        }
        slot_to_token_[s] = static_cast<int32_t>(token_id);
        token_to_slot_[token_id] = static_cast<int32_t>(s);
        ref_bits_[s] = 1u;
        src = slot_ptr;
    }
    for (uint32_t i = 0u; i < dim_; ++i) dst_f32[i] = bf16_to_f32(src[i]);
    return true;
}

bool HotEmbeddingCache::lookup_batch_f32(const uint32_t* token_ids, uint32_t count, float* dst_f32, std::string& err) {
    for (uint32_t i = 0u; i < count; ++i) {
        if (!lookup_f32(token_ids[i], dst_f32 + static_cast<size_t>(i) * dim_, err)) return false;
    }
    return true;
}

bool HotEmbeddingCache::prefetch_rows(const uint32_t* token_ids, uint32_t count, std::string& err) {
    std::vector<uint16_t> tmp(dim_);
    for (uint32_t i = 0u; i < count; ++i) {
        if (!lookup_bf16(token_ids[i], tmp.data(), err)) return false;
    }
    return true;
}

// ============================================================================
// 4. Domain Warm-Profile Helpers & Exclusive 3-Tier ExpertTierManager
// ============================================================================

std::string sanitize_warm_domain(std::string_view domain) {
    if (domain.empty() || domain.size() > 48u) return {};
    std::string out;
    out.reserve(domain.size());
    for (char c : domain) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (uc >= 'A' && uc <= 'Z') {
            out.push_back(static_cast<char>(uc - 'A' + 'a'));
        } else if ((uc >= 'a' && uc <= 'z') || (uc >= '0' && uc <= '9') || c == '-' || c == '_') {
            out.push_back(c);
        } else {
            // Fail closed on '/', '\\', '.', "..", NUL, whitespace, or control chars.
            return {};
        }
    }
    return out;
}

std::string resolve_domain_warm_profile_path(const std::string& base_path, std::string_view domain) {
    const std::string clean = sanitize_warm_domain(domain);
    if (clean.empty() || base_path.empty()) return base_path;
    namespace fs = std::filesystem;
    const fs::path p(base_path);
    if (p.parent_path().filename() != "warm-cache" || p.extension() != ".bin") {
        return base_path;
    }
    const std::string stem = p.stem().string();
    if (stem.empty()) return base_path;
    return (p.parent_path() / (stem + "-" + clean + ".bin")).string();
}

LookaheadConfig read_lookahead_config_from_env() {
    LookaheadConfig cfg{};
    if (const char* env = std::getenv("EXTENSA_M5_NVME_LOOKAHEAD")) {
        std::string v(env);
        for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (v == "0" || v == "off" || v == "false" || v == "no") {
            cfg.mode = LookaheadMode::Off;
        } else if (v == "1" || v == "on" || v == "true" || v == "yes" || v == "force") {
            cfg.mode = LookaheadMode::ForceOn;
        } else {
            cfg.mode = LookaheadMode::Auto;
        }
    }
    if (const char* env = std::getenv("EXTENSA_M5_L1_WARMLIST")) {
        std::string v(env);
        for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (v == "0" || v == "off" || v == "false" || v == "no") {
            cfg.l1_warmlist_enabled = false;
        } else if (v == "1" || v == "on" || v == "true" || v == "yes") {
            cfg.l1_warmlist_enabled = true;
        }
    }
    return cfg;
}

struct ExpertTierManager::AsyncLookaheadWorker {
    enum class State : uint8_t { Idle = 0, Pending = 1, Running = 2, Ready = 3 };

    SafetensorsColdReader reader;
    std::vector<uint32_t> req_gids;
    std::vector<std::vector<uint8_t>> staged_bufs;
    std::vector<uint8_t*> staged_ptrs;
    std::vector<size_t> staged_bytes;
    uint32_t max_batch{8u};
    uint32_t req_count{0u};
    uint32_t ready_count{0u};
    uint64_t ready_bytes_read{0ull};

    std::atomic<uint8_t> state{static_cast<uint8_t>(State::Idle)};
    bool stop{false};
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_idle;
    std::thread th;

    ~AsyncLookaheadWorker() { shutdown(); }

    bool init(const SafetensorsColdReader& src, uint32_t batch_cap, std::string& err) {
        shutdown();
        if (!src.is_open() || src.shard_paths().empty()) {
            err = "AsyncLookaheadWorker::init: source SafetensorsColdReader not open";
            return false;
        }
        max_batch = std::clamp<uint32_t>(batch_cap, 1u, 16u);
        const uint32_t total_exp = static_cast<uint32_t>(src.locations().size());
        if (!reader.init(src.shard_paths(), total_exp, src.latent_dim(), src.inter_dim(),
                         max_batch, src.direct_io(), err, /*codec_threads=*/1u)) {
            return false;
        }
        for (uint32_t gid = 0u; gid < total_exp; ++gid) {
            if (src.location(gid).valid()) {
                reader.register_expert(gid, src.location(gid));
            }
        }
        const size_t max_rec = extensa::ops::compact_mxfp4_max_bytes(src.latent_dim(), src.inter_dim());
        req_gids.resize(max_batch, 0u);
        staged_bufs.assign(max_batch, std::vector<uint8_t>(max_rec));
        staged_ptrs.resize(max_batch, nullptr);
        staged_bytes.assign(max_batch, 0u);
        for (uint32_t i = 0u; i < max_batch; ++i) staged_ptrs[i] = staged_bufs[i].data();
        req_count = 0u;
        ready_count = 0u;
        ready_bytes_read = 0ull;
        stop = false;
        state.store(static_cast<uint8_t>(State::Idle), std::memory_order_release);
        th = std::thread([this]() { loop(); });
        return true;
    }

    void shutdown() noexcept {
        if (th.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_work.notify_all();
            th.join();
        }
        reader.close();
        req_count = 0u;
        ready_count = 0u;
        ready_bytes_read = 0ull;
        state.store(static_cast<uint8_t>(State::Idle), std::memory_order_release);
    }

    void cancel_and_drain() noexcept {
        std::unique_lock<std::mutex> lk(mu);
        cv_idle.wait(lk, [&]() {
            const uint8_t s = state.load(std::memory_order_acquire);
            return s == static_cast<uint8_t>(State::Idle) || s == static_cast<uint8_t>(State::Ready);
        });
        req_count = 0u;
        ready_count = 0u;
        ready_bytes_read = 0ull;
        state.store(static_cast<uint8_t>(State::Idle), std::memory_order_release);
    }

    void loop() {
        while (true) {
            uint32_t cnt = 0u;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&]() {
                    return stop || state.load(std::memory_order_acquire) == static_cast<uint8_t>(State::Pending);
                });
                if (stop) break;
                cnt = req_count;
                state.store(static_cast<uint8_t>(State::Running), std::memory_order_release);
            }
            const uint64_t b0 = reader.total_bytes_read();
            std::string werr;
            const bool ok = (cnt > 0u) &&
                            reader.fetch_and_compact_batch(req_gids.data(), cnt, staged_ptrs.data(),
                                                           staged_bufs[0].size(), staged_bytes.data(), werr);
            const uint64_t bdelta = reader.total_bytes_read() - b0;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (stop) {
                    ready_count = 0u;
                    ready_bytes_read = 0ull;
                    state.store(static_cast<uint8_t>(State::Idle), std::memory_order_release);
                    cv_idle.notify_all();
                    break;
                }
                ready_count = ok ? cnt : 0u;
                ready_bytes_read = ok ? bdelta : 0ull;
                state.store(static_cast<uint8_t>(ok ? State::Ready : State::Idle), std::memory_order_release);
                cv_idle.notify_all();
            }
        }
    }
};

ExpertTierManager::ExpertTierManager() = default;

ExpertTierManager::~ExpertTierManager() {
    stop_l3_lookahead_prefetcher();
}

uint64_t ExpertTierManager::compute_ram_arena_budget(uint32_t total_experts,
                                                     uint32_t vram_slots,
                                                     uint32_t latent_dim,
                                                     uint32_t inter_dim,
                                                     uint64_t mem_avail_bytes,
                                                     uint64_t ram_headroom_bytes) noexcept {
    if (vram_slots >= total_experts || mem_avail_bytes <= ram_headroom_bytes) return 0ull;
    const uint64_t usable = mem_avail_bytes - ram_headroom_bytes;
    const uint32_t remaining = total_experts - vram_slots;
    const size_t max_rec = extensa::ops::compact_mxfp4_max_bytes(latent_dim, inter_dim);
    // Cap budget at what is actually needed to hold 100% of non-VRAM experts (with 6% class headroom).
    const uint64_t max_needed = static_cast<uint64_t>(remaining) * max_rec;
    return std::min(usable, max_needed);
}

bool ExpertTierManager::init(const TierManagerConfig& cfg, std::string& err) {
    reset();
    cfg_ = cfg;
    total_experts_ = cfg.geom.total_experts();
    if (total_experts_ == 0u || cfg.geom.experts_per_layer == 0u) {
        err = "ExpertTierManager::init: empty MoE geometry";
        return false;
    }

    uint64_t ram_budget = cfg.ram_budget_bytes;
    if (ram_budget == 0ull) {
        uint64_t tot = 0, avail = 0, swp = 0;
        extensa::compat::query_host_mem_bytes(tot, avail, swp);
        ram_budget = compute_ram_arena_budget(total_experts_, cfg.vram_slots, cfg.latent_dim, cfg.inter_dim,
                                              avail, cfg.ram_headroom_bytes);
    }
    if (ram_budget > 0ull) {
        if (!ram_arena_.init(cfg.latent_dim, cfg.inter_dim, ram_budget, err, cfg.ram_chunk_bytes)) {
            return false;
        }
    }
    ram_est_capacity_ = CompactRamArena::estimate_slot_capacity(cfg.latent_dim, cfg.inter_dim, ram_budget);
    // Demote VRAM victims directly to SSD when VRAM + RAM cannot hold all experts (8/12/16 GB + 32 GB RAM).
    demote_to_ssd_ = (static_cast<uint64_t>(cfg.vram_slots) + ram_est_capacity_) < total_experts_;

    tier_.assign(total_experts_, ExpertTier::Ssd);
    vram_slot_.assign(total_experts_, -1);
    ram_handle_.assign(total_experts_, CompactRamArena::kInvalidSlot);
    vram_slot_to_gid_.assign(cfg.vram_slots, -1);
    vram_pinned_.assign(total_experts_, 0u);
    conv_hits_.assign(total_experts_, 0u);
    conv_seen_.assign(total_experts_, 0u);
    session_hits_.assign(total_experts_, 0.0);
    session_hits_sum_ = 0.0;
    vram_resident_ = 0u;

    vram_policy_.reset(total_experts_, cfg.vram_slots);
    vram_policy_.lock_rounds = cfg.victim_lock_rounds;
    vram_policy_.hysteresis = cfg.promote_hysteresis;

    ram_resident_gids_.clear();
    gid_to_ram_pos_.assign(total_experts_, -1);
    gid_last_hit_round_.assign(total_experts_, 0u);

    const float hl = std::max(1.0f, cfg.lrfu_half_life_tokens);
    decay_step_ = std::pow(2.0, 1.0 / static_cast<double>(hl));
    current_round_ = 0u;

    const size_t max_rec = extensa::ops::compact_mxfp4_max_bytes(cfg.latent_dim, cfg.inter_dim);
    encode_buf_.resize(max_rec);
    promo_cands_.reserve(total_experts_);
    promo_empty_slots_.reserve(std::max(cfg.steady_promote_moves, cfg.burst_promote_moves));
    promo_popped_victims_.reserve(std::max(cfg.steady_promote_moves, cfg.burst_promote_moves));
    vacated_vram_start_ = 0u;
    vacated_vram_count_ = 0u;
    carved_tail_slots_ = 0u;
    refill_ssd_cap_override_ = UINT32_MAX;
    vacated_prior_gids_.clear();
    lookahead_cfg_ = LookaheadConfig{};
    lookahead_stats_ = LookaheadStats{};
    l3_active_ = false;
    ssd_miss_ema_ = 0.0f;
    lookahead_rounds_observed_ = 0u;
    warm_list_dirty_ = false;
    stats_ = TierStats{};
    return true;
}

void ExpertTierManager::reset() {
    stop_l3_lookahead_prefetcher();
    quiesce_warm_list();
    ram_arena_.release();
    tier_.clear();
    vram_slot_.clear();
    ram_handle_.clear();
    vram_slot_to_gid_.clear();
    vram_pinned_.clear();
    conv_hits_.clear();
    conv_seen_.clear();
    session_hits_.clear();
    session_hits_sum_ = 0.0;
    ram_resident_gids_.clear();
    gid_to_ram_pos_.clear();
    gid_last_hit_round_.clear();
    ram_victim_cursor_ = 0u;
    encode_buf_.clear();
    batch_encode_bufs_.clear();
    vacated_prior_gids_.clear();
    total_experts_ = 0u;
    vram_resident_ = 0u;
    vacated_vram_start_ = 0u;
    vacated_vram_count_ = 0u;
    carved_tail_slots_ = 0u;
    refill_ssd_cap_override_ = UINT32_MAX;
    lookahead_stats_ = LookaheadStats{};
    l3_active_ = false;
    ssd_miss_ema_ = 0.0f;
    lookahead_rounds_observed_ = 0u;
    warm_list_dirty_ = false;
    stats_ = TierStats{};
}

void ExpertTierManager::seed_initial_lrfu(uint32_t gid, float score) noexcept {
    if (gid >= total_experts_ || !(score >= 0.0f)) return;
    vram_policy_.expert_lrfu[gid] = score;
    if (tier_[gid] == ExpertTier::Vram && !vram_pinned_[gid] && vram_slot_[gid] >= 0) {
        vram_policy_.update(static_cast<uint32_t>(vram_slot_[gid]), vram_slot_to_gid_, vram_policy_.expert_lrfu);
    }
}

bool ExpertTierManager::bind_initial_vram(uint32_t gid, uint32_t vram_slot, bool pinned) {
    if (gid >= total_experts_ || vram_slot >= active_vram_slots()) return false;
    if (tier_[gid] != ExpertTier::Ssd) return false;  // Exclusive invariant!
    if (vram_slot_to_gid_[vram_slot] >= 0) return false;

    tier_[gid] = ExpertTier::Vram;
    vram_slot_[gid] = static_cast<int32_t>(vram_slot);
    vram_slot_to_gid_[vram_slot] = static_cast<int32_t>(gid);
    vram_pinned_[gid] = pinned ? 1u : 0u;
    ++vram_resident_;
    if (!pinned) {
        vram_policy_.touch_slot_round(vram_slot, current_round_);
        vram_policy_.push(vram_slot, vram_slot_to_gid_, vram_policy_.expert_lrfu);
    }
    return true;
}

bool ExpertTierManager::try_admit_initial_ram(uint32_t gid, const uint8_t* compact_rec, size_t compact_bytes) {
    if (gid >= total_experts_ || !compact_rec || compact_bytes == 0u) return false;
    if (tier_[gid] != ExpertTier::Ssd) return false;
    const uint32_t handle = ram_arena_.allocate_and_copy(compact_rec, compact_bytes, gid);
    if (handle == CompactRamArena::kInvalidSlot) return false;
    tier_[gid] = ExpertTier::Ram;
    ram_handle_[gid] = handle;
    gid_to_ram_pos_[gid] = static_cast<int32_t>(ram_resident_gids_.size());
    ram_resident_gids_.push_back(gid);
    return true;
}

bool ExpertTierManager::reserve_initial_ram_slot(uint32_t gid, size_t compact_bytes, uint8_t** out_dst) {
    if (out_dst) *out_dst = nullptr;
    if (gid >= total_experts_ || compact_bytes == 0u || !out_dst) return false;
    if (tier_[gid] != ExpertTier::Ssd) return false;
    const uint32_t handle = ram_arena_.allocate_slot_uninitialized(compact_bytes, gid, out_dst);
    if (handle == CompactRamArena::kInvalidSlot) return false;
    tier_[gid] = ExpertTier::Ram;
    ram_handle_[gid] = handle;
    gid_to_ram_pos_[gid] = static_cast<int32_t>(ram_resident_gids_.size());
    ram_resident_gids_.push_back(gid);
    return true;
}

void ExpertTierManager::export_warm_ranking(std::vector<uint32_t>& out_asc_gids, bool include_pinned) const {
    out_asc_gids.clear();
    out_asc_gids.reserve(vram_resident_ + ram_resident_gids_.size());
    for (uint32_t g = 0u; g < total_experts_; ++g) {
        if (tier_[g] == ExpertTier::Vram) {
            if (include_pinned || !vram_pinned_[g]) out_asc_gids.push_back(g);
        } else if (tier_[g] == ExpertTier::Ram) {
            out_asc_gids.push_back(g);
        }
    }
    // Ascending order: coldest RAM first, hottest VRAM last (matches WarmProfileV2 / M5LW convention).
    std::sort(out_asc_gids.begin(), out_asc_gids.end(), [&](uint32_t a, uint32_t b) {
        const float sa = vram_policy_.expert_lrfu[a];
        const float sb = vram_policy_.expert_lrfu[b];
        if (sa != sb) return sa < sb;
        const uint8_t ta = static_cast<uint8_t>(tier_[a]);
        const uint8_t tb = static_cast<uint8_t>(tier_[b]);
        if (ta != tb) return ta < tb;  // Ram (1) < Vram (2)
        if (gid_last_hit_round_[a] != gid_last_hit_round_[b]) {
            return gid_last_hit_round_[a] < gid_last_hit_round_[b];
        }
        return a < b;
    });
}

void ExpertTierManager::record_prefill_hits(std::span<const uint32_t> prompt_hits, double weight) noexcept {
    if (!(weight > 0.0) || session_hits_.empty()) return;
    const size_t n = std::min<size_t>(prompt_hits.size(), session_hits_.size());
    for (size_t g = 0u; g < n; ++g) {
        if (prompt_hits[g] > 0u) {
            const double delta = static_cast<double>(prompt_hits[g]) * weight;
            session_hits_[g] += delta;
            session_hits_sum_ += delta;
        }
    }
}

void ExpertTierManager::rank_warm_profile_experts(const WarmProfileV2::Loaded& loaded,
                                                  uint32_t num_slots,
                                                  std::vector<uint32_t>& out_desc_gids) {
    out_desc_gids.clear();
    if (num_slots == 0u || loaded.format == WarmProfileV2::Format::None) return;

    std::vector<uint8_t> seen(num_slots, 0u);
    if ((loaded.format == WarmProfileV2::Format::Exwp0002 || loaded.format == WarmProfileV2::Format::Exwp0001) &&
        !loaded.scores.empty()) {
        // Assign optional tie-break rank from lru_order (higher = hotter).
        std::vector<uint32_t> lru_rank(num_slots, 0u);
        for (size_t r = 0u; r < loaded.lru_order.size(); ++r) {
            const uint32_t id = loaded.lru_order[r];
            if (id < num_slots) lru_rank[id] = static_cast<uint32_t>(r + 1u);
        }
        const uint32_t n_sc = static_cast<uint32_t>(std::min<size_t>(loaded.scores.size(), num_slots));
        out_desc_gids.reserve(num_slots);
        for (uint32_t g = 0u; g < n_sc; ++g) {
            if (std::isfinite(loaded.scores[g]) && loaded.scores[g] > 0.0f) {
                out_desc_gids.push_back(g);
                seen[g] = 1u;
            }
        }
        std::sort(out_desc_gids.begin(), out_desc_gids.end(), [&](uint32_t a, uint32_t b) {
            if (loaded.scores[a] != loaded.scores[b]) return loaded.scores[a] > loaded.scores[b];
            if (lru_rank[a] != lru_rank[b]) return lru_rank[a] > lru_rank[b];
            return a < b;
        });
        for (size_t j = loaded.lru_order.size(); j-- > 0u;) {
            const uint32_t id = loaded.lru_order[j];
            if (id < num_slots && !seen[id]) {
                seen[id] = 1u;
                out_desc_gids.push_back(id);
            }
        }
        return;
    }

    // Legacy M5LW format: lru_order is coldest -> hottest, so walk backwards.
    out_desc_gids.reserve(loaded.lru_order.size());
    for (size_t j = loaded.lru_order.size(); j-- > 0u;) {
        const uint32_t id = loaded.lru_order[j];
        if (id < num_slots && !seen[id]) {
            seen[id] = 1u;
            out_desc_gids.push_back(id);
        }
    }
}

bool ExpertTierManager::preload_compact_ram_parallel(SafetensorsColdReader& cold_reader,
                                                     const uint32_t* ram_gids,
                                                     uint32_t count,
                                                     uint32_t& out_admitted,
                                                     std::string& err) {
    out_admitted = 0u;
    if (count == 0u) return true;
    if (!cold_reader.is_open() || !ram_gids) {
        err = "ExpertTierManager::preload_compact_ram_parallel: reader not open or null gids";
        return false;
    }
    const uint32_t batch_cap = std::min<uint32_t>(cold_reader.max_batch(), 31u);
    if (batch_cap == 0u) return true;

    const size_t bank_bytes = cold_reader.scratch_per_expert_bytes() * static_cast<size_t>(batch_cap);
    const size_t max_rec = extensa::ops::compact_mxfp4_max_bytes(cfg_.latent_dim, cfg_.inter_dim);
    uint8_t* bank0 = static_cast<uint8_t*>(extensa::compat::aligned_alloc_bytes(4096u, bank_bytes));
    uint8_t* bank1 = static_cast<uint8_t*>(extensa::compat::aligned_alloc_bytes(4096u, bank_bytes));
    struct BankGuard {
        uint8_t* a;
        uint8_t* b;
        ~BankGuard() {
            extensa::compat::aligned_free_bytes(a);
            extensa::compat::aligned_free_bytes(b);
        }
    } bank_guard{bank0, bank1};
    if (!bank0 || !bank1) {
        err = "ExpertTierManager::preload_compact_ram_parallel: failed to allocate aligned banks";
        return false;
    }

    uint8_t* banks[2] = {bank0, bank1};
    std::vector<const uint8_t*> part_ptrs[2];
    std::vector<std::vector<uint8_t>> comp_bufs(batch_cap, std::vector<uint8_t>(max_rec));
    std::vector<size_t> comp_bytes(batch_cap, 0u);

    const uint64_t bytes_before = cold_reader.total_bytes_read();
    uint32_t cur_off = 0u;
    uint32_t cur_cnt = std::min<uint32_t>(batch_cap, count);
    uint32_t cur_bank = 0u;
    if (!cold_reader.read_raw_chunk_into_bank(ram_gids + cur_off, cur_cnt, banks[cur_bank], bank_bytes,
                                              part_ptrs[cur_bank], err)) {
        return false;
    }

    bool arena_full = false;
    while (cur_cnt > 0u) {
        const uint32_t next_off = cur_off + cur_cnt;
        const uint32_t next_cnt = (!arena_full && next_off < count) ? std::min<uint32_t>(batch_cap, count - next_off) : 0u;
        const uint32_t next_bank = cur_bank ^ 1u;

        std::atomic<bool> enc_failed{false};
        const auto& cur_parts = part_ptrs[cur_bank];
        auto encode_one = [&](uint32_t idx) {
            const size_t enc = extensa::ops::compact_mxfp4_encode_parts(
                cur_parts[static_cast<size_t>(idx) * 4u + 0u], cur_parts[static_cast<size_t>(idx) * 4u + 1u],
                cur_parts[static_cast<size_t>(idx) * 4u + 2u], cur_parts[static_cast<size_t>(idx) * 4u + 3u],
                cfg_.latent_dim, cfg_.inter_dim, comp_bufs[idx].data(), comp_bufs[idx].size());
            if (enc == 0u) enc_failed.store(true, std::memory_order_relaxed);
            comp_bytes[idx] = enc;
        };

        bool next_io_ok = true;
        if (next_cnt > 0u) {
            struct AsyncWaitGuard {
                SafetensorsColdReader& r;
                ~AsyncWaitGuard() { r.wait_parallel_async(); }
            };
            cold_reader.launch_parallel_async(cur_cnt, encode_one);
            AsyncWaitGuard wait_guard{cold_reader};
            next_io_ok = cold_reader.read_raw_chunk_into_bank(ram_gids + next_off, next_cnt, banks[next_bank],
                                                              bank_bytes, part_ptrs[next_bank], err);
        } else {
            cold_reader.parallel_for(cur_cnt, encode_one);
        }
        if (!next_io_ok) return false;
        if (enc_failed.load(std::memory_order_relaxed)) {
            err = "ExpertTierManager::preload_compact_ram_parallel: compact encode failed";
            return false;
        }

        for (uint32_t i = 0u; i < cur_cnt; ++i) {
            if (!try_admit_initial_ram(ram_gids[cur_off + i], comp_bufs[i].data(), comp_bytes[i])) {
                arena_full = true;
                break;
            }
            ++out_admitted;
        }
        if (arena_full) break;
        cur_off = next_off;
        cur_cnt = next_cnt;
        cur_bank = next_bank;
    }

    stats_.ssd_bytes_read += (cold_reader.total_bytes_read() - bytes_before);
    return true;
}

bool ExpertTierManager::load_initial_ram_from_parts(uint32_t gid,
                                                    const uint8_t* w1_nib,
                                                    const uint8_t* w1_scale,
                                                    const uint8_t* w2_nib,
                                                    const uint8_t* w2_scale,
                                                    std::string& err) {
    if (gid >= total_experts_ || tier_[gid] != ExpertTier::Ssd) {
        err = "ExpertTierManager::load_initial_ram_from_parts: invalid or already resident gid";
        return false;
    }
    const size_t enc = extensa::ops::compact_mxfp4_encode_parts(
        w1_nib, w1_scale, w2_nib, w2_scale, cfg_.latent_dim, cfg_.inter_dim,
        encode_buf_.data(), encode_buf_.size());
    if (enc == 0u) {
        err = "ExpertTierManager: compact encode failed";
        return false;
    }
    const uint32_t h = admit_compact_to_ram(gid, encode_buf_.data(), enc);
    if (h == CompactRamArena::kInvalidSlot) {
        err = "ExpertTierManager: CompactRamArena capacity exhausted";
        return false;
    }
    return true;
}

bool ExpertTierManager::load_initial_ram_from_raw(uint32_t gid, const uint8_t* raw_canonical, std::string& err) {
    if (gid >= total_experts_ || tier_[gid] != ExpertTier::Ssd) {
        err = "ExpertTierManager::load_initial_ram_from_raw: invalid or already resident gid";
        return false;
    }
    const size_t enc = extensa::ops::compact_mxfp4_encode(
        raw_canonical, cfg_.latent_dim, cfg_.inter_dim, encode_buf_.data(), encode_buf_.size());
    if (enc == 0u) {
        err = "ExpertTierManager: compact encode failed";
        return false;
    }
    const uint32_t h = admit_compact_to_ram(gid, encode_buf_.data(), enc);
    if (h == CompactRamArena::kInvalidSlot) {
        err = "ExpertTierManager: CompactRamArena capacity exhausted";
        return false;
    }
    return true;
}

void ExpertTierManager::begin_round(uint32_t round_id) noexcept {
    current_round_ = round_id;
    vram_policy_.inv_decay *= decay_step_;
    vram_policy_.maybe_rescale_decay();
}

void ExpertTierManager::bump_lrfu(uint32_t gid) noexcept {
    vram_policy_.expert_lrfu[gid] += static_cast<float>(vram_policy_.inv_decay);
    gid_last_hit_round_[gid] = current_round_;
    session_hits_[gid] += 1.0;
    session_hits_sum_ += 1.0;
    if (conv_seen_[gid] == 0u) {
        conv_seen_[gid] = 1u;
        conv_hits_[gid]++;
    }
}

void ExpertTierManager::quiesce_warm_list() noexcept {
    if (warm_list_dirty_ && warm_quiesce_fn_) {
        warm_quiesce_fn_(warm_quiesce_ctx_);
        warm_list_dirty_ = false;
    }
}

void ExpertTierManager::classify_layer_picks(uint32_t layer,
                                             const int32_t* expert_ids,
                                             uint32_t num_picks,
                                             std::vector<RouteHit>& out_vram_hits,
                                             std::vector<RouteHit>& out_ram_hits,
                                             std::vector<RouteHit>& out_ssd_misses) {
    out_vram_hits.clear();
    out_ram_hits.clear();
    out_ssd_misses.clear();
    for (uint32_t i = 0u; i < num_picks; ++i) {
        const int32_t eid = expert_ids[i];
        if (eid < 0 || static_cast<uint32_t>(eid) >= cfg_.geom.experts_per_layer) continue;
        const uint32_t gid = cfg_.geom.gid(layer, static_cast<uint32_t>(eid));
        bump_lrfu(gid);

        switch (tier_[gid]) {
            case ExpertTier::Vram: {
                const uint32_t slot = static_cast<uint32_t>(vram_slot_[gid]);
                if (!vram_pinned_[gid]) {
                    vram_policy_.touch_slot_round(slot, current_round_);
                    vram_policy_.update(slot, vram_slot_to_gid_, vram_policy_.expert_lrfu);
                }
                out_vram_hits.push_back(RouteHit{gid, slot, i});
                ++stats_.vram_hits;
                break;
            }
            case ExpertTier::Ram: {
                out_ram_hits.push_back(RouteHit{gid, ram_handle_[gid], i});
                ++stats_.ram_hits;
                break;
            }
            case ExpertTier::Ssd: {
                out_ssd_misses.push_back(RouteHit{gid, CompactRamArena::kInvalidSlot, i});
                ++stats_.ssd_misses;
                break;
            }
        }
    }
}

bool ExpertTierManager::evict_specific_ram_gid(uint32_t victim_gid) {
    if (victim_gid >= total_experts_ || tier_[victim_gid] != ExpertTier::Ram) return false;
    const int32_t rpos = gid_to_ram_pos_[victim_gid];
    if (rpos < 0 || static_cast<size_t>(rpos) >= ram_resident_gids_.size()) return false;

    quiesce_warm_list();
    ram_arena_.free_slot(ram_handle_[victim_gid]);
    ram_handle_[victim_gid] = CompactRamArena::kInvalidSlot;
    tier_[victim_gid] = ExpertTier::Ssd;

    const uint32_t last_gid = ram_resident_gids_.back();
    ram_resident_gids_[static_cast<size_t>(rpos)] = last_gid;
    gid_to_ram_pos_[last_gid] = rpos;
    ram_resident_gids_.pop_back();
    gid_to_ram_pos_[victim_gid] = -1;
    ++stats_.ram_evictions;
    return true;
}

size_t ExpertTierManager::find_ram_victim_pos(uint32_t min_class,
                                              bool allow_locked_fallback,
                                              std::span<const uint32_t> protected_gids) const {
    if (ram_resident_gids_.empty()) return 0u;
    const size_t n = ram_resident_gids_.size();
    const size_t start = ram_victim_cursor_ % n;

    auto is_protected = [&](uint32_t g) -> bool {
        for (uint32_t pg : protected_gids) {
            if (pg == g) return true;
        }
        return false;
    };

    // Exact tiered victim selection (eliminates 64-sample blind spots that evicted hot experts
    // while thousands of cold never-hit slots existed in >= min_class):
    //   Fast path (~20 ns): return immediately on the FIRST unlocked 100%-cold expert
    //   (`last_hit_round == 0 && lrfu <= 0`) starting from rotating cursor `ram_victim_cursor_`.
    //   Fallback (~3 us for 6K slots): exact global minimum LRFU across all entries in >= min_class.
    size_t best_pos = n;
    uint32_t best_tier = 3u;
    float best_score = 1e38f;
    for (size_t k = 0u; k < n; ++k) {
        const size_t pos = (start + k < n) ? (start + k) : (start + k - n);
        const uint32_t g = ram_resident_gids_[pos];
        if (min_class > 0u && CompactRamArena::handle_size_class(ram_handle_[g]) < min_class) {
            continue;
        }
        if (!protected_gids.empty() && is_protected(g)) {
            continue;
        }
        const uint32_t last_r = gid_last_hit_round_[g];
        uint32_t tier = 0u;
        if (is_slot_victim_locked(last_r, current_round_, cfg_.victim_lock_rounds)) {
            if (!allow_locked_fallback) continue;
            tier = (current_round_ > 0u && last_r == current_round_) ? 2u : 1u;
        }
        const float sc = vram_policy_.expert_lrfu[g];
        if (tier == 0u && last_r == 0u && sc <= 0.0f) {
            ram_victim_cursor_ = (pos + 1u < n) ? (pos + 1u) : 0u;
            return pos;
        }
        if (tier < best_tier || (tier == best_tier && sc < best_score)) {
            best_tier = tier;
            best_score = sc;
            best_pos = pos;
        }
    }
    if (best_pos < n) {
        ram_victim_cursor_ = (best_pos + 1u < n) ? (best_pos + 1u) : 0u;
    }
    return best_pos;
}

bool ExpertTierManager::evict_one_ram_victim(uint32_t min_class,
                                             bool allow_locked_fallback,
                                             std::span<const uint32_t> protected_gids) {
    if (ram_resident_gids_.empty()) return false;
    const size_t victim_pos = find_ram_victim_pos(min_class, allow_locked_fallback, protected_gids);
    if (victim_pos >= ram_resident_gids_.size()) return false;
    return evict_specific_ram_gid(ram_resident_gids_[victim_pos]);
}

uint32_t ExpertTierManager::admit_compact_to_ram(uint32_t gid,
                                                 const uint8_t* compact_rec,
                                                 size_t compact_bytes,
                                                 std::span<const uint32_t> protected_gids) {
    if (gid >= total_experts_ || !compact_rec || compact_bytes == 0u) return CompactRamArena::kInvalidSlot;
    if (tier_[gid] == ExpertTier::Ram) return ram_handle_[gid];
    if (tier_[gid] == ExpertTier::Vram) return CompactRamArena::kInvalidSlot;  // Exclusive invariant!

    const uint32_t base_cls = ram_arena_.class_for_bytes(compact_bytes);
    if (base_cls >= CompactRamArena::kNumClasses) return CompactRamArena::kInvalidSlot;

    // First try exact `base_cls` allocation (or growing `base_cls`) WITHOUT stealing free slots
    // from larger classes (`> base_cls`), preventing small experts from starving high-class slots.
    uint32_t handle = ram_arena_.allocate_and_copy(compact_rec, compact_bytes, gid,
                                                   /*allow_larger_class_borrow=*/false);
    if (handle == CompactRamArena::kInvalidSlot) {
        size_t cand_pos = ram_resident_gids_.size();
        bool cand_is_warm = false;
        float cand_lrfu = 0.0f;
        if (ram_arena_.has_capacity_in_or_above(base_cls)) {
            cand_pos = find_ram_victim_pos(base_cls, /*allow_locked_fallback=*/false, protected_gids);
            if (cand_pos < ram_resident_gids_.size()) {
                const uint32_t vg = ram_resident_gids_[cand_pos];
                cand_lrfu = vram_policy_.expert_lrfu[vg];
                cand_is_warm = (gid_last_hit_round_[vg] > 0u && cand_lrfu > 0.0f);
            }
        }

        // Fast path: if a 100%-cold unlocked victim exists right inside `>= base_cls`, evict it
        // immediately (0 warm loss, 0 chunk churn) before borrowing larger classes or compacting.
        if (!cand_is_warm && cand_pos < ram_resident_gids_.size()) {
            if (evict_specific_ram_gid(ram_resident_gids_[cand_pos])) {
                handle = ram_arena_.allocate_and_copy(compact_rec, compact_bytes, gid,
                                                      /*allow_larger_class_borrow=*/true);
            }
        }

        // Case 0: If `>= base_cls` only holds WARM experts (or has 0 chunks), try warm-preserving
        // chunk coalescing / migration from `< base_cls` so cold/stale smaller-class slots convert
        // dynamically into `base_cls` capacity with ZERO warm experts evicted!
        if (handle == CompactRamArena::kInvalidSlot &&
            (cand_is_warm || !ram_arena_.has_capacity_in_or_above(base_cls)) && base_cls > 0u) {
            const uint64_t need_bytes = ram_arena_.min_chunk_bytes_for_class(base_cls);
            if (ram_arena_.budget_bytes() >= need_bytes) {
                const float ref_lrfu = cand_is_warm ? cand_lrfu : 1e30f;
                for (int attempt = 0; attempt < 4 && handle == CompactRamArena::kInvalidSlot; ++attempt) {
                    if (ram_arena_.allocated_bytes() + need_bytes > ram_arena_.budget_bytes()) {
                        const uint64_t deficit =
                            (ram_arena_.allocated_bytes() + need_bytes) - ram_arena_.budget_bytes();
                        ram_arena_.reclaim_empty_chunks(deficit);
                    }
                    if (ram_arena_.allocated_bytes() + need_bytes <= ram_arena_.budget_bytes()) {
                        handle = ram_arena_.allocate_and_copy(compact_rec, compact_bytes, gid,
                                                              /*allow_larger_class_borrow=*/false);
                        break;
                    }
                    if (!ram_arena_.plan_warm_preserving_reclaim(
                            base_cls, ref_lrfu, vram_policy_.expert_lrfu, gid_last_hit_round_,
                            current_round_, cfg_.victim_lock_rounds, protected_gids, warm_reclaim_plan_)) {
                        break;
                    }

                    if (warm_reclaim_plan_.same_class_relocate) {
                        // Evict ONLY cold/stale experts, relocate the chunk's warm residents into
                        // other chunks of the exact same class (0 padding waste, 0 warm loss),
                        // then reclaim the emptied chunk!
                        for (uint32_t eg : warm_reclaim_plan_.evict_gids) {
                            evict_specific_ram_gid(eg);
                        }
                        bool reloc_ok = true;
                        for (uint32_t wg : warm_reclaim_plan_.keep_gids) {
                            if (tier_[wg] != ExpertTier::Ram) continue;
                            quiesce_warm_list();
                            const uint32_t nh = ram_arena_.relocate_slot_within_class(
                                ram_handle_[wg], warm_reclaim_plan_.src_chunk);
                            if (nh == CompactRamArena::kInvalidSlot) {
                                reloc_ok = false;
                                break;
                            }
                            ram_handle_[wg] = nh;
                        }
                        if (!reloc_ok) break;
                        const uint64_t post_def =
                            (ram_arena_.allocated_bytes() + need_bytes > ram_arena_.budget_bytes())
                                ? ((ram_arena_.allocated_bytes() + need_bytes) - ram_arena_.budget_bytes())
                                : 0ull;
                        if (post_def > 0ull) ram_arena_.reclaim_empty_chunks(post_def);
                        handle = ram_arena_.allocate_and_copy(compact_rec, compact_bytes, gid,
                                                              /*allow_larger_class_borrow=*/false);
                    } else {
                        // Single-chunk up-migration: save <= 3 warm experts, free chunk, grow
                        // `base_cls`, admit `gid`, and immediately re-admit the saved warm experts!
                        struct SavedWarm {
                            uint32_t gid;
                            size_t bytes;
                        };
                        std::array<SavedWarm, 4u> saved{};
                        uint32_t saved_cnt = 0u;
                        if (migrate_bufs_.size() < warm_reclaim_plan_.keep_gids.size()) {
                            migrate_bufs_.resize(warm_reclaim_plan_.keep_gids.size());
                        }
                        for (uint32_t wg : warm_reclaim_plan_.keep_gids) {
                            if (saved_cnt >= saved.size() || tier_[wg] != ExpertTier::Ram) continue;
                            const uint32_t h = ram_handle_[wg];
                            const uint8_t* ptr = ram_arena_.record_ptr(h);
                            const size_t pb = ram_arena_.record_payload_bytes(h);
                            if (!ptr || pb == 0u) continue;
                            auto& buf = migrate_bufs_[saved_cnt];
                            if (buf.size() < pb) buf.resize(pb);
                            std::memcpy(buf.data(), ptr, pb);
                            saved[saved_cnt++] = SavedWarm{wg, pb};
                        }
                        for (uint32_t eg : warm_reclaim_plan_.evict_gids) {
                            evict_specific_ram_gid(eg);
                        }
                        for (uint32_t si = 0u; si < saved_cnt; ++si) {
                            if (evict_specific_ram_gid(saved[si].gid) && stats_.ram_evictions > 0ull) {
                                --stats_.ram_evictions;  // Relocated, not evicted!
                            }
                        }
                        const uint64_t need_all = std::max<uint64_t>(
                            need_bytes,
                            align_up_sz(static_cast<size_t>(saved_cnt + 1u) * ram_arena_.class_slot_bytes(base_cls),
                                        4096u));
                        const uint64_t post_def =
                            (ram_arena_.allocated_bytes() + need_all > ram_arena_.budget_bytes())
                                ? ((ram_arena_.allocated_bytes() + need_all) - ram_arena_.budget_bytes())
                                : 0ull;
                        if (post_def > 0ull) ram_arena_.reclaim_empty_chunks(post_def);
                        handle = ram_arena_.allocate_and_copy(compact_rec, compact_bytes, gid,
                                                              /*allow_larger_class_borrow=*/false);
                        for (uint32_t si = 0u; si < saved_cnt; ++si) {
                            const uint32_t wg = saved[si].gid;
                            const uint32_t nh = ram_arena_.allocate_and_copy(
                                migrate_bufs_[si].data(), saved[si].bytes, wg,
                                /*allow_larger_class_borrow=*/true);
                            if (nh != CompactRamArena::kInvalidSlot) {
                                tier_[wg] = ExpertTier::Ram;
                                ram_handle_[wg] = nh;
                                gid_to_ram_pos_[wg] = static_cast<int32_t>(ram_resident_gids_.size());
                                ram_resident_gids_.push_back(wg);
                            } else {
                                ++stats_.ram_evictions;
                            }
                        }
                        break;
                    }
                }
            }
        }

        // Case 1a: If a free slot already sits idle in a larger class (`> base_cls`, e.g. freed by
        // a VRAM promotion), reuse it BEFORE evicting any warm resident.
        if (handle == CompactRamArena::kInvalidSlot) {
            handle = ram_arena_.allocate_and_copy(compact_rec, compact_bytes, gid,
                                                  /*allow_larger_class_borrow=*/true);
        }

        // Case 1b: Evict the coldest UNLOCKED non-protected victim from classes >= base_cls.
        if (handle == CompactRamArena::kInvalidSlot && ram_arena_.has_capacity_in_or_above(base_cls)) {
            if (evict_one_ram_victim(base_cls, /*allow_locked_fallback=*/false, protected_gids)) {
                handle = ram_arena_.allocate_and_copy(compact_rec, compact_bytes, gid,
                                                      /*allow_larger_class_borrow=*/true);
            }
        }
    }
    if (handle == CompactRamArena::kInvalidSlot) {
        // Case 2: Drain whole smaller-class chunk(s) (< base_cls, skipping chunks with protected_gids)
        // and reclaim their backing memory so `base_cls` can grow without starvation/deadlock.
        const uint64_t need_bytes = ram_arena_.min_chunk_bytes_for_class(base_cls);
        if (ram_arena_.budget_bytes() >= need_bytes) {
            while (ram_arena_.allocated_bytes() + need_bytes > ram_arena_.budget_bytes()) {
                const uint64_t deficit = (ram_arena_.allocated_bytes() + need_bytes) - ram_arena_.budget_bytes();
                ram_arena_.reclaim_empty_chunks(deficit);
                if (ram_arena_.allocated_bytes() + need_bytes <= ram_arena_.budget_bytes()) break;
                if (!ram_arena_.pick_drain_chunk(base_cls, drain_gids_,
                                                 gid_last_hit_round_, current_round_, cfg_.victim_lock_rounds,
                                                 protected_gids)) {
                    break;
                }
                for (uint32_t dg : drain_gids_) {
                    evict_specific_ram_gid(dg);
                }
                const uint64_t post_deficit =
                    (ram_arena_.allocated_bytes() + need_bytes > ram_arena_.budget_bytes())
                        ? ((ram_arena_.allocated_bytes() + need_bytes) - ram_arena_.budget_bytes())
                        : 0ull;
                if (post_deficit > 0ull) ram_arena_.reclaim_empty_chunks(post_deficit);
            }
            handle = ram_arena_.allocate_and_copy(compact_rec, compact_bytes, gid);
        }
    }
    if (handle == CompactRamArena::kInvalidSlot) {
        // Case 3: Last resort — allow evicting a locked non-protected resident in classes >= base_cls
        // (strictly preferring earlier rounds over current-round experts, never evicting `protected_gids`).
        if (ram_arena_.has_capacity_in_or_above(base_cls)) {
            if (evict_one_ram_victim(base_cls, /*allow_locked_fallback=*/true, protected_gids)) {
                handle = ram_arena_.allocate_and_copy(compact_rec, compact_bytes, gid);
            }
        }
    }
    if (handle == CompactRamArena::kInvalidSlot) return CompactRamArena::kInvalidSlot;

    tier_[gid] = ExpertTier::Ram;
    ram_handle_[gid] = handle;
    gid_to_ram_pos_[gid] = static_cast<int32_t>(ram_resident_gids_.size());
    ram_resident_gids_.push_back(gid);
    return handle;
}

bool ExpertTierManager::fetch_and_admit_cold_misses(SafetensorsColdReader& cold_reader,
                                                    const uint32_t* miss_gids,
                                                    uint32_t count,
                                                    std::vector<uint32_t>& out_ram_handles,
                                                    std::string& err) {
    out_ram_handles.assign(count, CompactRamArena::kInvalidSlot);
    if (count == 0u) return true;

    // Deduplicate cold SSD gids in this batch so each missing expert is fetched ONCE.
    miss_unique_gids_.clear();
    miss_map_idx_.assign(count, 0u);
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t g = miss_gids[i];
        if (g >= total_experts_) {
            err = "ExpertTierManager::fetch_and_admit_cold_misses: gid out of range";
            return false;
        }
        gid_last_hit_round_[g] = current_round_;
        if (tier_[g] == ExpertTier::Ram) {
            miss_map_idx_[i] = UINT32_MAX;
            continue;
        }
        uint32_t u = static_cast<uint32_t>(miss_unique_gids_.size());
        for (uint32_t j = 0u; j < miss_unique_gids_.size(); ++j) {
            if (miss_unique_gids_[j] == g) {
                u = j;
                break;
            }
        }
        if (u == miss_unique_gids_.size()) miss_unique_gids_.push_back(g);
        miss_map_idx_[i] = u;
    }

    if (!miss_unique_gids_.empty()) {
        const size_t max_rec = extensa::ops::compact_mxfp4_max_bytes(cfg_.latent_dim, cfg_.inter_dim);
        if (batch_encode_bufs_.size() < miss_unique_gids_.size()) {
            batch_encode_bufs_.resize(miss_unique_gids_.size());
        }
        miss_dst_ptrs_.resize(miss_unique_gids_.size());
        for (size_t i = 0u; i < miss_unique_gids_.size(); ++i) {
            if (batch_encode_bufs_[i].size() < max_rec) batch_encode_bufs_[i].resize(max_rec);
            miss_dst_ptrs_[i] = batch_encode_bufs_[i].data();
        }
        miss_enc_bytes_.assign(miss_unique_gids_.size(), 0u);

        const uint64_t bytes_before = cold_reader.total_bytes_read();
        if (!cold_reader.fetch_and_compact_batch(miss_unique_gids_.data(),
                                                 static_cast<uint32_t>(miss_unique_gids_.size()),
                                                 miss_dst_ptrs_.data(), max_rec, miss_enc_bytes_.data(), err)) {
            return false;
        }
        stats_.ssd_bytes_read += (cold_reader.total_bytes_read() - bytes_before);

        const std::span<const uint32_t> batch_protected(miss_unique_gids_.data(), miss_unique_gids_.size());
        for (size_t i = 0u; i < miss_unique_gids_.size(); ++i) {
            const uint32_t h = admit_compact_to_ram(miss_unique_gids_[i], miss_dst_ptrs_[i], miss_enc_bytes_[i],
                                                    batch_protected);
            if (h == CompactRamArena::kInvalidSlot) {
                err = "ExpertTierManager: failed to admit cold miss into CompactRamArena";
                return false;
            }
        }
    }
    // Populate live RAM handles after the whole batch lands so chunk reclamation during admission
    // can never leave a stale or reclaimed handle in out_ram_handles.
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t g = miss_gids[i];
        if (tier_[g] != ExpertTier::Ram || ram_handle_[g] == CompactRamArena::kInvalidSlot) {
            err = "ExpertTierManager: RAM arena too small to keep concurrent cold-miss batch resident";
            return false;
        }
        out_ram_handles[i] = ram_handle_[g];
    }
    return true;
}

void ExpertTierManager::plan_tail_promotions(uint32_t ssd_loads_this_round, std::vector<PromotionMove>& out_moves) {
    out_moves.clear();
    const uint32_t active_slots = active_vram_slots();
    if (active_slots == 0u || vacated_vram_count_ > 0u || ram_resident_gids_.empty()) return;

    const uint32_t budget = (ssd_loads_this_round > cfg_.burst_ssd_threshold)
                                ? cfg_.burst_promote_moves
                                : cfg_.steady_promote_moves;
    if (budget == 0u) return;

    // Pick top-`budget` hottest RAM residents (partial selection, zero hot-path allocations),
    // and detect whether RAM still holds any 100%-cold never-hit startup slots.
    promo_cands_.clear();
    bool ram_has_cold_resident = false;
    for (uint32_t g : ram_resident_gids_) {
        const float sc = vram_policy_.expert_lrfu[g];
        if (gid_last_hit_round_[g] == 0u || sc <= 0.0f) {
            ram_has_cold_resident = true;
        }
        if (sc > 0.0f) promo_cands_.push_back(PromoCand{g, sc});
    }
    if (promo_cands_.empty()) return;
    const size_t k = std::min<size_t>(budget, promo_cands_.size());
    std::partial_sort(promo_cands_.begin(), promo_cands_.begin() + static_cast<std::ptrdiff_t>(k),
                      promo_cands_.end(),
                      [](const PromoCand& a, const PromoCand& b) { return a.score > b.score; });

    // Check empty VRAM slots first (strictly inside active_slots, excluding KV-carved tail),
    // then lowest-LRFU unlocked VRAM victims with hysteresis.
    promo_empty_slots_.clear();
    for (uint32_t s = 0u; s < active_slots && promo_empty_slots_.size() < k; ++s) {
        if (vram_slot_to_gid_[s] < 0) promo_empty_slots_.push_back(s);
    }

    promo_popped_victims_.clear();
    for (size_t i = 0u; i < k; ++i) {
        const uint32_t pgid = promo_cands_[i].gid;
        if (!promo_empty_slots_.empty()) {
            const uint32_t slot = promo_empty_slots_.back();
            promo_empty_slots_.pop_back();
            out_moves.push_back(PromotionMove{pgid, slot, -1, ram_handle_[pgid], false});
            continue;
        }
        const int32_t victim_slot = vram_policy_.pop_victim_with_lock(
            promo_cands_[i].score, current_round_, cfg_.promote_hysteresis,
            vram_slot_to_gid_, vram_policy_.expert_lrfu);
        if (victim_slot < 0) break;
        promo_popped_victims_.push_back(static_cast<uint32_t>(victim_slot));
        const int32_t ev_gid = vram_slot_to_gid_[static_cast<size_t>(victim_slot)];
        bool demote_to_ram = !demote_to_ssd_;
        if (!demote_to_ram && ev_gid >= 0) {
            const uint32_t ev_u = static_cast<uint32_t>(ev_gid);
            const float ev_score = vram_policy_.expert_lrfu[ev_u];
            // Only preserve actively-used VRAM victims in CompactRamArena while RAM STILL holds
            // 100%-cold never-hit startup experts; once RAM is warm, drop cleanly to SSD so
            // `launch_tail_promotions_async()` runs fully overlapped with 0 D2H/encode stall and
            // never displaces warm RAM residents in other size classes!
            if (ram_has_cold_resident && gid_last_hit_round_[ev_u] > 0u && ev_score > 0.0f) {
                demote_to_ram = true;
            }
        }
        out_moves.push_back(PromotionMove{
            pgid, static_cast<uint32_t>(victim_slot), ev_gid, ram_handle_[pgid], demote_to_ram});
    }
    // Restore popped victim slots back to the heap until commit_promotion() actually commits the swap!
    for (uint32_t vs : promo_popped_victims_) {
        vram_policy_.push(vs, vram_slot_to_gid_, vram_policy_.expert_lrfu);
    }
}

bool ExpertTierManager::commit_promotion(const PromotionMove& move,
                                         const uint8_t* evicted_compact_rec,
                                         size_t evicted_compact_bytes,
                                         std::span<const uint32_t> protected_gids) {
    if (move.promote_gid >= total_experts_ || move.vram_slot >= active_vram_slots()) return false;
    if (tier_[move.promote_gid] != ExpertTier::Ram) return false;
    const int32_t cur_ev = vram_slot_to_gid_[move.vram_slot];
    if (cur_ev >= 0 && vram_pinned_[static_cast<uint32_t>(cur_ev)]) return false;

    // 1. Remove promoted expert from CompactRamArena FIRST (frees space if evict_gid returns to RAM!).
    quiesce_warm_list();
    const uint32_t old_handle = ram_handle_[move.promote_gid];
    ram_arena_.free_slot(old_handle);
    ram_handle_[move.promote_gid] = CompactRamArena::kInvalidSlot;
    const int32_t rpos = gid_to_ram_pos_[move.promote_gid];
    if (rpos >= 0) {
        const uint32_t last_gid = ram_resident_gids_.back();
        ram_resident_gids_[static_cast<size_t>(rpos)] = last_gid;
        gid_to_ram_pos_[last_gid] = rpos;
        ram_resident_gids_.pop_back();
        gid_to_ram_pos_[move.promote_gid] = -1;
    }

    // 2. Evict existing occupant of `move.vram_slot` (if any).
    if (cur_ev >= 0) {
        const uint32_t ev_gid = static_cast<uint32_t>(cur_ev);
        vram_policy_.remove(move.vram_slot, vram_slot_to_gid_, vram_policy_.expert_lrfu);
        vram_slot_[ev_gid] = -1;
        vram_slot_to_gid_[move.vram_slot] = -1;
        tier_[ev_gid] = ExpertTier::Ssd;
        --vram_resident_;

        if (move.demote_evicted_to_ram && evicted_compact_rec && evicted_compact_bytes > 0u) {
            if (admit_compact_to_ram(ev_gid, evicted_compact_rec, evicted_compact_bytes, protected_gids) !=
                CompactRamArena::kInvalidSlot) {
                ++stats_.vram_demotions_ram;
            } else {
                ++stats_.vram_demotions_ssd;
            }
        } else {
            ++stats_.vram_demotions_ssd;
        }
    }

    // 3. Bind promoted expert to VRAM slot exclusively.
    tier_[move.promote_gid] = ExpertTier::Vram;
    vram_slot_[move.promote_gid] = static_cast<int32_t>(move.vram_slot);
    vram_slot_to_gid_[move.vram_slot] = static_cast<int32_t>(move.promote_gid);
    ++vram_resident_;
    vram_policy_.touch_slot_round(move.vram_slot, current_round_);
    vram_policy_.push(move.vram_slot, vram_slot_to_gid_, vram_policy_.expert_lrfu);
    ++stats_.vram_promotions;
    return true;
}

uint32_t ExpertTierManager::vacate_vram_prefix(uint32_t count, bool vacate_drop) {
    if (vacated_vram_count_ > 0u) return vacated_vram_count_;
    cancel_and_drain_l3_lookahead();
    const uint32_t active = active_vram_slots();
    // Skip any contiguous pinned slots at the VRAM prefix [0 .. start) so pinned slots stay intact
    // while elastic KV carving keeps ownership of the unpinned VRAM tail.
    uint32_t start = 0u;
    while (start < active) {
        const int32_t g = vram_slot_to_gid_[start];
        if (g >= 0 && vram_pinned_[static_cast<uint32_t>(g)] != 0u) {
            ++start;
        } else {
            break;
        }
    }
    const uint32_t limit = std::min(start + count, active);
    vacated_prior_gids_.clear();
    uint32_t vacated = 0u;

    for (uint32_t s = start; s < limit; ++s) {
        const int32_t g = vram_slot_to_gid_[s];
        if (g >= 0) {
            const uint32_t gid = static_cast<uint32_t>(g);
            if (vram_pinned_[gid]) break;  // Stop before any pinned slot!
            vram_policy_.remove(s, vram_slot_to_gid_, vram_policy_.expert_lrfu);
            vram_slot_[gid] = -1;
            vram_slot_to_gid_[s] = -1;
            tier_[gid] = ExpertTier::Ssd;  // vacate_drop=true: 0 D2H traffic!
            --vram_resident_;
            if (vacate_drop) ++stats_.vram_demotions_ssd;
            vacated_prior_gids_.push_back(gid);
        }
        ++vacated;
    }
    vacated_vram_start_ = start;
    vacated_vram_count_ = vacated;
    return vacated;
}

uint32_t ExpertTierManager::expand_vacated_vram_prefix(uint32_t count, bool vacate_drop) {
    if (vacated_vram_count_ == 0u) return vacate_vram_prefix(count, vacate_drop);
    if (vacated_vram_count_ >= count) return vacated_vram_count_;
    cancel_and_drain_l3_lookahead();
    const uint32_t active = active_vram_slots();
    const uint32_t cur_end = std::min(vacated_vram_start_ + vacated_vram_count_, active);
    const uint32_t limit = std::min(vacated_vram_start_ + count, active);
    uint32_t added = 0u;
    for (uint32_t s = cur_end; s < limit; ++s) {
        const int32_t g = vram_slot_to_gid_[s];
        if (g >= 0) {
            const uint32_t gid = static_cast<uint32_t>(g);
            if (vram_pinned_[gid]) break;  // Stop before any pinned slot!
            vram_policy_.remove(s, vram_slot_to_gid_, vram_policy_.expert_lrfu);
            vram_slot_[gid] = -1;
            vram_slot_to_gid_[s] = -1;
            tier_[gid] = ExpertTier::Ssd;  // vacate_drop=true: 0 D2H traffic!
            --vram_resident_;
            if (vacate_drop) ++stats_.vram_demotions_ssd;
            vacated_prior_gids_.push_back(gid);
        }
        ++added;
    }
    vacated_vram_count_ += added;
    return vacated_vram_count_;
}

void ExpertTierManager::plan_post_ingest_refill(std::span<const uint32_t> prompt_hit_counts,
                                                uint32_t max_ssd_reads,
                                                std::vector<PostIngestRefillItem>& out_plan) {
    out_plan.clear();
    if (vacated_vram_count_ == 0u) return;

    struct Ranked {
        uint32_t gid;
        double score;
        bool in_ram;
    };
    std::vector<Ranked> pool;
    pool.reserve(total_experts_);
    for (uint32_t g = 0u; g < total_experts_; ++g) {
        if (tier_[g] == ExpertTier::Vram) continue;
        const uint32_t ph = (g < prompt_hit_counts.size()) ? prompt_hit_counts[g] : 0u;
        const double lrfu = static_cast<double>(vram_policy_.expert_lrfu[g]);
        const double sc = static_cast<double>(ph) * 100.0 + lrfu;
        if (sc > 0.0 || tier_[g] == ExpertTier::Ram) {
            pool.push_back(Ranked{g, sc, tier_[g] == ExpertTier::Ram});
        }
    }
    std::sort(pool.begin(), pool.end(), [](const Ranked& a, const Ranked& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.in_ram && !b.in_ram;
    });

    const uint32_t slot_end = std::min<uint32_t>(vacated_vram_start_ + vacated_vram_count_, active_vram_slots());
    uint32_t slot = vacated_vram_start_;
    uint32_t ssd_used = 0u;
    // Pass 1: assign top-ranked experts respecting `max_ssd_reads` cap (so TTFT stays fast!).
    for (const Ranked& r : pool) {
        while (slot < slot_end && vram_slot_to_gid_[slot] >= 0) ++slot;
        if (slot >= slot_end) break;
        if (!r.in_ram) {
            if (ssd_used >= max_ssd_reads) continue;
            ++ssd_used;
        }
        out_plan.push_back(PostIngestRefillItem{
            r.gid, slot, r.in_ram, r.in_ram ? ram_handle_[r.gid] : CompactRamArena::kInvalidSlot});
        ++slot;
    }
}

bool ExpertTierManager::commit_post_ingest_refill(const PostIngestRefillItem& item) {
    if (item.gid >= total_experts_ || item.vram_slot >= active_vram_slots()) return false;
    if (vram_slot_to_gid_[item.vram_slot] >= 0 || tier_[item.gid] == ExpertTier::Vram) return false;

    if (tier_[item.gid] == ExpertTier::Ram) {
        quiesce_warm_list();
        ram_arena_.free_slot(ram_handle_[item.gid]);
        ram_handle_[item.gid] = CompactRamArena::kInvalidSlot;
        const int32_t rpos = gid_to_ram_pos_[item.gid];
        if (rpos >= 0) {
            const uint32_t last_gid = ram_resident_gids_.back();
            ram_resident_gids_[static_cast<size_t>(rpos)] = last_gid;
            gid_to_ram_pos_[last_gid] = rpos;
            ram_resident_gids_.pop_back();
            gid_to_ram_pos_[item.gid] = -1;
        }
    }

    tier_[item.gid] = ExpertTier::Vram;
    vram_slot_[item.gid] = static_cast<int32_t>(item.vram_slot);
    vram_slot_to_gid_[item.vram_slot] = static_cast<int32_t>(item.gid);
    ++vram_resident_;
    vram_policy_.touch_slot_round(item.vram_slot, current_round_);
    vram_policy_.push(item.vram_slot, vram_slot_to_gid_, vram_policy_.expert_lrfu);
    return true;
}

void ExpertTierManager::finish_post_ingest_refill() noexcept {
    vacated_vram_start_ = 0u;
    vacated_vram_count_ = 0u;
    refill_ssd_cap_override_ = UINT32_MAX;
    vacated_prior_gids_.clear();
}

void ExpertTierManager::configure_lookahead(const LookaheadConfig& lcfg) noexcept {
    lookahead_cfg_ = lcfg;
    if (lookahead_cfg_.mode == LookaheadMode::Off) {
        l3_active_ = false;
    } else if (lookahead_cfg_.mode == LookaheadMode::ForceOn) {
        l3_active_ = true;
    } else {
        l3_active_ = false;
    }
    ssd_miss_ema_ = 0.0f;
    lookahead_rounds_observed_ = 0u;
}

bool ExpertTierManager::init_l3_lookahead_prefetcher(const SafetensorsColdReader& cold_reader, std::string& err) {
    stop_l3_lookahead_prefetcher();
    if (lookahead_cfg_.mode == LookaheadMode::Off) return true;
    auto worker = std::make_unique<AsyncLookaheadWorker>();
    if (!worker->init(cold_reader, lookahead_cfg_.max_l3_batch, err)) {
        return false;
    }
    l3_worker_ = std::move(worker);
    return true;
}

void ExpertTierManager::stop_l3_lookahead_prefetcher() noexcept {
    if (l3_worker_) {
        l3_worker_->shutdown();
        l3_worker_.reset();
    }
}

void ExpertTierManager::observe_round_ssd_misses(uint32_t ssd_misses, uint32_t tokens) noexcept {
    const uint32_t denom = std::max<uint32_t>(1u, tokens);
    const float rate = static_cast<float>(ssd_misses) / static_cast<float>(denom);
    const float alpha = std::clamp(lookahead_cfg_.ema_alpha, 0.01f, 1.0f);
    if (lookahead_rounds_observed_ == 0u) {
        ssd_miss_ema_ = rate;
    } else {
        ssd_miss_ema_ = (1.0f - alpha) * ssd_miss_ema_ + alpha * rate;
    }
    ++lookahead_rounds_observed_;

    if (lookahead_cfg_.mode == LookaheadMode::Off) {
        l3_active_ = false;
        return;
    }
    if (lookahead_cfg_.mode == LookaheadMode::ForceOn) {
        l3_active_ = true;
        return;
    }
    // Hysteresis gate: ON strictly > 5.0 SSD misses/tok, OFF strictly < 3.0 SSD misses/tok.
    if (!l3_active_ && ssd_miss_ema_ > lookahead_cfg_.on_ssd_misses_per_tok) {
        l3_active_ = true;
        ++lookahead_stats_.l3_activations;
    } else if (l3_active_ && ssd_miss_ema_ < lookahead_cfg_.off_ssd_misses_per_tok) {
        l3_active_ = false;
        ++lookahead_stats_.l3_deactivations;
    }
}

uint32_t ExpertTierManager::drain_ready_l3_lookahead() {
    if (!l3_worker_) return 0u;
    if (l3_worker_->state.load(std::memory_order_acquire) !=
        static_cast<uint8_t>(AsyncLookaheadWorker::State::Ready)) {
        return 0u;
    }
    uint32_t admitted = 0u;
    const uint32_t cnt = l3_worker_->ready_count;
    stats_.ssd_bytes_read += l3_worker_->ready_bytes_read;
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint32_t gid = l3_worker_->req_gids[i];
        if (gid >= total_experts_ || tier_[gid] != ExpertTier::Ssd) continue;
        const size_t enc = l3_worker_->staged_bytes[i];
        if (enc == 0u) continue;
        if (admit_compact_to_ram(gid, l3_worker_->staged_ptrs[i], enc) != CompactRamArena::kInvalidSlot) {
            ++admitted;
            ++lookahead_stats_.l3_admitted_ram;
        }
    }
    l3_worker_->ready_count = 0u;
    l3_worker_->ready_bytes_read = 0ull;
    l3_worker_->state.store(static_cast<uint8_t>(AsyncLookaheadWorker::State::Idle), std::memory_order_release);
    return admitted;
}

uint32_t ExpertTierManager::submit_l3_lookahead(uint32_t target_layer, const int32_t* pred_ids, uint32_t count) {
    if (!l3_active_ || !l3_worker_ || !pred_ids || count == 0u || target_layer >= cfg_.geom.num_layers) {
        return 0u;
    }
    // Admit any previously completed batch first so we free the single-slot worker immediately.
    const uint8_t cur_state = l3_worker_->state.load(std::memory_order_acquire);
    if (cur_state == static_cast<uint8_t>(AsyncLookaheadWorker::State::Ready)) {
        (void)drain_ready_l3_lookahead();
    } else if (cur_state != static_cast<uint8_t>(AsyncLookaheadWorker::State::Idle)) {
        ++lookahead_stats_.l3_skipped_busy;
        return 0u;
    }

    const uint32_t scan_n = std::min<uint32_t>(count, lookahead_cfg_.max_l3_candidates);
    const uint32_t batch_cap = std::min<uint32_t>(lookahead_cfg_.max_l3_batch, l3_worker_->max_batch);
    uint32_t n_sub = 0u;
    for (uint32_t i = 0u; i < scan_n && n_sub < batch_cap; ++i) {
        const int32_t eid = pred_ids[i];
        if (eid < 0 || static_cast<uint32_t>(eid) >= cfg_.geom.experts_per_layer) continue;
        const uint32_t gid = cfg_.geom.gid(target_layer, static_cast<uint32_t>(eid));
        if (gid >= total_experts_ || tier_[gid] != ExpertTier::Ssd) continue;
        bool dup = false;
        for (uint32_t j = 0u; j < n_sub; ++j) {
            if (l3_worker_->req_gids[j] == gid) {
                dup = true;
                break;
            }
        }
        if (!dup) l3_worker_->req_gids[n_sub++] = gid;
    }
    if (n_sub == 0u) return 0u;

    {
        std::lock_guard<std::mutex> lk(l3_worker_->mu);
        l3_worker_->req_count = n_sub;
        l3_worker_->ready_count = 0u;
        l3_worker_->ready_bytes_read = 0ull;
        l3_worker_->state.store(static_cast<uint8_t>(AsyncLookaheadWorker::State::Pending), std::memory_order_release);
    }
    l3_worker_->cv_work.notify_one();
    ++lookahead_stats_.l3_submits;
    lookahead_stats_.l3_candidates_ssd += n_sub;
    return n_sub;
}

void ExpertTierManager::cancel_and_drain_l3_lookahead() noexcept {
    if (l3_worker_) l3_worker_->cancel_and_drain();
}

uint32_t ExpertTierManager::collect_l1_warm_records(uint32_t next_layer,
                                                    const int32_t* predicted_expert_ids,
                                                    uint32_t count,
                                                    uint32_t batch_size,
                                                    const uint8_t** out_records,
                                                    uint32_t max_out) noexcept {
    if (!lookahead_cfg_.l1_warmlist_enabled || batch_size == 0u || batch_size > lookahead_cfg_.max_l1_batch ||
        !predicted_expert_ids || !out_records || count == 0u || max_out == 0u ||
        next_layer >= cfg_.geom.num_layers) {
        return 0u;
    }
    const uint32_t scan_n = std::min<uint32_t>(count, lookahead_cfg_.max_l1_warm);
    const uint32_t cap = std::min<uint32_t>(max_out, lookahead_cfg_.max_l1_warm);
    uint32_t out_n = 0u;
    for (uint32_t i = 0u; i < scan_n && out_n < cap; ++i) {
        const int32_t eid = predicted_expert_ids[i];
        if (eid < 0 || static_cast<uint32_t>(eid) >= cfg_.geom.experts_per_layer) continue;
        const uint32_t gid = cfg_.geom.gid(next_layer, static_cast<uint32_t>(eid));
        if (gid >= total_experts_ || tier_[gid] != ExpertTier::Ram) continue;
        const uint8_t* ptr = ram_arena_.record_ptr(ram_handle_[gid]);
        if (!ptr) continue;
        bool dup = false;
        for (uint32_t j = 0u; j < out_n; ++j) {
            if (out_records[j] == ptr) {
                dup = true;
                break;
            }
        }
        if (!dup) out_records[out_n++] = ptr;
    }
    if (out_n > 0u) {
        warm_list_dirty_ = true;
        ++lookahead_stats_.l1_warm_calls;
        lookahead_stats_.l1_warm_records += out_n;
    }
    return out_n;
}

bool ExpertTierManager::carve_vram_tail(uint32_t num_slots,
                                        uint32_t min_floor_slots,
                                        uint32_t& out_first_slot,
                                        std::vector<uint32_t>* out_evicted_gids) {
    out_first_slot = 0u;
    if (num_slots == 0u) return false;
    const uint32_t active = active_vram_slots();
    if (num_slots > active) return false;
    const uint32_t new_active = active - num_slots;
    // Allow non-overlapping coexistence with deferred post-ingest refill (`vacated_vram_start_ + count`)
    // so tokens 0..1 crossing a 1K KV page boundary never fail KV allocation!
    const uint32_t vacated_end = vacated_vram_start_ + vacated_vram_count_;
    if (new_active < min_floor_slots || new_active < vacated_end) return false;

    // Never carve into permanently pinned VRAM slots.
    for (uint32_t s = new_active; s < active; ++s) {
        const int32_t g = vram_slot_to_gid_[s];
        if (g >= 0 && vram_pinned_[static_cast<uint32_t>(g)] != 0u) return false;
    }

    for (uint32_t s = new_active; s < active; ++s) {
        const int32_t g = vram_slot_to_gid_[s];
        if (g >= 0) {
            const uint32_t gid = static_cast<uint32_t>(g);
            vram_policy_.remove(s, vram_slot_to_gid_, vram_policy_.expert_lrfu);
            vram_slot_[gid] = -1;
            vram_slot_to_gid_[s] = -1;
            tier_[gid] = ExpertTier::Ssd;
            --vram_resident_;
            ++stats_.vram_demotions_ssd;
            if (out_evicted_gids != nullptr) out_evicted_gids->push_back(gid);
        }
    }
    carved_tail_slots_ += num_slots;
    out_first_slot = new_active;
    return true;
}

uint32_t ExpertTierManager::reclaim_vram_tail() noexcept {
    const uint32_t reclaimed = carved_tail_slots_;
    carved_tail_slots_ = 0u;
    return reclaimed;
}

bool ExpertTierManager::verify_invariants(std::string& err) const {
    const uint32_t active = active_vram_slots();
    if (carved_tail_slots_ > cfg_.vram_slots) {
        err = "invariant fail: carved_tail_slots exceeds vram_slots";
        return false;
    }
    if (vacated_vram_count_ > 0u && vacated_vram_start_ + vacated_vram_count_ > active) {
        err = "invariant fail: vacated VRAM range overlaps carved tail";
        return false;
    }
    for (uint32_t s = active; s < cfg_.vram_slots; ++s) {
        if (vram_slot_to_gid_[s] >= 0 || vram_policy_.slot_heap_pos[s] >= 0) {
            err = "invariant fail: carved tail slot still occupied or in LRFU heap";
            return false;
        }
    }
    uint32_t cnt_vram = 0u;
    uint32_t cnt_ram = 0u;
    for (uint32_t g = 0u; g < total_experts_; ++g) {
        switch (tier_[g]) {
            case ExpertTier::Vram: {
                ++cnt_vram;
                const int32_t s = vram_slot_[g];
                if (s < 0 || static_cast<uint32_t>(s) >= active || vram_slot_to_gid_[s] != static_cast<int32_t>(g)) {
                    err = "invariant fail: VRAM slot mapping mismatch for gid " + std::to_string(g);
                    return false;
                }
                if (ram_handle_[g] != CompactRamArena::kInvalidSlot || gid_to_ram_pos_[g] >= 0) {
                    err = "invariant fail: VRAM expert also present in RAM for gid " + std::to_string(g);
                    return false;
                }
                break;
            }
            case ExpertTier::Ram: {
                ++cnt_ram;
                if (vram_slot_[g] >= 0) {
                    err = "invariant fail: RAM expert also has VRAM slot for gid " + std::to_string(g);
                    return false;
                }
                if (ram_handle_[g] == CompactRamArena::kInvalidSlot ||
                    ram_arena_.record_owner(ram_handle_[g]) != g ||
                    gid_to_ram_pos_[g] < 0) {
                    err = "invariant fail: RAM handle/owner mismatch for gid " + std::to_string(g);
                    return false;
                }
                break;
            }
            case ExpertTier::Ssd: {
                if (vram_slot_[g] >= 0 || ram_handle_[g] != CompactRamArena::kInvalidSlot || gid_to_ram_pos_[g] >= 0) {
                    err = "invariant fail: SSD expert still holds VRAM/RAM slot for gid " + std::to_string(g);
                    return false;
                }
                break;
            }
        }
    }
    if (cnt_vram != vram_resident_ || cnt_ram != ram_arena_.live_count() || cnt_ram != ram_resident_gids_.size()) {
        err = "invariant fail: resident counters disagree";
        return false;
    }
    if (ram_arena_.allocated_bytes() > ram_arena_.budget_bytes()) {
        err = "invariant fail: CompactRamArena allocated_bytes exceeds budget_bytes";
        return false;
    }
    // Verify LRFU min-heap bijection & heap ordering across all unpinned resident VRAM slots.
    uint32_t expected_heap_slots = 0u;
    for (uint32_t s = 0u; s < cfg_.vram_slots; ++s) {
        const int32_t g = vram_slot_to_gid_[s];
        const int32_t hpos = vram_policy_.slot_heap_pos[s];
        const bool should_be_in_heap = (g >= 0 && vram_pinned_[static_cast<uint32_t>(g)] == 0u);
        if (should_be_in_heap) {
            ++expected_heap_slots;
            if (hpos < 0 || static_cast<size_t>(hpos) >= vram_policy_.heap_slot.size() ||
                vram_policy_.heap_slot[static_cast<size_t>(hpos)] != s) {
                err = "invariant fail: VRAM LRFU heap position mismatch for slot " + std::to_string(s);
                return false;
            }
        } else if (hpos >= 0) {
            err = "invariant fail: empty or pinned VRAM slot present in LRFU heap: " + std::to_string(s);
            return false;
        }
    }
    if (vram_policy_.heap_slot.size() != expected_heap_slots) {
        err = "invariant fail: VRAM LRFU heap size mismatch";
        return false;
    }
    for (size_t i = 1u; i < vram_policy_.heap_slot.size(); ++i) {
        const size_t p = (i - 1u) >> 1;
        const int32_t gc = vram_slot_to_gid_[vram_policy_.heap_slot[i]];
        const int32_t gp = vram_slot_to_gid_[vram_policy_.heap_slot[p]];
        const float kc = (gc >= 0) ? vram_policy_.expert_lrfu[static_cast<size_t>(gc)] : -1.0f;
        const float kp = (gp >= 0) ? vram_policy_.expert_lrfu[static_cast<size_t>(gp)] : -1.0f;
        if (kp > kc) {
            err = "invariant fail: VRAM LRFU min-heap order violated";
            return false;
        }
    }
    return true;
}

}  // namespace extensa::kit
