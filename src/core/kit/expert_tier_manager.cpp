// Unified Exclusive 3-Tier Expert Manager (`VRAM ∩ Compact-RAM ∩ NVMe = ∅`):
// CompactRamArena (16-size-class MXC2), SafetensorsColdReader (4-SQE io_uring O_DIRECT / Win IOCP),
// HotEmbeddingCache (192 MiB pread + POSIX_FADV_DONTNEED), and ExpertTierManager (B7 LRFU + SlotLender).

#include "extensa/kit/expert_tier_manager.hpp"
#include "extensa/core/win_compat.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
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
    const size_t lo = align_up_sz(std::max<size_t>(512u, (raw_nib * 78u) / 100u), 64u);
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
        sc.free_slots.clear();
        sc.owners.clear();
        sc.payload_bytes.clear();
        sc.total_slots = 0u;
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

bool CompactRamArena::grow_class(uint32_t cls) {
    if (cls >= kNumClasses) return false;
    const size_t stride = class_bytes_[cls];
    if (stride == 0u || allocated_bytes_ >= budget_bytes_) return false;
    const uint64_t rem = budget_bytes_ - allocated_bytes_;
    if (rem < stride) return false;

    const uint64_t want_bytes = std::min<uint64_t>(rem, std::max<uint64_t>(chunk_bytes_, stride));
    const uint32_t n_slots = static_cast<uint32_t>(want_bytes / stride);
    if (n_slots == 0u) return false;

    const size_t alloc_bytes = align_up_sz(static_cast<size_t>(n_slots) * stride, 4096u);
    if (allocated_bytes_ + alloc_bytes > budget_bytes_) {
        const uint32_t fit_slots = static_cast<uint32_t>((rem & ~4095ull) / stride);
        if (fit_slots == 0u) return false;
        const size_t fit_bytes = align_up_sz(static_cast<size_t>(fit_slots) * stride, 4096u);
        if (allocated_bytes_ + fit_bytes > budget_bytes_) return false;
        void* mem = extensa::compat::aligned_alloc_bytes(4096u, fit_bytes);
        if (!mem) return false;
        extensa::compat::advise_hugepage(mem, fit_bytes);
        SizeClass& sc = classes_[cls];
        const uint32_t base_idx = sc.total_slots;
        sc.chunks.push_back(Chunk{static_cast<uint8_t*>(mem), fit_bytes, fit_slots});
        sc.total_slots += fit_slots;
        sc.owners.resize(sc.total_slots, kInvalidSlot);
        sc.payload_bytes.resize(sc.total_slots, 0u);
        sc.free_slots.reserve(sc.free_slots.size() + fit_slots);
        for (uint32_t i = fit_slots; i > 0u; --i) {
            sc.free_slots.push_back(base_idx + (i - 1u));
        }
        allocated_bytes_ += fit_bytes;
        return true;
    }

    void* mem = extensa::compat::aligned_alloc_bytes(4096u, alloc_bytes);
    if (!mem) return false;
    extensa::compat::advise_hugepage(mem, alloc_bytes);

    SizeClass& sc = classes_[cls];
    const uint32_t base_idx = sc.total_slots;
    sc.chunks.push_back(Chunk{static_cast<uint8_t*>(mem), alloc_bytes, n_slots});
    sc.total_slots += n_slots;
    sc.owners.resize(sc.total_slots, kInvalidSlot);
    sc.payload_bytes.resize(sc.total_slots, 0u);
    sc.free_slots.reserve(sc.free_slots.size() + n_slots);
    for (uint32_t i = n_slots; i > 0u; --i) {
        sc.free_slots.push_back(base_idx + (i - 1u));
    }
    allocated_bytes_ += alloc_bytes;
    return true;
}

uint32_t CompactRamArena::allocate_and_copy(const uint8_t* src_compact, size_t record_bytes, uint32_t owner_gid) {
    if (!src_compact || record_bytes == 0u) return kInvalidSlot;
    const uint32_t base_cls = choose_class(record_bytes);
    if (base_cls >= kNumClasses) return kInvalidSlot;

    // 1. Prefer an existing free slot in `base_cls`.
    uint32_t chosen_cls = base_cls;
    if (classes_[chosen_cls].free_slots.empty()) {
        // 2. Try growing `base_cls` if budget allows.
        if (!grow_class(chosen_cls)) {
            // 3. Fallback: borrow a free slot from the next larger class that already has space.
            chosen_cls = kNumClasses;
            for (uint32_t c = base_cls + 1u; c < kNumClasses; ++c) {
                if (!classes_[c].free_slots.empty()) {
                    chosen_cls = c;
                    break;
                }
            }
            if (chosen_cls >= kNumClasses) return kInvalidSlot;
        }
    }

    SizeClass& sc = classes_[chosen_cls];
    const uint32_t local = sc.free_slots.back();
    sc.free_slots.pop_back();
    sc.owners[local] = owner_gid;
    sc.payload_bytes[local] = static_cast<uint32_t>(record_bytes);

    const uint32_t handle = pack_handle(chosen_cls, local);
    uint8_t* dst = record_ptr_mut(handle);
    std::memcpy(dst, src_compact, record_bytes);
    live_payload_bytes_ += record_bytes;
    ++live_count_;
    return handle;
}

void CompactRamArena::free_slot(uint32_t handle) noexcept {
    if (handle == kInvalidSlot) return;
    const uint32_t cls = handle_class(handle);
    const uint32_t local = handle_local(handle);
    if (cls >= kNumClasses) return;
    SizeClass& sc = classes_[cls];
    if (local >= sc.total_slots || sc.owners[local] == kInvalidSlot) return;

    live_payload_bytes_ -= sc.payload_bytes[local];
    sc.owners[local] = kInvalidSlot;
    sc.payload_bytes[local] = 0u;
    sc.free_slots.push_back(local);
    --live_count_;
}

const uint8_t* CompactRamArena::record_ptr(uint32_t handle) const noexcept {
    if (handle == kInvalidSlot) return nullptr;
    const uint32_t cls = handle_class(handle);
    uint32_t local = handle_local(handle);
    if (cls >= kNumClasses) return nullptr;
    const SizeClass& sc = classes_[cls];
    if (local >= sc.total_slots) return nullptr;
    const size_t stride = class_bytes_[cls];
    for (const Chunk& ch : sc.chunks) {
        if (local < ch.slots) {
            return ch.base + static_cast<size_t>(local) * stride;
        }
        local -= ch.slots;
    }
    return nullptr;
}

uint8_t* CompactRamArena::record_ptr_mut(uint32_t handle) noexcept {
    return const_cast<uint8_t*>(record_ptr(handle));
}

uint32_t CompactRamArena::record_owner(uint32_t handle) const noexcept {
    if (handle == kInvalidSlot) return kInvalidSlot;
    const uint32_t cls = handle_class(handle);
    const uint32_t local = handle_local(handle);
    if (cls >= kNumClasses || local >= classes_[cls].total_slots) return kInvalidSlot;
    return classes_[cls].owners[local];
}

size_t CompactRamArena::slot_capacity_bytes(uint32_t handle) const noexcept {
    if (handle == kInvalidSlot) return 0u;
    const uint32_t cls = handle_class(handle);
    return (cls < kNumClasses) ? class_bytes_[cls] : 0u;
}

bool CompactRamArena::expand_to_canonical(uint32_t handle, uint8_t* dst_canonical, size_t dst_capacity) const {
    const uint8_t* rec = record_ptr(handle);
    if (!rec) return false;
    return extensa::ops::compact_mxfp4_decode_canonical(rec, dst_canonical, dst_capacity);
}

uint32_t CompactRamArena::estimate_slot_capacity(uint32_t latent_dim, uint32_t inter_dim,
                                                 uint64_t budget_bytes) noexcept {
    if (latent_dim == 0u || inter_dim == 0u || (latent_dim % 32u) != 0u || (inter_dim % 64u) != 0u) return 0u;
    // Conservative empirical Mistral 5 Nano average compact size: ~94.1% of canonical raw slot (~3.000 MiB vs 3.1875 MiB).
    const uint64_t raw = static_cast<uint64_t>(inter_dim) * (latent_dim / 2u)
                       + static_cast<uint64_t>(inter_dim) * (latent_dim / 32u)
                       + static_cast<uint64_t>(latent_dim) * (inter_dim / 2u)
                       + static_cast<uint64_t>(latent_dim) * (inter_dim / 32u);
    const uint64_t avg_compact = std::max<uint64_t>(1024ull, (raw * 942ull) / 1000ull);
    return static_cast<uint32_t>(budget_bytes / avg_compact);
}

// ============================================================================
// 2. SafetensorsColdReader (4-SQE io_uring O_DIRECT / Win32 IOCP)
// ============================================================================

SafetensorsColdReader::~SafetensorsColdReader() {
    close();
}

bool SafetensorsColdReader::init(const std::vector<std::string>& shard_paths,
                                 uint32_t total_experts,
                                 uint32_t latent_dim,
                                 uint32_t inter_dim,
                                 uint32_t max_batch_experts,
                                 bool use_direct_io,
                                 std::string& err) {
    close();
    if (shard_paths.empty() || total_experts == 0u || max_batch_experts == 0u) {
        err = "SafetensorsColdReader::init: invalid arguments";
        return false;
    }
    const size_t w1_bytes = static_cast<size_t>(inter_dim) * (latent_dim / 2u);
    const size_t w1_sc_bytes = static_cast<size_t>(inter_dim) * (latent_dim / 32u);
    const size_t w2_bytes = static_cast<size_t>(latent_dim) * (inter_dim / 2u);
    const size_t w2_sc_bytes = static_cast<size_t>(latent_dim) * (inter_dim / 32u);

    // Every part buffer reserves +8192 B (head alignment <= 4095 B + tail rounding <= 4095 B)
    // so arbitrary unaligned safetensors offsets always issue 4 KiB-aligned O_DIRECT DMA!
    part_stride_[0] = align_up_sz(w1_bytes + 2u * kAlign, kAlign);
    part_stride_[1] = align_up_sz(w1_sc_bytes + 2u * kAlign, kAlign);
    part_stride_[2] = align_up_sz(w2_bytes + 2u * kAlign, kAlign);
    part_stride_[3] = align_up_sz(w2_sc_bytes + 2u * kAlign, kAlign);
    scratch_per_expert_ = part_stride_[0] + part_stride_[1] + part_stride_[2] + part_stride_[3];

    const uint32_t qdepth = std::max<uint32_t>(32u, max_batch_experts * 4u);
    if (!store_.init(shard_paths, qdepth, use_direct_io, err)) {
        if (use_direct_io) {
            // Filesystem (e.g., tmpfs in unit tests) may reject O_DIRECT; retry buffered transparently.
            err.clear();
            if (!store_.init(shard_paths, qdepth, false, err)) return false;
        } else {
            return false;
        }
    }

    const size_t total_scratch = scratch_per_expert_ * max_batch_experts;
    aligned_scratch_ = static_cast<uint8_t*>(extensa::compat::aligned_alloc_bytes(kAlign, total_scratch));
    if (!aligned_scratch_) {
        store_.close();
        err = "SafetensorsColdReader::init: failed to allocate aligned I/O scratch";
        return false;
    }

    locs_.assign(total_experts, ExpertShardLoc{});
    latent_dim_ = latent_dim;
    inter_dim_ = inter_dim;
    max_batch_ = max_batch_experts;
    open_ = true;
    return true;
}

void SafetensorsColdReader::close() {
    store_.close();
    extensa::compat::aligned_free_bytes(aligned_scratch_);
    aligned_scratch_ = nullptr;
    locs_.clear();
    open_ = false;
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

    uint32_t indexed = 0u;
    const uint32_t total_layers = num_moe_layers + (include_mtp ? 1u : 0u);
    for (uint32_t ord = 0u; ord < total_layers; ++ord) {
        const bool is_mtp = (ord >= num_moe_layers);
        const std::string layer_prefix =
            is_mtp ? "mtp_layers.0.feed_forward.experts."
                   : ("layers." + std::to_string(moe_layer_indices[ord]) + ".feed_forward.experts.");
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
    std::vector<IoReadReq> reqs;
    std::vector<const uint8_t*> part_ptrs;

    while (done < count) {
        const uint32_t chunk = std::min<uint32_t>(max_batch_, count - done);
        reqs.clear();
        reqs.reserve(chunk * 4u);
        part_ptrs.resize(chunk * 4u);

        for (uint32_t i = 0u; i < chunk; ++i) {
            const uint32_t gid = gids[done + i];
            if (gid >= locs_.size() || !locs_[gid].valid()) {
                err = "SafetensorsColdReader: unregistered expert gid " + std::to_string(gid);
                return false;
            }
            const ExpertShardLoc& loc = locs_[gid];
            const TensorSpan spans[4] = {loc.w1_nib, loc.w1_scale, loc.w2_nib, loc.w2_scale};
            uint8_t* base = aligned_scratch_ + static_cast<size_t>(i) * scratch_per_expert_;
            size_t part_off = 0u;
            for (int p = 0; p < 4; ++p) {
                const uint64_t raw_off = spans[p].file_offset;
                const uint64_t aligned_off = align_down_u64(raw_off, kAlign);
                const size_t head_skip = static_cast<size_t>(raw_off - aligned_off);
                const uint64_t aligned_end = align_up_u64(raw_off + spans[p].nbytes, kAlign);
                const uint32_t read_len = static_cast<uint32_t>(aligned_end - aligned_off);
                uint8_t* dst = base + part_off;
                part_off += part_stride_[p];

                IoReadReq r{};
                r.file_index = spans[p].shard_index;
                r.file_offset = aligned_off;
                r.nbytes = read_len;
                r.dst = dst;
                reqs.push_back(r);
                part_ptrs[i * 4u + p] = dst + head_skip;
                bytes_read_ += read_len;
            }
        }

        // Submit all 4*chunk SQEs in ONE batched io_uring / IOCP call!
        if (!store_.read_batch(reqs.data(), reqs.size(), err)) return false;

        for (uint32_t i = 0u; i < chunk; ++i) {
            const size_t enc = extensa::ops::compact_mxfp4_encode_parts(
                part_ptrs[i * 4u + 0u], part_ptrs[i * 4u + 1u],
                part_ptrs[i * 4u + 2u], part_ptrs[i * 4u + 3u],
                latent_dim_, inter_dim_,
                out_compact_ptrs[done + i], out_buf_capacity);
            if (enc == 0u) {
                err = "SafetensorsColdReader: compact_mxfp4_encode_parts failed";
                return false;
            }
            out_encoded_bytes[done + i] = enc;
        }
        experts_read_ += chunk;
        done += chunk;
    }
    return true;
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
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFull);
    ov.OffsetHigh = static_cast<DWORD>(off >> 32);
    DWORD got = 0;
    if (!::ReadFile(static_cast<HANDLE>(file_handle_), dst_bf16, static_cast<DWORD>(row_bytes), &got, &ov) ||
        got != static_cast<DWORD>(row_bytes)) {
        err = "HotEmbeddingCache: ReadFile failed for token " + std::to_string(token_id);
        return false;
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
    // Keep OS page cache clean so cold embedding rows never steal RAM from CompactRamArena!
    (void) ::posix_fadvise(fd_, static_cast<off_t>(off), static_cast<off_t>(row_bytes), POSIX_FADV_DONTNEED);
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
// 4. ExpertTierManager (Exclusive VRAM ∩ Compact-RAM ∩ SSD = ∅)
// ============================================================================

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
    vacated_vram_count_ = 0u;
    vacated_prior_gids_.clear();
    stats_ = TierStats{};
    return true;
}

void ExpertTierManager::reset() {
    ram_arena_.release();
    tier_.clear();
    vram_slot_.clear();
    ram_handle_.clear();
    vram_slot_to_gid_.clear();
    vram_pinned_.clear();
    conv_hits_.clear();
    conv_seen_.clear();
    ram_resident_gids_.clear();
    gid_to_ram_pos_.clear();
    gid_last_hit_round_.clear();
    encode_buf_.clear();
    batch_encode_bufs_.clear();
    vacated_prior_gids_.clear();
    total_experts_ = 0u;
    vram_resident_ = 0u;
    vacated_vram_count_ = 0u;
    stats_ = TierStats{};
}

bool ExpertTierManager::bind_initial_vram(uint32_t gid, uint32_t vram_slot, bool pinned) {
    if (gid >= total_experts_ || vram_slot >= cfg_.vram_slots) return false;
    if (tier_[gid] != ExpertTier::Ssd) return false;  // Exclusive invariant!
    if (vram_slot_to_gid_[vram_slot] >= 0) return false;

    tier_[gid] = ExpertTier::Vram;
    vram_slot_[gid] = static_cast<int32_t>(vram_slot);
    vram_slot_to_gid_[vram_slot] = static_cast<int32_t>(gid);
    vram_pinned_[gid] = pinned ? 1u : 0u;
    ++vram_resident_;
    if (!pinned) {
        vram_policy_.on_admit(vram_slot, gid, current_round_);
    }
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
    if (conv_seen_[gid] == 0u) {
        conv_seen_[gid] = 1u;
        conv_hits_[gid]++;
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

bool ExpertTierManager::evict_one_ram_victim() {
    if (ram_resident_gids_.empty()) return false;
    // Sample up to 64 candidates (or all if small) to find lowest-LRFU unlocked RAM victim in O(1) amortized.
    const size_t n = ram_resident_gids_.size();
    const size_t sample_step = (n > 64u) ? (n / 64u) : 1u;
    size_t best_pos = n;
    float best_score = 1e38f;
    size_t fallback_pos = 0u;
    float fallback_score = 1e38f;

    for (size_t pos = 0u; pos < n; pos += sample_step) {
        const uint32_t g = ram_resident_gids_[pos];
        const float sc = vram_policy_.expert_lrfu[g];
        if (sc < fallback_score) {
            fallback_score = sc;
            fallback_pos = pos;
        }
        if (is_slot_victim_locked(gid_last_hit_round_[g], current_round_, cfg_.victim_lock_rounds)) {
            continue;
        }
        if (sc < best_score) {
            best_score = sc;
            best_pos = pos;
        }
    }
    const size_t victim_pos = (best_pos < n) ? best_pos : fallback_pos;
    const uint32_t victim_gid = ram_resident_gids_[victim_pos];

    ram_arena_.free_slot(ram_handle_[victim_gid]);
    ram_handle_[victim_gid] = CompactRamArena::kInvalidSlot;
    tier_[victim_gid] = ExpertTier::Ssd;

    const uint32_t last_gid = ram_resident_gids_.back();
    ram_resident_gids_[victim_pos] = last_gid;
    gid_to_ram_pos_[last_gid] = static_cast<int32_t>(victim_pos);
    ram_resident_gids_.pop_back();
    gid_to_ram_pos_[victim_gid] = -1;
    ++stats_.ram_evictions;
    return true;
}

uint32_t ExpertTierManager::admit_compact_to_ram(uint32_t gid, const uint8_t* compact_rec, size_t compact_bytes) {
    if (gid >= total_experts_ || !compact_rec || compact_bytes == 0u) return CompactRamArena::kInvalidSlot;
    if (tier_[gid] == ExpertTier::Ram) return ram_handle_[gid];
    if (tier_[gid] == ExpertTier::Vram) return CompactRamArena::kInvalidSlot;  // Exclusive invariant!

    uint32_t handle = ram_arena_.allocate_and_copy(compact_rec, compact_bytes, gid);
    // Evict lowest-LRFU RAM residents if arena is full (try up to 4 victims across size classes).
    for (int tries = 0; handle == CompactRamArena::kInvalidSlot && tries < 8; ++tries) {
        if (!evict_one_ram_victim()) break;
        handle = ram_arena_.allocate_and_copy(compact_rec, compact_bytes, gid);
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
    std::vector<uint32_t> unique_gids;
    std::vector<uint32_t> map_idx(count, 0u);
    unique_gids.reserve(count);
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t g = miss_gids[i];
        if (g >= total_experts_) {
            err = "ExpertTierManager::fetch_and_admit_cold_misses: gid out of range";
            return false;
        }
        if (tier_[g] == ExpertTier::Ram) {
            out_ram_handles[i] = ram_handle_[g];
            map_idx[i] = UINT32_MAX;
            continue;
        }
        uint32_t u = static_cast<uint32_t>(unique_gids.size());
        for (uint32_t j = 0u; j < unique_gids.size(); ++j) {
            if (unique_gids[j] == g) {
                u = j;
                break;
            }
        }
        if (u == unique_gids.size()) unique_gids.push_back(g);
        map_idx[i] = u;
    }

    if (unique_gids.empty()) return true;

    const size_t max_rec = extensa::ops::compact_mxfp4_max_bytes(cfg_.latent_dim, cfg_.inter_dim);
    if (batch_encode_bufs_.size() < unique_gids.size()) {
        batch_encode_bufs_.resize(unique_gids.size());
    }
    std::vector<uint8_t*> dst_ptrs(unique_gids.size());
    for (size_t i = 0u; i < unique_gids.size(); ++i) {
        if (batch_encode_bufs_[i].size() < max_rec) batch_encode_bufs_[i].resize(max_rec);
        dst_ptrs[i] = batch_encode_bufs_[i].data();
    }
    std::vector<size_t> enc_bytes(unique_gids.size(), 0u);

    const uint64_t bytes_before = cold_reader.total_bytes_read();
    if (!cold_reader.fetch_and_compact_batch(unique_gids.data(), static_cast<uint32_t>(unique_gids.size()),
                                             dst_ptrs.data(), max_rec, enc_bytes.data(), err)) {
        return false;
    }
    stats_.ssd_bytes_read += (cold_reader.total_bytes_read() - bytes_before);

    std::vector<uint32_t> unique_handles(unique_gids.size(), CompactRamArena::kInvalidSlot);
    for (size_t i = 0u; i < unique_gids.size(); ++i) {
        unique_handles[i] = admit_compact_to_ram(unique_gids[i], dst_ptrs[i], enc_bytes[i]);
        if (unique_handles[i] == CompactRamArena::kInvalidSlot) {
            err = "ExpertTierManager: failed to admit cold miss into CompactRamArena";
            return false;
        }
    }
    for (uint32_t i = 0u; i < count; ++i) {
        if (map_idx[i] != UINT32_MAX) {
            out_ram_handles[i] = unique_handles[map_idx[i]];
        }
    }
    return true;
}

void ExpertTierManager::plan_tail_promotions(uint32_t ssd_loads_this_round, std::vector<PromotionMove>& out_moves) {
    out_moves.clear();
    if (cfg_.vram_slots == 0u || vacated_vram_count_ > 0u || ram_resident_gids_.empty()) return;

    const uint32_t budget = (ssd_loads_this_round > cfg_.burst_ssd_threshold)
                                ? cfg_.burst_promote_moves
                                : cfg_.steady_promote_moves;
    if (budget == 0u) return;

    // Pick top-`budget` hottest RAM residents (partial selection).
    struct Cand {
        uint32_t gid;
        float score;
    };
    std::vector<Cand> cands;
    cands.reserve(ram_resident_gids_.size());
    for (uint32_t g : ram_resident_gids_) {
        const float sc = vram_policy_.expert_lrfu[g];
        if (sc > 0.0f) cands.push_back(Cand{g, sc});
    }
    if (cands.empty()) return;
    const size_t k = std::min<size_t>(budget, cands.size());
    std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k), cands.end(),
                      [](const Cand& a, const Cand& b) { return a.score > b.score; });

    // Check empty VRAM slots first, then lowest-LRFU unlocked VRAM victims with hysteresis.
    std::vector<uint32_t> empty_slots;
    for (uint32_t s = 0u; s < cfg_.vram_slots && empty_slots.size() < k; ++s) {
        if (vram_slot_to_gid_[s] < 0) empty_slots.push_back(s);
    }

    std::vector<uint32_t> popped_victims;
    for (size_t i = 0u; i < k; ++i) {
        const uint32_t pgid = cands[i].gid;
        if (!empty_slots.empty()) {
            const uint32_t slot = empty_slots.back();
            empty_slots.pop_back();
            out_moves.push_back(PromotionMove{pgid, slot, -1, ram_handle_[pgid], false});
            continue;
        }
        const int32_t victim_slot = vram_policy_.pop_victim_with_lock(
            cands[i].score, current_round_, cfg_.promote_hysteresis,
            vram_slot_to_gid_, vram_policy_.expert_lrfu);
        if (victim_slot < 0) break;
        popped_victims.push_back(static_cast<uint32_t>(victim_slot));
        const int32_t ev_gid = vram_slot_to_gid_[static_cast<size_t>(victim_slot)];
        out_moves.push_back(PromotionMove{
            pgid, static_cast<uint32_t>(victim_slot), ev_gid, ram_handle_[pgid], !demote_to_ssd_});
    }
    // Restore popped victim slots back to the heap until commit_promotion() actually commits the swap!
    for (uint32_t vs : popped_victims) {
        vram_policy_.push(vs, vram_slot_to_gid_, vram_policy_.expert_lrfu);
    }
}

bool ExpertTierManager::commit_promotion(const PromotionMove& move,
                                         const uint8_t* evicted_compact_rec,
                                         size_t evicted_compact_bytes) {
    if (move.promote_gid >= total_experts_ || move.vram_slot >= cfg_.vram_slots) return false;
    if (tier_[move.promote_gid] != ExpertTier::Ram) return false;

    // 1. Remove promoted expert from CompactRamArena FIRST (frees space if evict_gid returns to RAM!).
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
    const int32_t cur_ev = vram_slot_to_gid_[move.vram_slot];
    if (cur_ev >= 0) {
        const uint32_t ev_gid = static_cast<uint32_t>(cur_ev);
        vram_policy_.remove(move.vram_slot, vram_slot_to_gid_, vram_policy_.expert_lrfu);
        vram_slot_[ev_gid] = -1;
        vram_slot_to_gid_[move.vram_slot] = -1;
        tier_[ev_gid] = ExpertTier::Ssd;
        --vram_resident_;

        if (move.demote_evicted_to_ram && evicted_compact_rec && evicted_compact_bytes > 0u) {
            if (admit_compact_to_ram(ev_gid, evicted_compact_rec, evicted_compact_bytes) !=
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
    vram_policy_.on_admit(move.vram_slot, move.promote_gid, current_round_);
    ++stats_.vram_promotions;
    return true;
}

uint32_t ExpertTierManager::vacate_vram_prefix(uint32_t count, bool vacate_drop) {
    if (vacated_vram_count_ > 0u) return vacated_vram_count_;
    const uint32_t limit = std::min(count, cfg_.vram_slots);
    vacated_prior_gids_.clear();
    uint32_t vacated = 0u;

    for (uint32_t s = 0u; s < limit; ++s) {
        const int32_t g = vram_slot_to_gid_[s];
        if (g >= 0) {
            const uint32_t gid = static_cast<uint32_t>(g);
            if (vram_pinned_[gid]) break;  // Stop before pinned tail slots (e.g. MTP)!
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
    vacated_vram_count_ = vacated;
    return vacated;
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

    uint32_t slot = 0u;
    uint32_t ssd_used = 0u;
    // Pass 1: assign top-ranked experts respecting `max_ssd_reads` cap (so TTFT stays fast!).
    for (const Ranked& r : pool) {
        if (slot >= vacated_vram_count_) break;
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
    if (item.gid >= total_experts_ || item.vram_slot >= cfg_.vram_slots) return false;
    if (vram_slot_to_gid_[item.vram_slot] >= 0 || tier_[item.gid] == ExpertTier::Vram) return false;

    if (tier_[item.gid] == ExpertTier::Ram) {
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
    vram_policy_.on_admit(item.vram_slot, item.gid, current_round_);
    if (vacated_vram_count_ > 0u && item.vram_slot + 1u >= vacated_vram_count_) {
        vacated_vram_count_ = 0u;
    }
    return true;
}

bool ExpertTierManager::verify_invariants(std::string& err) const {
    uint32_t cnt_vram = 0u;
    uint32_t cnt_ram = 0u;
    for (uint32_t g = 0u; g < total_experts_; ++g) {
        switch (tier_[g]) {
            case ExpertTier::Vram: {
                ++cnt_vram;
                const int32_t s = vram_slot_[g];
                if (s < 0 || static_cast<uint32_t>(s) >= cfg_.vram_slots || vram_slot_to_gid_[s] != static_cast<int32_t>(g)) {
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
    return true;
}

}  // namespace extensa::kit
