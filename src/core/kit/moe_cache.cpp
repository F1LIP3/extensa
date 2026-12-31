#include "extensa/kit/moe_cache.hpp"
#include "extensa/core/win_compat.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace extensa::kit {

namespace {

constexpr char kMagicV1[8] = {'E', 'X', 'W', 'P', '0', '0', '0', '1'};
constexpr char kMagicV2[8] = {'E', 'X', 'W', 'P', '0', '0', '0', '2'};
constexpr uint32_t kMagicM5Lw = 0x574c354du;  // "M5LW"

bool atomic_replace_file(const std::string& path,
                         const void* data,
                         size_t bytes,
                         std::string& err) {
    const std::string tmp_path = path + ".tmp." + std::to_string(compat::current_pid());
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        err = "failed to open warm profile for write: " + tmp_path;
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    ofs.close();
    std::error_code ec;
    if (!ofs) {
        std::filesystem::remove(tmp_path, ec);
        err = "failed to write warm profile: " + tmp_path;
        return false;
    }
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        std::error_code rec;
        std::filesystem::remove(tmp_path, rec);
        err = "failed to replace warm profile " + path + ": " + ec.message();
        return false;
    }
    return true;
}

}  // namespace

bool WarmProfileV2::load(const std::string& path, uint32_t total_experts, Loaded& out) {
    out = Loaded{};
    if (path.empty() || total_experts == 0u) return false;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;

    char head[8]{};
    ifs.read(head, 8);
    if (!ifs) return false;

    if (std::memcmp(head, kMagicV2, 8) == 0) {
        uint32_t n_exp = 0u;
        uint64_t total_samples = 0ull;
        uint32_t lru_count = 0u;
        ifs.read(reinterpret_cast<char*>(&n_exp), sizeof(n_exp));
        ifs.read(reinterpret_cast<char*>(&total_samples), sizeof(total_samples));
        ifs.read(reinterpret_cast<char*>(&lru_count), sizeof(lru_count));
        if (!ifs || n_exp != total_experts || lru_count > total_experts) return false;
        std::vector<float> scores(total_experts, 0.0f);
        ifs.read(reinterpret_cast<char*>(scores.data()),
                 static_cast<std::streamsize>(scores.size() * sizeof(float)));
        std::vector<uint32_t> lru(lru_count);
        if (lru_count > 0u) {
            ifs.read(reinterpret_cast<char*>(lru.data()),
                     static_cast<std::streamsize>(lru.size() * sizeof(uint32_t)));
        }
        if (!ifs) return false;
        for (float& s : scores) {
            if (!std::isfinite(s) || s < 0.0f) s = 0.0f;
        }
        std::vector<uint32_t> clean_lru;
        clean_lru.reserve(lru.size());
        for (uint32_t id : lru) {
            if (id < total_experts) clean_lru.push_back(id);
        }
        out.format = Format::Exwp0002;
        out.total_samples = total_samples;
        out.scores = std::move(scores);
        out.lru_order = std::move(clean_lru);
        return true;
    }

    if (std::memcmp(head, kMagicV1, 8) == 0) {
        uint32_t n_exp = 0u;
        uint64_t total_samples = 0ull;
        ifs.read(reinterpret_cast<char*>(&n_exp), sizeof(n_exp));
        ifs.read(reinterpret_cast<char*>(&total_samples), sizeof(total_samples));
        if (!ifs || n_exp != total_experts) return false;
        std::vector<float> scores(total_experts, 0.0f);
        ifs.read(reinterpret_cast<char*>(scores.data()),
                 static_cast<std::streamsize>(scores.size() * sizeof(float)));
        if (!ifs) return false;
        for (float& s : scores) {
            if (!std::isfinite(s) || s < 0.0f) s = 0.0f;
        }
        out.format = Format::Exwp0001;
        out.total_samples = total_samples;
        out.scores = std::move(scores);
        return true;
    }

    uint32_t m5_magic = 0u;
    uint32_t m5_count = 0u;
    std::memcpy(&m5_magic, head, sizeof(m5_magic));
    std::memcpy(&m5_count, head + 4, sizeof(m5_count));
    if (m5_magic == kMagicM5Lw && m5_count <= total_experts) {
        std::vector<uint32_t> lru(m5_count);
        if (m5_count > 0u) {
            ifs.read(reinterpret_cast<char*>(lru.data()),
                     static_cast<std::streamsize>(lru.size() * sizeof(uint32_t)));
        }
        if (!ifs) return false;
        std::vector<float> scores(total_experts, 0.0f);
        std::vector<uint32_t> clean_lru;
        clean_lru.reserve(m5_count);
        for (size_t i = 0u; i < lru.size(); ++i) {
            if (lru[i] < total_experts) {
                clean_lru.push_back(lru[i]);
                scores[lru[i]] = static_cast<float>(i + 1u);
            }
        }
        out.format = Format::M5Lw;
        out.total_samples = static_cast<uint64_t>(clean_lru.size());
        out.scores = std::move(scores);
        out.lru_order = std::move(clean_lru);
        return true;
    }

    return false;
}

bool WarmProfileV2::save_atomic_v2(const std::string& path,
                                   uint32_t total_experts,
                                   std::span<const double> session_hits,
                                   std::span<const uint32_t> lru_order,
                                   float history_decay,
                                   std::string& err) {
    if (path.empty() || total_experts == 0u) return true;
    std::vector<float> scores(total_experts, 0.0f);
    uint64_t total_samples = 0ull;
    Loaded prev;
    if (load(path, total_experts, prev) &&
        (prev.format == Format::Exwp0002 || prev.format == Format::Exwp0001) &&
        prev.scores.size() == total_experts) {
        scores = std::move(prev.scores);
        total_samples = prev.total_samples;
    }
    const float decay = (total_samples > 0ull) ? history_decay : 0.0f;
    double session_sum = 0.0;
    const size_t n_hits = std::min<size_t>(session_hits.size(), total_experts);
    for (size_t gid = 0u; gid < total_experts; ++gid) {
        const double h = (gid < n_hits) ? session_hits[gid] : 0.0;
        session_sum += h;
        scores[gid] = scores[gid] * decay + static_cast<float>(h);
    }
    total_samples += static_cast<uint64_t>(session_sum);

    const uint32_t lru_count =
        static_cast<uint32_t>(std::min<size_t>(lru_order.size(), total_experts));
    const size_t total_bytes =
        8u + sizeof(uint32_t) + sizeof(uint64_t) + sizeof(uint32_t) +
        static_cast<size_t>(total_experts) * sizeof(float) +
        static_cast<size_t>(lru_count) * sizeof(uint32_t);
    std::vector<uint8_t> buf(total_bytes);
    size_t off = 0u;
    std::memcpy(buf.data() + off, kMagicV2, 8u);
    off += 8u;
    std::memcpy(buf.data() + off, &total_experts, sizeof(total_experts));
    off += sizeof(total_experts);
    std::memcpy(buf.data() + off, &total_samples, sizeof(total_samples));
    off += sizeof(total_samples);
    std::memcpy(buf.data() + off, &lru_count, sizeof(lru_count));
    off += sizeof(lru_count);
    std::memcpy(buf.data() + off, scores.data(), scores.size() * sizeof(float));
    off += scores.size() * sizeof(float);
    if (lru_count > 0u) {
        std::memcpy(buf.data() + off, lru_order.data(), static_cast<size_t>(lru_count) * sizeof(uint32_t));
    }
    return atomic_replace_file(path, buf.data(), buf.size(), err);
}

bool WarmProfileV2::save_atomic_exwp0001(const std::string& path,
                                         uint32_t total_experts,
                                         std::span<const double> session_hits,
                                         float history_decay,
                                         double min_session_sum,
                                         std::string& err) {
    if (path.empty() || session_hits.size() != total_experts) return true;
    double session_sum = 0.0;
    for (double h : session_hits) session_sum += h;
    if (session_sum < min_session_sum) return true;

    std::vector<float> scores(total_experts, 0.0f);
    uint64_t total_samples = 0ull;
    Loaded prev;
    if (load(path, total_experts, prev) &&
        (prev.format == Format::Exwp0001 || prev.format == Format::Exwp0002) &&
        prev.scores.size() == total_experts) {
        const bool all_valid = std::all_of(prev.scores.begin(), prev.scores.end(),
                                           [](float v) { return std::isfinite(v) && v >= 0.0f; });
        if (all_valid) {
            scores = std::move(prev.scores);
            total_samples = prev.total_samples;
        }
    }

    const float decay = (total_samples > 0ull) ? history_decay : 0.0f;
    for (uint32_t gid = 0u; gid < total_experts; ++gid) {
        scores[gid] = scores[gid] * decay + static_cast<float>(session_hits[gid]);
    }
    total_samples += static_cast<uint64_t>(session_sum);

    const size_t total_bytes =
        8u + sizeof(uint32_t) + sizeof(uint64_t) + static_cast<size_t>(total_experts) * sizeof(float);
    std::vector<uint8_t> buf(total_bytes);
    size_t off = 0u;
    std::memcpy(buf.data() + off, kMagicV1, 8u);
    off += 8u;
    std::memcpy(buf.data() + off, &total_experts, sizeof(total_experts));
    off += sizeof(total_experts);
    std::memcpy(buf.data() + off, &total_samples, sizeof(total_samples));
    off += sizeof(total_samples);
    std::memcpy(buf.data() + off, scores.data(), scores.size() * sizeof(float));
    return atomic_replace_file(path, buf.data(), buf.size(), err);
}

bool WarmProfileV2::save_atomic_m5lw(const std::string& path,
                                     std::span<const uint32_t> lru_order,
                                     std::string& err) {
    if (path.empty()) return true;
    std::vector<uint32_t> data;
    data.reserve(2u + lru_order.size());
    data.push_back(kMagicM5Lw);
    data.push_back(static_cast<uint32_t>(lru_order.size()));
    data.insert(data.end(), lru_order.begin(), lru_order.end());
    return atomic_replace_file(path, data.data(), data.size() * sizeof(uint32_t), err);
}

bool SlotLender::lend_prefix(uint8_t* cache_base,
                             uint32_t count,
                             uint64_t slot_bytes,
                             uint64_t file_stride,
                             uint32_t first_host_park_slot,
                             uint8_t* host_base,
                             std::span<const uint8_t*> slots,
                             std::vector<uint32_t>& cold_index,
                             void* copy_stream,
                             void* evict_stream,
                             std::string& err) {
    if (!lent_host_.empty() && count > lent_host_.size()) {
        err = "SlotLender::lend_prefix: requested slots exceed host parking capacity";
        return false;
    }
    if (!cuda_stream_sync(copy_stream, err) || !cuda_stream_sync(evict_stream, err)) return false;
    plan_lend(cache_base, count, slot_bytes, std::span<const uint8_t* const>(slots.data(), slots.size()));
    if (!lent_host_.empty()) {
        for (uint32_t j = 0u; j < count; ++j) {
            const uint32_t id = lent_gids_[j];
            if (id == kEmptySlot) continue;
            if (lent_host_[j] != id &&
                !cuda_copy_d2h_async(host_base + static_cast<uint64_t>(first_host_park_slot + j) * file_stride,
                                     slots[id], slot_bytes, evict_stream, err)) {
                return false;
            }
            lent_host_[j] = id;
        }
        if (!cuda_stream_sync(evict_stream, err)) {
            std::fill(lent_host_.begin(), lent_host_.end(), kEmptySlot);
            return false;
        }
    }
    for (uint32_t j = 0u; j < count; ++j) {
        const uint32_t id = lent_gids_[j];
        if (id != kEmptySlot) {
            slots[id] = nullptr;
            if (!lent_host_.empty()) cold_index[id] = first_host_park_slot + j;
        }
    }
    return true;
}

bool SlotLender::reclaim_prefix(uint64_t slot_bytes,
                                uint64_t file_stride,
                                const uint8_t* host_base,
                                std::span<const uint8_t*> slots,
                                std::span<const uint32_t> cold_index,
                                void* copy_stream,
                                std::string& err) {
    bool ok = true;
    for (uint32_t j = 0u; j < lent_gids_.size(); ++j) {
        const uint32_t id = lent_gids_[j];
        if (id == kEmptySlot) continue;
        uint8_t* dst = lent_base_ + static_cast<uint64_t>(j) * slot_bytes;
        const uint64_t host_slot = cold_index.empty() ? static_cast<uint64_t>(id) : static_cast<uint64_t>(cold_index[id]);
        ok = ok && cuda_copy_h2d_async(dst, host_base + host_slot * file_stride, slot_bytes, copy_stream, err);
        slots[id] = dst;
    }
    lent_gids_.clear();
    std::string sync_err;
    if (!cuda_stream_sync(copy_stream, ok ? err : sync_err)) ok = false;
    return ok;
}

}  // namespace extensa::kit
