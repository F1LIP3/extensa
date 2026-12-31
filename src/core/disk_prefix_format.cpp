#include "extensa/core/disk_prefix_format.hpp"

#include "extensa/core/disk_prefix_cache.hpp"
#include "extensa/core/os_compat.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include "extensa/core/win_compat.hpp"
#endif

namespace extensa {

namespace {

constexpr uint64_t kPrime1 = 0x9E3779B185EBCA87ull;
constexpr uint64_t kPrime2 = 0xC2B2AE3D27D4EB4Full;
constexpr uint64_t kPrime3 = 0x165667B19E3779F9ull;
constexpr uint64_t kPrime4 = 0x85EBCA77C2B2AE63ull;
constexpr uint64_t kPrime5 = 0x27D4EB2F165667C5ull;

inline uint64_t rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

inline uint64_t read_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t round64(uint64_t acc, uint64_t input) {
    acc += input * kPrime2;
    acc = rotl64(acc, 31);
    acc *= kPrime1;
    return acc;
}

inline uint64_t merge_round64(uint64_t acc, uint64_t val) {
    val = round64(0, val);
    acc ^= val;
    acc = acc * kPrime1 + kPrime4;
    return acc;
}

void hash_dir_files(FastHash64& fh, const std::string& tag, const std::string& dir, bool include_adapter_cfg) {
    namespace fs = std::filesystem;
    fh.update(tag.data(), tag.size());
    if (dir.empty()) {
        const uint8_t empty_marker = 0;
        fh.update_pod(empty_marker);
        return;
    }
    const uint8_t present_marker = 1;
    fh.update_pod(present_marker);

    std::vector<fs::path> files;
    std::error_code ec;
    if (fs::is_directory(dir, ec)) {
        for (const auto& ent : fs::directory_iterator(dir, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            const std::string name = ent.path().filename().string();
            const bool is_st = (name.size() > 12 && name.compare(name.size() - 12, 12, ".safetensors") == 0);
            const bool is_cfg = (name == "config.json") || (include_adapter_cfg && name == "adapter_config.json");
            if (is_st || is_cfg) {
                files.push_back(ent.path());
            }
        }
    }
    std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
        return a.filename().string() < b.filename().string();
    });

    if (files.empty()) {
        fh.update(dir.data(), dir.size());
        return;
    }

    const uint64_t n = files.size();
    fh.update_pod(n);
    for (const auto& p : files) {
        const std::string name = p.filename().string();
        const uint64_t name_len = name.size();
        fh.update_pod(name_len);
        fh.update(name.data(), name.size());
#ifndef _WIN32
        struct stat st{};
        if (::stat(p.c_str(), &st) == 0) {
            fh.update_pod(static_cast<uint64_t>(st.st_size));
            fh.update_pod(static_cast<int64_t>(st.st_mtim.tv_sec));
            fh.update_pod(static_cast<int64_t>(st.st_mtim.tv_nsec));
        }
#else
        std::error_code fec;
        const uint64_t fsz = fs::file_size(p, fec);
        const auto mtime = fs::last_write_time(p, fec).time_since_epoch().count();
        fh.update_pod(fsz);
        fh.update_pod(static_cast<int64_t>(mtime));
#endif
    }
}

}  // namespace

FastHash64::FastHash64(uint64_t seed) {
    v0_ = seed + kPrime1 + kPrime2;
    v1_ = seed + kPrime2;
    v2_ = seed;
    v3_ = seed - kPrime1;
}

void FastHash64::process_block(const uint8_t block[32]) {
    v0_ = round64(v0_, read_u64_le(block + 0));
    v1_ = round64(v1_, read_u64_le(block + 8));
    v2_ = round64(v2_, read_u64_le(block + 16));
    v3_ = round64(v3_, read_u64_le(block + 24));
}

void FastHash64::update(const void* data, size_t len) {
    if (len == 0 || data == nullptr) return;
    const auto* p = static_cast<const uint8_t*>(data);
    total_len_ += len;

    if (tail_len_ > 0) {
        const size_t fill = std::min(len, 32u - tail_len_);
        std::memcpy(tail_ + tail_len_, p, fill);
        tail_len_ += fill;
        p += fill;
        len -= fill;
        if (tail_len_ == 32u) {
            process_block(tail_);
            tail_len_ = 0;
        }
    }

    while (len >= 32u) {
        process_block(p);
        p += 32u;
        len -= 32u;
    }

    if (len > 0) {
        std::memcpy(tail_, p, len);
        tail_len_ = len;
    }
}

uint64_t FastHash64::finish() const {
    uint64_t h = 0;
    if (total_len_ >= 32u) {
        h = rotl64(v0_, 1) + rotl64(v1_, 7) + rotl64(v2_, 12) + rotl64(v3_, 18);
        h = merge_round64(h, v0_);
        h = merge_round64(h, v1_);
        h = merge_round64(h, v2_);
        h = merge_round64(h, v3_);
    } else {
        h = v2_ + kPrime5;
    }
    h += total_len_;

    size_t i = 0;
    while (i + 8u <= tail_len_) {
        const uint64_t k1 = round64(0, read_u64_le(tail_ + i));
        h ^= k1;
        h = rotl64(h, 27) * kPrime1 + kPrime4;
        i += 8u;
    }
    while (i < tail_len_) {
        h ^= static_cast<uint64_t>(tail_[i]) * kPrime5;
        h = rotl64(h, 11) * kPrime1;
        ++i;
    }

    h ^= h >> 33;
    h *= kPrime2;
    h ^= h >> 29;
    h *= kPrime3;
    h ^= h >> 32;
    return h;
}

uint64_t hash_token_prefix(const int32_t* tokens, size_t count) {
    FastHash64 fh(0xD6E8FEB86659FD93ull);
    const uint64_t n = count;
    fh.update_pod(n);
    if (count > 0 && tokens != nullptr) {
        fh.update(tokens, count * sizeof(int32_t));
    }
    return fh.finish();
}

uint64_t hash_kv_page(const void* data, uint64_t bytes) {
    FastHash64 fh(0x94D049BB133111EBull);
    fh.update_pod(bytes);
    if (bytes > 0 && data != nullptr) {
        fh.update(data, static_cast<size_t>(bytes));
    }
    return fh.finish();
}

uint64_t compute_model_fingerprint(const std::string& arch,
                                   const std::string& model_dir,
                                   const std::string& lora_dir,
                                   float lora_scale,
                                   const std::string& dflash_dir,
                                   bool dense_bf16,
                                   uint32_t dense_policy_bits) {
    FastHash64 fh(0xA0761D6478BD642Full);
    fh.update(arch.data(), arch.size());
    hash_dir_files(fh, "model:", model_dir, /*include_adapter_cfg=*/false);
    hash_dir_files(fh, "lora:", lora_dir, /*include_adapter_cfg=*/true);
    if (!lora_dir.empty()) {
        uint32_t scale_bits = 0;
        std::memcpy(&scale_bits, &lora_scale, sizeof(scale_bits));
        fh.update_pod(scale_bits);
    }
    hash_dir_files(fh, "dflash:", dflash_dir, /*include_adapter_cfg=*/false);
    const uint8_t bf16_flag = dense_bf16 ? 1u : 0u;
    fh.update_pod(bf16_flag);
    fh.update("dpol:", 5);
    fh.update_pod(dense_policy_bits);
    return fh.finish();
}

namespace disk_prefix_format {

using namespace os_compat;

namespace {

uint64_t compute_header_checksum(const DiskCheckpointHeader& h) {
    FastHash64 fh(0x517CC1B727220A95ull);
    fh.update(&h, offsetof(DiskCheckpointHeader, header_checksum));
    return fh.finish();
}
}  // namespace

DiskCheckpointHeader make_checkpoint_header(const DiskCheckpointMeta& meta,
                                            const DiskPrefixCacheContext& ctx, uint32_t external_pages) {
    DiskCheckpointHeader hdr{};
    std::memcpy(hdr.magic, kDiskMagic, sizeof(kDiskMagic));
    hdr.version = kDiskFormatVersion;
    hdr.header_bytes = sizeof(DiskCheckpointHeader);
    hdr.model_fingerprint = ctx.model_fingerprint;
    hdr.kv_mode = ctx.kv_mode;
    hdr.kv_pages = meta.kv_pages;
    hdr.kv_page_bytes = meta.kv_page_bytes;
    hdr.state_bytes = meta.state_bytes->size();
    hdr.dflash_ring_bytes = meta.dflash_ring_bytes->size();
    hdr.token_count = static_cast<uint32_t>(meta.tokens->size());
    hdr.pos = meta.pos;
    hdr.prev_tok1 = meta.prev_tok1;
    hdr.prev_tok2 = meta.prev_tok2;
    hdr.token_prefix_hash = hash_token_prefix(meta.tokens->data(), meta.tokens->size());
    hdr.external_kv_pages = external_pages;
    hdr.inline_kv_pages = meta.kv_pages - external_pages;
    return hdr;
}

void finalize_checkpoint_header(DiskCheckpointHeader& h, const FastHash64& payload) {
    h.payload_checksum = payload.finish();
    h.header_checksum = compute_header_checksum(h);
}

bool compute_expected_manifest_size(const DiskCheckpointHeader& h, uint64_t& out_size) {
    uint64_t tok_bytes = 0;
    uint64_t hash_table_bytes = 0;
    uint64_t inline_kv_bytes = 0;
    if (!checked_mul_u64(static_cast<uint64_t>(h.token_count), sizeof(int32_t), tok_bytes)) return false;
    if (!checked_mul_u64(static_cast<uint64_t>(h.external_kv_pages), sizeof(uint64_t), hash_table_bytes)) return false;
    if (!checked_mul_u64(static_cast<uint64_t>(h.inline_kv_pages), h.kv_page_bytes, inline_kv_bytes)) return false;
    uint64_t total = sizeof(DiskCheckpointHeader);
    if (!checked_add_u64(total, tok_bytes, total)) return false;
    if (!checked_add_u64(total, h.state_bytes, total)) return false;
    if (!checked_add_u64(total, h.dflash_ring_bytes, total)) return false;
    if (!checked_add_u64(total, hash_table_bytes, total)) return false;
    if (!checked_add_u64(total, inline_kv_bytes, total)) return false;
    out_size = total;
    return true;
}

bool compute_logical_checkpoint_bytes(const DiskCheckpointHeader& h, uint64_t manifest_size, uint64_t& out_logical) {
    uint64_t ext_bytes = 0;
    if (!checked_mul_u64(static_cast<uint64_t>(h.external_kv_pages), h.kv_page_bytes, ext_bytes)) return false;
    return checked_add_u64(manifest_size, ext_bytes, out_logical);
}

bool is_legacy_version_header(const DiskCheckpointHeader& h) {
    return std::memcmp(h.magic, kDiskMagic, sizeof(kDiskMagic)) == 0 &&
           h.version > 0u && h.version < kDiskFormatVersion &&
           h.header_bytes == sizeof(DiskCheckpointHeader);
}

bool validate_header_structure(const DiskCheckpointHeader& h, uint64_t file_size, std::string& why) {
    if (std::memcmp(h.magic, kDiskMagic, sizeof(kDiskMagic)) != 0) {
        why = "bad magic";
        return false;
    }
    if (h.version != kDiskFormatVersion || h.header_bytes != sizeof(DiskCheckpointHeader)) {
        why = "unsupported header version/size";
        return false;
    }
    if (h.header_checksum != compute_header_checksum(h)) {
        why = "header checksum mismatch";
        return false;
    }
    if (h.token_count == 0 || h.pos <= 0 || static_cast<uint32_t>(h.pos) != h.token_count) {
        why = "invalid token count or position";
        return false;
    }
    if (static_cast<uint64_t>(h.external_kv_pages) + static_cast<uint64_t>(h.inline_kv_pages) !=
        static_cast<uint64_t>(h.kv_pages)) {
        why = "external + inline kv_pages mismatch";
        return false;
    }
    if (h.kv_pages > 0 && h.kv_page_bytes == 0) {
        why = "invalid kv_page_bytes";
        return false;
    }
    uint64_t expected_size = 0;
    if (!compute_expected_manifest_size(h, expected_size)) {
        why = "file size overflow";
        return false;
    }
    if (file_size != expected_size) {
        why = "truncated or mismatched file size";
        return false;
    }
    return true;
}

bool header_matches_context(const DiskCheckpointHeader& h, const DiskPrefixCacheContext& ctx, std::string& why) {
    if (h.model_fingerprint != ctx.model_fingerprint) {
        why = "model fingerprint mismatch";
        return false;
    }
    if (h.kv_mode != ctx.kv_mode) {
        why = "kv_mode mismatch";
        return false;
    }
    if (ctx.state_bytes > 0 && h.state_bytes != ctx.state_bytes) {
        why = "state_bytes mismatch";
        return false;
    }
    if (ctx.kv_page_bytes > 0 && h.kv_pages > 0 && h.kv_page_bytes != ctx.kv_page_bytes) {
        why = "kv_page_bytes mismatch";
        return false;
    }
    if (ctx.check_dflash_bytes && h.dflash_ring_bytes != ctx.dflash_ring_bytes) {
        why = "dflash_ring_bytes mismatch";
        return false;
    }
    return true;
}

bool parse_strict_u64(const std::string& s, uint64_t& out) {
    if (s.empty()) return false;
    uint64_t val = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - d) / 10ull) return false;
        val = val * 10ull + d;
    }
    out = val;
    return true;
}

bool parse_kvpg_filename(const std::string& name, uint64_t& out_hash, uint64_t& out_bytes) {
    // Expected: <16-hex-lowercase>-<bytes>.kvpg
    if (name.size() < 23u) return false;  // 16 + 1 + 1 + 5
    if (name.compare(name.size() - 5u, 5u, ".kvpg") != 0) return false;
    if (name[16] != '-') return false;
    uint64_t h = 0;
    for (size_t i = 0; i < 16u; ++i) {
        const char c = name[i];
        uint64_t nibble = 0;
        if (c >= '0' && c <= '9') nibble = static_cast<uint64_t>(c - '0');
        else if (c >= 'a' && c <= 'f') nibble = static_cast<uint64_t>(c - 'a' + 10);
        else return false;
        h = (h << 4) | nibble;
    }
    const std::string bytes_str = name.substr(17u, name.size() - 22u);
    uint64_t b = 0;
    if (!parse_strict_u64(bytes_str, b) || b == 0u) return false;
    out_hash = h;
    out_bytes = b;
    return true;
}

std::string format_kvpg_path(const std::string& pdir, uint64_t hash, uint64_t bytes) {
    char name[96];
    std::snprintf(name, sizeof(name), "%016llx-%llu.kvpg",
                  static_cast<unsigned long long>(hash),
                  static_cast<unsigned long long>(bytes));
    return (std::filesystem::path(pdir) / name).string();
}

KvpgReadStatus read_and_verify_kvpg_file(const std::string& page_path,
                                         uint8_t* dst,
                                         uint64_t expected_bytes,
                                         uint64_t expected_hash,
                                         std::string& why) {
    uint64_t fsz = 0;
    int64_t mtime_ns = 0;
    const FileStatResult sr = stat_regular_file(page_path, fsz, mtime_ns);
    if (sr == FileStatResult::Missing) {
        why = "missing kvpg page";
        return KvpgReadStatus::Missing;
    }
    if (sr == FileStatResult::TransientError) {
        why = "cannot stat kvpg page";
        return KvpgReadStatus::TransientIo;
    }
    if (sr == FileStatResult::NotRegular || fsz != expected_bytes) {
        why = "truncated or mismatched kvpg page size";
        return KvpgReadStatus::Corrupt;
    }
#ifndef _WIN32
    const int fd = ::open(page_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        const int saved_errno = errno;
        why = "cannot open kvpg page: " + errno_str();
        if (saved_errno == ENOENT || saved_errno == ENOTDIR) return KvpgReadStatus::Missing;
        return KvpgReadStatus::TransientIo;
    }
    bool hit_eof = false;
    const bool ok = pread_full(fd, dst, expected_bytes, 0, &hit_eof);
    const int saved_errno = errno;
#ifdef __linux__
    // Avoid polluting the Linux page cache with multi-MB .kvpg pages on 32 GB hosts running a large expert arena.
    if (ok && expected_bytes >= (1ull << 20)) {
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }
#endif
    ::close(fd);
    if (!ok) {
        if (hit_eof) {
            why = "truncated kvpg page read";
            return KvpgReadStatus::Corrupt;
        }
        errno = saved_errno;
        why = "kvpg page read failed: " + errno_str();
        return KvpgReadStatus::TransientIo;
    }
#else
    std::ifstream ifs(page_path, std::ios::binary);
    if (!ifs.is_open()) {
        uint64_t tmp_sz = 0;
        int64_t tmp_mt = 0;
        if (stat_regular_file(page_path, tmp_sz, tmp_mt) == FileStatResult::Missing) {
            why = "missing kvpg page";
            return KvpgReadStatus::Missing;
        }
        why = "cannot open kvpg page";
        return KvpgReadStatus::TransientIo;
    }
    ifs.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(expected_bytes));
    const bool hit_eof = ifs.eof();
    const bool ok = static_cast<bool>(ifs);
    ifs.close();
    if (!ok) {
        if (hit_eof) {
            why = "truncated kvpg page read";
            return KvpgReadStatus::Corrupt;
        }
        why = "kvpg page read failed";
        return KvpgReadStatus::TransientIo;
    }
#endif
    if (hash_kv_page(dst, expected_bytes) != expected_hash) {
        why = "kvpg page checksum mismatch";
        return KvpgReadStatus::Corrupt;
    }
    return KvpgReadStatus::Ok;
}

}  // namespace disk_prefix_format
}  // namespace extensa
