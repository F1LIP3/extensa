#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace extensa {

// Fast 4-lane 64-bit streaming hash/checksum (memory-bandwidth speed for 100-300 MiB checkpoints).
class FastHash64 {
public:
    explicit FastHash64(uint64_t seed = 0x9E3779B97F4A7C15ull);

    void update(const void* data, size_t len);

    template <typename T>
    void update_pod(const T& v) {
        update(&v, sizeof(v));
    }

    uint64_t finish() const;

private:
    void process_block(const uint8_t block[32]);

    uint64_t v0_{0};
    uint64_t v1_{0};
    uint64_t v2_{0};
    uint64_t v3_{0};
    uint64_t total_len_{0};
    uint8_t tail_[32]{};
    size_t tail_len_{0};
};

// Deterministic 64-bit hash of a token prefix.
uint64_t hash_token_prefix(const int32_t* tokens, size_t count);

// Deterministic 64-bit content hash of a completed KV page payload.
uint64_t hash_kv_page(const void* data, uint64_t bytes);

// Computes a deterministic 64-bit fingerprint for a model checkpoint (+ optional LoRA, DFlash2, dense mode/policy).
uint64_t compute_model_fingerprint(const std::string& arch,
                                   const std::string& model_dir,
                                   const std::string& lora_dir,
                                   float lora_scale,
                                   const std::string& dflash_dir,
                                   bool dense_bf16,
                                   uint32_t dense_policy_bits = 0u);

struct DiskPrefixCacheContext;
struct DiskCheckpointMeta;

namespace disk_prefix_format {

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline constexpr char kDiskMagic[8] = {'E', 'X', 'P', 'C', '0', '0', '0', '1'};
// Format v3: content-addressed deduplicated 1,024-token KV pages under pages/<hash16>-<bytes>.kvpg.
// Stale v1/v2 monolithic .ecpk files are automatically purged on open().
inline constexpr uint32_t kDiskFormatVersion = 3u;

struct DiskCheckpointHeader {
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint64_t model_fingerprint;
    uint32_t kv_mode;
    uint32_t kv_pages;
    uint64_t kv_page_bytes;
    uint64_t state_bytes;
    uint64_t dflash_ring_bytes;
    uint32_t token_count;
    int32_t pos;
    int32_t prev_tok1;
    int32_t prev_tok2;
    uint64_t token_prefix_hash;
    uint64_t payload_checksum;
    uint32_t external_kv_pages;
    uint32_t inline_kv_pages;
    uint64_t reserved[3];
    uint64_t header_checksum;
};
static_assert(sizeof(DiskCheckpointHeader) == 128);
static_assert(offsetof(DiskCheckpointHeader, header_checksum) == 120);

DiskCheckpointHeader make_checkpoint_header(const DiskCheckpointMeta& meta,
                                            const DiskPrefixCacheContext& ctx, uint32_t external_pages);
void finalize_checkpoint_header(DiskCheckpointHeader& h, const FastHash64& payload);
bool compute_expected_manifest_size(const DiskCheckpointHeader& h, uint64_t& out_size);
bool compute_logical_checkpoint_bytes(const DiskCheckpointHeader& h, uint64_t manifest_size, uint64_t& out_logical);
bool is_legacy_version_header(const DiskCheckpointHeader& h);
bool validate_header_structure(const DiskCheckpointHeader& h, uint64_t file_size, std::string& why);
bool header_matches_context(const DiskCheckpointHeader& h, const DiskPrefixCacheContext& ctx, std::string& why);
bool parse_strict_u64(const std::string& s, uint64_t& out);
bool parse_kvpg_filename(const std::string& name, uint64_t& out_hash, uint64_t& out_bytes);
std::string format_kvpg_path(const std::string& pdir, uint64_t hash, uint64_t bytes);

enum class KvpgReadStatus : uint8_t {
    Ok = 0,
    Missing,
    Corrupt,
    TransientIo,
};

KvpgReadStatus read_and_verify_kvpg_file(const std::string& page_path,
                                         uint8_t* dst,
                                         uint64_t expected_bytes,
                                         uint64_t expected_hash,
                                         std::string& why);

}  // namespace disk_prefix_format
}  // namespace extensa
