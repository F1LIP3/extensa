#pragma once

// Binary shard writer/reader for Mistral 5 MTP hidden-state dumps (--dump-last-hidden).
//
// Format "EXTMTP01" (little-endian, streaming-safe, O(1) RAM):
//   Header (64 bytes):
//     [0..7]   char     magic[8]    = "EXTMTP01"
//     [8..11]  uint32_t version     = 1
//     [12..15] uint32_t hidden_dim  (e.g. 3072)
//     [16..19] uint32_t top_k       (default 32, clamped to vocab_size)
//     [20..23] uint32_t vocab_size  (e.g. 262144)
//     [24..27] uint32_t flags       (bit 0: has_top_k_logits, bit 1: post_final_norm)
//     [28..31] uint32_t reserved0   = 0
//     [32..39] uint64_t num_tokens  (updated on every flush_header / close)
//     [40..63] uint64_t reserved[3] = {0, 0, 0}
//
//   Per-token record (8 + 2 * hidden_dim + 8 * top_k bytes):
//     int32_t  token_id
//     uint32_t seq_pos              (0 marks start of a new sequence/document)
//     uint16_t h_last_bf16[hidden_dim]
//     int32_t  topk_ids[top_k]      (descending logit order)
//     float    topk_logits[top_k]

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace extensa::models::mistral5 {

inline constexpr char kMtpHiddenMagic[8] = {'E', 'X', 'T', 'M', 'T', 'P', '0', '1'};
inline constexpr uint32_t kMtpHiddenVersion = 1u;
inline constexpr uint32_t kMtpHiddenTopK = 32u;
inline constexpr uint32_t kMtpHiddenFlagTopK = 1u << 0;
inline constexpr uint32_t kMtpHiddenFlagPostNorm = 1u << 1;

struct MtpHiddenHeader {
    char magic[8]{'E', 'X', 'T', 'M', 'T', 'P', '0', '1'};
    uint32_t version{kMtpHiddenVersion};
    uint32_t hidden_dim{0};
    uint32_t top_k{0};
    uint32_t vocab_size{0};
    uint32_t flags{0};
    uint32_t reserved0{0};
    uint64_t num_tokens{0};
    uint64_t reserved[3]{0, 0, 0};
};
static_assert(sizeof(MtpHiddenHeader) == 64);

inline uint64_t mtp_hidden_record_bytes(uint32_t hidden_dim, uint32_t top_k) {
    return 8ull + 2ull * hidden_dim + 8ull * top_k;
}

inline uint16_t f32_to_bf16_rne(float value) {
    uint32_t bits = std::bit_cast<uint32_t>(value);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        if ((bits & 0x007fffffu) != 0u) bits |= 0x00400000u;
        return static_cast<uint16_t>(bits >> 16);
    }
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}

class MtpHiddenWriter {
  public:
    MtpHiddenWriter() = default;
    ~MtpHiddenWriter() { close(); }

    MtpHiddenWriter(const MtpHiddenWriter&) = delete;
    MtpHiddenWriter& operator=(const MtpHiddenWriter&) = delete;

    bool is_open() const { return file_ != nullptr; }
    uint64_t num_tokens() const { return header_.num_tokens; }
    const MtpHiddenHeader& header() const { return header_; }

    bool open(const std::string& path,
              uint32_t hidden_dim,
              uint32_t top_k,
              uint32_t vocab_size,
              uint32_t flags,
              std::string& err) {
        close();
        if (hidden_dim == 0 || vocab_size == 0) {
            err = "MtpHiddenWriter: hidden_dim and vocab_size must be non-zero";
            return false;
        }
        file_ = std::fopen(path.c_str(), "wb");
        if (!file_) {
            err = "cannot open --dump-last-hidden output file: " + path;
            return false;
        }
        header_ = MtpHiddenHeader{};
        header_.hidden_dim = hidden_dim;
        header_.top_k = top_k;
        header_.vocab_size = vocab_size;
        header_.flags = flags;
        header_.num_tokens = 0;
        if (std::fwrite(&header_, sizeof(header_), 1, file_) != 1) {
            err = "failed to write EXTMTP01 header to " + path;
            close();
            return false;
        }
        return true;
    }

    bool write_rows(std::span<const int32_t> tokens,
                    uint32_t seq_pos_base,
                    std::span<const uint16_t> h_bf16,
                    std::span<const int32_t> topk_ids,
                    std::span<const float> topk_logits,
                    std::string& err) {
        if (!file_) {
            err = "MtpHiddenWriter is not open";
            return false;
        }
        const size_t n = tokens.size();
        const size_t d = header_.hidden_dim;
        const size_t k = header_.top_k;
        if (h_bf16.size() != n * d || topk_ids.size() != n * k || topk_logits.size() != n * k) {
            err = "MtpHiddenWriter::write_rows buffer size mismatch";
            return false;
        }
        const size_t rec_bytes = static_cast<size_t>(mtp_hidden_record_bytes(header_.hidden_dim, header_.top_k));
        row_buf_.resize(rec_bytes);
        for (size_t i = 0; i < n; ++i) {
            uint8_t* p = row_buf_.data();
            const int32_t tid = tokens[i];
            const uint32_t pos = seq_pos_base + static_cast<uint32_t>(i);
            std::memcpy(p, &tid, sizeof(tid));
            p += sizeof(tid);
            std::memcpy(p, &pos, sizeof(pos));
            p += sizeof(pos);
            std::memcpy(p, h_bf16.data() + i * d, d * sizeof(uint16_t));
            p += d * sizeof(uint16_t);
            if (k > 0) {
                std::memcpy(p, topk_ids.data() + i * k, k * sizeof(int32_t));
                p += k * sizeof(int32_t);
                std::memcpy(p, topk_logits.data() + i * k, k * sizeof(float));
            }
            if (std::fwrite(row_buf_.data(), 1, rec_bytes, file_) != rec_bytes) {
                err = "failed to write EXTMTP01 token record";
                return false;
            }
        }
        header_.num_tokens += n;
        return true;
    }

    bool flush_header(std::string& err) {
        if (!file_) return true;
        if (std::fseek(file_, 0, SEEK_SET) != 0 ||
            std::fwrite(&header_, sizeof(header_), 1, file_) != 1 ||
            std::fseek(file_, 0, SEEK_END) != 0 ||
            std::fflush(file_) != 0) {
            err = "failed to flush EXTMTP01 header";
            return false;
        }
        return true;
    }

    void close() {
        if (file_) {
            std::string ignored;
            (void) flush_header(ignored);
            std::fclose(file_);
            file_ = nullptr;
        }
    }

  private:
    std::FILE* file_{nullptr};
    MtpHiddenHeader header_{};
    std::vector<uint8_t> row_buf_;
};

inline bool read_mtp_hidden_header(const std::string& path, MtpHiddenHeader& out, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open EXTMTP01 file: " + path;
        return false;
    }
    MtpHiddenHeader hdr{};
    const size_t got = std::fread(&hdr, sizeof(hdr), 1, f);
    std::fclose(f);
    if (got != 1) {
        err = "truncated EXTMTP01 header: " + path;
        return false;
    }
    if (std::memcmp(hdr.magic, kMtpHiddenMagic, sizeof(kMtpHiddenMagic)) != 0 ||
        hdr.version != kMtpHiddenVersion || hdr.hidden_dim == 0 || hdr.vocab_size == 0) {
        err = "invalid EXTMTP01 header: " + path;
        return false;
    }
    out = hdr;
    return true;
}

}  // namespace extensa::models::mistral5
