#include "extensa/kit/spec_lookup.hpp"

#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

namespace extensa::kit {

namespace {

// Binary format layout (all little-endian, native struct packing):
//   [0..7]    magic "EXSC0001"
//   [8..11]   uint32 version (=1)
//   [12..15]  uint32 header_bytes (=64)
//   [16..23]  uint64 model_fingerprint
//   [24..31]  uint64 pos (logical ring position)
//   [32..39]  uint64 total_recorded
//   [40..47]  uint64 total_proposals
//   [48..55]  uint64 total_accepted
//   [56..63]  uint64 payload_checksum (FNV-1a 64 over everything after the header)
//   [64..]    payload:
//               uint32 ring_size      (always kCapacity when allocated, 0 when empty)
//               int32  ring[ring_size]
//               per window w in {0,1}:
//                 uint32 table_slots  (kSets*kWays when allocated, 0 when empty)
//                 struct { uint64 key; uint64 end1; } slots[table_slots]
//                 double hits
//                 double misses
constexpr char kMagic[8] = {'E', 'X', 'S', 'C', '0', '0', '0', '1'};
constexpr uint32_t kFormatVersion = 1u;
constexpr uint32_t kHeaderBytes = 64u;

struct SuffixCacheHeader {
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint64_t model_fingerprint;
    uint64_t pos;
    uint64_t total_recorded;
    uint64_t total_proposals;
    uint64_t total_accepted;
    uint64_t payload_checksum;
};
static_assert(sizeof(SuffixCacheHeader) == kHeaderBytes, "SuffixCacheHeader must be 64 bytes");

uint64_t fnv1a64(const void* data, size_t len, uint64_t h = 14695981039346656037ull) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

template <typename T>
uint64_t fnv1a64_pod(const T& v, uint64_t h = 14695981039346656037ull) {
    return fnv1a64(&v, sizeof(v), h);
}

bool write_all(std::ofstream& ofs, const void* data, size_t len) {
    ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
    return ofs.good();
}

bool read_all(std::ifstream& ifs, void* data, size_t len) {
    ifs.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(len));
    return ifs.good() || static_cast<size_t>(ifs.gcount()) == len;
}

// Source-file extensions considered seedable (text source code only).
bool is_seedable_extension(const std::string& ext) {
    static constexpr const char* kExts[] = {
        ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".inl",
        ".cu", ".cuh", ".m", ".mm",
        ".py", ".pyi",
        ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
        ".rs", ".go", ".java", ".kt", ".kts", ".scala",
        ".cs", ".fs", ".vb",
        ".sh", ".bash", ".zsh", ".fish",
        ".rb", ".php", ".pl", ".pm",
        ".lua", ".r", ".jl", ".swift",
        ".json", ".toml", ".yaml", ".yml", ".xml", ".cfg", ".ini", ".conf",
        ".md", ".txt", ".rst",
        ".cmake", ".mk", ".gradle", ".groovy",
        ".sql", ".graphql", ".proto",
        ".css", ".scss", ".less", ".html", ".htm",
        ".dockerfile", ".tf", ".hcl",
    };
    std::string lower = ext;
    for (char& c : lower) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    for (const char* e : kExts) {
        if (lower == e) return true;
    }
    // Extensionless files like "Makefile", "Dockerfile" are handled by the caller.
    return false;
}

bool is_skipped_dirname(const std::string& name) {
    static constexpr const char* kSkip[] = {
        ".git", ".hg", ".svn",
        "build", "node_modules", "target", "out", "dist",
        "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
        ".idea", ".vscode", ".fleet",
        "venv", ".venv", "env", ".env",
        "vendor", "third_party", "external", "deps",
        "coverage", ".coverage", "htmlcov",
        ".next", ".nuxt", ".cache", ".parcel-cache",
        "Pods", "DerivedData",
        ".gradle", ".m2", ".ivy2",
    };
    for (const char* s : kSkip) {
        if (name == s) return true;
    }
    return false;
}

bool looks_binary(const std::string& path, size_t max_bytes) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return true;
    char buf[8192];
    const size_t to_read = std::min(max_bytes, sizeof(buf));
    ifs.read(buf, static_cast<std::streamsize>(to_read));
    const std::streamsize n = ifs.gcount();
    if (n <= 0) return false;  // empty file is fine (just no tokens)
    int null_bytes = 0;
    for (std::streamsize i = 0; i < n; ++i) {
        if (buf[i] == '\0') ++null_bytes;
    }
    // Heuristic: >2% null bytes in the first chunk means binary.
    return null_bytes > (n / 50);
}

}  // namespace

bool CrossRequestSuffixCache::save_to_file(const std::string& path, std::string& err) {
    std::lock_guard<std::mutex> lock(mu_);
    err.clear();
    if (path.empty()) {
        err = "empty path";
        return false;
    }

    // Build payload in memory first so we can checksum it before writing.
    std::vector<uint8_t> payload;
    {
        const uint32_t ring_size = ring_.empty() ? 0u : static_cast<uint32_t>(ring_.size());
        const uint8_t* rs = reinterpret_cast<const uint8_t*>(&ring_size);
        payload.insert(payload.end(), rs, rs + sizeof(ring_size));
        if (ring_size > 0u) {
            const uint8_t* rd = reinterpret_cast<const uint8_t*>(ring_.data());
            payload.insert(payload.end(), rd, rd + ring_size * sizeof(int32_t));
        }
        for (size_t w = 0; w < kWindows.size(); ++w) {
            const HistoryTable& tbl = tables_[w];
            const uint32_t n_slots = tbl.slots.empty() ? 0u : static_cast<uint32_t>(tbl.slots.size());
            const uint8_t* ns = reinterpret_cast<const uint8_t*>(&n_slots);
            payload.insert(payload.end(), ns, ns + sizeof(n_slots));
            if (n_slots > 0u) {
                const uint8_t* sd = reinterpret_cast<const uint8_t*>(tbl.slots.data());
                payload.insert(payload.end(), sd, sd + n_slots * sizeof(HistoryTable::Slot));
            }
            const uint8_t* hp = reinterpret_cast<const uint8_t*>(&estimates_[w].hits);
            payload.insert(payload.end(), hp, hp + sizeof(double));
            const uint8_t* mp = reinterpret_cast<const uint8_t*>(&estimates_[w].misses);
            payload.insert(payload.end(), mp, mp + sizeof(double));
        }
    }

    SuffixCacheHeader hdr{};
    std::memcpy(hdr.magic, kMagic, 8);
    hdr.version = kFormatVersion;
    hdr.header_bytes = kHeaderBytes;
    hdr.model_fingerprint = model_fingerprint_;
    hdr.pos = pos_;
    hdr.total_recorded = total_recorded_;
    hdr.total_proposals = total_proposals_;
    hdr.total_accepted = total_accepted_;
    hdr.payload_checksum = fnv1a64(payload.data(), payload.size());

    // Ensure parent directory exists before atomic .tmp + rename write.
    {
        std::error_code parent_ec;
        const auto parent = std::filesystem::path(path).parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent, parent_ec);
        }
    }
    // Atomic write: write to .tmp then rename.
    const std::string tmp_path = path + ".tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            err = "cannot open " + tmp_path + " for writing";
            return false;
        }
        if (!write_all(ofs, &hdr, sizeof(hdr)) ||
            (!payload.empty() && !write_all(ofs, payload.data(), payload.size()))) {
            err = "write failed for " + tmp_path;
            ofs.close();
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
        ofs.flush();
        if (!ofs.good()) {
            err = "flush failed for " + tmp_path;
            ofs.close();
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
    }

    std::error_code ec;
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        err = "rename " + tmp_path + " -> " + path + " failed: " + ec.message();
        std::filesystem::remove(tmp_path, ec);
        return false;
    }

    dirty_ = false;
    requests_since_save_ = 0u;
    return true;
}

bool CrossRequestSuffixCache::load_from_file(const std::string& path, std::string& err) {
    std::lock_guard<std::mutex> lock(mu_);
    err.clear();
    if (path.empty()) {
        err = "empty path";
        return false;
    }

    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        err = "file does not exist: " + path;
        return false;  // not an error — just nothing to load yet
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "cannot open " + path;
        std::fprintf(stderr, "[extensa] suffix-cache: cannot open %s (%s); starting empty\n",
                     path.c_str(), err.c_str());
        return false;
    }

    SuffixCacheHeader hdr{};
    if (!read_all(ifs, &hdr, sizeof(hdr))) {
        err = "truncated header in " + path;
        std::fprintf(stderr, "[extensa] suffix-cache: %s; starting empty\n", err.c_str());
        return false;
    }

    if (std::memcmp(hdr.magic, kMagic, 8) != 0) {
        err = "bad magic in " + path;
        std::fprintf(stderr, "[extensa] suffix-cache: %s; starting empty\n", err.c_str());
        return false;
    }
    if (hdr.version != kFormatVersion) {
        err = "unsupported version " + std::to_string(hdr.version) + " in " + path;
        std::fprintf(stderr, "[extensa] suffix-cache: %s; starting empty\n", err.c_str());
        return false;
    }
    if (hdr.header_bytes != kHeaderBytes) {
        err = "bad header size in " + path;
        std::fprintf(stderr, "[extensa] suffix-cache: %s; starting empty\n", err.c_str());
        return false;
    }
    if (hdr.model_fingerprint != model_fingerprint_) {
        err = "model fingerprint mismatch in " + path + " (file=" +
              std::to_string(hdr.model_fingerprint) + ", current=" +
              std::to_string(model_fingerprint_) + ")";
        std::fprintf(stderr, "[extensa] suffix-cache: %s; starting empty\n", err.c_str());
        return false;
    }

    // Read payload and verify checksum.
    std::vector<uint8_t> payload;
    {
        ifs.seekg(0, std::ios::end);
        const std::streamoff file_size = ifs.tellg();
        if (file_size < static_cast<std::streamoff>(kHeaderBytes)) {
            err = "file too small: " + path;
            std::fprintf(stderr, "[extensa] suffix-cache: %s; starting empty\n", err.c_str());
            return false;
        }
        const size_t payload_size = static_cast<size_t>(file_size) - kHeaderBytes;
        // Sanity cap: ring (256 KiB) + 2 tables (2 MiB) + estimates — anything larger is corrupt.
        constexpr size_t kMaxPayload = 8u * 1024u * 1024u;
        if (payload_size > kMaxPayload) {
            err = "payload too large (" + std::to_string(payload_size) + " bytes) in " + path;
            std::fprintf(stderr, "[extensa] suffix-cache: %s; starting empty\n", err.c_str());
            return false;
        }
        payload.resize(payload_size);
        ifs.seekg(kHeaderBytes, std::ios::beg);
        if (payload_size > 0u && !read_all(ifs, payload.data(), payload_size)) {
            err = "truncated payload in " + path;
            std::fprintf(stderr, "[extensa] suffix-cache: %s; starting empty\n", err.c_str());
            return false;
        }
    }

    const uint64_t actual_checksum = fnv1a64(payload.data(), payload.size());
    if (actual_checksum != hdr.payload_checksum) {
        err = "checksum mismatch in " + path;
        std::fprintf(stderr, "[extensa] suffix-cache: %s; starting empty\n", err.c_str());
        return false;
    }

    // Parse payload.
    size_t off = 0u;
    auto take = [&](void* dst, size_t len) -> bool {
        if (off + len > payload.size()) return false;
        std::memcpy(dst, payload.data() + off, len);
        off += len;
        return true;
    };

    uint32_t ring_size = 0u;
    if (!take(&ring_size, sizeof(ring_size))) {
        err = "corrupt payload (ring_size) in " + path;
        std::fprintf(stderr, "[extensa] suffix-cache: %s; starting empty\n", err.c_str());
        return false;
    }
    if (ring_size != 0u && ring_size != kCapacity) {
        err = "corrupt payload (invalid ring_size) in " + path;
        std::fprintf(stderr, "[extensa] suffix-cache: %s; starting empty\n", err.c_str());
        return false;
    }

    std::vector<int32_t> new_ring;
    if (ring_size > 0u) {
        new_ring.resize(ring_size);
        if (!take(new_ring.data(), ring_size * sizeof(int32_t))) {
            err = "corrupt payload (ring data) in " + path;
            std::fprintf(stderr, "[extensa] suffix-cache: %s; starting empty\n", err.c_str());
            return false;
        }
    }

    std::array<std::vector<HistoryTable::Slot>, kWindows.size()> new_slots;
    std::array<Estimate, kWindows.size()> new_estimates{};
    for (size_t w = 0; w < kWindows.size(); ++w) {
        uint32_t n_slots = 0u;
        if (!take(&n_slots, sizeof(n_slots))) {
            err = "corrupt payload (table size) in " + path;
            std::fprintf(stderr, "[extensa] suffix-cache: %s; starting empty\n", err.c_str());
            return false;
        }
        if (n_slots != 0u && n_slots != kSets * kWays) {
            err = "corrupt payload (invalid table size) in " + path;
            std::fprintf(stderr, "[extensa] suffix-cache: %s; starting empty\n", err.c_str());
            return false;
        }
        if (n_slots > 0u) {
            new_slots[w].resize(n_slots);
            if (!take(new_slots[w].data(), n_slots * sizeof(HistoryTable::Slot))) {
                err = "corrupt payload (table data) in " + path;
                std::fprintf(stderr, "[extensa] suffix-cache: %s; starting empty\n", err.c_str());
                return false;
            }
        }
        if (!take(&new_estimates[w].hits, sizeof(double)) ||
            !take(&new_estimates[w].misses, sizeof(double)) ||
            !std::isfinite(new_estimates[w].hits) || new_estimates[w].hits < 0.0 ||
            !std::isfinite(new_estimates[w].misses) || new_estimates[w].misses < 0.0) {
            err = "corrupt payload (estimates) in " + path;
            std::fprintf(stderr, "[extensa] suffix-cache: %s; starting empty\n", err.c_str());
            return false;
        }
    }

    if (off != payload.size()) {
        err = "trailing bytes in payload of " + path;
        std::fprintf(stderr, "[extensa] suffix-cache: %s; starting empty\n", err.c_str());
        return false;
    }

    // All validated — commit the loaded state.
    ring_ = std::move(new_ring);
    pos_ = hdr.pos;
    for (size_t w = 0; w < kWindows.size(); ++w) {
        tables_[w].slots = std::move(new_slots[w]);
        estimates_[w] = new_estimates[w];
    }
    total_recorded_ = hdr.total_recorded;
    total_proposals_ = hdr.total_proposals;
    total_accepted_ = hdr.total_accepted;
    last_proposal_.clear();
    last_window_ = -1;
    dirty_ = false;
    requests_since_save_ = 0u;
    return true;
}

// --- Repo / workspace seeding ---

namespace {

struct SeedLimits {
    size_t max_file_bytes = 256u * 1024u;       // skip files larger than 256 KiB
    size_t max_total_bytes = 2u * 1024u * 1024u; // cap total seeded bytes at 2 MiB
    size_t max_files = 4096u;                     // hard file count cap
    uint32_t max_time_ms = 250u;                  // startup budget
};

}  // namespace

// Scan `dir` for source files, tokenize them with `tokenizer`, and feed the token IDs
// into this cache via seed_tokens(). Respects skip-dirs (.git/build/node_modules/target/...),
// binary-file detection, per-file and total byte caps, and a wall-clock budget so startup
// adds < 250 ms. Returns the number of files seeded; negative on error.
int64_t seed_suffix_cache_from_directory(CrossRequestSuffixCache& cache,
                                          const extensa::tokenizer::TiktokenTokenizer& tokenizer,
                                          const std::string& dir,
                                          std::string& err) {
    err.clear();
    if (dir.empty()) {
        err = "empty seed directory";
        return -1;
    }

    const SeedLimits limits{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(limits.max_time_ms);

    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec) || ec) {
        err = "not a directory: " + dir;
        return -1;
    }

    // Collect candidate files with their modification times, most-recent first.
    struct Candidate {
        std::filesystem::path path;
        std::filesystem::file_time_type mtime;
        uint64_t size;
    };
    std::vector<Candidate> candidates;

    std::filesystem::recursive_directory_iterator it(
        dir, std::filesystem::directory_options::skip_permission_denied, ec);
    if (ec) {
        err = "cannot iterate " + dir + ": " + ec.message();
        return -1;
    }
    const std::filesystem::recursive_directory_iterator end{};

    size_t total_bytes = 0u;
    for (; it != end; it.increment(ec)) {
        if (ec) { ec.clear(); continue; }
        if (std::chrono::steady_clock::now() >= deadline) break;
        if (candidates.size() >= limits.max_files * 4u) break;  // soft cap during scan

        const auto& entry = *it;
        std::error_code e2;
        if (entry.is_directory(e2)) {
            const std::string fname = entry.path().filename().string();
            if (is_skipped_dirname(fname)) {
                it.disable_recursion_pending();
            }
            continue;
        }
        if (!entry.is_regular_file(e2) || e2) continue;

        const std::string fname = entry.path().filename().string();
        const std::string ext = entry.path().extension().string();
        // Accept known source extensions, plus extensionless files like Makefile/Dockerfile.
        const bool extless_ok = ext.empty() &&
            (fname == "Makefile" || fname == "Dockerfile" || fname == "CMakeLists.txt" ||
             fname == "Rakefile" || fname == "Gemfile" || fname == "BUILD" ||
             fname == "WORKSPACE" || fname == "justfile" || fname == "Justfile");
        if (!is_seedable_extension(ext) && !extless_ok) continue;

        const uint64_t fsize = entry.file_size(e2);
        if (e2 || fsize == 0u || fsize > limits.max_file_bytes) continue;
        if (total_bytes + fsize > limits.max_total_bytes) continue;

        const auto mtime = entry.last_write_time(e2);
        if (e2) continue;

        candidates.push_back(Candidate{entry.path(), mtime, fsize});
        total_bytes += fsize;
    }

    // Most-recently-modified first.
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& a, const Candidate& b) { return a.mtime > b.mtime; });

    int64_t files_seeded = 0;
    size_t bytes_seeded = 0;
    for (const auto& cand : candidates) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        if (files_seeded >= static_cast<int64_t>(limits.max_files)) break;
        if (bytes_seeded + cand.size > limits.max_total_bytes) break;

        if (looks_binary(cand.path.string(), 8192u)) continue;

        std::ifstream ifs(cand.path, std::ios::binary);
        if (!ifs) continue;
        std::string content;
        content.resize(static_cast<size_t>(cand.size));
        ifs.read(content.data(), static_cast<std::streamsize>(cand.size));
        const std::streamsize nread = ifs.gcount();
        if (nread <= 0) continue;
        content.resize(static_cast<size_t>(nread));

        const std::vector<int32_t> tokens = tokenizer.encode(content, /*allow_special=*/false);
        if (tokens.size() < 5u) continue;

        cache.seed_tokens(tokens);
        ++files_seeded;
        bytes_seeded += static_cast<size_t>(nread);
    }

    return files_seeded;
}

}  // namespace extensa::kit
