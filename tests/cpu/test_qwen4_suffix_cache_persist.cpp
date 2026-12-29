#include "extensa/core/assert.hpp"
#include "extensa/core/win_compat.hpp"

#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/suffix_cache.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using extensa::models::qwen4_moe::CrossRequestSuffixCache;
using extensa::models::qwen4_moe::seed_suffix_cache_from_directory;

namespace {

// Build a minimal synthetic tiktoken tokenizer in a temp directory (same pattern as
// test_core_server_cache.cpp phase13a) so seeding tests can run CPU-only.
fs::path make_synthetic_tokenizer_dir() {
    const fs::path tok_dir =
        fs::temp_directory_path() / ("extensa-sc-persist-tok-" + std::to_string(extensa::compat::current_pid()));
    fs::remove_all(tok_dir);
    fs::create_directories(tok_dir);

    auto b64_enc = [](const std::string& raw) -> std::string {
        static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        size_t i = 0;
        while (i < raw.size()) {
            const uint32_t a = static_cast<uint8_t>(raw[i++]);
            const bool has_b = (i < raw.size());
            const uint32_t b = has_b ? static_cast<uint8_t>(raw[i++]) : 0u;
            const bool has_c = (i < raw.size());
            const uint32_t c = has_c ? static_cast<uint8_t>(raw[i++]) : 0u;
            const uint32_t v = (a << 16) | (b << 8) | c;
            out.push_back(kTab[(v >> 18) & 63u]);
            out.push_back(kTab[(v >> 12) & 63u]);
            out.push_back(has_b ? kTab[(v >> 6) & 63u] : '=');
            out.push_back(has_c ? kTab[v & 63u] : '=');
        }
        return out;
    };

    {
        std::ofstream mf(tok_dir / "tiktoken.model");
        EXTENSA_ASSERT(mf.is_open());
        for (uint32_t b = 0; b < 256u; ++b) {
            const std::string s(1, static_cast<char>(b));
            mf << b64_enc(s) << ' ' << b << '\n';
        }
        const char* merges[] = {"th", "he", "the", " the", "in", "er", "on", "at", "an", "es", "re", "or",
                                "is", "it", "en", "to", " to", "of", " of", "and", " and", "hello", " world",
                                "int", "void", "return", "const", "auto", "struct", "class", "namespace"};
        uint32_t rank = 256u;
        for (const char* m : merges) {
            mf << b64_enc(std::string(m)) << ' ' << rank++ << '\n';
        }
        std::ofstream cf(tok_dir / "tokenizer_config.json");
        EXTENSA_ASSERT(cf.is_open());
        cf << R"({"added_tokens_decoder":{"248044":{"content":"<|endoftext|>"},"248046":{"content":"<|im_end|>"}}})";
    }
    return tok_dir;
}

}  // namespace

void test_suffix_cache_persistence_roundtrip() {
    const fs::path tmp_dir =
        fs::temp_directory_path() / ("extensa-sc-roundtrip-" + std::to_string(extensa::compat::current_pid()));
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);
    const std::string cache_path = (tmp_dir / "suffix.bin").string();

    constexpr uint64_t kFp = 0xDEADBEEFCAFEBABEull;

    // Record some outputs into cache A.
    CrossRequestSuffixCache cache_a;
    cache_a.set_enabled_override(1);
    cache_a.set_model_fingerprint(kFp);
    const std::vector<int32_t> req1 = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
    const std::vector<int32_t> req2 = {200, 201, 202, 203, 204, 205, 206, 207, 208, 209};
    cache_a.record_output(req1);
    cache_a.record_output(req2);
    EXTENSA_ASSERT(cache_a.is_dirty());

    // Capture proposals from cache A.
    int32_t out_a[16]{};
    const int32_t q8[8] = {10, 20, 30, 40, 50, 60, 70, 80};
    const auto pa = cache_a.propose(q8, 8u, out_a, 8u);
    EXTENSA_ASSERT(pa.count == 4u);
    EXTENSA_ASSERT(out_a[0] == 90 && out_a[1] == 100 && out_a[2] == 110 && out_a[3] == 120);

    // Save cache A to disk.
    std::string err;
    EXTENSA_ASSERT_MSG(cache_a.save_to_file(cache_path, err), err.c_str());
    EXTENSA_ASSERT(!cache_a.is_dirty());
    EXTENSA_ASSERT(fs::exists(cache_path));
    EXTENSA_ASSERT(!fs::exists(cache_path + ".tmp"));  // atomic rename cleaned up

    // Load into a fresh cache B and verify identical proposals.
    CrossRequestSuffixCache cache_b;
    cache_b.set_enabled_override(1);
    cache_b.set_model_fingerprint(kFp);
    EXTENSA_ASSERT_MSG(cache_b.load_from_file(cache_path, err), err.c_str());
    EXTENSA_ASSERT(!cache_b.is_dirty());
    EXTENSA_ASSERT(cache_b.total_recorded() == cache_a.total_recorded());

    int32_t out_b[16]{};
    const auto pb = cache_b.propose(q8, 8u, out_b, 8u);
    EXTENSA_ASSERT(pb.count == pa.count);
    EXTENSA_ASSERT(pb.match_len == pa.match_len);
    EXTENSA_ASSERT(pb.window_idx == pa.window_idx);
    for (uint32_t i = 0; i < pa.count; ++i) {
        EXTENSA_ASSERT(out_b[i] == out_a[i]);
    }

    // Window-4 proposal should also match.
    const int32_t q4[4] = {200, 201, 202, 203};
    int32_t out_a4[8]{}, out_b4[8]{};
    const auto pa4 = cache_a.propose(q4, 4u, out_a4, 8u);
    const auto pb4 = cache_b.propose(q4, 4u, out_b4, 8u);
    EXTENSA_ASSERT(pa4.count == pb4.count && pa4.count > 0u);
    for (uint32_t i = 0; i < pa4.count; ++i) {
        EXTENSA_ASSERT(out_a4[i] == out_b4[i]);
    }

    // Record more into B, save again, reload into C — verify accumulation persists.
    const std::vector<int32_t> req3 = {300, 301, 302, 303, 304, 305, 306, 307, 308, 309};
    cache_b.record_output(req3);
    EXTENSA_ASSERT(cache_b.is_dirty());
    EXTENSA_ASSERT_MSG(cache_b.save_to_file(cache_path, err), err.c_str());

    CrossRequestSuffixCache cache_c;
    cache_c.set_enabled_override(1);
    cache_c.set_model_fingerprint(kFp);
    EXTENSA_ASSERT_MSG(cache_c.load_from_file(cache_path, err), err.c_str());
    int32_t out_c[16]{};
    const auto pc = cache_c.propose(q8, 8u, out_c, 8u);
    EXTENSA_ASSERT(pc.count == pa.count);
    const int32_t q3[8] = {300, 301, 302, 303, 304, 305, 306, 307};
    const auto pc3 = cache_c.propose(q3, 8u, out_c, 8u);
    EXTENSA_ASSERT(pc3.count == 2u);  // 308, 309

    fs::remove_all(tmp_dir);
    std::printf("[PASS] suffix_cache_persistence_roundtrip\n");
}

void test_suffix_cache_corrupt_and_wrong_model() {
    const fs::path tmp_dir =
        fs::temp_directory_path() / ("extensa-sc-corrupt-" + std::to_string(extensa::compat::current_pid()));
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);
    const std::string cache_path = (tmp_dir / "suffix.bin").string();

    constexpr uint64_t kFpA = 0x1111111111111111ull;
    constexpr uint64_t kFpB = 0x2222222222222222ull;

    // Create a valid cache file with fingerprint A.
    {
        CrossRequestSuffixCache cache;
        cache.set_enabled_override(1);
        cache.set_model_fingerprint(kFpA);
        const std::vector<int32_t> req = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        cache.record_output(req);
        std::string err;
        EXTENSA_ASSERT(cache.save_to_file(cache_path, err));
    }

    // (b1) Wrong model fingerprint: must warn + start empty, never crash.
    {
        CrossRequestSuffixCache cache;
        cache.set_enabled_override(1);
        cache.set_model_fingerprint(kFpB);  // different fingerprint
        std::string err;
        const bool loaded = cache.load_from_file(cache_path, err);
        EXTENSA_ASSERT(!loaded);
        EXTENSA_ASSERT(!err.empty());
        EXTENSA_ASSERT(cache.total_recorded() == 0ull);
        // Cache must still be fully functional (empty but usable).
        const std::vector<int32_t> req = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        cache.record_output(req);
        int32_t out[8]{};
        const int32_t q[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        EXTENSA_ASSERT(cache.propose(q, 8u, out, 4u).count == 2u);
    }

    // (b2) Truncated file: must warn + start empty, never crash.
    {
        const std::string trunc_path = (tmp_dir / "trunc.bin").string();
        {
            std::ifstream src(cache_path, std::ios::binary);
            std::ofstream dst(trunc_path, std::ios::binary);
            char buf[32];
            src.read(buf, sizeof(buf));  // only copy first 32 bytes (header is 64)
            dst.write(buf, src.gcount());
        }
        CrossRequestSuffixCache cache;
        cache.set_enabled_override(1);
        cache.set_model_fingerprint(kFpA);
        std::string err;
        const bool loaded = cache.load_from_file(trunc_path, err);
        EXTENSA_ASSERT(!loaded);
        EXTENSA_ASSERT(cache.total_recorded() == 0ull);
    }

    // (b3) Bad magic: must warn + start empty, never crash.
    {
        const std::string bad_path = (tmp_dir / "badmagic.bin").string();
        {
            std::ifstream src(cache_path, std::ios::binary);
            std::ofstream dst(bad_path, std::ios::binary);
            std::vector<char> buf((std::istreambuf_iterator<char>(src)), std::istreambuf_iterator<char>());
            EXTENSA_ASSERT(!buf.empty());
            buf[0] = 'X';  // corrupt magic
            dst.write(buf.data(), static_cast<std::streamsize>(buf.size()));
        }
        CrossRequestSuffixCache cache;
        cache.set_enabled_override(1);
        cache.set_model_fingerprint(kFpA);
        std::string err;
        const bool loaded = cache.load_from_file(bad_path, err);
        EXTENSA_ASSERT(!loaded);
        EXTENSA_ASSERT(cache.total_recorded() == 0ull);
    }

    // (b4) Corrupted payload byte (checksum mismatch): must warn + start empty.
    {
        const std::string corrupt_path = (tmp_dir / "corrupt.bin").string();
        {
            std::ifstream src(cache_path, std::ios::binary);
            std::ofstream dst(corrupt_path, std::ios::binary);
            std::vector<char> buf((std::istreambuf_iterator<char>(src)), std::istreambuf_iterator<char>());
            // Flip a byte near the end (inside payload, past the 64-byte header).
            if (buf.size() > 80u) buf[buf.size() - 10u] ^= 0xFF;
            dst.write(buf.data(), static_cast<std::streamsize>(buf.size()));
        }
        CrossRequestSuffixCache cache;
        cache.set_enabled_override(1);
        cache.set_model_fingerprint(kFpA);
        std::string err;
        const bool loaded = cache.load_from_file(corrupt_path, err);
        EXTENSA_ASSERT(!loaded);
        EXTENSA_ASSERT(cache.total_recorded() == 0ull);
    }

    // (b5) Nonexistent file: returns false with "does not exist" (not a crash, not a warning).
    {
        CrossRequestSuffixCache cache;
        cache.set_enabled_override(1);
        cache.set_model_fingerprint(kFpA);
        std::string err;
        const bool loaded = cache.load_from_file((tmp_dir / "nonexistent.bin").string(), err);
        EXTENSA_ASSERT(!loaded);
        EXTENSA_ASSERT(err.find("does not exist") != std::string::npos);
    }

    fs::remove_all(tmp_dir);
    std::printf("[PASS] suffix_cache_corrupt_and_wrong_model\n");
}

void test_suffix_cache_repo_seeding() {
    const fs::path tmp_dir =
        fs::temp_directory_path() / ("extensa-sc-seed-" + std::to_string(extensa::compat::current_pid()));
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    // Build a synthetic tokenizer.
    const fs::path tok_dir = make_synthetic_tokenizer_dir();
    extensa::tokenizer::TiktokenTokenizer tok;
    std::string err;
    EXTENSA_ASSERT_MSG(tok.load(tok_dir.string(), err), err.c_str());

    // Create a fake repo layout:
    //   src/main.cpp       (seedable)
    //   src/util.hpp       (seedable)
    //   .git/config        (must be skipped)
    //   build/output.o     (must be skipped — build dir)
    //   node_modules/x.js  (must be skipped — node_modules)
    //   big.bin            (must be skipped — binary content)
    //   huge.cpp           (must be skipped — > 256 KiB)
    //   README.md          (seedable)
    const fs::path src_dir = tmp_dir / "src";
    fs::create_directories(src_dir);
    fs::create_directories(tmp_dir / ".git");
    fs::create_directories(tmp_dir / "build");
    fs::create_directories(tmp_dir / "node_modules");

    const std::string cpp_code =
        "#include <stdio.h>\n"
        "int main() {\n"
        "    const char* msg = \"hello world\";\n"
        "    printf(\"%s\\n\", msg);\n"
        "    for (int i = 0; i < 10; ++i) {\n"
        "        printf(\"iter %d and more text here\\n\", i);\n"
        "    }\n"
        "    return 0;\n"
        "}\n";
    const std::string hpp_code =
        "#pragma once\n"
        "namespace util {\n"
        "struct Point { int x; int y; };\n"
        "inline int add(int a, int b) { return a + b; }\n"
        "}\n";
    const std::string md_code =
        "# Project README\n"
        "This is the hello world project with and without features.\n";

    {
        std::ofstream f(src_dir / "main.cpp"); f << cpp_code;
        std::ofstream f2(src_dir / "util.hpp"); f2 << hpp_code;
        std::ofstream f3(tmp_dir / "README.md"); f3 << md_code;
        std::ofstream f4(tmp_dir / ".git" / "config"); f4 << "[core]\nrepositoryformatversion=0\n";
        std::ofstream f5(tmp_dir / "build" / "output.o"); f5 << "ELF binary content here";
        std::ofstream f6(tmp_dir / "node_modules" / "x.js"); f6 << "module.exports = {};\n";
        // Binary file: lots of null bytes.
        std::ofstream f7(tmp_dir / "big.bin", std::ios::binary);
        for (int i = 0; i < 1000; ++i) { char c = 0; f7.write(&c, 1); }
        // Huge file: > 256 KiB.
        std::ofstream f8(tmp_dir / "huge.cpp");
        for (int i = 0; i < 30000; ++i) f8 << "// line " << i << " with some code content here\n";
    }

    // Seed the cache from the temp directory.
    CrossRequestSuffixCache cache;
    cache.set_enabled_override(1);
    cache.set_model_fingerprint(0xABCDull);

    const auto t0 = std::chrono::steady_clock::now();
    const int64_t n_seeded = seed_suffix_cache_from_directory(cache, tok, tmp_dir.string(), err);
    const double seed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    EXTENSA_ASSERT(n_seeded >= 0);
    // Should have seeded main.cpp, util.hpp, README.md (3 files), skipping .git, build,
    // node_modules, big.bin (binary), huge.cpp (>256 KiB).
    EXTENSA_ASSERT(n_seeded == 3);
    EXTENSA_ASSERT(cache.total_recorded() > 0ull);
    EXTENSA_ASSERT_MSG(seed_ms < 250.0, "seeding exceeded 250 ms budget");

    // Verify proposals work from seeded content: tokenize a known suffix and query.
    // Use a longer string to guarantee >= 4 tokens even with a minimal synthetic vocab.
    const std::string query_text = "hello world and more text here for testing";
    const auto query_ids = tok.encode(query_text, false);
    if (query_ids.size() >= 4u) {
        int32_t out[16]{};
        const auto prop = cache.propose(query_ids.data(), query_ids.size(), out, 8u);
        // May or may not match depending on tokenizer merges, but must not crash.
        (void)prop;
    }

    // Verify .git content was NOT seeded: the .git config text should not produce proposals.
    const std::string git_text = "repositoryformatversion core filemode bare";
    const auto git_ids = tok.encode(git_text, false);
    if (git_ids.size() >= 4u) {
        int32_t out[16]{};
        const auto prop = cache.propose(git_ids.data(), git_ids.size(), out, 8u);
        EXTENSA_ASSERT(prop.count == 0u);  // .git was skipped
    }

    // Test caps: create a directory with many files exceeding the byte cap.
    {
        const fs::path cap_dir = tmp_dir / "cap_test";
        fs::create_directories(cap_dir);
        // Create 100 files of ~30 KiB each = ~3 MiB total (exceeds 2 MiB cap).
        const std::string line = "// this is a fairly long comment line with plenty of text content for testing\n";
        for (int i = 0; i < 100; ++i) {
            std::ofstream f(cap_dir / ("file_" + std::to_string(i) + ".cpp"));
            for (int j = 0; j < 400; ++j) f << line;
        }
        CrossRequestSuffixCache cache2;
        cache2.set_enabled_override(1);
        const int64_t n2 = seed_suffix_cache_from_directory(cache2, tok, cap_dir.string(), err);
        EXTENSA_ASSERT(n2 >= 0);
        // Byte cap should limit how many files get seeded (2 MiB / ~30 KiB per file ~ 68 files max).
        EXTENSA_ASSERT(n2 < 100);
    }

    // Test nonexistent directory.
    {
        CrossRequestSuffixCache cache3;
        cache3.set_enabled_override(1);
        const int64_t n3 = seed_suffix_cache_from_directory(cache3, tok, (tmp_dir / "nonexistent").string(), err);
        EXTENSA_ASSERT(n3 < 0);
    }

    fs::remove_all(tmp_dir);
    fs::remove_all(tok_dir);
    std::printf("[PASS] suffix_cache_repo_seeding\n");
}

void test_suffix_cache_dirty_tracking() {
    CrossRequestSuffixCache cache;
    cache.set_enabled_override(1);
    EXTENSA_ASSERT(!cache.is_dirty());

    const std::vector<int32_t> req = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    cache.record_output(req);
    EXTENSA_ASSERT(cache.is_dirty());

    // note_request_completed returns false until threshold is reached.
    EXTENSA_ASSERT(!cache.note_request_completed(/*save_interval=*/3u));
    EXTENSA_ASSERT(!cache.note_request_completed(3u));
    EXTENSA_ASSERT(cache.note_request_completed(3u));  // third call hits interval

    cache.mark_clean();
    EXTENSA_ASSERT(!cache.is_dirty());
    EXTENSA_ASSERT(!cache.note_request_completed(3u));  // clean -> no save due

    // seed_tokens also marks dirty.
    cache.seed_tokens(req);
    EXTENSA_ASSERT(cache.is_dirty());

    // clear() resets dirty.
    cache.clear();
    EXTENSA_ASSERT(!cache.is_dirty());

    // interval=0 means never periodic-save.
    cache.record_output(req);
    EXTENSA_ASSERT(!cache.note_request_completed(0u));
    EXTENSA_ASSERT(!cache.note_request_completed(0u));

    std::printf("[PASS] suffix_cache_dirty_tracking\n");
}

#endif  // EXTENSA_MODEL_QWEN4_MOE
