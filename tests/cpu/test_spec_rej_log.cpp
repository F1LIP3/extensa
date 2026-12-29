#include "extensa/core/assert.hpp"
#include "extensa/core/spec_rej_log.hpp"
#include "extensa/core/win_compat.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

void test_spec_rej_log() {
    namespace fs = std::filesystem;
    using extensa::core::SpecRejLog;
    const auto dir = fs::temp_directory_path() / ("extensa_speclog_" + std::to_string(extensa::compat::current_pid()));
    fs::remove_all(dir);
    fs::create_directories(dir);
    const auto log_path = dir / "rej.jsonl";
    const std::string path_str = log_path.string();

    // (a) Exact JSONL schema & (anchor_pos, matched, draft_len, used_suffix) serialization.
    {
        std::vector<SpecRejLog::Round> rounds(2);
        rounds[0].anchor_pos = 5;
        rounds[0].anchor_tok = 42;
        rounds[0].matched = 2;
        rounds[0].draft_len = 7;
        rounds[0].used_suffix = 0;
        rounds[1].anchor_pos = 9;
        rounds[1].anchor_tok = 77;
        rounds[1].matched = 0;
        rounds[1].draft_len = 3;
        rounds[1].used_suffix = 1;
        rounds[1].ended_on_eos = true;
        const std::vector<int32_t> token_ids = {10, 11, 12, 13, 14, 42, 100, 101, 102, 77, 200};
        const std::string line = SpecRejLog::serialize_line("chatcmpl-x\"1", 5, 0.0f, token_ids, rounds);
        EXTENSA_ASSERT_MSG(line == "{\"req_id\":\"chatcmpl-x\\\"1\",\"prompt_len\":5,\"temp\":0.0,"
                                   "\"token_ids\":[10,11,12,13,14,42,100,101,102,77,200],\"rounds\":[[5,2,7,0],[9,0,3,1]]}",
                           line.c_str());
        EXTENSA_ASSERT(SpecRejLog::serialize_line("r", 1, 0.7f, {1}, {}).find("\"temp\":0.7") != std::string::npos);
        EXTENSA_ASSERT(SpecRejLog::serialize_line("r", 1, 1.0f, {1}, {}).find("\"temp\":1.0") != std::string::npos);
    }

    // (b) Unset/empty env var: zero files opened, zero writes, zero buffered rounds.
    {
        extensa::compat::unset_env("EXTENSA_SPEC_LOG_PATH");
        SpecRejLog::reset_cache_for_testing();
        EXTENSA_ASSERT(!SpecRejLog::enabled());
        SpecRejLog::begin_request();
        SpecRejLog::record_round(0, 10, 0, 3, 0, false);
        SpecRejLog::flush_request("req-unset", 1, 0.0f, {10, 11});
        EXTENSA_ASSERT(!fs::exists(log_path));
        extensa::compat::set_env("EXTENSA_SPEC_LOG_PATH", "");
        SpecRejLog::reset_cache_for_testing();
        EXTENSA_ASSERT(!SpecRejLog::enabled());
        SpecRejLog::record_round(0, 10, 0, 3, 0, false);
        SpecRejLog::flush_request("req-empty", 1, 0.0f, {10, 11});
        EXTENSA_ASSERT(!fs::exists(log_path));
    }

    // (c) Enabled: multi-round buffering, ONE line per request, clean reset between requests,
    //     and the anchor_pos invariant guard dropping misaligned traces.
    {
        extensa::compat::set_env("EXTENSA_SPEC_LOG_PATH", path_str.c_str());
        SpecRejLog::reset_cache_for_testing();
        EXTENSA_ASSERT(SpecRejLog::enabled());

        SpecRejLog::begin_request();
        SpecRejLog::record_round(2, 42, 1, 4, 0, false);
        SpecRejLog::record_round(4, 77, 0, 3, 1, false);
        SpecRejLog::flush_request("chatcmpl-1", 2, 0.7f, {10, 11, 42, 100, 77, 200});

        SpecRejLog::begin_request();
        SpecRejLog::record_round(2, 42, 0, 3, 0, false);
        SpecRejLog::begin_request();
        SpecRejLog::flush_request("chatcmpl-discarded", 2, 0.0f, {10, 11, 42, 100, 101});

        SpecRejLog::begin_request();
        SpecRejLog::record_round(2, 42, 2, 5, 0, false);
        SpecRejLog::record_round(5, 102, 0, 4, 0, true);
        SpecRejLog::flush_request("chatcmpl-2", 2, 0.0f, {10, 11, 42, 100, 101, 102});

        SpecRejLog::begin_request();
        SpecRejLog::record_round(99, 42, 0, 3, 0, false);
        SpecRejLog::flush_request("chatcmpl-bad", 2, 0.0f, {10, 11, 42, 100, 101, 102});

        std::ifstream in(log_path);
        EXTENSA_ASSERT(in.good());
        std::vector<std::string> lines;
        for (std::string l; std::getline(in, l);) lines.push_back(l);
        EXTENSA_ASSERT_MSG(lines.size() == 2u, std::to_string(lines.size()).c_str());
        EXTENSA_ASSERT(lines[0] == "{\"req_id\":\"chatcmpl-1\",\"prompt_len\":2,\"temp\":0.7,"
                                    "\"token_ids\":[10,11,42,100,77,200],\"rounds\":[[2,1,4,0],[4,0,3,1]]}");
        EXTENSA_ASSERT(lines[1] == "{\"req_id\":\"chatcmpl-2\",\"prompt_len\":2,\"temp\":0.0,"
                                    "\"token_ids\":[10,11,42,100,101,102],\"rounds\":[[2,2,5,0]]}");
    }

    extensa::compat::unset_env("EXTENSA_SPEC_LOG_PATH");
    SpecRejLog::reset_cache_for_testing();
    fs::remove_all(dir);
    std::printf("[PASS] spec rejection-trace logger (JSONL schema, unset-env no-op, per-request buffer reset, "
                "anchor_pos invariant guard)\n");
}
