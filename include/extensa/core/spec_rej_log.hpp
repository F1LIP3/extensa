#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace extensa::core {

// Opt-in speculative rejection-trace logger (EXTENSA_SPEC_LOG_PATH).
//
// When EXTENSA_SPEC_LOG_PATH is unset or empty: zero files opened, zero heap
// allocations and zero per-round overhead beyond one cached-flag load.
// When set to a non-empty path, every speculative round of a request is buffered
// in a tiny thread-local host vector (zero VRAM, zero per-round disk I/O) and
// flushed as ONE compact JSONL line when the request completes:
//
//   {"req_id":"...","prompt_len":N,"temp":0.0,"token_ids":[...],"rounds":[[anchor_pos,matched,draft_len,used_suffix],...]}
//
// Tuple semantics (0-based positions in token_ids = prompt + generated tokens):
//   anchor_pos   index of the anchor token fed to the drafter this round;
//                token_ids[anchor_pos] is exactly that anchor token
//   matched      drafted tokens accepted, 0..draft_len; 0 means slot 1 was
//                rejected immediately, r means slots 1..r were accepted and slot
//                r+1 was the first rejected draft when r < draft_len.
//                token_ids[anchor_pos + 1 + j] is the target-verified token at
//                slot j+1 for j = 0..matched (accepted drafts, then the bonus
//                token that replaced the first rejected draft)
//   draft_len    drafted tokens verified this round (verify window minus anchor)
//   used_suffix  0 = DFlash2 drafted this round, 1 = SAM / suffix-cache /
//                grammar-forced proposal instead (Draft-OPD trains only on
//                used_suffix == 0 rounds)
class SpecRejLog {
public:
    struct Round {
        int64_t anchor_pos = 0;
        int32_t anchor_tok = -1;    // internal: verified against token_ids at flush, not serialized
        uint32_t matched = 0;
        uint32_t draft_len = 0;
        uint32_t used_suffix = 0;
        bool ended_on_eos = false;  // internal: terminal round (emitted the request-ending EOS/EOT or
                                    // disable-parallel tool-close). Exempt from the flush-time size
                                    // invariant because the runner does not append the terminal
                                    // token to `generated`.
    };

    // Cached env gate. True only when EXTENSA_SPEC_LOG_PATH is set and non-empty.
    static bool enabled();

    // Clears this thread's round buffer. Call once before a request's decode loop
    // so an aborted previous request can never leak rounds into the next trace.
    static void begin_request();

    // Buffers one speculative round. No-op unless enabled().
    static void record_round(int64_t anchor_pos, int32_t anchor_tok, uint32_t matched,
                             uint32_t draft_len, uint32_t used_suffix, bool ended_on_eos);

    // Verifies the anchor_pos invariant against token_ids, then appends one JSONL
    // line to EXTENSA_SPEC_LOG_PATH under a process-wide mutex (opened in append
    // mode and closed, i.e. flushed, per request). No-op unless enabled() or when
    // no rounds were buffered. On invariant violation, warns on stderr and drops
    // the line rather than writing misaligned training data.
    static void flush_request(const std::string& req_id, uint32_t prompt_len, float temperature,
                              const std::vector<int32_t>& token_ids);

    // Pure serializer (unit-test hook): the exact JSONL line, no trailing newline.
    static std::string serialize_line(const std::string& req_id, uint32_t prompt_len, float temperature,
                                      const std::vector<int32_t>& token_ids, const std::vector<Round>& rounds);

    // Test-only: forget the cached env gate so tests can toggle EXTENSA_SPEC_LOG_PATH.
    static void reset_cache_for_testing();
};

}  // namespace extensa::core
