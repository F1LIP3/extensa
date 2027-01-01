#pragma once

// Per-request latency aggregation + recent-request ledger for the dashboard.
// Single-user node: mutex-protected snapshots on the metrics path are fine (not a hot path).

#include <cstdint>
#include <deque>
#include <mutex>
#include <string>

namespace extensa::server {

struct PerfAgg {
    uint64_t completed{0}, cancelled{0}, errored{0}, rejected{0};
    // EWMA (alpha = 0.2) + running max. Seconds unless suffixed _tps.
    double pf_sec_ewma{0}, pf_sec_max{0};
    double pf_tps_ewma{0}, pf_tps_max{0};
    double ttft_sec_ewma{0}, ttft_sec_max{0};
    double dec_sec_ewma{0}, dec_sec_max{0};
    double dec_tps_ewma{0}, dec_tps_max{0};
    // Epoch seconds when each running max was last observed (0 = never set). Lets the dashboard
    // age stale maxima instead of presenting a 51-minute-old peak as if it were current.
    double pf_sec_max_t{0}, pf_tps_max_t{0}, ttft_sec_max_t{0}, dec_sec_max_t{0}, dec_tps_max_t{0};
};

struct ReqRecord {
    std::string id;
    double started_epoch{0};
    uint32_t prompt_tokens{0}, cached_tokens{0}, completion_tokens{0};
    double prefill_sec{0}, decode_sec{0}, ttft_sec{0};  // ttft_sec < 0 = no token emitted
    double pf_tps{0};                                   // uncached prompt tokens / prefill_sec
    double dec_tps{0};
    std::string finish;
    std::string err;  // truncated failure reason (outcome 'e'); empty otherwise
    char outcome{'o'};  // o=ok c=cancelled e=errored
};

namespace perf {

// Record a finished generation (called once per request at each run_generation exit).
void record_request(const ReqRecord& rec);
// Record a connection rejected with 503 (queue full).
void record_reject();
// Copy the aggregate + ledger (newest first, capped) under lock.
void snapshot(PerfAgg& out_agg, std::deque<ReqRecord>& out_ledger);

}  // namespace perf
}  // namespace extensa::server