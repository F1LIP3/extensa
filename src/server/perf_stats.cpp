#include "perf_stats.hpp"

#include <algorithm>

namespace extensa::server {
namespace {

std::mutex g_mu;
PerfAgg g_agg;
std::deque<ReqRecord> g_ledger;
constexpr size_t kLedgerCap = 32;

void ewma(double& state, double v) {
    state = state == 0.0 ? v : state + 0.2 * (v - state);
}

}  // namespace

namespace perf {

void record_request(const ReqRecord& rec) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (rec.outcome == 'o') g_agg.completed++;
    else if (rec.outcome == 'c') g_agg.cancelled++;
    else g_agg.errored++;
    if (rec.prefill_sec > 0) {
        ewma(g_agg.pf_sec_ewma, rec.prefill_sec);
        if (rec.prefill_sec > g_agg.pf_sec_max) {
            g_agg.pf_sec_max = rec.prefill_sec;
            g_agg.pf_sec_max_t = rec.started_epoch;
        }
        // A cache-hit prefill carries pf_tps == 0; feeding it in would drag the throughput
        // EWMA/max toward zero, so only meaningful (non-zero) rates update them.
        if (rec.pf_tps > 0) {
            ewma(g_agg.pf_tps_ewma, rec.pf_tps);
            if (rec.pf_tps > g_agg.pf_tps_max) {
                g_agg.pf_tps_max = rec.pf_tps;
                g_agg.pf_tps_max_t = rec.started_epoch;
            }
        }
    }
    if (rec.ttft_sec >= 0) {
        ewma(g_agg.ttft_sec_ewma, rec.ttft_sec);
        if (rec.ttft_sec > g_agg.ttft_sec_max) {
            g_agg.ttft_sec_max = rec.ttft_sec;
            g_agg.ttft_sec_max_t = rec.started_epoch;
        }
    }
    if (rec.decode_sec > 0) {
        ewma(g_agg.dec_sec_ewma, rec.decode_sec);
        if (rec.decode_sec > g_agg.dec_sec_max) {
            g_agg.dec_sec_max = rec.decode_sec;
            g_agg.dec_sec_max_t = rec.started_epoch;
        }
        if (rec.dec_tps > 0) {
            ewma(g_agg.dec_tps_ewma, rec.dec_tps);
            if (rec.dec_tps > g_agg.dec_tps_max) {
                g_agg.dec_tps_max = rec.dec_tps;
                g_agg.dec_tps_max_t = rec.started_epoch;
            }
        }
    }
    g_ledger.push_front(rec);
    while (g_ledger.size() > kLedgerCap) g_ledger.pop_back();
}

void record_reject() {
    std::lock_guard<std::mutex> lk(g_mu);
    g_agg.rejected++;
}

void snapshot(PerfAgg& out_agg, std::deque<ReqRecord>& out_ledger) {
    std::lock_guard<std::mutex> lk(g_mu);
    out_agg = g_agg;
    out_ledger = g_ledger;
}

}  // namespace perf
}  // namespace extensa::server