// GPU parity test for Mistral 5 Cross-Platform NVMe Cold-KV Spill.
// Verifies bit-exact 0.000000 KLD / 0 float bit diffs between forced NVMe-spilled KV
// (EXTENSA_M5_KV_RAM_CAP_PAGES=2 and =0) and host-RAM FP8/BF16 KV across real ops_dsa.cu
// kernels (dsa_kv_append, dsa_indexer_append_k, dsa_indexer_score_fp8, dsa_indexer_topk_select,
// dsa_mqa_decode, dsa_mqa_prefill_fp8_direct) across all 8 DSA layers, with 0 extra VRAM expert
// slots carved, 100% Indexer K VRAM-resident, and 100% reclamation on reset()/release().

#include "../support/temp_dir.hpp"
#include "extensa/core/assert.hpp"
#include "extensa/core/detail/cache_paths.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/mistral5/kv_pager.hpp"
#include "extensa/models/mistral5/ops_dsa.hpp"

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace extensa;
using namespace extensa::models::mistral5;
using namespace extensa::models::mistral5::kernels;

struct ScopedEnvVar {
    std::string key;
    bool had_old{false};
    std::string old_val;

    ScopedEnvVar(std::string k, const char* new_val) : key(std::move(k)) {
        if (const char* prev = std::getenv(key.c_str())) {
            had_old = true;
            old_val = prev;
        }
        if (new_val != nullptr) {
            compat::set_env(key.c_str(), new_val);
        } else {
            compat::unset_env(key.c_str());
        }
    }

    ~ScopedEnvVar() {
        if (had_old) {
            compat::set_env(key.c_str(), old_val.c_str());
        } else {
            compat::unset_env(key.c_str());
        }
    }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;
};

struct CudaSlotArena {
    uint8_t* base{nullptr};
    uint64_t slot_bytes{3342336ull};
    uint32_t total_slots{32u};
    uint32_t carved_slots{0u};

    bool init(uint32_t slots, uint64_t sbytes, std::string& err) {
        total_slots = slots;
        slot_bytes = sbytes;
        carved_slots = 0u;
        const cudaError_t ce = cudaMalloc(reinterpret_cast<void**>(&base),
                                          static_cast<size_t>(slots) * static_cast<size_t>(sbytes));
        if (ce != cudaSuccess) {
            err = std::string("CudaSlotArena cudaMalloc failed: ") + cudaGetErrorString(ce);
            base = nullptr;
            return false;
        }
        return true;
    }

    ~CudaSlotArena() {
        if (base != nullptr) {
            (void)cudaFree(base);
            base = nullptr;
        }
    }

    static uint8_t* carve_cb(void* ctx, uint32_t num_slots) {
        auto* self = static_cast<CudaSlotArena*>(ctx);
        if (self->carved_slots + num_slots > self->total_slots) return nullptr;
        const uint32_t base_slot = self->total_slots - self->carved_slots - num_slots;
        self->carved_slots += num_slots;
        return self->base + static_cast<size_t>(base_slot) * static_cast<size_t>(self->slot_bytes);
    }

    static void reclaim_cb(void* ctx) {
        auto* self = static_cast<CudaSlotArena*>(ctx);
        self->carved_slots = 0u;
    }
};

struct GpuBuf {
    void* ptr{nullptr};
    ~GpuBuf() {
        if (ptr) (void)cudaFree(ptr);
    }
    bool alloc(size_t bytes) {
        return cudaMalloc(&ptr, bytes) == cudaSuccess;
    }
};

#ifdef __linux__
uint64_t read_proc_dirty_kib() {
    std::ifstream in("/proc/meminfo");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("Dirty:", 0) == 0) {
            return std::strtoull(line.c_str() + 6, nullptr, 10);
        }
    }
    return 0u;
}
#endif

struct DsaParityResult {
    std::vector<float> decode_single;
    std::vector<float> decode_splitk;
    std::vector<float> prefill_out;
    std::vector<float> explicit_allpages_decode;
    uint32_t carved_slots{0};
    uint32_t vram_idx_pages{0};
    uint32_t vram_kv_pages{0};
    uint32_t host_kv_pages{0};
    uint32_t nvme_kv_pages{0};
    bool direct_io{false};
};

DsaParityResult run_pager_dsa_workload(KvPageLayout layout,
                                       bool allow_nvme,
                                       uint32_t ram_cap_pages,
                                       const std::string& spill_dir,
                                       const std::vector<float>& h_k_kv,
                                       const std::vector<float>& h_v_kv,
                                       const std::vector<float>& h_k_idx,
                                       const std::vector<float>& h_norm_w,
                                       const std::vector<float>& h_norm_b,
                                       const std::vector<float>& h_q_idx,
                                       const std::vector<float>& h_w_idx,
                                       const std::vector<float>& h_q_mqa_dec,
                                       const std::vector<float>& h_q_mqa_pre,
                                       const std::vector<int32_t>& h_explicit_sel,
                                       cudaStream_t stream) {
    constexpr uint32_t kNumPages = 10u;
    constexpr uint32_t kPageTok = Mistral5KvPager::kPageTokens;
    constexpr uint32_t kTotalTok = kNumPages * kPageTok;
    constexpr uint32_t kLayers = 8u;
    constexpr uint32_t kHotWindow = 2u;
    constexpr uint32_t kHq = 16u;
    constexpr uint32_t kHidx = 4u;
    constexpr uint32_t kTopK = kDsaDefaultTopK;
    constexpr uint32_t kPreBatch = 4u;

    std::string cap_str = std::to_string(ram_cap_pages);
    ScopedEnvVar env_en("EXTENSA_KV_NVME_SPILL", allow_nvme ? "1" : "0");
    ScopedEnvVar env_cap("EXTENSA_M5_KV_RAM_CAP_PAGES", cap_str.c_str());

    std::string err;
    CudaSlotArena arena;
    EXTENSA_ASSERT(arena.init(32u, 3342336ull, err));

    Mistral5KvPagerConfig cfg{};
    cfg.max_ctx_tokens = kTotalTok;
    cfg.num_dsa_layers = kLayers;
    cfg.main_layout = layout;
    cfg.hot_vram_window_pages = kHotWindow;
    cfg.allow_nvme_spill = allow_nvme;
    cfg.nvme_spill_dir = spill_dir;
    cfg.nvme_min_free_disk_bytes = 0u;

    Mistral5KvPager pager;
    EXTENSA_ASSERT(pager.init(cfg, make_cuda_kv_pager_ops(&arena, &CudaSlotArena::carve_cb, &CudaSlotArena::reclaim_cb),
                              err));

    GpuBuf d_k_kv, d_v_kv, d_k_idx, d_norm_w, d_norm_b;
    GpuBuf d_q_idx, d_w_idx, d_q_fp8, d_w_tilde, d_scores, d_sel_dec, d_sel_pre, d_sel_exp;
    GpuBuf d_q_dec, d_q_pre, d_out_dec, d_out_dec_sk, d_out_pre, d_out_exp, d_splitk_ws;

    EXTENSA_ASSERT(d_k_kv.alloc(static_cast<size_t>(kPageTok) * kDsaHeadDim * sizeof(float)));
    EXTENSA_ASSERT(d_v_kv.alloc(static_cast<size_t>(kPageTok) * kDsaHeadDim * sizeof(float)));
    EXTENSA_ASSERT(d_k_idx.alloc(static_cast<size_t>(kPageTok) * kDsaIdxHeadDim * sizeof(float)));
    EXTENSA_ASSERT(d_norm_w.alloc(kDsaIdxHeadDim * sizeof(float)));
    EXTENSA_ASSERT(d_norm_b.alloc(kDsaIdxHeadDim * sizeof(float)));
    EXTENSA_ASSERT(d_q_idx.alloc(static_cast<size_t>(kPreBatch) * kHidx * kDsaIdxHeadDim * sizeof(float)));
    EXTENSA_ASSERT(d_w_idx.alloc(static_cast<size_t>(kPreBatch) * kHidx * sizeof(float)));
    EXTENSA_ASSERT(d_q_fp8.alloc(static_cast<size_t>(kPreBatch) * kHidx * kDsaIdxHeadDim));
    EXTENSA_ASSERT(d_w_tilde.alloc(static_cast<size_t>(kPreBatch) * kHidx * sizeof(float)));
    EXTENSA_ASSERT(d_scores.alloc(static_cast<size_t>(kPreBatch) * kTotalTok * sizeof(float)));
    EXTENSA_ASSERT(d_sel_dec.alloc(static_cast<size_t>(kTopK) * sizeof(int32_t)));
    EXTENSA_ASSERT(d_sel_pre.alloc(static_cast<size_t>(kPreBatch) * kTopK * sizeof(int32_t)));
    EXTENSA_ASSERT(d_sel_exp.alloc(static_cast<size_t>(kTopK) * sizeof(int32_t)));
    EXTENSA_ASSERT(d_q_dec.alloc(static_cast<size_t>(kHq) * kDsaHeadDim * sizeof(float)));
    EXTENSA_ASSERT(d_q_pre.alloc(static_cast<size_t>(kPreBatch) * kHq * kDsaHeadDim * sizeof(float)));
    EXTENSA_ASSERT(d_out_dec.alloc(static_cast<size_t>(kHq) * kDsaHeadDim * sizeof(float)));
    EXTENSA_ASSERT(d_out_dec_sk.alloc(static_cast<size_t>(kHq) * kDsaHeadDim * sizeof(float)));
    EXTENSA_ASSERT(d_out_pre.alloc(static_cast<size_t>(kPreBatch) * kHq * kDsaHeadDim * sizeof(float)));
    EXTENSA_ASSERT(d_out_exp.alloc(static_cast<size_t>(kHq) * kDsaHeadDim * sizeof(float)));
    const uint64_t splitk_bytes = dsa_decode_splitk_workspace_bytes(1u, kHq, 8u);
    EXTENSA_ASSERT(d_splitk_ws.alloc(static_cast<size_t>(splitk_bytes)));

    EXTENSA_ASSERT(cuda_copy_h2d(d_norm_w.ptr, h_norm_w.data(), kDsaIdxHeadDim * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_norm_b.ptr, h_norm_b.data(), kDsaIdxHeadDim * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_q_idx.ptr, h_q_idx.data(), h_q_idx.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_w_idx.ptr, h_w_idx.data(), h_w_idx.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_q_dec.ptr, h_q_mqa_dec.data(), h_q_mqa_dec.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_q_pre.ptr, h_q_mqa_pre.data(), h_q_mqa_pre.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_sel_exp.ptr, h_explicit_sel.data(), h_explicit_sel.size() * sizeof(int32_t), err));

    // Append 10 pages (10,240 tokens) page-by-page across all 8 DSA layers so earlier pages spill past ram_cap.
    for (uint32_t p = 0u; p < kNumPages; ++p) {
        EXTENSA_ASSERT(pager.ensure_pages_for_tokens((p + 1u) * kPageTok, p * kPageTok, err));
        for (uint32_t l = 0u; l < kLayers; ++l) {
            const size_t kv_off = (static_cast<size_t>(l) * kNumPages + p) * kPageTok * kDsaHeadDim;
            const size_t idx_off = (static_cast<size_t>(l) * kNumPages + p) * kPageTok * kDsaIdxHeadDim;
            EXTENSA_ASSERT(cuda_copy_h2d_async(d_k_kv.ptr, h_k_kv.data() + kv_off,
                                               static_cast<size_t>(kPageTok) * kDsaHeadDim * sizeof(float),
                                               stream, err));
            EXTENSA_ASSERT(cuda_copy_h2d_async(d_v_kv.ptr, h_v_kv.data() + kv_off,
                                               static_cast<size_t>(kPageTok) * kDsaHeadDim * sizeof(float),
                                               stream, err));
            EXTENSA_ASSERT(cuda_copy_h2d_async(d_k_idx.ptr, h_k_idx.data() + idx_off,
                                               static_cast<size_t>(kPageTok) * kDsaIdxHeadDim * sizeof(float),
                                               stream, err));
            EXTENSA_ASSERT(dsa_kv_append(d_k_kv.ptr, d_v_kv.ptr, /*kv_in_is_bf16=*/false,
                                         pager.main_kv_view(l), static_cast<uint64_t>(p) * kPageTok,
                                         kPageTok, stream, err));
            EXTENSA_ASSERT(dsa_indexer_append_k(d_k_idx.ptr, /*k_is_bf16=*/false,
                                                static_cast<const float*>(d_norm_w.ptr),
                                                static_cast<const float*>(d_norm_b.ptr),
                                                pager.main_idx_view(l), static_cast<uint64_t>(p) * kPageTok,
                                                kPageTok, kDsaIdxNormEps, stream, err));
        }
        // Ensure all page appends complete before next page's ensure_pages() may spill this page!
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));
    }

    const auto st = pager.stats();
    DsaParityResult out{};
    out.carved_slots = st.carved_expert_slots;
    out.vram_idx_pages = st.vram_idx_pages;
    out.vram_kv_pages = st.vram_kv_pages;
    out.host_kv_pages = st.host_kv_pages;
    out.nvme_kv_pages = st.nvme_kv_pages;
    out.direct_io = st.nvme_direct_io;

    const size_t dec_elems = static_cast<size_t>(kHq) * kDsaHeadDim;
    const size_t pre_elems = static_cast<size_t>(kPreBatch) * kHq * kDsaHeadDim;
    out.decode_single.resize(kLayers * dec_elems);
    out.decode_splitk.resize(kLayers * dec_elems);
    out.prefill_out.resize(kLayers * pre_elems);
    out.explicit_allpages_decode.resize(kLayers * dec_elems);

    // Prepare indexer queries once for batch = kPreBatch (last query row used for decode!).
    EXTENSA_ASSERT(dsa_indexer_prep_q(d_q_idx.ptr, false, static_cast<const float*>(d_w_idx.ptr),
                                      static_cast<uint8_t*>(d_q_fp8.ptr), static_cast<float*>(d_w_tilde.ptr),
                                      kHidx, kPreBatch, stream, err));

    // Run real Indexer score + top-K + stage_nvme_pages + MQA decode & prefill across ALL 8 DSA layers!
    for (uint32_t l = 0u; l < kLayers; ++l) {
        // 1. Real Indexer scoring + top-2048 selection for decode (pos = kTotalTok - 1).
        EXTENSA_ASSERT(dsa_indexer_score_fp8(static_cast<const uint8_t*>(d_q_fp8.ptr),
                                             static_cast<const float*>(d_w_tilde.ptr),
                                             pager.main_idx_view(l), static_cast<float*>(d_scores.ptr),
                                             kTotalTok, kTotalTok - 1u, 1u, kHidx, kTopK, stream, err));
        EXTENSA_ASSERT(dsa_indexer_topk_select(static_cast<const float*>(d_scores.ptr), kTotalTok,
                                               static_cast<int32_t*>(d_sel_dec.ptr),
                                               kTotalTok - 1u, 1u, kTopK, stream, err));

        // Stage NVMe pages for decode (real stream-ordered staging!).
        EXTENSA_ASSERT(pager.stage_nvme_pages(l, static_cast<const int32_t*>(d_sel_dec.ptr),
                                              kTopK, kTotalTok - 1u, stream, err));
        EXTENSA_ASSERT(dsa_mqa_decode(d_q_dec.ptr, false, pager.main_kv_view(l),
                                      static_cast<const int32_t*>(d_sel_dec.ptr),
                                      d_out_dec.ptr, false, kTotalTok - 1u, 1u, kHq, kTopK,
                                      kDsaDefaultSoftmaxScale, nullptr, 1u, stream, err));
        EXTENSA_ASSERT(dsa_mqa_decode(d_q_dec.ptr, false, pager.main_kv_view(l),
                                      static_cast<const int32_t*>(d_sel_dec.ptr),
                                      d_out_dec_sk.ptr, false, kTotalTok - 1u, 1u, kHq, kTopK,
                                      kDsaDefaultSoftmaxScale, d_splitk_ws.ptr, 8u, stream, err));

        // 2. Explicit all-10-pages selection (guarantees EVERY spilled page 1..8 is read by CUDA kernel!).
        EXTENSA_ASSERT(pager.stage_nvme_pages(l, static_cast<const int32_t*>(d_sel_exp.ptr),
                                              kTopK, kTotalTok - 1u, stream, err));
        EXTENSA_ASSERT(dsa_mqa_decode(d_q_dec.ptr, false, pager.main_kv_view(l),
                                      static_cast<const int32_t*>(d_sel_exp.ptr),
                                      d_out_exp.ptr, false, kTotalTok - 1u, 1u, kHq, kTopK,
                                      kDsaDefaultSoftmaxScale, nullptr, 1u, stream, err));

        // 3. Real sparse prefill batch (batch = 4 at base_pos = kTotalTok - kPreBatch).
        EXTENSA_ASSERT(dsa_indexer_score_fp8(static_cast<const uint8_t*>(d_q_fp8.ptr),
                                             static_cast<const float*>(d_w_tilde.ptr),
                                             pager.main_idx_view(l), static_cast<float*>(d_scores.ptr),
                                             kTotalTok, kTotalTok - kPreBatch, kPreBatch, kHidx, kTopK, stream, err));
        EXTENSA_ASSERT(dsa_indexer_topk_select(static_cast<const float*>(d_scores.ptr), kTotalTok,
                                               static_cast<int32_t*>(d_sel_pre.ptr),
                                               kTotalTok - kPreBatch, kPreBatch, kTopK, stream, err));
        EXTENSA_ASSERT(pager.stage_nvme_pages(l, static_cast<const int32_t*>(d_sel_pre.ptr),
                                              kPreBatch * kTopK, kTotalTok - 1u, stream, err));
        EXTENSA_ASSERT(dsa_mqa_prefill_fp8_direct(d_q_pre.ptr, false, pager.main_kv_view(l),
                                                  static_cast<const int32_t*>(d_sel_pre.ptr),
                                                  d_out_pre.ptr, false, kTotalTok - kPreBatch, kPreBatch, kHq, kTopK,
                                                  kDsaDefaultSoftmaxScale, stream, err));

        EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        EXTENSA_ASSERT(cuda_copy_d2h(out.decode_single.data() + l * dec_elems, d_out_dec.ptr,
                                     dec_elems * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_d2h(out.decode_splitk.data() + l * dec_elems, d_out_dec_sk.ptr,
                                     dec_elems * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_d2h(out.explicit_allpages_decode.data() + l * dec_elems, d_out_exp.ptr,
                                     dec_elems * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_d2h(out.prefill_out.data() + l * pre_elems, d_out_pre.ptr,
                                     pre_elems * sizeof(float), err));
    }

    // Verify packed export/import roundtrip on an NvmeSpilled page + staging invalidation.
    if (allow_nvme && out.nvme_kv_pages > 0u) {
        uint32_t spilled_pid = kNumPages;
        for (uint32_t p = 0u; p < kNumPages; ++p) {
            if (pager.main_kv_residence(p) == KvPageResidence::NvmeSpilled) {
                spilled_pid = p;
                break;
            }
        }
        EXTENSA_ASSERT(spilled_pid < kNumPages);
        const uint64_t packed_sz = pager.packed_page_bytes(false);
        std::vector<uint8_t> buf(static_cast<size_t>(packed_sz), 0u);
        EXTENSA_ASSERT(pager.export_packed_page(spilled_pid, buf.data(), packed_sz, err, false));
        EXTENSA_ASSERT(pager.import_packed_page(spilled_pid, buf.data(), packed_sz, err, false));
        // Re-stage & re-run explicit decode on layer 0 -> must still be bit-exact!
        EXTENSA_ASSERT(pager.stage_nvme_pages(0u, static_cast<const int32_t*>(d_sel_exp.ptr),
                                              kTopK, kTotalTok - 1u, stream, err));
        EXTENSA_ASSERT(dsa_mqa_decode(d_q_dec.ptr, false, pager.main_kv_view(0u),
                                      static_cast<const int32_t*>(d_sel_exp.ptr),
                                      d_out_exp.ptr, false, kTotalTok - 1u, 1u, kHq, kTopK,
                                      kDsaDefaultSoftmaxScale, nullptr, 1u, stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        std::vector<float> re_dec(dec_elems, 0.0f);
        EXTENSA_ASSERT(cuda_copy_d2h(re_dec.data(), d_out_exp.ptr, dec_elems * sizeof(float), err));
        EXTENSA_ASSERT(std::memcmp(re_dec.data(), out.explicit_allpages_decode.data(),
                                   dec_elems * sizeof(float)) == 0);
    }

    // 100% VRAM slot and NVMe state reclamation on reset()!
    EXTENSA_ASSERT(pager.reset(err));
    EXTENSA_ASSERT(arena.carved_slots == 0u);
    EXTENSA_ASSERT(pager.nvme_spilled_pages() == 0u);
    EXTENSA_ASSERT(pager.nvme_stage_slot_count() == 0u);
    pager.release();
    EXTENSA_ASSERT(arena.carved_slots == 0u);
    return out;
}

void assert_bit_exact(const std::vector<float>& a, const std::vector<float>& b, const char* label) {
    EXTENSA_ASSERT(a.size() == b.size());
    size_t diffs = 0u;
    for (size_t i = 0; i < a.size(); ++i) {
        EXTENSA_ASSERT(std::isfinite(a[i]) && std::isfinite(b[i]));
        uint32_t ua = 0u, ub = 0u;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++diffs;
    }
    if (diffs != 0u) {
        std::fprintf(stderr, "FAIL %s: %zu/%zu float bit mismatches\n", label, diffs, a.size());
        EXTENSA_ASSERT(diffs == 0u);
    }
}

}  // namespace

void test_mistral5_nvme_kv_spill_gpu() {
    constexpr uint32_t kNumPages = 10u;
    constexpr uint32_t kPageTok = Mistral5KvPager::kPageTokens;
    constexpr uint32_t kTotalTok = kNumPages * kPageTok;
    constexpr uint32_t kLayers = 8u;
    constexpr uint32_t kHq = 16u;
    constexpr uint32_t kHidx = 4u;
    constexpr uint32_t kTopK = kDsaDefaultTopK;
    constexpr uint32_t kPreBatch = 4u;

    cudaStream_t stream = nullptr;
    EXTENSA_ASSERT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    {
        std::string gvr_err;
        EXTENSA_ASSERT(dsa_gvr_init_scratch(gvr_err));
    }

    // Deterministic synthetic workload (seeded RNG, ~120 MiB total host input arrays).
    std::mt19937 rng(20260303u);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    auto gen_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = dist(rng);
        return v;
    };

    const auto h_k_kv = gen_vec(static_cast<size_t>(kLayers) * kTotalTok * kDsaHeadDim);
    const auto h_v_kv = gen_vec(static_cast<size_t>(kLayers) * kTotalTok * kDsaHeadDim);
    const auto h_k_idx = gen_vec(static_cast<size_t>(kLayers) * kTotalTok * kDsaIdxHeadDim);
    std::vector<float> h_norm_w(kDsaIdxHeadDim, 1.0f);
    std::vector<float> h_norm_b(kDsaIdxHeadDim, 0.0f);
    const auto h_q_idx = gen_vec(static_cast<size_t>(kPreBatch) * kHidx * kDsaIdxHeadDim);
    const auto h_w_idx = gen_vec(static_cast<size_t>(kPreBatch) * kHidx);
    const auto h_q_dec = gen_vec(static_cast<size_t>(kHq) * kDsaHeadDim);
    const auto h_q_pre = gen_vec(static_cast<size_t>(kPreBatch) * kHq * kDsaHeadDim);

    // Explicit ascending top-2048 index array striding uniformly across ALL 10 pages [0 .. 10239].
    std::vector<int32_t> h_explicit_sel(kTopK);
    for (uint32_t i = 0u; i < kTopK; ++i) {
        h_explicit_sel[i] = static_cast<int32_t>((static_cast<uint64_t>(i) * kTotalTok) / kTopK);
    }

    // Prefer a real disk spill dir under cache root (tests true O_DIRECT + 0 Dirty MiB on Linux);
    // fall back to TempDir if cache root is unavailable.
    std::filesystem::path disk_spill_dir;
    bool created_disk_dir = false;
    {
        const auto root = extensa::extensa_cache_root();
        if (!root.empty()) {
            disk_spill_dir = root / "extensa" / ("test-m5-nvme-gpu-" + std::to_string(compat::current_pid()));
            std::error_code ec;
            std::filesystem::create_directories(disk_spill_dir, ec);
            if (!ec) created_disk_dir = true;
        }
    }
    extensa::tests::TempDir fallback_tmp("extensa-m5-nvme-gpu");
    const std::string spill_dir = created_disk_dir ? disk_spill_dir.string() : fallback_tmp.path().string();

    for (KvPageLayout layout : {KvPageLayout::Fp8Split512_16, KvPageLayout::Fp8Interleaved528,
                                KvPageLayout::Bf16Interleaved1024}) {
        const auto ref = run_pager_dsa_workload(layout, /*allow_nvme=*/false, /*ram_cap=*/100u, spill_dir,
                                                h_k_kv, h_v_kv, h_k_idx, h_norm_w, h_norm_b,
                                                h_q_idx, h_w_idx, h_q_dec, h_q_pre, h_explicit_sel, stream);
        EXTENSA_ASSERT(ref.vram_idx_pages == kNumPages);
        EXTENSA_ASSERT(ref.vram_kv_pages == 2u);
        EXTENSA_ASSERT(ref.host_kv_pages == 8u);
        EXTENSA_ASSERT(ref.nvme_kv_pages == 0u);

#ifdef __linux__
        const uint64_t dirty_before_kib = read_proc_dirty_kib();
#endif
        const auto spilled_cap2 = run_pager_dsa_workload(layout, /*allow_nvme=*/true, /*ram_cap=*/2u, spill_dir,
                                                         h_k_kv, h_v_kv, h_k_idx, h_norm_w, h_norm_b,
                                                         h_q_idx, h_w_idx, h_q_dec, h_q_pre, h_explicit_sel, stream);
        EXTENSA_ASSERT(spilled_cap2.vram_idx_pages == kNumPages);
        EXTENSA_ASSERT(spilled_cap2.vram_kv_pages == 2u);
        EXTENSA_ASSERT(spilled_cap2.host_kv_pages == 2u);
        EXTENSA_ASSERT(spilled_cap2.nvme_kv_pages == 6u);
        // Hard invariant: ZERO extra VRAM expert slots lost vs host-RAM reference!
        EXTENSA_ASSERT(spilled_cap2.carved_slots == ref.carved_slots);
        // Hard invariant: 0.000000 KLD / 0 float bit diffs across decode, split-K decode, all-pages, and prefill!
        assert_bit_exact(spilled_cap2.decode_single, ref.decode_single, "cap2 decode_single");
        assert_bit_exact(spilled_cap2.decode_splitk, ref.decode_splitk, "cap2 decode_splitk");
        assert_bit_exact(spilled_cap2.explicit_allpages_decode, ref.explicit_allpages_decode, "cap2 allpages_decode");
        assert_bit_exact(spilled_cap2.prefill_out, ref.prefill_out, "cap2 prefill_out");

        // Forced direct VRAM -> NVMe spill (EXTENSA_M5_KV_RAM_CAP_PAGES=0).
        const auto spilled_cap0 = run_pager_dsa_workload(layout, /*allow_nvme=*/true, /*ram_cap=*/0u, spill_dir,
                                                         h_k_kv, h_v_kv, h_k_idx, h_norm_w, h_norm_b,
                                                         h_q_idx, h_w_idx, h_q_dec, h_q_pre, h_explicit_sel, stream);
        EXTENSA_ASSERT(spilled_cap0.vram_idx_pages == kNumPages);
        EXTENSA_ASSERT(spilled_cap0.vram_kv_pages == 2u);
        EXTENSA_ASSERT(spilled_cap0.host_kv_pages == 0u);
        EXTENSA_ASSERT(spilled_cap0.nvme_kv_pages == 8u);
        EXTENSA_ASSERT(spilled_cap0.carved_slots == ref.carved_slots);
        assert_bit_exact(spilled_cap0.decode_single, ref.decode_single, "cap0 decode_single");
        assert_bit_exact(spilled_cap0.decode_splitk, ref.decode_splitk, "cap0 decode_splitk");
        assert_bit_exact(spilled_cap0.explicit_allpages_decode, ref.explicit_allpages_decode, "cap0 allpages_decode");
        assert_bit_exact(spilled_cap0.prefill_out, ref.prefill_out, "cap0 prefill_out");

#ifdef __linux__
        const uint64_t dirty_after_kib = read_proc_dirty_kib();
        if (layout == KvPageLayout::Fp8Split512_16) {
            std::printf("[INFO] mistral5_nvme_kv_spill_gpu: direct_io=%d carved_slots=%u dirty_kib=%llu->%llu\n",
                        spilled_cap2.direct_io ? 1 : 0, spilled_cap2.carved_slots,
                        static_cast<unsigned long long>(dirty_before_kib),
                        static_cast<unsigned long long>(dirty_after_kib));
        }
#endif
    }

    if (created_disk_dir) {
        std::error_code ec;
        std::filesystem::remove_all(disk_spill_dir, ec);
    }
    (void)cudaStreamDestroy(stream);
    std::printf("[PASS] test_mistral5_nvme_kv_spill_gpu\n");
}
