#include "extensa/models/mistral5/engine.hpp"
#include "extensa/models/mistral5/lookup_drafter.hpp"
#include "extensa/models/mistral5/ops_moe_m5.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/core/runtime_config.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <thread>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace extensa::models::mistral5 {
namespace gpu = extensa::ops;
using namespace kernels;

namespace {

// Sensitive projections that HybridQ6MxFp8 keeps in checkpoint-native format
// (BF16 for indexer.wk and down_proj; checkpoint-QAT MXFP8 for indexer.wq_b)
// instead of downgrading to Q6 or lossy MXFP8.
// routed_expert_up_proj is intentionally excluded: keeping up_proj in BF16 flips
// a near-tie on row 6 of the 26-token cold-start accuracy gate.
bool is_hybrid_keep_native_tensor(std::string_view name) {
    return name.ends_with(".attention.indexer.wk.weight") || name.ends_with(".attention.indexer.wq_b.weight") ||
           name.ends_with(".routed_expert_down_proj.weight");
}

// Called only after the hardware and mode guards, so auto is enabled here.
bool l1_dma_requested() {
    auto mode = env::parse_env_string("EXTENSA_M5_L1_DMA_PREFETCH");
    std::transform(mode.begin(), mode.end(), mode.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    const auto first = mode.find_first_not_of(" \t\r\n");
    if (first == std::string::npos)
        return true;
    const auto value = std::string_view(mode).substr(first, mode.find_last_not_of(" \t\r\n") - first + 1);
    if (value == "0" || value == "off" || value == "false")
        return false;
    if (value != "auto" && value != "1" && value != "on" && value != "true")
        std::fprintf(stderr, "[m5] invalid EXTENSA_M5_L1_DMA_PREFETCH value, using auto\n");
    return true;
}

uint64_t q2_lmhead_arena_bytes(uint32_t rows, uint32_t cols) {
    auto align256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };
    return align256(uint64_t(rows) * (cols >> 2)) + align256(uint64_t(rows) * (cols >> 5)) +
           align256(uint64_t(rows) * (cols >> 5)) + align256(uint64_t(rows) * sizeof(float));
}

bool hybrid_keep_bf16_enabled(DenseQuantMode mode) {
    if (mode != DenseQuantMode::HybridQ6MxFp8)
        return false;
    if (const char* env = std::getenv("EXTENSA_M5_HYBRID_KEEP_BF16"); env && *env)
        return std::atoi(env) != 0;
    return false;
}

// Exact aligned device allocation size for a packed Matrix in `format`, ensuring 16-byte
// alignment for sub-arrays (data, group_scales, row_scales).
uint64_t packed_matrix_bytes(DenseFormat fmt, uint64_t rows, uint32_t cols) {
    const uint64_t c = cols == 0u ? 1ull : uint64_t(cols);
    switch (fmt) {
        case DenseFormat::Bf16:
            return rows * c * 2ull;
        case DenseFormat::F32:
            return rows * c * 4ull;
        case DenseFormat::MxFp8:
            return align_up(rows * c, 16ull) + rows * (c >> 5);
        case DenseFormat::Q6Block1024:
            return align_up(rows * (c >> 10) * 800ull, 16ull) + rows * sizeof(float);
        case DenseFormat::Q6Block256:
            return align_up(rows * (c >> 8) * 200ull, 16ull) + rows * sizeof(float);
        case DenseFormat::Nvfp4:
        case DenseFormat::Rht128Nvfp4:
            return align_up(rows * (c >> 1), 16ull) + align_up(rows * (c >> 4), 16ull) + rows * sizeof(float);
    }
    return 0ull;
}

uint64_t fnv1a_mix(uint64_t h, uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ull;
    return h;
}

uint64_t default_model_fingerprint(const Mistral5Config& cfg, DenseQuantMode mode, uint64_t total_tensor_bytes) {
    uint64_t h = 14695981039346656037ull;
    h = fnv1a_mix(h, cfg.dim);
    h = fnv1a_mix(h, cfg.hidden_dim);
    h = fnv1a_mix(h, cfg.n_layers);
    h = fnv1a_mix(h, cfg.vocab_size);
    h = fnv1a_mix(h, cfg.moe.num_experts);
    h = fnv1a_mix(h, static_cast<uint64_t>(mode));
    h = fnv1a_mix(h, total_tensor_bytes);
    for (unsigned char ch : cfg.hybrid_layer_pattern)
        h = fnv1a_mix(h, ch);
    return h ? h : 1ull;
}

void seed_spec_cost_priors(extensa::kit::SpecCostModel& cm, uint64_t vram_total_bytes) {
    if (vram_total_bytes <= (10ull << 30)) {
        cm.configure_hybrid_tier(1.4f, 6.2f, 0.35f, 0.85f, 4.5f);
    } else if (vram_total_bytes <= (14ull << 30)) {
        cm.configure_hybrid_tier(1.0f, 4.5f, 0.25f, 0.65f, 3.8f);
    } else if (vram_total_bytes <= (20ull << 30)) {
        cm.configure_hybrid_tier(0.8f, 3.2f, 0.20f, 0.50f, 3.0f);
    } else {
        cm.configure_hybrid_tier(0.6f, 2.2f, 0.15f, 0.20f, 2.0f);
    }
}

bool read_expert_raw_slot(const SafeTensorsArchive& ar,
                          const extensa::kit::ExpertShardLoc& loc,
                          const gpu::MxFp4ExpertLayout& layout,
                          uint8_t* dst,
                          std::string& err) {
    const extensa::kit::TensorSpan spans[4] = {loc.w1_nib, loc.w1_scale, loc.w2_nib, loc.w2_scale};
    const uint64_t dst_offs[4] = {layout.w1_data_off, layout.w1_scale_off, layout.w2_data_off, layout.w2_scale_off};
    const uint64_t exp_bytes[4] = {layout.w1_scale_off - layout.w1_data_off,
                                   layout.w2_data_off - layout.w1_scale_off,
                                   layout.w2_scale_off - layout.w2_data_off,
                                   layout.slot_bytes - layout.w2_scale_off};
    TensorInfo ti{};
    ti.name = "expert_part";
    for (int p = 0; p < 4; ++p) {
        if (spans[p].nbytes != exp_bytes[p]) {
            err = "expert tensor span size mismatch";
            return false;
        }
        ti.shard_index = spans[p].shard_index;
        ti.file_offset = spans[p].file_offset;
        ti.nbytes = spans[p].nbytes;
        if (!ar.read_tensor(ti, dst + dst_offs[p], err))
            return false;
        ar.evict_range_dontneed(ti.shard_index, ti.file_offset, ti.nbytes);
    }
    return true;
}

}  // namespace

Mistral5Engine::~Mistral5Engine() {
    flush_suffix_cache();
    save_warm_profile();
    if (cpu_pending_)
        cpu_.wait();
    cpu_.shutdown();
    std::string ignored;
    const bool same_cuda_ctx = (cuda_epoch_ == 0ull || cuda_epoch_ == cuda_context_epoch());
    if (same_cuda_ctx) {
        for (auto s : {stream_, moe_aux_stream_, copy_stream_, evict_stream_, scan_stream_})
            if (s)
                cuda_stream_sync(s, ignored);
    }
    cache_adapter_.close();
    cache_adapter_active_ = false;
    kv_pager_.release();
    kv_pager_active_ = false;
    if (dflash2_) {
        dflash2_->release();
        dflash2_.reset();
    }
    dflash2_active_ = false;
    if (dfly2_) {
        dfly2_->release();
        dfly2_.reset();
    }
    dfly2_active_ = false;
    tier_mgr_.reset();
    cold_reader_.close();
    hot_embed_.close();
    hot_embed_active_ = false;
    mtp_hot_vram_.release();
    graphs_.release();
    mailbox_.release();
    if (head_.q6.blocks)
        gpu::q6_unregister_bitplane(head_.q6.blocks);
    blas_.release();
    if (same_cuda_ctx) {
        for (auto e : {ready_, done_, copied_, evicted_, route_ready_, bulk_ready_[0], bulk_ready_[1], bulk_done_[0],
                       bulk_done_[1], down_done_, scan_ready_[0], scan_ready_[1], scan_done_[0], scan_done_[1]})
            if (e)
                cuda_event_destroy(e);
        for (auto s : {stream_, moe_aux_stream_, copy_stream_, evict_stream_, scan_stream_})
            if (s) {
                gpu::release_q6_dp4a_scratch(s, cuda_epoch_);
                cuda_stream_destroy(s);
            }
    }
}

// Run once to size, then again with the allocated base. Auxiliary MoE work has
// independent storage so it can outlive the main stream's mixer scratch.
uint64_t Mistral5Engine::workspace(uint8_t* base) {
    extensa::kit::WorkspaceBinder binder(base);
    auto reserve = [&]<class T>(T*& p, uint64_t n) { binder.bind(p, n); };
    auto scratch = [&](void*& p, uint64_t n) { binder.bind_raw(p, n); };
    auto& d = cfg_.dsa;
    auto& m = cfg_.moe;
    // Dense scratch holds b rows. Residual streams, routing and expert latents hold every row of the pass.
    const uint32_t bulk_rows = bulk_dense_rows();
    uint64_t b = bulk_n_ ? std::min(bulk_n_, bulk_rows) : chunk_, all = bulk_n_ ? bulk_n_ : chunk_;
    uint64_t dim = cfg_.dim, e = m.num_experts, l = m.expert_latent_dim, i = m.expert_hidden_dim;
    uint32_t pairs = static_cast<uint32_t>(all * m.top_k);
    // These outlive a pass, so bulk prefill keeps the regular allocation.
    auto keep = [&]<class T>(T*& p, uint64_t n) {
        if (!bulk_n_)
            reserve(p, n);
    };
    const uint32_t qdim = d.n_heads * d.head_dim;
    const uint64_t win_rows = window_rows();
    reserve(h_, 3 * all * dim);
    reserve(emb_, b * dim);
    reserve(x_, b * dim);
    reserve(route_x_, b * dim);
    reserve(delta_, b * dim);
    reserve(hidden_, b * std::max<uint64_t>({i, cfg_.hidden_dim, 2 * dim}));
    reserve(q_, b * std::max(qdim, g_.qkv_channels() + g_.z_dim()));
    reserve(k_, b * 256);
    reserve(v_, b * 256);
    reserve(out_, b * std::max(qdim, g_.z_dim()));
    reserve(conv_, b * g_.qkv_channels());
    reserve(ab_, b * 4 * g_.h_v);
    if (!bulk_n_)
        scratch(wy_, gdp_wy_prefill_scratch_bytes(static_cast<uint32_t>(b), g_));
    else
        wy_ = nullptr;
    if (plan_.mtp_enabled) {
        reserve(concat_, 2 * dim);
        reserve(residual_, dim);
        reserve(draft_hidden_, dim);
        keep(last_hidden_, dim);
        keep(mtp_zero_f32_, 1);
        reserve(trunk_, b * dim);
    } else if (dfly2_active_) {
        keep(last_hidden_, dim);
    }
    if (verify_enabled() && !bulk_n_) {
        if (!plan_.mtp_enabled)
            reserve(trunk_, b * dim);
        reserve(shortcut_rows_, win_rows * dim);
        reserve(shared_rows_, win_rows * dim);
        reserve(verify_qkv_, win_rows * cfg_.num_gdp_layers * (g_.qkv_channels() + g_.z_dim()));
        reserve(verify_ab_, win_rows * cfg_.num_gdp_layers * 4 * g_.h_v);
    }
    auto heads = plan_.mtp_enabled ? std::max(d.indexer_heads, cfg_.mtp.indexer_heads) : d.indexer_heads;
    reserve(iq_, b * heads * 128);
    reserve(ik_, b * 128);
    reserve(norm_, b * dim);
    reserve(raw_, b * heads);
    reserve(scaled_, b * heads);
    reserve(fp8_, b * heads * 128);
    reserve(scores_, std::min<uint64_t>(b, score_rows()) * max_ctx());
    if (!bulk_n_ && max_ctx() >= kTiledSelectMinSeq)
        scratch(select_, dsa_select_tiled_workspace_bytes(max_ctx()));
    reserve(selected_, b * (plan_.mtp_enabled ? std::max(d.topk, cfg_.mtp.topk) : d.topk));
    if (!bulk_n_) {
        scratch(split_, dsa_decode_splitk_workspace_bytes(static_cast<uint32_t>(win_rows), d.n_heads, kDsaSplits));
        reserve(device_logits_, uint64_t(cfg_.vocab_size) * win_rows);
    }
    reserve(router_, b * e);
    const uint64_t route_cap = std::max<uint64_t>({pairs, kDraftTopK, win_rows * kSampleTopK});
    reserve(routes_, route_cap);
    reserve(route_w_, route_cap);
    reserve(latent_, all * l);
    reserve(gpu_, all * l);
    if (deterministic_prefill_)
        reserve(det_acc_, all * l);
    else
        det_acc_ = nullptr;
    // Sized for the full speculative verify window so batched hybrid CPU verify never overruns.
    reserve(cpu_out_, win_rows * l);
    reserve(normalized_, b * l);
    reserve(slot_table_, std::max(e, uint64_t(m.top_k) * win_rows));
    keep(dev_slots_, cfg_.total_routed_slots(true));
    keep(dev_dummy_mail_, ops::kRouteMailboxWords);
    keep(dev_dummy_ctrl_, 2);
    const uint64_t entries = bulk_n_ ? bulk_entries_cap(bulk_n_) : e;
    reserve(unique_, entries);
    reserve(off_, entries);
    reserve(count_, entries);
    reserve(pair_tok_, pairs);
    if (!bulk_n_)
        reserve(pair_pos_, pairs);
    else
        pair_pos_ = nullptr;
    reserve(num_unique_, 1);
    reserve(pair_w_, pairs);
    if (!bulk_n_)
        scratch(routing_, ops::routing_plan_scratch_bytes(pairs, static_cast<uint32_t>(e)));
    else
        routing_ = nullptr;
    const gpu::MxFp4Path grouped_path =
        bulk_n_ ? (bulk_path_ == gpu::MxFp4Path::PortableW4A16
                       ? gpu::MxFp4Path::PortableW4A16
                       : ((gpu::mxfp4_prefill_moe_v2_enabled() && (l % 128 == 0) && (i % 128 == 0))
                              ? gpu::MxFp4Path::BlackwellW4A8
                              : gpu::MxFp4Path::Auto))
                : gpu::MxFp4Path::PortableW4A16;
    const uint64_t decode_tc_bytes =
        !bulk_n_ ? gpu::mxfp4_decode_tc_scratch_bytes(static_cast<uint32_t>(win_rows),
                                                      static_cast<uint32_t>(win_rows * m.top_k),
                                                      static_cast<uint32_t>(l), static_cast<uint32_t>(i))
                 : 0ull;
    const uint64_t grouped_bytes = gpu::mxfp4_grouped_scratch_bytes(
        static_cast<uint32_t>(all), bulk_n_ ? std::min(pairs, kBulkPairs) : pairs, static_cast<uint32_t>(l),
        static_cast<uint32_t>(i), grouped_path);
    const uint64_t mtp_hot_inter_bytes = uint64_t(m.top_k) * i * sizeof(float);
    scratch(experts_, std::max({gpu::mxfp4_decode_scratch_bytes(m.top_k, static_cast<uint32_t>(l),
                                                                static_cast<uint32_t>(i)),
                                decode_tc_bytes, grouped_bytes, mtp_hot_inter_bytes}));
    keep(stage_, m.top_k * plan_.expert_slot_bytes);
    ws_elements_ = std::max({dim * (g_.qkv_channels() + g_.z_dim()), dim * cfg_.hidden_dim, dim * i, dim * l,
                             dim * qdim, dim * d.indexer_heads * 128, dim * 4096});
    if (bulk_n_ && prefill_fp8_dense_ != PrefillFp8DenseMode::All)
        ws_elements_ = std::max(ws_elements_, dim * (g_.qkv_channels() + 2 * g_.z_dim()));
    reserve(ws_w_, ws_elements_);
    ws_x_elements_ = b * std::max({dim, i, l, uint64_t(cfg_.hidden_dim), uint64_t(qdim), uint64_t(g_.z_dim())});
    reserve(ws_x_, ws_x_elements_);
    reserve(ws_x_sc_, b);

    // RHT-128 rotated activation scratch for S2/S3 dense weights (0 extra launches in decode/verify).
    const bool has_rht =
        (plan_.dense_mode == DenseQuantMode::SelectiveS2 || plan_.dense_mode == DenseQuantMode::SelectiveS3) &&
        (dim % 128u == 0u);
    if (has_rht) {
        reserve(x_rht_, b * std::max<uint64_t>(dim, g_.z_dim()));
        if (!bulk_n_)
            reserve(route_x_rht_, b * dim);
        else
            route_x_rht_ = nullptr;
    } else {
        x_rht_ = nullptr;
        route_x_rht_ = nullptr;
    }

    const bool head_is_q6 =
        select_dense_format(plan_.dense_mode, "output.weight", DenseRole::Projection, cfg_.dim, false) ==
        DenseFormat::Q6Block1024;
    if (!bulk_n_ && head_is_q6 && dim % 1024 == 0) {
        const uint32_t topk_batch = std::min<uint32_t>(static_cast<uint32_t>(win_rows), 8u);
        const uint64_t screen_bytes =
            gpu::gemv_q6_lmhead_screen_scratch_bytes(cfg_.vocab_size, static_cast<uint32_t>(dim),
                                                     static_cast<uint32_t>(win_rows));
        const uint64_t topk_bytes =
            gpu::gemv_q6_lmhead_topk_scratch_bytes(static_cast<uint32_t>(dim), topk_batch, kSampleTopK);
        scratch(screen_, std::max(screen_bytes, topk_bytes));
    } else if (!bulk_n_) {
        screen_ = nullptr;
    }
    if (!bulk_n_ && plan_.mtp_enabled && head_is_q6 && dim % 1024 == 0)
        scratch(draft_topk_, gpu::gemv_q6_lmhead_topk_scratch_bytes(static_cast<uint32_t>(dim), 1, kDraftTopK));
    else if (!bulk_n_)
        draft_topk_ = nullptr;
    if (!bulk_n_ && gpu::m5_q2_lmhead_enabled() && dim % 32 == 0) {
        const uint32_t q2_batch = std::min<uint32_t>(static_cast<uint32_t>(win_rows), kQ2LmheadMaxBatch);
        const uint32_t q2_max_cand = std::min<uint32_t>(kQ2LmheadMaxCand, cfg_.vocab_size);
        scratch(q2_ws_, gpu::q2_lmhead_pipeline_scratch_bytes(static_cast<uint32_t>(dim), cfg_.vocab_size, q2_batch,
                                                              q2_max_cand));
    } else if (!bulk_n_) {
        q2_ws_ = nullptr;
    }
    if (!bulk_n_ && dim % 32 == 0) {
        const uint32_t q8_b = std::min<uint32_t>(static_cast<uint32_t>(win_rows), 8u);
        const uint64_t q8_bytes = gpu::q8_1_vec_total_bytes(q8_b, static_cast<uint32_t>(dim), false);
        scratch(x_q8_buf_, q8_bytes);
        scratch(route_x_q8_buf_, q8_bytes);
    } else {
        x_q8_buf_ = route_x_q8_buf_ = nullptr;
    }
    if (!bulk_n_ && (dflash2_active_ || dfly2_active_))
        reserve(d_block_verify_res_, 1u);
    else if (!bulk_n_)
        d_block_verify_res_ = nullptr;
    if (!bulk_n_ && dfly2_active_ && dfly2_num_sel_slots_ > 0u) {
        reserve(dfly2_sel_work_, uint64_t(dfly2_num_sel_slots_) * win_rows * d.topk);
        keep(dfly2_sel_snap_, uint64_t(dfly2_num_sel_slots_) * d.topk);
    } else if (!bulk_n_) {
        dfly2_sel_work_ = nullptr;
        dfly2_sel_snap_ = nullptr;
    }

    if (bulk_n_)
        scratch(blas_ws_, kBulkBlasWsBytes);
    else
        blas_ws_ = nullptr;
    if (bulk_n_)
        for (auto& rows : gdp_rows_) {
            const bool first = &rows == gdp_rows_;
            // The first set is the regular scratch, which has the same sizes.
            if (first) {
                rows = {q_, conv_, out_, nullptr};
            } else {
                reserve(rows.qkv, b * (g_.qkv_channels() + g_.z_dim()));
                reserve(rows.conv, b * g_.qkv_channels());
                reserve(rows.out, b * g_.z_dim());
            }
            scratch(rows.wy, gdp_wy_prefill_scratch_bytes(static_cast<uint32_t>(b), g_, bulk_rows));
        }
    if (bulk_n_ && cfg_.dsa.fp8_kv_cache) {
        const uint64_t kv_ws_rows = std::min<uint64_t>(max_ctx(), 65536ull);
        reserve(kv_ws_, kv_ws_rows);
        kv_ws_bytes_ = kv_ws_rows * sizeof(DsaBf16KvRow);
    } else if (bulk_n_) {
        kv_ws_ = nullptr;
        kv_ws_bytes_ = 0ull;
    }
    if (bulk_n_)
        reserve(bulk_stage_, 2 * kBulkStage * plan_.expert_slot_bytes);
    if (bulk_n_ && dflash2_active_ && dflash2_) {
        const uint32_t tap_rows = std::min<uint32_t>(bulk_n_, dflash2_->config().sliding_window);
        const uint32_t num_taps = static_cast<uint32_t>(dflash2_->config().target_layer_ids.size());
        bulk_dflash_tap_rows_ = tap_rows;
        reserve(bulk_dflash_taps_, uint64_t(num_taps) * tap_rows * dim);
    } else {
        bulk_dflash_taps_ = nullptr;
        bulk_dflash_tap_rows_ = 0u;
    }
    return binder.bytes();
}

bool Mistral5Engine::init(const std::string& dir, const EngineOptions& opts, std::string& err) {
    using InitClock = std::chrono::steady_clock;
    auto ms_since = [](InitClock::time_point a, InitClock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t_init0 = InitClock::now();
    // Lazy loading synchronizes the device at a kernel's first launch. That deadlocks against a routing kernel
    // that waits for the host, so load everything up front. CUDA reads this once, when it starts.
    compat::set_env("CUDA_MODULE_LOADING", "EAGER");
    SafeTensorsArchive ar;
    WeightMap refs;
    if (stream_) {
        err = "engine is already initialized";
        return false;
    }
    initialized_ = false;
    cuda_epoch_ = 0ull;
    engine_state_ = EngineState::Uninitialized;
    if (!load_config(dir, cfg_, err) || !ar.open(dir, err))
        return false;
    model_dir_ = dir;
    cached_vision_shards_.clear();
    cached_vision_shards_.reserve(ar.shards().size());
    for (const auto& sh : ar.shards())
        cached_vision_shards_.push_back(sh.path);
    cached_vision_tensors_.clear();
    for (const auto& t : ar.tensors()) {
        if (is_vision_tensor(t.name))
            cached_vision_tensors_.push_back(t);
    }
    vision_index_cached_ = true;
    auto inventory = validate_checkpoint_tensors(ar, cfg_);
    if (!inventory.ok()) {
        err = inventory.problems.empty() ? "invalid checkpoint" : inventory.problems.front();
        return false;
    }
    if (!build_weight_map(ar, cfg_, refs, err))
        return false;
    const auto t_open1 = InitClock::now();
    auto& c = cfg_;
    auto& m = c.moe;
    auto& g = c.gdp;
    if (g.qk_head_dim != 128 || g.v_head_dim != 64 || g.num_householder != 3 || g.conv_kernel != 4 ||
        c.dsa.n_kv_heads != 1 || c.dsa.head_dim != 256 || c.dsa.indexer_dim != 128 ||
        c.wide_residual.num_residuals != 3 || c.wide_residual.residual_in_fp32 || m.top_k > gpu::kCpuMxfp4MaxExperts ||
        m.num_experts > 4096 || !opts.ctx_tokens || !opts.chunk_tokens || c.dim % 32 || c.hidden_dim % 32 ||
        std::find(c.dsa.sharing.begin(), c.dsa.sharing.end(), DsaSharing::Shared) != c.dsa.sharing.end()) {
        err = "unsupported Mistral 5 dimensions, shared indexer or residual format";
        return false;
    }
    g_.h_qk = g.n_qk_heads;
    g_.h_v = g.n_v_heads;
    g_.norm_eps = c.norm_eps;
    g_.has_decay_lower_bound = g.decay_lower_bound.has_value();
    g_.decay_lower_bound = g.decay_lower_bound.value_or(-20);
    layout_ = gpu::MxFp4ExpertLayout::packed(m.expert_latent_dim, m.expert_hidden_dim);
    auto enabled = [](const char* v) { return v && std::atoi(v) != 0; };
    serial_ = enabled(std::getenv("EXTENSA_M5_SERIAL_MOE"));
    dma_ = enabled(std::getenv("EXTENSA_CPU_OFF_ON_FAST_LINK"));
    if (const auto dp = extensa::env::parse_env_opt_bool("EXTENSA_DETERMINISTIC_PREFILL"); dp.has_value())
        deterministic_prefill_ = *dp;
    min_p_ = opts.min_p;
    if (opts.bf16_kv)
        c.dsa.fp8_kv_cache = false;
    elastic_kv_ = opts.elastic_kv && c.num_dsa_layers > 0u;
    prefix_cache_opts_ = opts.prefix_cache_opts;
    prefix_cache_ram_bytes_ = opts.prefix_cache_ram_bytes;
    if (!opts.dump_last_hidden_path.empty())
        dump_last_hidden_path_ = opts.dump_last_hidden_path;

    Mistral5LoraAdapter adapter;
    if (!opts.lora_dir.empty() && !adapter.load(opts.lora_dir, opts.lora_scale, err, opts.lora_partial, &c))
        return false;
    DeviceInfo dev;
    if (!query_device_info(0, dev, err))
        return false;
    gpu::cache_decode_grid_hint();
    cuda_epoch_ = cuda_context_epoch();
    if (!cuda_stream_create(stream_, err, -1) ||
        !cuda_stream_create(moe_aux_stream_, err) || !cuda_stream_create(copy_stream_, err) ||
        !cuda_stream_create(evict_stream_, err) || !cuda_stream_create(scan_stream_, err, -1) ||
        !cuda_event_create_disable_timing(copied_, err) || !cuda_event_create_disable_timing(evicted_, err) ||
        !cuda_event_create_disable_timing(ready_, err) || !cuda_event_create_disable_timing(done_, err) ||
        !cuda_event_create_disable_timing(route_ready_, err) ||
        !blas_.init(stream_, err) || !query_vram_usage(dev.vram_free_bytes, dev.vram_total_bytes, err))
        return false;
    if (!std::getenv("EXTENSA_CPU_OFF_ON_FAST_LINK") && dev.cc_major == 12 &&
        dev.pcie_gen >= 5 && dev.pcie_width >= 16 && opts.expert_store.mode == ExpertStoreMode::Ram)
        dma_ = true;
    // Drop the 126 MiB BF16 up_proj duplicate; up_proj is stored compactly (Q6_256 in S2/S3).
    expand_up_ = false;
    const bool fp8_ok = blas_.fp8_tc_supported() && gpu::prefill_fp8_tc_enabled();
    if (const char* fp8_env = std::getenv("EXTENSA_M5_PREFILL_FP8_DENSE"); fp8_env && *fp8_env) {
        std::string v(fp8_env);
        std::transform(v.begin(), v.end(), v.begin(), [](unsigned char ch) { return char(std::tolower(ch)); });
        if (v == "0" || v == "off" || v == "false")
            prefill_fp8_dense_ = PrefillFp8DenseMode::Off;
        else if (v == "qat_only" || v == "qat")
            prefill_fp8_dense_ = blas_.fp8_tc_supported() ? PrefillFp8DenseMode::QatOnly : PrefillFp8DenseMode::Off;
        else
            prefill_fp8_dense_ = blas_.fp8_tc_supported() ? PrefillFp8DenseMode::All : PrefillFp8DenseMode::Off;
    } else {
        prefill_fp8_dense_ = fp8_ok ? PrefillFp8DenseMode::All : PrefillFp8DenseMode::Off;
    }
    if (const char* w4a16_env = std::getenv("EXTENSA_M5_BULK_MOE_W4A16");
        w4a16_env && *w4a16_env && std::atoi(w4a16_env) != 0)
        bulk_path_ = gpu::MxFp4Path::PortableW4A16;

    // Optional model-agnostic kit::DFlash2Drafter or 0-KV kit::DFly2Drafter (--dflash <dir>).
    // Per docs/STABILITY.md, any failed or incompatible load warns and continues without speculation.
    const auto t_drafter0 = InitClock::now();
    dflash2_active_ = false;
    dflash2_.reset();
    dflash2_taps_.clear();
    dflash2_block_tap_slot_.fill(-1);
    dflash2_final_tap_slot_ = -1;
    dfly2_active_ = false;
    dfly2_.reset();
    dfly2_block_sel_slot_.fill(-1);
    dfly2_layer_sel_slot_.fill(0u);
    dfly2_num_sel_slots_ = 0u;
    dfly2_state_pos_ = -1;
    dfly2_supp_synced_len_ = 0u;
    spec_window_ = std::clamp<uint32_t>(opts.spec_window ? opts.spec_window : 8u, 2u, kMaxWindow);
    const DenseQuantMode expected_dense_mode = opts.dense_mode.value_or(
        elastic_kv_ ? default_auto_dense_mode(dev.vram_total_bytes) : DenseQuantMode::HybridQ6MxFp8);
    if (!opts.dflash_dir.empty()) {
        std::string df_err;
        extensa::kit::DrafterDetection det{};
        const DenseFormat expected_head_fmt = select_dense_format(
            expected_dense_mode, refs.lm_head.weight ? std::string_view(refs.lm_head.weight->name) : "output.weight",
            DenseRole::Projection, c.dim, refs.lm_head.qscale != nullptr);
        if (expected_head_fmt != DenseFormat::Q6Block1024) {
            std::fprintf(stderr,
                         "[m5] warning: --dflash disabled because dense mode '%s' has no Q6Block1024 lm_head\n",
                         dense_quant_mode_name(expected_dense_mode));
        } else if (!extensa::kit::detect_drafter_kind(opts.dflash_dir, det, df_err)) {
            std::fprintf(stderr, "[m5] warning: --dflash load failed (%s); continuing without speculation\n",
                         df_err.c_str());
        } else if (det.kind == extensa::kit::DrafterKind::Mistral5DFly2) {
            extensa::kit::DFly2ModelConfig df_cfg{};
            if (!extensa::kit::dfly2_config_from_stub(det.dfly2, df_cfg, df_err)) {
                std::fprintf(stderr, "[m5] warning: --dflash DFly2 config invalid (%s); continuing without speculation\n",
                             df_err.c_str());
            } else if (df_cfg.hidden_size != c.dim || df_cfg.vocab_size != c.vocab_size ||
                       df_cfg.num_attention_heads != c.dsa.n_heads ||
                       df_cfg.num_key_value_heads != c.dsa.n_kv_heads ||
                       df_cfg.head_dim != c.dsa.head_dim ||
                       df_cfg.target_index_topk != c.dsa.topk) {
                std::fprintf(stderr,
                             "[m5] warning: --dflash DFly2 geometry mismatch (H=%u/%u V=%u/%u Q=%u/%u D=%u/%u K=%u/%u); "
                             "continuing without speculation\n",
                             df_cfg.hidden_size, c.dim, df_cfg.vocab_size, c.vocab_size,
                             df_cfg.num_attention_heads, c.dsa.n_heads, df_cfg.head_dim, c.dsa.head_dim,
                             df_cfg.target_index_topk, c.dsa.topk);
            } else {
                bool layers_ok = true;
                std::array<int8_t, 64> tmp_block_slot{};
                tmp_block_slot.fill(-1);
                std::array<uint8_t, extensa::kit::DFly2TargetKvBinding::kMaxLayers> tmp_layer_slot{};
                uint32_t unique_sel_slots = 0u;
                for (uint32_t l = 0u; l < df_cfg.num_hidden_layers; ++l) {
                    const uint32_t kv_blk = df_cfg.target_kv_layers[l];
                    const uint32_t idx_blk = df_cfg.target_index_layers[l];
                    if (kv_blk >= c.num_blocks() || idx_blk >= c.num_blocks() ||
                        idx_blk >= tmp_block_slot.size() ||
                        c.blocks[kv_blk].mixer != SublayerKind::Dsa ||
                        c.blocks[idx_blk].mixer != SublayerKind::Dsa) {
                        layers_ok = false;
                        break;
                    }
                    if (tmp_block_slot[idx_blk] < 0) {
                        tmp_block_slot[idx_blk] = static_cast<int8_t>(unique_sel_slots++);
                    }
                    tmp_layer_slot[l] = static_cast<uint8_t>(tmp_block_slot[idx_blk]);
                }
                if (!layers_ok) {
                    std::fprintf(stderr,
                                 "[m5] warning: --dflash DFly2 target_kv_layers/target_index_layer do not name "
                                 "valid Mistral 5 DSA blocks; continuing without speculation\n");
                } else {
                    // Tiny 8-row target embedding probe (48 KiB) to verify bit-identical embed_tokens reuse (0 MiB extra RAM).
                    extensa::kit::HotEmbeddingCache embed_probe;
                    extensa::kit::DFlash2TargetView embed_check{};
                    const extensa::kit::DFlash2TargetView* embed_check_ptr = nullptr;
                    if (refs.tok_embeddings != nullptr &&
                        refs.tok_embeddings->shard_index < ar.shards().size()) {
                        std::string probe_err;
                        if (embed_probe.init(ar.shards()[refs.tok_embeddings->shard_index].path,
                                             refs.tok_embeddings->file_offset, c.vocab_size, c.dim, 16u, probe_err)) {
                            embed_check.embed_vocab_size = c.vocab_size;
                            embed_check.fetch_ctx = &embed_probe;
                            embed_check.fetch_embed_row = [](void* ctx, int32_t tok_id, uint16_t* dst) -> bool {
                                std::string ignored;
                                return static_cast<extensa::kit::HotEmbeddingCache*>(ctx)->lookup_bf16(
                                    static_cast<uint32_t>(tok_id), dst, ignored);
                            };
                            embed_check_ptr = &embed_check;
                        }
                    }
                    auto df = std::make_unique<extensa::kit::DFly2Drafter>();
                    const bool loaded_ok = df->load(opts.dflash_dir, df_err, -1, embed_check_ptr);
                    embed_probe.close();
                    if (!loaded_ok) {
                        std::fprintf(stderr,
                                     "[m5] warning: --dflash DFly2 load failed (%s); continuing without speculation\n",
                                     df_err.c_str());
                    } else {
                        dfly2_ = std::move(df);
                        dfly2_active_ = true;
                        dfly2_block_sel_slot_ = tmp_block_slot;
                        dfly2_layer_sel_slot_ = tmp_layer_slot;
                        dfly2_num_sel_slots_ = unique_sel_slots;
                        const uint32_t req_win = opts.spec_window ? opts.spec_window : dfly2_->active_query_width();
                        spec_window_ = std::clamp<uint32_t>(
                            req_win, 2u, std::min<uint32_t>(kMaxWindow, extensa::kit::DFly2Drafter::kMaxQueryWidth));
                        std::fprintf(stderr,
                                     "[m5] dfly2: %uL NoPE MQA (0-KV alias, %.1f MiB VRAM, embed=%s, hc_topk=%u, load=%.2fs)\n",
                                     dfly2_->config().num_hidden_layers,
                                     double(dfly2_->vram_bytes()) / (1024.0 * 1024.0),
                                     dfly2_->reusing_target_embed() ? "shared-target" : "lazy-cache",
                                     dfly2_->hc_topk(), dfly2_->load_sec());
                        if (!query_vram_usage(dev.vram_free_bytes, dev.vram_total_bytes, err))
                            return false;
                    }
                }
            }
        } else if (det.kind != extensa::kit::DrafterKind::Mistral5DFlash2) {
            std::fprintf(stderr,
                         "[m5] warning: --dflash checkpoint kind '%s' is incompatible with Mistral 5; continuing "
                         "without speculation\n",
                         extensa::kit::drafter_kind_name(det.kind));
        } else if (det.dflash2.hidden_size != c.dim || det.dflash2.vocab_size != c.vocab_size) {
            std::fprintf(stderr,
                         "[m5] warning: --dflash geometry mismatch (H=%u/%u V=%u/%u); continuing without speculation\n",
                         det.dflash2.hidden_size, c.dim, det.dflash2.vocab_size, c.vocab_size);
        } else {
            std::vector<extensa::kit::Mistral5TapPoint> resolved_taps;
            if (!extensa::kit::resolve_mistral5_tap_points(det.dflash2, c.hybrid_layer_pattern, resolved_taps,
                                                           df_err)) {
                std::fprintf(stderr,
                             "[m5] warning: --dflash tap resolution failed (%s); continuing without speculation\n",
                             df_err.c_str());
            } else {
                bool taps_valid = true;
                for (const auto& tp : resolved_taps) {
                    if (tp.source != extensa::kit::Mistral5TapSource::FinalTrunk &&
                        (tp.block_idx >= c.num_blocks() || tp.block_idx >= dflash2_block_tap_slot_.size())) {
                        taps_valid = false;
                        break;
                    }
                }
                if (!taps_valid) {
                    std::fprintf(stderr,
                                 "[m5] warning: --dflash tap block index out of range; continuing without speculation\n");
                } else {
                    auto df = std::make_unique<extensa::kit::DFlash2Drafter>();
                    if (!df->load(opts.dflash_dir, df_err)) {
                        std::fprintf(stderr,
                                     "[m5] warning: --dflash load failed (%s); continuing without speculation\n",
                                     df_err.c_str());
                    } else {
                        dflash2_ = std::move(df);
                        dflash2_active_ = true;
                        dflash2_taps_ = std::move(resolved_taps);
                        for (const auto& tp : dflash2_taps_) {
                            if (tp.source == extensa::kit::Mistral5TapSource::FinalTrunk) {
                                dflash2_final_tap_slot_ = static_cast<int8_t>(tp.slot);
                            } else {
                                dflash2_block_tap_slot_[tp.block_idx] = static_cast<int8_t>(tp.slot);
                            }
                        }
                        const uint32_t req_win = opts.spec_window ? opts.spec_window : dflash2_->active_block_size();
                        spec_window_ = std::clamp<uint32_t>(
                            req_win, 2u, std::min<uint32_t>(kMaxWindow, dflash2_->config().block_size));
                        // Account for DFlash2 VRAM before sizing the trunk arena & expert cache.
                        if (!query_vram_usage(dev.vram_free_bytes, dev.vram_total_bytes, err))
                            return false;
                    }
                }
            }
        }
    }

    // Native MTP & Hot-K Q2_32/Q3_32 policy (disabled when DFlash2 loads, or when --dflash failed with auto draft).
    automatic_ = !opts.draft_k;
    const char* mtp_bits_env = std::getenv("EXTENSA_M5_MTP_EXPERT_BITS");
    const char* mtp_hot_k_env = std::getenv("EXTENSA_M5_MTP_HOT_K");
    const bool mtp_bits_explicit = mtp_bits_env != nullptr && *mtp_bits_env != '\0';
    const bool mtp_hot_k_explicit = mtp_hot_k_env != nullptr && *mtp_hot_k_env != '\0';
    mtp_hot_plan_ = MtpHotExpertPolicy::resolve_from_env(dev.vram_total_bytes, opts.ctx_tokens, m.num_experts,
                                                         m.expert_latent_dim, m.expert_hidden_dim);
    const bool want_mtp_hot_quant =
        !dflash2_active_ && !dfly2_active_ && c.mtp.n_layers == 1 && c.mtp.is_moe &&
        mtp_hot_plan_.format != MtpExpertQuantFormat::MxFp4 && mtp_hot_plan_.hot_k > 0u &&
        (mtp_hot_plan_.hot_k < m.num_experts || mtp_bits_explicit || mtp_hot_k_explicit);

    uint32_t depth = 0u;
    if (dflash2_active_ || dfly2_active_) {
        depth = 0u;
    } else if (!opts.dflash_dir.empty() && automatic_) {
        // STABILITY.md: failed --dflash load continues without speculation.
        depth = 0u;
    } else {
        const uint32_t auto_depth =
            std::min(c.mtp.depth,
                     Mistral5MtpDrafter::default_depth_for_vram_hot_k(dev.vram_total_bytes, want_mtp_hot_quant));
        depth = opts.draft_k.value_or(auto_depth);
        if (depth == UINT32_MAX && c.mtp.depth)
            depth = auto_depth;
    }
    if (depth && (c.mtp.n_layers != 1 || depth > c.mtp.depth || c.mtp.indexer_dim != 128 || !c.mtp.topk ||
                  !c.mtp.indexer_heads || (c.mtp.fp8_kv_cache && !want_mtp_hot_quant))) {
        if (!automatic_) {
            err = "requested MTP depth or cache layout unavailable";
            return false;
        }
        depth = 0;
    }
    float min_prob = opts.min_draft_prob;
    if (const char* prob_env = std::getenv("EXTENSA_M5_MIN_DRAFT_PROB"); prob_env && *prob_env) {
        char* end = nullptr;
        const float parsed = std::strtof(prob_env, &end);
        if (end != prob_env && *end == '\0' && std::isfinite(parsed) && parsed >= 0.0f && parsed <= 1.0f)
            min_prob = parsed;
    }
    if (depth && (!drafter_.set_max_depth(depth, err) || !drafter_.set_min_draft_prob(min_prob, err)))
        return false;
    if (depth) {
        adaptive_.set_max_depth(depth);
        adaptive_.set_min_draft_prob(min_prob);
        if (min_prob <= 0.0f) {
            adaptive_.set_chain_probs(0.0f, 0.0f, 0.0f);
        } else {
            adaptive_.set_chain_probs(std::max(min_prob, 0.92f), std::max(min_prob, 0.90f),
                                      std::max(min_prob, 0.55f));
        }
    }
    const char* suffix_env = std::getenv("EXTENSA_M5_SUFFIX_DRAFT");
    const bool explicit_no_mtp = opts.draft_k.has_value() && *opts.draft_k == 0u;
    bool suffix_wanted = (suffix_env && *suffix_env) ? (std::atoi(suffix_env) != 0) : !explicit_no_mtp;

    MemoryPlanOptions o;
    o.ctx_tokens = opts.ctx_tokens;
    o.dense_mode = opts.dense_mode;
    o.gdp_state_fp16 = false;
    o.host_ram_bytes = query_host_mem_available();
    o.vram_headroom_bytes = opts.headroom_bytes;
    o.elastic_kv = elastic_kv_;
    o.host_mapped_kv = elastic_kv_;
    o.enable_mtp = depth > 0;

    uint64_t mtp_hot_extra_vram = 0ull;
    bool mtp_kv_uses_pager = false;
    for (;;) {
        suffix_enabled_ = (suffix_env && *suffix_env)
                              ? suffix_wanted
                              : (dflash2_active_ || dfly2_active_ || o.enable_mtp || suffix_wanted);
        plan_ = compute_memory_plan(c, dev, o);
        auto& p = plan_;
        mtp_hot_quant_active_ = p.mtp_enabled && want_mtp_hot_quant;
        mtp_kv_uses_pager =
            elastic_kv_ && p.mtp_enabled && !mtp_hot_quant_active_ && (p.ctx_tokens > MtpFp8KvRingPlan::kMaxRingTokens);
        if (opts.expert_store.mode == ExpertStoreMode::Mmap)
            p.host_tier = HostExpertTier::ThreeTierMmapNvme;
        chunk_ = std::min({std::max(opts.chunk_tokens, window_rows()), max_ctx(), 256u});

        // Budget exact BF16 router, FP32 small weights, and 5-arg S2/S3/Hybrid/Native dense projections.
        const bool keep_bf16 = hybrid_keep_bf16_enabled(p.dense_mode);
        p.dense_vram_bytes = p.mtp_dense_vram_bytes = 0;
        for (auto& t : dense_tensor_specs(c)) {
            if ((t.mtp && !p.mtp_enabled) || t.role == DenseRole::HostEmbedding)
                continue;
            const DenseQuantMode eff_mode =
                (keep_bf16 && is_hybrid_keep_native_tensor(t.name)) ? DenseQuantMode::CheckpointNative : p.dense_mode;
            auto fmt = t.role == DenseRole::RouterGate ? DenseFormat::Bf16
                       : t.role == DenseRole::ExactBf16
                           ? DenseFormat::F32
                           : select_dense_format(eff_mode, t.name, t.role, t.cols, t.has_qscale);
            (t.mtp ? p.mtp_dense_vram_bytes : p.dense_vram_bytes) +=
                align_up(packed_matrix_bytes(fmt, t.rows, t.cols), 256ull);
        }
        if (gpu::m5_q2_lmhead_enabled() && c.dim % 32 == 0)
            p.dense_vram_bytes += q2_lmhead_arena_bytes(c.vocab_size, c.dim);

        // When elastic KV is enabled, startup static KV is 0 MiB (pages demand-carved from cache_ tail).
        // Bounded 32K FP8 MTP KV ring (<= 20.6 MiB) or small contiguous MTP KV stays inside arena_.
        if (elastic_kv_) {
            p.kv_vram_bytes = 0ull;
            if (p.mtp_enabled && mtp_hot_quant_active_) {
                p.mtp_dense_vram_bytes += align_up(mtp_hot_plan_.kv_ring.kv_bytes, 256ull) +
                                          align_up(mtp_hot_plan_.kv_ring.indexer_bytes, 256ull);
            } else if (p.mtp_enabled && !mtp_kv_uses_pager) {
                p.mtp_dense_vram_bytes += align_up(sizeof(DsaBf16KvRow) * max_ctx(), 256ull) +
                                          align_up(sizeof(DsaIdxKRow) * max_ctx(), 256ull);
            }
        } else if (p.mtp_enabled && mtp_hot_quant_active_) {
            p.mtp_dense_vram_bytes += align_up(mtp_hot_plan_.kv_ring.kv_bytes, 256ull) +
                                      align_up(mtp_hot_plan_.kv_ring.indexer_bytes, 256ull);
        }
        mtp_hot_extra_vram = 0ull;
        if (mtp_hot_quant_active_) {
            mtp_hot_extra_vram = align_up(mtp_hot_plan_.experts_vram_bytes, 256ull) +
                                 align_up(uint64_t(m.num_experts) * sizeof(uint8_t*), 256ull) +
                                 align_up(uint64_t(m.top_k) * sizeof(uint8_t*), 256ull);
        }
        p.total_expert_slots = c.total_routed_slots(p.mtp_enabled && c.mtp.is_moe && !mtp_hot_quant_active_);
        p.workspace_vram_bytes =
            workspace(nullptr) + (elastic_kv_ ? 0ull : 2ull * p.kv_pages * sizeof(uint8_t*)) + 4096 +
            512ull * c.num_blocks();
        if (p.fixed_vram_bytes() + mtp_hot_extra_vram <= dev.vram_free_bytes)
            break;
        if (automatic_ && o.enable_mtp) {
            o.enable_mtp = false;
            continue;
        }
        if (!(suffix_env && *suffix_env) && suffix_wanted) {
            suffix_wanted = false;
            continue;
        }
        err = "insufficient VRAM for dense weights, context and workspace";
        return false;
    }
    auto& p = plan_;
    draft_vocab_rows_ =
        (c.vocab_size >= 65536u) ? MtpDraftVocabPolicy::draft_vocab_rows(c.vocab_size) : c.vocab_size;
    if (dflash2_active_ && dflash2_) {
        dflash2_->set_draft_vocab_limit(draft_vocab_rows_);
        seed_spec_cost_priors(spec_cost_greedy_, dev.vram_total_bytes);
        seed_spec_cost_priors(spec_cost_stoch_, dev.vram_total_bytes);
        seed_spec_cost_priors(dflash2_->cost_model(false), dev.vram_total_bytes);
        seed_spec_cost_priors(dflash2_->cost_model(true), dev.vram_total_bytes);
    } else if (dfly2_active_ && dfly2_) {
        dfly2_->set_draft_vocab_limit(draft_vocab_rows_);
        seed_spec_cost_priors(spec_cost_greedy_, dev.vram_total_bytes);
        seed_spec_cost_priors(spec_cost_stoch_, dev.vram_total_bytes);
        seed_spec_cost_priors(dfly2_->cost_model(false), dev.vram_total_bytes);
        seed_spec_cost_priors(dfly2_->cost_model(true), dev.vram_total_bytes);
    }
    if (verify_enabled())
        recent_.reserve(max_ctx() + 4);
    // Load Tekken tokenizer on a background thread overlapped with load_weights() + init_store()
    // so both LookupDrafter's vocab codec and ShadowViewSam share one parse with 0 ms startup stall.
    std::shared_ptr<extensa::tokenizer::TiktokenTokenizer> bg_tok;
    std::thread tekken_thread;
    struct TekkenJoinGuard {
        std::thread& thr;
        ~TekkenJoinGuard() {
            if (thr.joinable())
                thr.join();
        }
    } tekken_guard{tekken_thread};
    if (suffix_enabled_ && !dir.empty()) {
        tekken_thread = std::thread([&bg_tok, this, dir]() {
            auto tok = std::make_shared<extensa::tokenizer::TiktokenTokenizer>();
            std::string terr;
            if (tok->load(dir, terr)) {
                std::string cerr;
                (void)extensa::kit::attach_tekken_vocab_codec(lookup_drafter_, *tok, cerr);
                bg_tok = std::move(tok);
            }
        });
    }
    suffix_cache_.cache_env_setting();
    {
        const std::string env_path = extensa::kit::CrossRequestSuffixCache::env_cache_path();
        if (!env_path.empty() && suffix_cache_path_.empty()) {
            suffix_cache_path_ = env_path;
            suffix_cache_save_interval_ = extensa::kit::CrossRequestSuffixCache::env_save_interval();
        }
    }
    const uint64_t avail_for_experts =
        dev.vram_free_bytes > (p.fixed_vram_bytes() + mtp_hot_extra_vram)
            ? (dev.vram_free_bytes - p.fixed_vram_bytes() - mtp_hot_extra_vram)
            : 0ull;
    p.expert_cache_slots = static_cast<uint32_t>(
        std::min<uint64_t>({opts.cache_slots, p.total_expert_slots, avail_for_experts / p.expert_slot_bytes}));
    p.expert_cache_vram_bytes = p.expert_cache_slots * p.expert_slot_bytes;
    p.fits = true; // Top-k cold staging is already included in workspace.
    if (!arena_.init(p.fixed_vram_bytes() - p.headroom_vram_bytes, err))
        return false;
    auto ws = workspace(nullptr);
    ws_base_ = static_cast<uint8_t*>(arena_.alloc(ws));
    workspace(ws_base_);
    if (mtp_zero_f32_ && !cuda_memset_zero(mtp_zero_f32_, sizeof(float), err))
        return false;
    if (dev_dummy_ctrl_ && !cuda_memset_zero(dev_dummy_ctrl_, 2 * sizeof(uint32_t), err))
        return false;

    const uint32_t win_rows = window_rows();
    history_.reserve(max_ctx());
    input_.resize(size_t(chunk_) * c.dim);
    order_.resize(c.vocab_size);
    logits_.resize(c.vocab_size);
    ids_.resize(size_t(chunk_) * m.top_k);
    weights_.resize(size_t(chunk_) * m.top_k);
    host_x_.resize(size_t(win_rows) * m.expert_latent_dim);
    partial_.resize(host_x_.size());
    table_.resize(m.num_experts);
    misses_.resize(size_t(win_rows) * m.top_k);
    missing_.resize(ids_.size());
    miss_weights_.resize(size_t(win_rows) * m.top_k);
    cold_.resize(size_t(m.top_k) * win_rows);
    requests_.resize(std::max<size_t>(m.top_k, size_t(win_rows) * m.top_k));
    topk_ids_.resize(size_t(win_rows) * kSampleTopK);
    topk_vals_.resize(size_t(win_rows) * kSampleTopK);
    ram_resident_mask_.assign(m.num_experts, 0u);
    cpu_compact_ptrs_.assign(m.num_experts, nullptr);
    hybrid_route_plan_.reserve(win_rows, m.top_k, m.num_experts);
    // Pre-allocate small pinned staging arena (~270 KiB) for eager 3-tier decode D2H/H2D transfers.
    {
        auto align256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };
        const uint64_t pairs = uint64_t(win_rows) * m.top_k;
        const uint64_t lat_f = uint64_t(win_rows) * m.expert_latent_dim;
        const uint64_t off_ids = 0ull;
        const uint64_t off_w = align256(off_ids + pairs * sizeof(int32_t));
        const uint64_t off_x = align256(off_w + pairs * sizeof(float));
        const uint64_t off_part = align256(off_x + lat_f * sizeof(float));
        const uint64_t off_slots = align256(off_part + lat_f * sizeof(float));
        const uint64_t off_uoff = align256(off_slots + uint64_t(m.num_experts) * sizeof(const uint8_t*));
        const uint64_t off_ucnt = align256(off_uoff + uint64_t(m.num_experts) * sizeof(uint32_t));
        const uint64_t off_ptok = align256(off_ucnt + uint64_t(m.num_experts) * sizeof(uint32_t));
        const uint64_t off_ppos = align256(off_ptok + pairs * sizeof(uint32_t));
        const uint64_t off_pw = align256(off_ppos + pairs * sizeof(uint32_t));
        const uint64_t pin_total = align256(off_pw + pairs * sizeof(float));
        std::string pin_err;
        if (decode_pin_.init(pin_total, /*gpu_mapped=*/false, pin_err)) {
            uint8_t* base = decode_pin_.host_base();
            decode_pin_rows_ = win_rows;
            pin_ids_ = reinterpret_cast<int32_t*>(base + off_ids);
            pin_weights_ = reinterpret_cast<float*>(base + off_w);
            pin_host_x_ = reinterpret_cast<float*>(base + off_x);
            pin_partial_ = reinterpret_cast<float*>(base + off_part);
            pin_gpu_slots_ = reinterpret_cast<const uint8_t**>(base + off_slots);
            pin_gpu_off_ = reinterpret_cast<uint32_t*>(base + off_uoff);
            pin_gpu_cnt_ = reinterpret_cast<uint32_t*>(base + off_ucnt);
            pin_pair_tok_ = reinterpret_cast<uint32_t*>(base + off_ptok);
            pin_pair_pos_ = reinterpret_cast<uint32_t*>(base + off_ppos);
            pin_pair_w_ = reinterpret_cast<float*>(base + off_pw);
        }
    }
    if (gpu::q6_dp4a_enabled()) {
        const uint32_t q8_b = std::min<uint32_t>(win_rows, 8u);
        const uint32_t max_q6_cols = std::max(
            {c.dim, c.hidden_dim, m.expert_hidden_dim, c.dsa.n_heads * c.dsa.head_dim, g_.z_dim(), 2u * c.dim});
        if (!gpu::ensure_q6_dp4a_scratch(stream_, q8_b, max_q6_cols, err) ||
            !gpu::ensure_q6_dp4a_scratch(moe_aux_stream_, q8_b, c.dim, err))
            return false;
    }

    const auto t_weights0 = InitClock::now();
    const double drafter_ms = ms_since(t_drafter0, t_weights0);
    if (!load_weights(ar, refs, adapter, err) || !adapter.verify_all_applied(err) || !cuda_sync(err))
        return false;
    const auto t_weights1 = InitClock::now();
    if ((dflash2_active_ || dfly2_active_) && !head_.q6.blocks) {
        std::fprintf(stderr,
                     "[m5] warning: --dflash disabled because loaded lm_head is not Q6Block1024\n");
        if (dflash2_) {
            dflash2_->release();
            dflash2_.reset();
        }
        dflash2_active_ = false;
        dflash2_block_tap_slot_.fill(-1);
        dflash2_final_tap_slot_ = -1;
        if (dfly2_) {
            dfly2_->release();
            dfly2_.reset();
        }
        dfly2_active_ = false;
        dfly2_block_sel_slot_.fill(-1);
        dfly2_num_sel_slots_ = 0u;
        dfly2_state_pos_ = -1;
        // Re-bind workspace pointers for the reduced non-drafter window (always <= original ws).
        ws = workspace(ws_base_);
    }
    const auto t_store0 = InitClock::now();
#if defined(__GLIBC__)
    // Return freed temporary load_weights() heap buffers back to Linux before tier_mgr_.init()
    // queries MemAvailable so CompactRamArena captures full available host RAM.
    (void)::malloc_trim(0);
#endif
    if (!kernels::dsa_gvr_init_scratch(err) || !init_mtp_hot_experts(ar, err) || !init_store(ar, dir, opts, err))
        return false;
    const auto t_store1 = InitClock::now();
    if (tekken_thread.joinable())
        tekken_thread.join();
    if (bg_tok) {
        shadow_tok_ = std::move(bg_tok);
        shadow_tok_attempted_ = true;
    }

    // Wire elastic Mistral5KvPager (0 MiB static KV at startup) + Mistral5CacheAdapter.
    if (elastic_kv_) {
        Mistral5KvPagerConfig kcfg{};
        kcfg.max_ctx_tokens = plan_.ctx_tokens;
        kcfg.num_dsa_layers = cfg_.num_dsa_layers;
        kcfg.mtp_enabled = mtp_kv_uses_pager;
        kcfg.mtp_fp8_kv = cfg_.mtp.fp8_kv_cache;
        kcfg.main_layout = cfg_.dsa.fp8_kv_cache ? KvPageLayout::Fp8Split512_16 : KvPageLayout::Bf16Interleaved1024;
        kcfg.expert_slot_bytes = layout_.slot_bytes;
        kcfg.hot_vram_window_pages = plan_.hot_kv_pages;
        kcfg.allow_host_mapped_kv = true;
        kcfg.allow_host_mapped_mtp_kv = true;
        kcfg.allow_nvme_spill = true;

        auto carve_cb = [](void* raw, uint32_t num_slots) -> uint8_t* {
            return static_cast<Mistral5Engine*>(raw)->carve_kv_tail_slots(num_slots);
        };
        auto reclaim_cb = [](void* raw) {
            static_cast<Mistral5Engine*>(raw)->reclaim_kv_tail_slots();
        };
        if (!kv_pager_.init(kcfg, make_cuda_kv_pager_ops(this, carve_cb, reclaim_cb), err))
            return false;
        kv_pager_active_ = true;
        for (size_t j = 0; j < blocks_.size(); ++j) {
            if (cfg_.blocks[j].mixer == SublayerKind::Dsa) {
                const uint32_t di = cfg_.blocks[j].dsa_index;
                blocks_[j].kv = kv_pager_.main_kv_view(di);
                blocks_[j].index = kv_pager_.main_idx_view(di);
            }
        }
        if (kv_pager_.mtp_enabled()) {
            mtp_.kv = kv_pager_.mtp_kv_view();
            mtp_.index = kv_pager_.mtp_idx_view();
        }
        if (model_fingerprint_ == 0ull)
            model_fingerprint_ = default_model_fingerprint(cfg_, plan_.dense_mode, ar.total_tensor_bytes());
        if (!configure_prefix_cache(prefix_cache_opts_, model_fingerprint_, err))
            return false;
    }

    if (adapter.is_loaded()) {
        std::fprintf(stderr, "[m5] lora=%s r=%u alpha=%g scale=%g merged=%zu/%zu skipped_experts=%zu merge=%.3fs\n",
                     adapter.dir().c_str(), adapter.config().r, double(adapter.config().lora_alpha),
                     double(opts.lora_scale), adapter.applied_count(), adapter.pair_count(),
                     adapter.skipped_tensor_count(), adapter.merge_sec());
    }
    if (workspace(ws_base_) != ws) {
        err = "workspace size drifted after initialization";
        return false;
    }
    const auto t_init1 = InitClock::now();
    std::fprintf(stderr,
                 "[m5] init_ms: open=%.0f drafter=%.0f weights=%.0f store=%.0f total=%.0f\n",
                 ms_since(t_init0, t_open1), drafter_ms, ms_since(t_weights0, t_weights1),
                 ms_since(t_store0, t_store1), ms_since(t_init0, t_init1));
    initialized_ = true;
    if (!reset(err)) {
        initialized_ = false;
        engine_state_ = EngineState::Uninitialized;
        return false;
    }
    return true;
}

bool Mistral5Engine::load_weights(const SafeTensorsArchive& ar, const WeightMap& r, Mistral5LoraAdapter& adapter,
                                  std::string& err) {
    const PreloadedTensorMap* active_preloaded = nullptr;
    // Temporary pinned host staging for fast GPU-quantization H2D tiles (capped to 2 x 64 MiB = 128 MiB
    // so cudaHostAlloc stays fast; freed before init_store!).
    PinnedArena h2d_pin;
    uint16_t* h2d_pin_buf[2] = {nullptr, nullptr};
    const uint64_t pin_elems = std::min<uint64_t>(ws_elements_, 32ull << 20);
    {
        const uint64_t tile_bytes = pin_elems * sizeof(uint16_t);
        std::string pin_err;
        if (tile_bytes > 0ull && h2d_pin.init(2ull * tile_bytes, /*gpu_mapped=*/false, pin_err)) {
            h2d_pin_buf[0] = reinterpret_cast<uint16_t*>(h2d_pin.host_base());
            h2d_pin_buf[1] = reinterpret_cast<uint16_t*>(h2d_pin.host_base() + tile_bytes);
        } else if (tile_bytes > 0ull && h2d_pin.init(tile_bytes, /*gpu_mapped=*/false, pin_err)) {
            h2d_pin_buf[0] = reinterpret_cast<uint16_t*>(h2d_pin.host_base());
        }
    }

    auto upload = [&]<class T>(const std::vector<T>& src, T*& dst) {
        dst = static_cast<T*>(arena_.alloc(src.size() * sizeof(T)));
        return cuda_copy_h2d(dst, src.data(), src.size() * sizeof(T), err);
    };
    auto round_bf16 = [](float x) {
        auto u = std::bit_cast<uint32_t>(x);
        return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
    };
    auto targeted = [&](const TensorInfo* t) { return adapter.is_loaded() && adapter.find(t->name); };
    auto load_exact = [&](const TensorInfo* t, std::vector<uint16_t>& v) {
        if (!load_bf16_tensor(ar, *t, v, err, active_preloaded))
            return false;
        if (!targeted(t))
            return true;
        std::vector<float> fp;
        if (t->shape.size() != 2 || !adapter.merge_to_fp32(t->name, v, static_cast<uint32_t>(t->shape[0]),
                                                           static_cast<uint32_t>(t->shape[1]), fp, err))
            return false;
        std::transform(fp.begin(), fp.end(), v.begin(), round_bf16);
        return true;
    };
    auto exact = [&](const TensorInfo* t, uint16_t*& p) {
        std::vector<uint16_t> v;
        return load_exact(t, v) && upload(v, p);
    };
    auto floats = [&](const TensorInfo* t, float*& p) {
        std::vector<float> v;
        return load_f32_tensor(ar, *t, v, err, active_preloaded) && upload(v, p);
    };
    auto expand = [&](const std::vector<uint16_t>& src, float*& p) {
        std::vector<float> v(src.size());
        bf16_to_f32(src, v);
        return upload(v, p);
    };
    const bool q2_lmhead = gpu::m5_q2_lmhead_enabled() && cfg_.dim % 32 == 0;
    auto alloc_q2 = [&](gpu::Q2LmheadMatrix& q2, uint32_t rows, uint32_t cols) {
        auto align256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };
        auto* base = static_cast<uint8_t*>(arena_.alloc(q2_lmhead_arena_bytes(rows, cols)));
        uint64_t off = 0;
        q2.codes = base + off;
        off += align256(uint64_t(rows) * (cols >> 2));
        q2.group_scales = base + off;
        off += align256(uint64_t(rows) * (cols >> 5));
        q2.group_mins = base + off;
        off += align256(uint64_t(rows) * (cols >> 5));
        q2.row_scales = reinterpret_cast<float*>(base + off);
        q2.rows = rows;
        q2.cols = cols;
    };
    auto quantize_tile = [&](Matrix& w, bool pack_q2, uint64_t row, uint32_t n, uint32_t cols,
                             const uint16_t* tile_src, bool allow_pin_bounce = true) -> bool {
        const uint16_t* h2d_src = tile_src;
        if (allow_pin_bounce && h2d_pin_buf[0] != nullptr && uint64_t(n) * cols <= pin_elems &&
            tile_src != h2d_pin_buf[0] && tile_src != h2d_pin_buf[1]) {
            std::memcpy(h2d_pin_buf[0], tile_src, 2ull * n * cols);
            h2d_src = h2d_pin_buf[0];
        }
        if (!n || !cuda_copy_h2d(ws_w_, h2d_src, 2ull * n * cols, err))
            return false;
        if (w.mx.data) {
            if (!gpu::quantize_bf16_to_mxfp8_block32(ws_w_, w.mx.data + row * cols,
                                                     w.mx.scales + row * (cols >> 5), n, cols, err))
                return false;
        } else if (w.q6.blocks) {
            if (!gpu::quantize_bf16_to_q6_32(ws_w_, w.q6.blocks + row * w.q6.row_bytes(), w.q6.row_scales + row, n,
                                             cols, err))
                return false;
        } else if (w.q6_256.blocks) {
            if (!gpu::quantize_bf16_to_q6_256(ws_w_, w.q6_256.blocks + row * w.q6_256.row_bytes(),
                                              w.q6_256.row_scales + row, n, cols, err))
                return false;
        } else if (w.nvfp4.data) {
            const bool ok_fp4 =
                w.rht128 ? gpu::quantize_bf16_to_nvfp4_46_rht128(ws_w_, w.nvfp4.data + row * (cols >> 1),
                                                                 w.nvfp4.group_scales + row * (cols >> 4),
                                                                 w.nvfp4.row_scales + row, n, cols, err)
                         : gpu::quantize_bf16_to_nvfp4_mse(ws_w_, w.nvfp4.data + row * (cols >> 1),
                                                           w.nvfp4.group_scales + row * (cols >> 4),
                                                           w.nvfp4.row_scales + row, n, cols, err);
            if (!ok_fp4)
                return false;
        }
        if (pack_q2) {
            gpu::Q2LmheadMatrix slice{w.q2.codes + row * (cols >> 2), w.q2.group_scales + row * (cols >> 5),
                                      w.q2.group_mins + row * (cols >> 5), w.q2.row_scales + row, n, cols};
            if (!gpu::pack_bf16_to_q2_32(ws_w_, slice, gpu::Q2PackMode::AsymZeroPoint, nullptr, err))
                return false;
        }
        return true;
    };
    auto pack = [&](HostDenseMatrix& src, Matrix& w, std::span<const float> merged = {}) {
        w = Matrix{};
        const uint32_t rows = w.rows = src.rows;
        const uint32_t cols = w.cols = src.cols;
        w.rht128 = (src.format == DenseFormat::Rht128Nvfp4);
        const bool pack_q2 = q2_lmhead && &w == &head_;
        if (src.format == DenseFormat::Bf16) {
            if (!merged.empty())
                std::transform(merged.begin(), merged.end(), src.bf16.begin(), round_bf16);
            if (!upload(src.bf16, w.bf))
                return false;
            if (pack_q2) {
                alloc_q2(w.q2, rows, cols);
                if (!gpu::pack_bf16_to_q2_32(w.bf, w.q2, gpu::Q2PackMode::AsymZeroPoint, nullptr, err))
                    return false;
            }
            return true;
        }
        auto* data = static_cast<uint8_t*>(arena_.alloc(packed_matrix_bytes(src.format, rows, cols)));
        if (src.format == DenseFormat::MxFp8) {
            const uint64_t data_b = align_up(uint64_t(rows) * cols, 16ull);
            w.mx = {data, data + data_b, rows, cols};
            if (!merged.empty()) {
                Mistral5MxFp8Matrix mx;
                if (!pack_merged_mxfp8(merged, rows, cols, mx, err) ||
                    !cuda_copy_h2d(w.mx.data, mx.e4m3.data(), mx.e4m3.size(), err) ||
                    !cuda_copy_h2d(w.mx.scales, mx.ue8m0.data(), mx.ue8m0.size(), err))
                    return false;
                if (pack_q2) {
                    alloc_q2(w.q2, rows, cols);
                    std::vector<uint16_t> tile_bf16;
                    for (uint64_t row = 0; row < rows;) {
                        uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(rows - row, ws_elements_ / cols));
                        tile_bf16.resize(size_t(n) * cols);
                        std::transform(merged.begin() + row * cols, merged.begin() + (row + n) * cols,
                                       tile_bf16.begin(), round_bf16);
                        if (!n || !cuda_copy_h2d(ws_w_, tile_bf16.data(), 2ull * n * cols, err))
                            return false;
                        gpu::Q2LmheadMatrix slice{w.q2.codes + row * (cols >> 2),
                                                  w.q2.group_scales + row * (cols >> 5),
                                                  w.q2.group_mins + row * (cols >> 5), w.q2.row_scales + row, n, cols};
                        if (!gpu::pack_bf16_to_q2_32(ws_w_, slice, gpu::Q2PackMode::AsymZeroPoint, nullptr, err))
                            return false;
                        row += n;
                    }
                }
                return true;
            }
            if (!src.needs_gpu_quant) {
                return cuda_copy_h2d(w.mx.data, src.e4m3.data(), src.e4m3.size(), err) &&
                       cuda_copy_h2d(w.mx.scales, src.ue8m0.data(), src.ue8m0.size(), err);
            }
        } else if (src.format == DenseFormat::Q6Block1024) {
            const uint64_t blk_b = align_up(uint64_t(rows) * (cols >> 10) * 800ull, 16ull);
            w.q6 = {data, reinterpret_cast<float*>(data + blk_b), rows, cols};
            if (!merged.empty()) {
                std::vector<uint8_t> blocks;
                std::vector<float> scales;
                if (!pack_merged_q6(merged, rows, cols, blocks, scales, err) ||
                    !cuda_copy_h2d(w.q6.blocks, blocks.data(), blocks.size(), err) ||
                    !cuda_copy_h2d(w.q6.row_scales, scales.data(), rows * sizeof(float), err))
                    return false;
                if (pack_q2) {
                    alloc_q2(w.q2, rows, cols);
                    std::vector<uint16_t> tile_bf16;
                    for (uint64_t row = 0; row < rows;) {
                        uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(rows - row, ws_elements_ / cols));
                        tile_bf16.resize(size_t(n) * cols);
                        std::transform(merged.begin() + row * cols, merged.begin() + (row + n) * cols,
                                       tile_bf16.begin(), round_bf16);
                        if (!n || !cuda_copy_h2d(ws_w_, tile_bf16.data(), 2ull * n * cols, err))
                            return false;
                        gpu::Q2LmheadMatrix slice{w.q2.codes + row * (cols >> 2),
                                                  w.q2.group_scales + row * (cols >> 5),
                                                  w.q2.group_mins + row * (cols >> 5), w.q2.row_scales + row, n, cols};
                        if (!gpu::pack_bf16_to_q2_32(ws_w_, slice, gpu::Q2PackMode::AsymZeroPoint, nullptr, err))
                            return false;
                        row += n;
                    }
                }
                return true;
            }
        } else if (src.format == DenseFormat::Q6Block256) {
            const uint64_t blk_b = align_up(uint64_t(rows) * (cols >> 8) * 200ull, 16ull);
            w.q6_256 = {data, reinterpret_cast<float*>(data + blk_b), rows, cols};
        } else if (src.format == DenseFormat::Nvfp4 || src.format == DenseFormat::Rht128Nvfp4) {
            const uint64_t d_b = align_up(uint64_t(rows) * (cols >> 1), 16ull);
            const uint64_t g_b = align_up(uint64_t(rows) * (cols >> 4), 16ull);
            w.nvfp4 = {data, data + d_b, reinterpret_cast<float*>(data + d_b + g_b), rows, cols};
        } else {
            err = "unsupported dense packing format";
            return false;
        }

        if (pack_q2)
            alloc_q2(w.q2, rows, cols);
        // Tile BF16 rows through ws_w_ to avoid a second full matrix copy in VRAM.
        std::vector<uint16_t> merged_tile_bf16;
        for (uint64_t row = 0; row < rows;) {
            const uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(rows - row, ws_elements_ / cols));
            const uint16_t* tile_src = nullptr;
            if (!merged.empty()) {
                merged_tile_bf16.resize(size_t(n) * cols);
                std::transform(merged.begin() + row * cols, merged.begin() + (row + n) * cols, merged_tile_bf16.begin(),
                               round_bf16);
                tile_src = merged_tile_bf16.data();
            } else {
                tile_src = src.bf16.data() + row * cols;
            }
            if (!quantize_tile(w, pack_q2, row, n, cols, tile_src))
                return false;
            row += n;
        }
        return true;
    };
    const bool keep_bf16 = hybrid_keep_bf16_enabled(plan_.dense_mode);
    auto matrix = [&](const DenseRef& src, Matrix& w) {
        const DenseQuantMode eff_mode = (keep_bf16 && is_hybrid_keep_native_tensor(src.weight->name))
                                            ? DenseQuantMode::CheckpointNative
                                            : plan_.dense_mode;
        HostDenseMatrix h;
        if (targeted(src.weight)) {
            h.rows = static_cast<uint32_t>(src.weight->shape[0]);
            h.cols = static_cast<uint32_t>(src.weight->shape[1]);
            h.format =
                select_dense_format(eff_mode, src.weight->name, DenseRole::Projection, h.cols, src.qscale != nullptr);
            std::vector<float> fp;
            return load_bf16_tensor(ar, *src.weight, h.bf16, err, active_preloaded) &&
                   adapter.merge_to_fp32(src.weight->name, h.bf16, h.rows, h.cols, fp, err) &&
                   adapter.was_merged(src.weight->name) && pack(h, w, fp);
        }
        return load_dense_matrix(ar, src, DenseRole::Projection, eff_mode, DynamicQuantSite::Gpu, h, err,
                                 active_preloaded) &&
               pack(h, w);
    };
    auto connection = [&](const ConnectionRefs& src, const TensorInfo* norm, Connection& dst) {
        return floats(src.read_logit, dst.read) && floats(src.write_logit, dst.write) &&
               floats(src.retention_logit, dst.retention) && floats(norm, dst.norm);
    };

    // Hot-32K tok_embeddings cache on <= 32 GB RAM hosts (192 MiB vs 1.50 GiB -> saves +1.31 GiB RAM!).
    const HostMemInfo hmem = query_host_mem_info();
    const uint64_t embed_bytes = uint64_t(cfg_.vocab_size) * cfg_.dim * sizeof(uint16_t);
    const bool want_hot_embed = !targeted(r.tok_embeddings) && cfg_.vocab_size > 32768u &&
                                (hmem.total_bytes <= (40ull << 30) || hmem.available_bytes < embed_bytes + (4ull << 30));
    if (want_hot_embed) {
        const auto& sh = ar.shards()[r.tok_embeddings->shard_index];
        if (!hot_embed_.init(sh.path, r.tok_embeddings->file_offset, cfg_.vocab_size, cfg_.dim, 32768u, err))
            return false;
        hot_embed_active_ = true;
        embedding_.clear();
        plan_.host_embed_bytes = hot_embed_.cache_bytes();
        const uint32_t seed_rows = std::min<uint32_t>(1256u, cfg_.vocab_size);
        std::vector<uint32_t> seed_ids(seed_rows);
        for (uint32_t k = 0u; k < seed_rows; ++k)
            seed_ids[k] = k;
        (void)hot_embed_.prefetch_rows(seed_ids.data(), seed_rows, err);
        err.clear();
    } else {
        hot_embed_active_ = false;
        if (!load_exact(r.tok_embeddings, embedding_))
            return false;
    }

    // Stream lm_head (1.50 GiB) directly in double-buffered O_DIRECT pinned tiles (~0.3 s, 0 page cache!)
    // when not LoRA-targeted and GPU-quantized (Q6Block1024 / MxFp8 without qscale / Nvfp4 / Rht128Nvfp4).
    const auto lm_eff_mode = (keep_bf16 && is_hybrid_keep_native_tensor(r.lm_head.weight->name))
                                 ? DenseQuantMode::CheckpointNative
                                 : plan_.dense_mode;
    const uint32_t lm_rows = static_cast<uint32_t>(r.lm_head.weight->shape[0]);
    const uint32_t lm_cols = static_cast<uint32_t>(r.lm_head.weight->shape[1]);
    const DenseFormat lm_fmt = select_dense_format(lm_eff_mode, r.lm_head.weight->name, DenseRole::Projection,
                                                   lm_cols, r.lm_head.qscale != nullptr);
    const bool stream_lm_head =
        !targeted(r.lm_head.weight) && r.lm_head.weight->dtype == DType::BF16 &&
        lm_fmt != DenseFormat::Bf16 && !(lm_fmt == DenseFormat::MxFp8 && r.lm_head.qscale != nullptr) &&
        (ws_elements_ / lm_cols) > 0u;
    if (stream_lm_head) {
        head_ = Matrix{};
        head_.rows = lm_rows;
        head_.cols = lm_cols;
        head_.rht128 = (lm_fmt == DenseFormat::Rht128Nvfp4);
        auto* data = static_cast<uint8_t*>(arena_.alloc(packed_matrix_bytes(lm_fmt, lm_rows, lm_cols)));
        if (lm_fmt == DenseFormat::MxFp8) {
            const uint64_t data_b = align_up(uint64_t(lm_rows) * lm_cols, 16ull);
            head_.mx = {data, data + data_b, lm_rows, lm_cols};
        } else if (lm_fmt == DenseFormat::Q6Block1024) {
            const uint64_t blk_b = align_up(uint64_t(lm_rows) * (lm_cols >> 10) * 800ull, 16ull);
            head_.q6 = {data, reinterpret_cast<float*>(data + blk_b), lm_rows, lm_cols};
        } else if (lm_fmt == DenseFormat::Q6Block256) {
            const uint64_t blk_b = align_up(uint64_t(lm_rows) * (lm_cols >> 8) * 200ull, 16ull);
            head_.q6_256 = {data, reinterpret_cast<float*>(data + blk_b), lm_rows, lm_cols};
        } else if (lm_fmt == DenseFormat::Nvfp4 || lm_fmt == DenseFormat::Rht128Nvfp4) {
            const uint64_t d_b = align_up(uint64_t(lm_rows) * (lm_cols >> 1), 16ull);
            const uint64_t g_b = align_up(uint64_t(lm_rows) * (lm_cols >> 4), 16ull);
            head_.nvfp4 = {data, data + d_b, reinterpret_cast<float*>(data + d_b + g_b), lm_rows, lm_cols};
        } else {
            err = "unsupported streaming lm_head format";
            return false;
        }
        if (q2_lmhead)
            alloc_q2(head_.q2, lm_rows, lm_cols);

        const uint64_t lm_tile_elems =
            (h2d_pin_buf[0] && h2d_pin_buf[1] && pin_elems >= lm_cols) ? pin_elems : ws_elements_;
        const uint32_t tile_rows = static_cast<uint32_t>(lm_tile_elems / lm_cols);
        std::vector<uint16_t> fb_buf[2];
        uint16_t* lm_buf[2] = {h2d_pin_buf[0], h2d_pin_buf[1]};
        for (int b = 0; b < 2; ++b) {
            if (!lm_buf[b]) {
                fb_buf[b].resize(size_t(tile_rows) * lm_cols);
                lm_buf[b] = fb_buf[b].data();
            }
        }
        auto read_lm_tile = [&](uint64_t r0, uint32_t rn, uint16_t* dst, std::string& lerr) -> bool {
            std::vector<SafeTensorsCopySpan> sp = {{
                r.lm_head.weight->file_offset + r0 * lm_cols * sizeof(uint16_t),
                uint64_t(rn) * lm_cols * sizeof(uint16_t),
                reinterpret_cast<uint8_t*>(dst),
            }};
            return ar.read_spans_parallel(r.lm_head.weight->shard_index, /*allow_direct=*/true, sp, 6u, lerr);
        };
        uint64_t cur_row = 0;
        uint32_t cur_n = static_cast<uint32_t>(std::min<uint64_t>(lm_rows, tile_rows));
        int cur_b = 0;
        if (!read_lm_tile(cur_row, cur_n, lm_buf[cur_b], err))
            return false;
        while (cur_row < lm_rows) {
            const uint64_t next_row = cur_row + cur_n;
            const uint32_t next_n =
                (next_row < lm_rows) ? static_cast<uint32_t>(std::min<uint64_t>(lm_rows - next_row, tile_rows)) : 0u;
            const int next_b = cur_b ^ 1;
            bool next_ok = true;
            std::string next_err;
            std::thread reader;
            struct JoinGuard {
                std::thread& t;
                ~JoinGuard() {
                    if (t.joinable())
                        t.join();
                }
            } jg{reader};
            if (next_n > 0u) {
                reader = std::thread([&]() { next_ok = read_lm_tile(next_row, next_n, lm_buf[next_b], next_err); });
            }
            const bool q_ok =
                quantize_tile(head_, q2_lmhead, cur_row, cur_n, lm_cols, lm_buf[cur_b], /*allow_pin_bounce=*/false);
            if (reader.joinable())
                reader.join();
            if (!q_ok)
                return false;
            if (!next_ok) {
                err = next_err.empty() ? "failed reading lm_head tile" : next_err;
                return false;
            }
            cur_row = next_row;
            cur_n = next_n;
            cur_b = next_b;
        }
    } else if (!matrix(r.lm_head, head_)) {
        return false;
    }
    if (!floats(r.readout_logit, readout_) || !floats(r.final_norm, final_norm_))
        return false;
    // GPU quantization runs on the default stream, which does not order kernels on stream_.
    if (head_.q6.blocks && gpu::screened_lmhead_enabled() &&
        (!cuda_sync(err) || !gpu::q6_repack_bitplane_inplace(head_.q6, stream_, err)))
        return false;

    // Helper: collect all dense TensorInfo* referenced by a block or MTP layer and read them in one
    // 6-thread coalesced O_DIRECT pass (~5.3 GB/s, 0 page cache) overlapped with GPU quantization!
    auto collect_dense_ref = [](const DenseRef& dr, std::vector<const TensorInfo*>& out) {
        if (dr.weight) out.push_back(dr.weight);
        if (dr.qscale) out.push_back(dr.qscale);
    };
    auto collect_conn = [](const ConnectionRefs& c, const TensorInfo* norm, std::vector<const TensorInfo*>& out) {
        if (c.read_logit) out.push_back(c.read_logit);
        if (c.write_logit) out.push_back(c.write_logit);
        if (c.retention_logit) out.push_back(c.retention_logit);
        if (norm) out.push_back(norm);
    };
    auto collect_dsa = [&](const DsaRefs& d, std::vector<const TensorInfo*>& out) {
        collect_dense_ref(d.wq, out);
        collect_dense_ref(d.wk, out);
        collect_dense_ref(d.wv, out);
        collect_dense_ref(d.wo, out);
        collect_dense_ref(d.idx_wq_b, out);
        collect_dense_ref(d.idx_wk, out);
        if (d.idx_weights_proj) out.push_back(d.idx_weights_proj);
        if (d.idx_q_norm_weight) out.push_back(d.idx_q_norm_weight);
        if (d.idx_q_norm_bias) out.push_back(d.idx_q_norm_bias);
        if (d.idx_k_norm_weight) out.push_back(d.idx_k_norm_weight);
        if (d.idx_k_norm_bias) out.push_back(d.idx_k_norm_bias);
    };
    auto collect_moe = [&](const MoeRefs& m, std::vector<const TensorInfo*>& out) {
        collect_dense_ref(m.shared_w1, out);
        collect_dense_ref(m.shared_w2, out);
        collect_dense_ref(m.down_proj, out);
        collect_dense_ref(m.up_proj, out);
        collect_dense_ref(m.gate, out);
        if (m.routed_expert_norm) out.push_back(m.routed_expert_norm);
        if (m.router_biases) out.push_back(m.router_biases);
        if (m.shortcut_read_logit) out.push_back(m.shortcut_read_logit);
        if (m.shortcut_pre_norm) out.push_back(m.shortcut_pre_norm);
    };
    auto collect_block = [&](uint32_t j, std::vector<const TensorInfo*>& out) {
        const auto& ref = r.blocks[j];
        const auto& desc = cfg_.blocks[j];
        collect_conn(ref.mixer_connection, ref.mixer_norm, out);
        if (desc.mixer == SublayerKind::Gdp) {
            const auto& gd = ref.gdp;
            collect_dense_ref(gd.wq, out);
            collect_dense_ref(gd.wk, out);
            collect_dense_ref(gd.wv, out);
            collect_dense_ref(gd.wo_gate, out);
            collect_dense_ref(gd.wo, out);
            if (gd.w_decay) out.push_back(gd.w_decay);
            if (gd.w_beta) out.push_back(gd.w_beta);
            if (gd.q_conv1d) out.push_back(gd.q_conv1d);
            if (gd.k_conv1d) out.push_back(gd.k_conv1d);
            if (gd.v_conv1d) out.push_back(gd.v_conv1d);
            if (gd.o_norm) out.push_back(gd.o_norm);
            if (gd.a_log) out.push_back(gd.a_log);
            if (gd.dt_bias) out.push_back(gd.dt_bias);
        } else {
            collect_dsa(ref.dsa, out);
        }
        if (desc.ffn != FfnKind::None) {
            collect_conn(ref.ffn_connection, ref.ffn_norm, out);
            if (desc.ffn == FfnKind::Dense) {
                collect_dense_ref(ref.dense_w1, out);
                collect_dense_ref(ref.dense_w2, out);
            } else {
                collect_moe(ref.moe, out);
            }
        }
    };
    struct DenseBatch {
        std::vector<uint8_t> storage;
        PreloadedTensorMap map;
    };
    auto prefetch_tensor_list = [&](const std::vector<const TensorInfo*>& list, DenseBatch& out,
                                    std::string& lerr) -> bool {
        out.map.clear();
        if (list.empty())
            return true;
        uint64_t total_bytes = 0ull;
        std::vector<const TensorInfo*> uniq;
        uniq.reserve(list.size());
        out.map.reserve(list.size() * 2u);
        for (const TensorInfo* t : list) {
            if (!t) continue;
            if (out.map.emplace(t, nullptr).second) {
                uniq.push_back(t);
                total_bytes += align_up(t->nbytes, 16ull);
            }
        }
        out.storage.resize(static_cast<size_t>(total_bytes));
        std::vector<std::vector<SafeTensorsCopySpan>> by_shard(ar.shards().size());
        uint64_t cur = 0ull;
        for (const TensorInfo* t : uniq) {
            uint8_t* dst = out.storage.data() + cur;
            out.map[t] = dst;
            by_shard[t->shard_index].push_back(SafeTensorsCopySpan{t->file_offset, t->nbytes, dst});
            cur += align_up(t->nbytes, 16ull);
        }
        for (uint32_t si = 0u; si < static_cast<uint32_t>(by_shard.size()); ++si) {
            if (!by_shard[si].empty() &&
                !ar.read_spans_parallel(si, /*allow_direct=*/true, by_shard[si], 6u, lerr)) {
                return false;
            }
        }
        return true;
    };

    uint8_t **kv = nullptr, **idx = nullptr;
    const uint64_t ks =
        kKvPageTokens * (cfg_.dsa.fp8_kv_cache ? cfg_.dsa_fp8_kv_bytes_per_tok() : cfg_.dsa_bf16_kv_bytes_per_tok());
    const uint64_t is = kKvPageTokens * cfg_.dsa_idx_k_bytes_per_tok();
    if (!elastic_kv_ && cfg_.num_dsa_layers) {
        auto pages = [&](uint64_t stride, uint8_t**& dst) {
            std::vector<uint8_t*> ptrs(plan_.kv_pages);
            for (auto& ptr : ptrs)
                ptr = static_cast<uint8_t*>(arena_.alloc(stride * cfg_.num_dsa_layers));
            return upload(ptrs, dst);
        };
        if (!pages(ks, kv) || !pages(is, idx))
            return false;
    }
    auto load_dsa = [&](const DsaRefs& d, Block& b) {
        return matrix(d.wq, b.wq) && matrix(d.wk, b.wk) && matrix(d.wv, b.wv) && matrix(d.wo, b.wo) &&
               matrix(d.idx_wq_b, b.iq) && matrix(d.idx_wk, b.ik) && exact(d.idx_weights_proj, b.idx_weights) &&
               floats(d.idx_q_norm_weight, b.qgamma) && floats(d.idx_q_norm_bias, b.qbias) &&
               floats(d.idx_k_norm_weight, b.kgamma) && floats(d.idx_k_norm_bias, b.kbias);
    };
    auto load_moe = [&](const MoeRefs& m, Block& b) {
        return matrix(m.shared_w1, b.w1) && matrix(m.shared_w2, b.w2) && matrix(m.down_proj, b.down) &&
               matrix(m.up_proj, b.up) && exact(m.gate.weight, b.gate) &&
               exact(m.routed_expert_norm, b.latent_norm) && floats(m.router_biases, b.bias);
    };
    if (plan_.mtp_enabled) {
        const auto& layer = r.mtp_layers.front();
        DenseBatch mtp_batch;
        if (!adapter.is_loaded()) {
            std::vector<const TensorInfo*> mtp_list;
            collect_dense_ref(r.mtp_linear, mtp_list);
            if (r.mtp_norm_e) mtp_list.push_back(r.mtp_norm_e);
            if (r.mtp_norm_h) mtp_list.push_back(r.mtp_norm_h);
            if (r.mtp_norm) mtp_list.push_back(r.mtp_norm);
            if (layer.attention_norm) mtp_list.push_back(layer.attention_norm);
            if (layer.ffn_norm) mtp_list.push_back(layer.ffn_norm);
            collect_dsa(layer.dsa, mtp_list);
            collect_moe(layer.moe, mtp_list);
            if (!prefetch_tensor_list(mtp_list, mtp_batch, err))
                return false;
            active_preloaded = &mtp_batch.map;
        }
        mtp_.kv = {};
        mtp_.index = {};
        if (mtp_hot_quant_active_) {
            const auto& ring = mtp_hot_plan_.kv_ring;
            mtp_.kv.format = DsaKvFormat::Fp8_528;
            mtp_.kv.contiguous = static_cast<uint8_t*>(arena_.alloc(ring.kv_bytes));
            mtp_.index.contiguous = static_cast<uint8_t*>(arena_.alloc(ring.indexer_bytes));
            mtp_kv_ring_len_ = 0u;
            mtp_kv_ring_base_pos_ = 0u;
        } else if (!(elastic_kv_ && max_ctx() > MtpFp8KvRingPlan::kMaxRingTokens)) {
            mtp_.kv.format = DsaKvFormat::Bf16_1024;
            mtp_.kv.contiguous = static_cast<uint8_t*>(arena_.alloc(sizeof(DsaBf16KvRow) * max_ctx()));
            mtp_.index.contiguous = static_cast<uint8_t*>(arena_.alloc(sizeof(DsaIdxKRow) * max_ctx()));
        }
        const bool mtp_ok =
            matrix(r.mtp_linear, mtp_linear_) && floats(r.mtp_norm_e, norm_e_) && floats(r.mtp_norm_h, norm_h_) &&
            floats(r.mtp_norm, mtp_norm_) && floats(layer.attention_norm, mtp_.mix.norm) &&
            floats(layer.ffn_norm, mtp_.ffn.norm) && load_dsa(layer.dsa, mtp_) && load_moe(layer.moe, mtp_) &&
            (!cfg_.mtp.shortcut_moe || floats(layer.moe.shortcut_pre_norm, mtp_.pre_norm));
        active_preloaded = nullptr;
        if (!mtp_ok)
            return false;
    }
    blocks_.resize(cfg_.num_blocks());
    if (cfg_.num_gdp_layers) {
        gdp_state_stride_ = ((4ull * g_.state_floats() + 255ull) & ~255ull) / 4ull;
        gdp_ring_stride_ = ((4ull * g_.conv_state_floats() + 255ull) & ~255ull) / 4ull;
        gdp_states_base_ = static_cast<float*>(arena_.alloc(cfg_.num_gdp_layers * gdp_state_stride_ * 4ull));
        gdp_rings_base_ = static_cast<float*>(arena_.alloc(cfg_.num_gdp_layers * gdp_ring_stride_ * 4ull));
    }
    std::vector<const float*> gdp_conv_ptrs(cfg_.num_gdp_layers), gdp_alog_ptrs(cfg_.num_gdp_layers),
        gdp_dt_ptrs(cfg_.num_gdp_layers);

    // Partition blocks into ~320 MiB O_DIRECT batches and double-buffer disk reads with GPU quantize!
    struct BlockRange {
        uint32_t begin;
        uint32_t end;
        std::vector<const TensorInfo*> tensors;
    };
    std::vector<BlockRange> block_ranges;
    if (!adapter.is_loaded() && !blocks_.empty()) {
        constexpr uint64_t kDenseBatchBytes = 320ull << 20;
        uint32_t j = 0u;
        while (j < blocks_.size()) {
            BlockRange br{j, j, {}};
            uint64_t bytes = 0ull;
            while (br.end < blocks_.size()) {
                std::vector<const TensorInfo*> bt;
                collect_block(br.end, bt);
                uint64_t b_bytes = 0ull;
                for (const TensorInfo* t : bt) b_bytes += t->nbytes;
                if (br.end > br.begin && bytes + b_bytes > kDenseBatchBytes)
                    break;
                br.tensors.insert(br.tensors.end(), bt.begin(), bt.end());
                bytes += b_bytes;
                ++br.end;
            }
            block_ranges.push_back(std::move(br));
            j = block_ranges.back().end;
        }
    } else if (!blocks_.empty()) {
        block_ranges.push_back(BlockRange{0u, static_cast<uint32_t>(blocks_.size()), {}});
    }

    auto process_block = [&](uint32_t j) -> bool {
        auto& b = blocks_[j];
        auto& ref = r.blocks[j];
        auto& desc = cfg_.blocks[j];
        if (!connection(ref.mixer_connection, ref.mixer_norm, b.mix))
            return false;
        if (desc.mixer == SublayerKind::Gdp) {
            GdpHostWeights h;
            const auto& gd = ref.gdp;
            if (!load_gdp_host(ar, cfg_, gd, plan_.dense_mode, DynamicQuantSite::Gpu, h, err, active_preloaded))
                return false;
            std::vector<float> fused;
            auto patch = [&](const TensorInfo* t, uint32_t row, uint32_t heads, uint32_t updates,
                             bool exact_weight = false) {
                if (!targeted(t))
                    return true;
                std::vector<uint16_t> base;
                std::vector<float> merged;
                if (!load_bf16_tensor(ar, *t, base, err, active_preloaded) ||
                    !adapter.merge_to_fp32(t->name, base, static_cast<uint32_t>(t->shape[0]), cfg_.dim, merged, err))
                    return false;
                size_t offset = size_t(row) * cfg_.dim;
                size_t width = merged.size() / (heads * updates);
                if (exact_weight) {
                    std::transform(merged.begin(), merged.end(), base.begin(), round_bf16);
                    gdp_permute_head_to_update_major_host(base.data(), h.w_decay_beta.data() + offset, heads, updates,
                                                          width);
                } else {
                    if (fused.empty()) {
                        fused.resize(h.wqkv_gate.bf16.size());
                        bf16_to_f32(h.wqkv_gate.bf16, fused);
                    }
                    gdp_permute_head_to_update_major_host(merged.data(), fused.data() + offset, heads, updates, width);
                }
                return true;
            };
            auto& l = h.layout;
            if (!patch(gd.wq.weight, l.q_row, 1, 1) || !patch(gd.wk.weight, l.k_row, g_.h_qk, g_.n_h) ||
                !patch(gd.wv.weight, l.v_row, g_.h_v, g_.n_h) || !patch(gd.wo_gate.weight, l.gate_row, 1, 1) ||
                !patch(gd.w_decay, l.decay_row, 1, 1, true) || !patch(gd.w_beta, l.beta_row, g_.h_qk, g_.n_h, true) ||
                !pack(h.wqkv_gate, b.qkv_gate, fused) ||
                !(targeted(gd.wo.weight) ? matrix(gd.wo, b.wo) : pack(h.wo, b.wo)) ||
                !upload(h.w_decay_beta, b.decay_beta.bf) || !expand(h.conv1d, b.conv) || !expand(h.o_norm, b.onorm) ||
                !upload(h.a_log, b.alog) || !upload(h.dt_bias, b.dt))
                return false;
            b.decay_beta.rows = h.layout.decay_beta_rows;
            b.decay_beta.cols = cfg_.dim;
            b.state = gdp_states_base_ + desc.gdp_index * gdp_state_stride_;
            b.ring = gdp_rings_base_ + desc.gdp_index * gdp_ring_stride_;
            gdp_conv_ptrs[desc.gdp_index] = b.conv;
            gdp_alog_ptrs[desc.gdp_index] = b.alog;
            gdp_dt_ptrs[desc.gdp_index] = b.dt;
        } else {
            auto& d = ref.dsa;
            if (!elastic_kv_) {
                b.kv = {nullptr,
                        kv,
                        ks,
                        desc.dsa_index,
                        10,
                        kKvPageTokens - 1,
                        cfg_.dsa.fp8_kv_cache ? DsaKvFormat::Fp8_528 : DsaKvFormat::Bf16_1024};
                b.index = {nullptr, idx, is, desc.dsa_index, 10, kKvPageTokens - 1};
            }
            if (!load_dsa(d, b))
                return false;
        }
        if (desc.ffn == FfnKind::None)
            return true;
        if (!connection(ref.ffn_connection, ref.ffn_norm, b.ffn))
            return false;
        if (desc.ffn == FfnKind::Dense) {
            if (!matrix(ref.dense_w1, b.w1) || !matrix(ref.dense_w2, b.w2))
                return false;
        } else {
            auto& m = ref.moe;
            if (!load_moe(m, b) || !floats(m.shortcut_read_logit, b.shortcut) ||
                !floats(m.shortcut_pre_norm, b.pre_norm))
                return false;
        }
        return true;
    };

    if (!adapter.is_loaded() && !block_ranges.empty()) {
        DenseBatch batches[2];
        int cur = 0;
        if (!prefetch_tensor_list(block_ranges[0].tensors, batches[cur], err))
            return false;
        for (size_t bi = 0; bi < block_ranges.size(); ++bi) {
            const int next = cur ^ 1;
            bool next_ok = true;
            std::string next_err;
            std::thread reader;
            struct JoinGuard {
                std::thread& t;
                ~JoinGuard() {
                    if (t.joinable())
                        t.join();
                }
            } jg{reader};
            if (bi + 1u < block_ranges.size()) {
                reader = std::thread([&]() {
                    next_ok = prefetch_tensor_list(block_ranges[bi + 1u].tensors, batches[next], next_err);
                });
            }
            active_preloaded = &batches[cur].map;
            bool blk_ok = true;
            for (uint32_t j = block_ranges[bi].begin; j < block_ranges[bi].end; ++j) {
                if (!process_block(j)) {
                    blk_ok = false;
                    break;
                }
            }
            active_preloaded = nullptr;
            if (reader.joinable())
                reader.join();
            if (!blk_ok)
                return false;
            if (!next_ok) {
                err = next_err.empty() ? "failed reading dense weight batch" : next_err;
                return false;
            }
            cur = next;
        }
    } else {
        for (uint32_t j = 0; j < blocks_.size(); ++j) {
            if (!process_block(j))
                return false;
        }
    }
    if (cfg_.num_gdp_layers &&
        (!upload(gdp_conv_ptrs, gdp_conv_ptrs_) || !upload(gdp_alog_ptrs, gdp_alog_ptrs_) ||
         !upload(gdp_dt_ptrs, gdp_dt_ptrs_)))
        return false;
    // Opt-in coalesced col-major ReLU^2 sparse-W2 repack (EXTENSA_M5_SPARSE_W2=1; zero extra VRAM, 0.000 KLD).
    if (m5_sparse_down_enabled()) {
        // GPU quantization runs on the default stream, which does not order kernels on stream_.
        if (!cuda_sync(err))
            return false;
        auto repack_relu2_w2 = [&](const TensorInfo* info, Matrix& w) -> bool {
            if (!info || !is_relu2_down_proj_tensor(info->name) || w.rht128)
                return true;
            if (w.q6.blocks && (w.q6.rows & 3u) == 0u && (w.q6.cols & 1023u) == 0u)
                return gpu::q6_repack_colmajor_inplace(w.q6, stream_, err);
            if (w.nvfp4.data && (w.nvfp4.rows & 1u) == 0u && (w.nvfp4.cols & 15u) == 0u)
                return gpu::nvfp4_repack_colmajor_inplace(w.nvfp4, stream_, err);
            return true;
        };
        for (size_t j = 0; j < blocks_.size(); ++j) {
            const auto& desc = cfg_.blocks[j];
            const TensorInfo* w2_info = (desc.ffn == FfnKind::Dense) ? r.blocks[j].dense_w2.weight
                                      : (desc.ffn == FfnKind::Moe)   ? r.blocks[j].moe.shared_w2.weight
                                                                     : nullptr;
            if (!repack_relu2_w2(w2_info, blocks_[j].w2))
                return false;
        }
        if (plan_.mtp_enabled && !r.mtp_layers.empty()) {
            if (!repack_relu2_w2(r.mtp_layers.front().moe.shared_w2.weight, mtp_.w2))
                return false;
        }
    }
    return true;
}

bool Mistral5Engine::init_mtp_hot_experts(const SafeTensorsArchive& ar, std::string& err) {
    mtp_hot_slots_host_.clear();
    mtp_hot_slots_dev_ = nullptr;
    mtp_active_ptrs_dev_ = nullptr;
    mtp_hot_vram_.release();
    if (!mtp_hot_quant_active_ || !plan_.mtp_enabled || !cfg_.mtp.is_moe || cfg_.mtp.n_layers == 0u)
        return true;

    const uint32_t E = cfg_.moe.num_experts;
    const auto hot_ids = MtpHotExpertPolicy::select_hot_experts(mtp_hot_plan_.hot_k, E);
    const uint64_t rec_bytes = mtp_hot_plan_.expert_record_bytes;
    const uint64_t recs_total = align_up(uint64_t(hot_ids.size()) * rec_bytes, 256ull);
    const uint64_t slots_tbl_bytes = align_up(uint64_t(E) * sizeof(uint8_t*), 256ull);
    const uint64_t active_tbl_bytes = align_up(uint64_t(cfg_.moe.top_k) * sizeof(uint8_t*), 256ull);
    if (!mtp_hot_vram_.init(recs_total + slots_tbl_bytes + active_tbl_bytes, err))
        return false;

    auto* rec_base = static_cast<uint8_t*>(mtp_hot_vram_.alloc(recs_total));
    mtp_hot_slots_dev_ = static_cast<const uint8_t**>(mtp_hot_vram_.alloc(slots_tbl_bytes));
    mtp_active_ptrs_dev_ = static_cast<const uint8_t**>(mtp_hot_vram_.alloc(active_tbl_bytes));
    mtp_hot_slots_host_.assign(E, nullptr);

    struct LoadItem {
        uint16_t expert_id;
        uint32_t slot_idx;
        extensa::kit::ExpertShardLoc loc;
    };
    std::vector<LoadItem> items;
    items.reserve(hot_ids.size());
    for (uint32_t i = 0u; i < hot_ids.size(); ++i) {
        const uint16_t e = hot_ids[i];
        const std::string base = "mtp_layers.0.experts." + std::to_string(e);
        const TensorInfo* w1 = ar.find(base + ".w1.weight");
        const TensorInfo* w1s = ar.find(base + ".w1.weight_scale");
        const TensorInfo* w2 = ar.find(base + ".w2.weight");
        const TensorInfo* w2s = ar.find(base + ".w2.weight_scale");
        if (!w1 || !w1s || !w2 || !w2s) {
            err = "init_mtp_hot_experts: missing MTP expert tensor for " + base;
            return false;
        }
        extensa::kit::ExpertShardLoc loc{};
        loc.w1_nib = {w1->shard_index, w1->file_offset, static_cast<uint32_t>(w1->nbytes)};
        loc.w1_scale = {w1s->shard_index, w1s->file_offset, static_cast<uint32_t>(w1s->nbytes)};
        loc.w2_nib = {w2->shard_index, w2->file_offset, static_cast<uint32_t>(w2->nbytes)};
        loc.w2_scale = {w2s->shard_index, w2s->file_offset, static_cast<uint32_t>(w2s->nbytes)};
        items.push_back(LoadItem{e, i, loc});
    }
    // Sort in shard/offset order for sequential disk reads with 0 page-cache bloat.
    std::sort(items.begin(), items.end(), [](const LoadItem& a, const LoadItem& b) {
        if (a.loc.w1_nib.shard_index != b.loc.w1_nib.shard_index)
            return a.loc.w1_nib.shard_index < b.loc.w1_nib.shard_index;
        return a.loc.w1_nib.file_offset < b.loc.w1_nib.file_offset;
    });

    std::vector<uint8_t> raw_slot(layout_.slot_bytes);
    std::vector<uint8_t> packed_rec(rec_bytes, 0u);
    for (const auto& item : items) {
        if (!read_expert_raw_slot(ar, item.loc, layout_, raw_slot.data(), err))
            return false;
        if (!pack_mxfp4_expert_to_mtp_quant(raw_slot.data(), layout_, mtp_hot_plan_.format, packed_rec.data(), err))
            return false;
        uint8_t* dst = rec_base + static_cast<uint64_t>(item.slot_idx) * rec_bytes;
        if (!cuda_copy_h2d(dst, packed_rec.data(), rec_bytes, err))
            return false;
        mtp_hot_slots_host_[item.expert_id] = dst;
    }
    if (!cuda_copy_h2d(mtp_hot_slots_dev_, mtp_hot_slots_host_.data(), uint64_t(E) * sizeof(uint8_t*), err) ||
        !cuda_memset_zero(mtp_active_ptrs_dev_, uint64_t(cfg_.moe.top_k) * sizeof(uint8_t*), err))
        return false;
    return true;
}

// Small models can have sub-page payloads. Keep the kernel offsets intact
// and pad only the file stride so every direct read still covers whole pages.
static bool store_spec(const SafeTensorsArchive& ar, const Mistral5Config& c, bool mtp, ExpertStoreSpec& s,
                       std::string& err) {
    auto l = c.expert_slot_layout();
    if (l.slot_bytes % 4096 == 0)
        return build_expert_store_spec(ar, c, mtp, s, err);
    s.slot_bytes = (l.slot_bytes + 4095) & ~4095ull;
    s.num_slots = c.total_routed_slots(mtp);
    s.layout_version = 0x4d350002;
    for (auto& sh : ar.shards())
        s.shard_paths.push_back(sh.path);
    std::vector<std::string> prefixes;
    for (auto& b : c.blocks)
        if (b.ffn == FfnKind::Moe)
            prefixes.push_back("layers." + std::to_string(b.ffn_checkpoint_index));
    if (mtp)
        prefixes.push_back("mtp_layers.0");
    for (uint32_t layer = 0; layer < prefixes.size(); ++layer) {
        for (uint32_t e = 0; e < c.moe.num_experts; e++) {
            auto base = prefixes[layer] + ".experts." + std::to_string(e);
            auto dst = c.expert_slot_id(layer, e) * s.slot_bytes;
            for (auto suffix : {".w1.weight", ".w1.weight_scale", ".w2.weight", ".w2.weight_scale"}) {
                auto t = ar.find(base + suffix);
                if (!t || t->nbytes > UINT32_MAX) {
                    err = "invalid expert tensor " + base + suffix;
                    return false;
                }
                s.ops.push_back({t->shard_index, uint32_t(t->nbytes), t->file_offset, dst});
                dst += t->nbytes;
            }
        }
    }
    return true;
}

std::vector<uint32_t> Mistral5Engine::initial_hot_set(uint32_t num_slots, uint32_t layers,
                                                      const std::string& profile) const {
    uint32_t pinned = 0;
    std::vector<uint8_t> seen(num_slots);
    for (uint32_t id = 0; id < num_slots && id < pinned_slot_.size(); ++id) {
        if (pinned_slot_[id]) {
            seen[id] = 1;
            ++pinned;
        }
    }
    const uint32_t active = active_expert_slots();
    const uint32_t target = active > pinned ? active - pinned : 0u;
    std::vector<uint32_t> ranked_desc, hot;
    hot.reserve(target);
    extensa::kit::WarmProfileV2::Loaded loaded;
    if (!profile.empty() &&
        extensa::kit::WarmProfileV2::load(profile, cfg_.total_routed_slots(true), loaded)) {
        extensa::kit::ExpertTierManager::rank_warm_profile_experts(loaded, num_slots, ranked_desc);
    }
    // Keep the hottest valid unpinned IDs (from EXWP0002 decayed scores or legacy M5LW LRU).
    // A damaged profile can only cost speed.
    for (uint32_t id : ranked_desc) {
        if (hot.size() >= target)
            break;
        if (id < num_slots && !seen[id]) {
            seen[id] = 1;
            hot.push_back(id);
        }
    }
    // Fill the rest evenly across unpinned MoE layers, as the least recent entries.
    for (uint32_t n = 0; n < num_slots && hot.size() < target; ++n)
        if (auto id = cfg_.expert_slot_id(n % layers, n / layers); id < num_slots && !seen[id]) {
            seen[id] = 1;
            hot.push_back(id);
        }
    std::reverse(hot.begin(), hot.end());
    return hot;
}

void Mistral5Engine::save_warm_profile() const {
    if (warm_profile_out_.empty())
        return;
    std::vector<uint32_t> order;
    std::string werr;
    if (lru_) {
        lru_policy_.dump_lru_order(order);
        if (!extensa::kit::WarmProfileV2::save_atomic_m5lw(warm_profile_out_, order, werr)) {
            std::fprintf(stderr, "[m5] could not save warm expert profile: %s\n", warm_profile_out_.c_str());
        }
    } else if (three_tier_compact_) {
        // Never overwrite an existing domain warm profile on a 0-token load-test / inspect exit.
        if (tier_mgr_.session_hits_sum() < 1.0)
            return;
        tier_mgr_.export_warm_ranking(order, /*include_pinned=*/false);
        if (!extensa::kit::WarmProfileV2::save_atomic_v2(warm_profile_out_, cfg_.total_routed_slots(true),
                                                         tier_mgr_.session_hits(), order, 0.85f, werr)) {
            std::fprintf(stderr, "[m5] could not save WarmProfileV2: %s (%s)\n", warm_profile_out_.c_str(),
                         werr.c_str());
        }
    }
}

bool Mistral5Engine::init_store(const SafeTensorsArchive& ar, const std::string& /*dir*/, const EngineOptions& opts,
                                std::string& err) {
    const bool store_include_mtp = plan_.mtp_enabled && cfg_.mtp.is_moe && !mtp_hot_quant_active_;
    const uint32_t layers = cfg_.num_moe_layers + unsigned(store_include_mtp);
    if (!layers)
        return true;
    const char* bulk_env = std::getenv("EXTENSA_M5_BULK_PREFILL");
    const bool bulk_wanted = !bulk_env || !*bulk_env || std::atoi(bulk_env) != 0;

    ExpertStoreSpec s;
    if (!store_spec(ar, cfg_, store_include_mtp, s, err))
        return false;
    const uint32_t num_slots = static_cast<uint32_t>(s.num_slots);
    const uint32_t E = cfg_.moe.num_experts;
    const uint32_t k = cfg_.moe.top_k;
    const uint32_t route = k * window_rows();

    // Size the expert cache against live free VRAM (post CUDA/cuBLAS/DFlash2/Hot-K MTP allocations).
    // Reserve 32 MiB on < 23 GiB GPUs for lazy cuBLASLt (Pixtral vision) + promote_stream allocations
    // (48 MiB when EXTENSA_M5_DOORBELL_GRAPH=1 is explicitly opted-in on <= 12.5 GiB so bounded CUDA
    // graph capture clears min_free_floor even at default --vram-headroom).
    uint64_t vram_free = 0, vram_total = 0;
    if (!query_vram_usage(vram_free, vram_total, err))
        return false;
    const char* db_env = std::getenv("EXTENSA_M5_DOORBELL_GRAPH");
    const bool db_explicit_on = (db_env != nullptr && *db_env != '\0' && std::atoi(db_env) != 0);
    const uint64_t runtime =
        vram_total < (23ull << 30)
            ? ((db_explicit_on && vram_total <= (12ull << 30) + (512ull << 20)) ? (48ull << 20) : (32ull << 20))
            : (64ull << 20);
    const uint64_t usable = vram_free - std::min(vram_free, opts.headroom_bytes + runtime);
    if (plan_.expert_cache_vram_bytes > usable) {
        plan_.expert_cache_slots = static_cast<uint32_t>(usable / plan_.expert_slot_bytes);
        plan_.expert_cache_vram_bytes = plan_.expert_cache_slots * plan_.expert_slot_bytes;
    }
    uint32_t active = active_expert_slots();
    uint64_t cold_count = num_slots > active ? uint64_t(num_slots - active) : 0ull;
    const uint64_t cold_raw_bytes = cold_count * s.slot_bytes;
    const uint64_t full_raw_bytes = s.payload_bytes();
    const uint64_t avail_ram = query_host_mem_available();
    const bool can_compact =
        (cfg_.moe.expert_latent_dim % 32u == 0u) && (cfg_.moe.expert_hidden_dim % 64u == 0u) &&
        (gpu::compact_mxfp4_max_bytes(cfg_.moe.expert_latent_dim, cfg_.moe.expert_hidden_dim) > 0u);

    // Activate Exclusive 3-Tier Compact RAM + SafetensorsColdReader (0 B written to SSD!) whenever:
    //   - --expert-store mmap is requested, OR
    //   - Not all experts fit in VRAM AND either host RAM cannot hold the full raw cold set
    //     (eliminates the 62.22 GiB cliff!) or non-DMA CPU hybrid mode is active on a multi-GB model.
    const bool use_three_tier =
        can_compact && cold_count > 0ull &&
        (opts.expert_store.mode == ExpertStoreMode::Mmap ||
         (!dma_ && full_raw_bytes >= (4ull << 30)) ||
         (avail_ram < cold_raw_bytes + (12ull << 30) && full_raw_bytes >= (1ull << 30)));

    // In Path B (2-tier / all-VRAM), reserve a tail KV carve region outside active_expert_slots()
    // BEFORE building pinned_slot_ and hot-set masks so pinning/hot-set always match final active!
    // Uses exact per-pool Mistral5KvPager slab rounding (including 2-in-3 main KV & paged MTP KV/Idx).
    uint32_t kv_reserve_slots = 0u;
    if (!use_three_tier && elastic_kv_ && cfg_.num_dsa_layers > 0u) {
        auto pool_slots = [&](uint32_t pages, uint64_t pbytes, bool allow_pair_2in3) -> uint32_t {
            if (pages == 0u || pbytes == 0ull)
                return 0u;
            const uint32_t slots_per_carve =
                (layout_.slot_bytes >= pbytes)
                    ? 1u
                    : static_cast<uint32_t>((pbytes + layout_.slot_bytes - 1ull) / layout_.slot_bytes);
            if (allow_pair_2in3 && slots_per_carve == 2u && 2ull * pbytes <= 3ull * layout_.slot_bytes) {
                return (pages / 2u) * 3u + (pages % 2u) * 2u;
            }
            const uint32_t pages_per_slab =
                static_cast<uint32_t>((static_cast<uint64_t>(slots_per_carve) * layout_.slot_bytes) / pbytes);
            const uint32_t slabs = (pages + pages_per_slab - 1u) / pages_per_slab;
            return slabs * slots_per_carve;
        };
        const uint64_t main_kv_pb =
            kKvPageTokens * (cfg_.dsa.fp8_kv_cache ? Mistral5KvPager::kFp8RowBytes : Mistral5KvPager::kBf16RowBytes) *
            cfg_.num_dsa_layers;
        const uint64_t main_idx_pb = kKvPageTokens * Mistral5KvPager::kIdxRowBytes * cfg_.num_dsa_layers;
        const bool mtp_paged =
            plan_.mtp_enabled && !mtp_hot_quant_active_ && (plan_.ctx_tokens > MtpFp8KvRingPlan::kMaxRingTokens);
        const uint64_t mtp_kv_pb =
            kKvPageTokens * (cfg_.mtp.fp8_kv_cache ? Mistral5KvPager::kFp8RowBytes : Mistral5KvPager::kBf16RowBytes);
        const uint64_t mtp_idx_pb = kKvPageTokens * Mistral5KvPager::kIdxRowBytes;
        const uint32_t want_slots = pool_slots(plan_.hot_kv_pages, main_kv_pb, /*allow_pair_2in3=*/true) +
                                    pool_slots(plan_.kv_pages, main_idx_pb, false) +
                                    (mtp_paged ? (pool_slots(plan_.hot_kv_pages, mtp_kv_pb, false) +
                                                  pool_slots(plan_.kv_pages, mtp_idx_pb, false))
                                               : 0u);
        const uint64_t extra_vram =
            usable > plan_.expert_cache_vram_bytes ? (usable - plan_.expert_cache_vram_bytes) : 0ull;
        const uint32_t extra_slots = static_cast<uint32_t>(extra_vram / layout_.slot_bytes);
        if (extra_slots >= want_slots) {
            kv_reserve_slots = want_slots;
        } else {
            const uint32_t borrow = want_slots - extra_slots;
            if (active > borrow + std::max<uint32_t>(2u * k, 16u)) {
                plan_.expert_cache_slots = active - borrow;
                plan_.expert_cache_vram_bytes = plan_.expert_cache_slots * plan_.expert_slot_bytes;
                kv_reserve_slots = want_slots;
                active = active_expert_slots();
                cold_count = num_slots > active ? uint64_t(num_slots - active) : 0ull;
            } else {
                kv_reserve_slots = extra_slots;
            }
        }
    }

    // Build layer/slot pinning masks.
    // Pinned VRAM slots are placed at the PREFIX [0..pinned) so tail KV carving never touches pinned layers.
    fully_resident_.assign(layers, 0u);
    pinned_slot_.assign(num_slots, 0u);
    uint32_t pinned_slots = 0u;
    auto pin_layer = [&](uint32_t layer) {
        if (layer >= layers || fully_resident_[layer])
            return;
        fully_resident_[layer] = 1u;
        const uint32_t base = cfg_.expert_slot_id(layer, 0);
        for (uint32_t e = 0; e < E; ++e)
            pinned_slot_[base + e] = 1u;
        pinned_slots += E;
    };
    if (active == num_slots) {
        for (uint32_t l = 0; l < layers; ++l)
            pin_layer(l);
    } else if (E > 0 && active > 0) {
        const uint32_t min_evictable = std::max<uint32_t>(2u * route, E);
        const uint32_t max_pinnable = active > min_evictable ? active - min_evictable : 0u;
        const char* pin_mtp_env = std::getenv("EXTENSA_M5_PIN_MTP_EXPERTS");
        const bool pin_mtp_wanted =
            (pin_mtp_env && *pin_mtp_env) ? (std::atoi(pin_mtp_env) != 0) : (!use_three_tier && active >= 4096u);
        if (pin_mtp_wanted && store_include_mtp && cfg_.num_moe_layers < layers && pinned_slots + E <= max_pinnable) {
            pin_layer(cfg_.num_moe_layers);
        }
        constexpr uint32_t kAutoEarlyMinSlots = 8000u;
        constexpr uint32_t kAutoEarlyMaxLayers = 2u;
        constexpr uint32_t kAutoMinSlotsPerUnpinnedLayer = 260u;
        const char* pin_early_env = std::getenv("EXTENSA_M5_PIN_EARLY_LAYERS");
        const bool early_explicit = pin_early_env && *pin_early_env;
        uint32_t early_target = 0u;
        if (early_explicit) {
            const int parsed = std::atoi(pin_early_env);
            if (parsed > 0)
                early_target = std::min<uint32_t>(uint32_t(parsed), cfg_.num_moe_layers);
        } else if (!use_three_tier && dma_ && vram_total >= (23ull << 30) && active >= kAutoEarlyMinSlots) {
            early_target = std::min(kAutoEarlyMaxLayers, cfg_.num_moe_layers);
        }
        for (uint32_t l = 0; l < early_target; ++l) {
            if (pinned_slots + E > max_pinnable)
                break;
            const uint32_t rem_slots = active - (pinned_slots + E);
            const uint32_t next_pinned_layers = pinned_slots / E + 1u;
            const uint32_t rem_layers = layers > next_pinned_layers ? layers - next_pinned_layers : 0u;
            if (!early_explicit && rem_layers > 0 && rem_slots / rem_layers < kAutoMinSlotsPerUnpinnedLayer)
                break;
            pin_layer(l);
        }
    }

    const char* warm_domain_env = std::getenv("EXTENSA_WARM_DOMAIN");
    const std::string warm_domain =
        (warm_domain_env && *warm_domain_env) ? extensa::kit::sanitize_warm_domain(warm_domain_env) : std::string{};
    const std::string resolved_warm_in =
        extensa::kit::resolve_domain_warm_profile_path(opts.warm_profile_in, warm_domain);
    const std::string resolved_warm_out =
        extensa::kit::resolve_domain_warm_profile_path(opts.warm_profile_out, warm_domain);

    slots_.assign(num_slots, nullptr);
    const auto hot = initial_hot_set(num_slots, layers, resolved_warm_in);

    // -----------------------------------------------------------------------
    // Path A: Exclusive 3-Tier Compact RAM Arena + SafetensorsColdReader (0 B SSD write!)
    // -----------------------------------------------------------------------
    if (use_three_tier) {
        three_tier_compact_ = true;
        dma_ = false;
        lru_ = false;
        gpu_route_ = false;
        graph_ = false;
        verify_graph_ = false;
        plan_.host_tier = HostExpertTier::ThreeTierMmapNvme;

        if (active && !cache_.init(plan_.expert_cache_vram_bytes, err))
            return false;
        kv_tail_carved_slots_ = 0u;
        kv_tail_first_slot_ = active;

        std::vector<uint32_t> moe_layer_indices;
        moe_layer_indices.reserve(cfg_.num_moe_layers);
        for (const auto& b : cfg_.blocks) {
            if (b.ffn == FfnKind::Moe)
                moe_layer_indices.push_back(b.ffn_checkpoint_index);
        }
        std::vector<std::string> shard_paths;
        shard_paths.reserve(ar.shards().size());
        for (const auto& sh : ar.shards())
            shard_paths.push_back(sh.path);
        const uint32_t max_cold_batch = 31u;
        if (!cold_reader_.init(shard_paths, num_slots, cfg_.moe.expert_latent_dim, cfg_.moe.expert_hidden_dim,
                               max_cold_batch, /*use_direct_io=*/true, err))
            return false;
        if (cold_reader_.index_mistral5_archive(ar, cfg_.num_moe_layers, E, moe_layer_indices, store_include_mtp,
                                                err) != num_slots) {
            if (err.empty())
                err = "SafetensorsColdReader: failed to index all routed experts";
            return false;
        }

        extensa::kit::TierManagerConfig tcfg{};
        tcfg.geom.num_layers = layers;
        tcfg.geom.experts_per_layer = E;
        tcfg.geom.top_k = k;
        tcfg.geom.slot_bytes = layout_.slot_bytes;
        tcfg.geom.file_stride_bytes = s.slot_bytes;
        tcfg.latent_dim = cfg_.moe.expert_latent_dim;
        tcfg.inter_dim = cfg_.moe.expert_hidden_dim;
        tcfg.vram_slots = active;
        tcfg.ram_budget_bytes = 0ull; // auto-sized from live MemAvailable - headroom
        const uint64_t extra_host_res =
            (prefix_cache_ram_bytes_ ? std::min<uint64_t>(prefix_cache_ram_bytes_, 512ull << 20) : 0ull) +
            (bulk_wanted ? (640ull << 20) : 0ull);
        // Reserve 3.0 GiB pure OS headroom plus explicit bulk/prefix-cache host buffers (total
        // 3.625 GiB with bulk prefill, keeping > 3.0 GiB free OS RAM while maximizing Compact RAM).
        tcfg.ram_headroom_bytes = (3072ull << 20) + extra_host_res;
        // 16 MiB chunks (~5 experts/chunk, still 8x Linux 2 MiB THP) cut 16-class tail waste 4x
        // (+~120 RAM slots) and make warm-preserving cross-class chunk coalescing fast (~0.3 ms).
        tcfg.ram_chunk_bytes = 16ull << 20;
        if (full_raw_bytes < (1ull << 30)) {
            tcfg.ram_headroom_bytes = std::min<uint64_t>(tcfg.ram_headroom_bytes, 256ull << 20);
            tcfg.ram_chunk_bytes = 4ull << 20;
        }
        if (!tier_mgr_.init(tcfg, err))
            return false;

        // Wire WarmList quiesce hook (guarantees spinning CPU workers never read evicted RAM slots)
        // and configure Script A demand-gated L-3 NVMe->RAM lookahead + L-1 WarmList.
        tier_mgr_.set_warm_quiesce_hook(
            [](void* ctx) { static_cast<extensa::ops::CpuMxfp4Pool*>(ctx)->clear_warm_list(); }, &cpu_);
        const auto lcfg = extensa::kit::read_lookahead_config_from_env();
        tier_mgr_.configure_lookahead(lcfg);
        if (lcfg.mode != extensa::kit::LookaheadMode::Off) {
            std::string l3_err;
            if (!tier_mgr_.init_l3_lookahead_prefetcher(cold_reader_, l3_err)) {
                std::fprintf(stderr, "[m5] L-3 NVMe lookahead prefetcher unavailable: %s\n", l3_err.c_str());
            }
        }

        // Assign VRAM slots with pinned experts at prefix [0..pinned_slots) and unpinned at [pinned_slots..active).
        std::vector<int32_t> vram_slot_for_gid(num_slots, -1);
        uint32_t cur_slot = 0u;
        for (uint32_t id = 0; id < num_slots; ++id) {
            if (!pinned_slot_[id])
                continue;
            auto* dst = static_cast<uint8_t*>(cache_.alloc(layout_.slot_bytes, 1));
            slots_[id] = dst;
            vram_slot_for_gid[id] = static_cast<int32_t>(cur_slot++);
        }
        for (auto id : hot) {
            auto* dst = static_cast<uint8_t*>(cache_.alloc(layout_.slot_bytes, 1));
            slots_[id] = dst;
            vram_slot_for_gid[id] = static_cast<int32_t>(cur_slot++);
        }

        // Load optional domain warm profile (`WarmProfileV2` EXWP0002 / EXWP0001 / legacy M5LW) to
        // prioritize hot RAM experts (disjoint from VRAM -> top ~70% domain experts in VRAM + RAM)
        // and seed tiny monotonic LRFU priors (< 1e-4, strictly below 1 live hit = 1.0).
        std::vector<uint32_t> warm_ranked_desc;
        if (!resolved_warm_in.empty()) {
            extensa::kit::WarmProfileV2::Loaded loaded_wp;
            if (extensa::kit::WarmProfileV2::load(resolved_warm_in, cfg_.total_routed_slots(true), loaded_wp)) {
                extensa::kit::ExpertTierManager::rank_warm_profile_experts(loaded_wp, num_slots, warm_ranked_desc);
                const bool use_scores =
                    (loaded_wp.format == extensa::kit::WarmProfileV2::Format::Exwp0002 ||
                     loaded_wp.format == extensa::kit::WarmProfileV2::Format::Exwp0001) &&
                    !loaded_wp.scores.empty();
                float max_sc = 0.0f;
                if (use_scores) {
                    for (uint32_t wid : warm_ranked_desc) {
                        if (wid < loaded_wp.scores.size() && loaded_wp.scores[wid] > max_sc)
                            max_sc = loaded_wp.scores[wid];
                    }
                }
                const float denom = warm_ranked_desc.empty() ? 1.0f : static_cast<float>(warm_ranked_desc.size());
                for (size_t rank = 0u; rank < warm_ranked_desc.size(); ++rank) {
                    const uint32_t wid = warm_ranked_desc[rank];
                    if (wid >= num_slots)
                        continue;
                    float prior = 1e-4f * static_cast<float>(warm_ranked_desc.size() - rank) / denom;
                    if (use_scores && max_sc > 0.0f && wid < loaded_wp.scores.size() && loaded_wp.scores[wid] > 0.0f) {
                        prior = 1e-4f * (loaded_wp.scores[wid] / max_sc);
                    }
                    tier_mgr_.seed_initial_lrfu(wid, prior);
                }
            }
        }

        // Select initial Compact RAM experts (strictly disjoint from VRAM -> VRAM ∩ RAM ∩ SSD = ∅).
        // Over-provision by +10% so a single sequential pass fills all 16 size classes cleanly
        // without triggering a 2nd seek pass when real experts compress smaller than estimated.
        const uint32_t ram_cap = extensa::kit::CompactRamArena::estimate_slot_capacity(
            cfg_.moe.expert_latent_dim, cfg_.moe.expert_hidden_dim, tier_mgr_.ram_arena().budget_bytes());
        const uint32_t ram_target =
            (ram_cap > 0u) ? std::min<uint32_t>(static_cast<uint32_t>(cold_count),
                                                ram_cap + std::max<uint32_t>(64u, ram_cap / 10u))
                           : 0u;
        std::vector<uint8_t> ram_preload(num_slots, 0u);
        uint32_t ram_selected = 0u;
        for (uint32_t id : warm_ranked_desc) {
            if (ram_selected >= ram_target)
                break;
            if (id < num_slots && vram_slot_for_gid[id] < 0 && !ram_preload[id]) {
                ram_preload[id] = 1u;
                ++ram_selected;
            }
        }
        for (uint32_t n = 0; n < num_slots && ram_selected < ram_target; ++n) {
            const uint32_t id = cfg_.expert_slot_id(n % layers, n / layers);
            if (id < num_slots && vram_slot_for_gid[id] < 0 && !ram_preload[id]) {
                ram_preload[id] = 1u;
                ++ram_selected;
            }
        }

        // Stream all initial VRAM + RAM experts in single-pass shard/file order (0 B SSD writes!).
        std::vector<uint32_t> load_order;
        load_order.reserve(active + ram_selected);
        for (uint32_t id = 0; id < num_slots; ++id) {
            if (vram_slot_for_gid[id] >= 0 || ram_preload[id])
                load_order.push_back(id);
        }
        auto by_shard_offset = [&](uint32_t a, uint32_t b) {
            const auto& la = cold_reader_.location(a);
            const auto& lb = cold_reader_.location(b);
            if (la.w1_nib.shard_index != lb.w1_nib.shard_index)
                return la.w1_nib.shard_index < lb.w1_nib.shard_index;
            return la.w1_nib.file_offset < lb.w1_nib.file_offset;
        };
        std::sort(load_order.begin(), load_order.end(), by_shard_offset);

        const char* preload_direct_env = std::getenv("EXTENSA_M5_PRELOAD_DIRECT");
        const bool use_direct_preload =
            (!preload_direct_env || !*preload_direct_env || std::atoi(preload_direct_env) != 0);

        const size_t max_rec = gpu::compact_mxfp4_max_bytes(cfg_.moe.expert_latent_dim, cfg_.moe.expert_hidden_dim);
        bool ram_arena_full = (ram_target == 0u);
        uint32_t ram_alloc_consec_fails = 0u;

        if (use_direct_preload && !load_order.empty()) {
            // Double-buffered 6-thread persistent O_DIRECT preload (0 B SSD writes, 0 page cache):
            // reads directly into 2 pinned banks (eliminating vram_stage + 3.8 GiB VRAM memcpy),
            // overlaps NVMe reads with CodecPool MXC2 encoding + async copy_stream_ H2D, and
            // parallelizes CompactRamArena THP zero-faulting + memcpy across worker threads!
            const uint32_t kPreloadChunk = std::min<uint32_t>(48u, static_cast<uint32_t>(load_order.size()));
            const size_t bank_bytes = static_cast<size_t>(layout_.slot_bytes) * static_cast<size_t>(kPreloadChunk);

            PinnedArena banks_pin[2];
            uint8_t* bank_fb[2] = {nullptr, nullptr};
            uint8_t* banks[2] = {nullptr, nullptr};
            struct PreloadBankGuard {
                uint8_t* fb0;
                uint8_t* fb1;
                void* ev0;
                void* ev1;
                ~PreloadBankGuard() {
                    if (ev0)
                        cuda_event_destroy(ev0);
                    if (ev1)
                        cuda_event_destroy(ev1);
                    extensa::compat::aligned_free_bytes(fb0);
                    extensa::compat::aligned_free_bytes(fb1);
                }
            } preload_guard{nullptr, nullptr, nullptr, nullptr};

            for (int bi = 0; bi < 2; ++bi) {
                std::string pin_err;
                if (active > 0u && banks_pin[bi].init(bank_bytes, /*gpu_mapped=*/false, pin_err)) {
                    banks[bi] = banks_pin[bi].host_base();
                } else {
                    bank_fb[bi] = static_cast<uint8_t*>(extensa::compat::aligned_alloc_bytes(4096u, bank_bytes));
                    banks[bi] = bank_fb[bi];
                }
            }
            preload_guard.fb0 = bank_fb[0];
            preload_guard.fb1 = bank_fb[1];
            if (!banks[0] || !banks[1]) {
                err = "init_store(3-tier): failed to allocate double-buffered O_DIRECT preload banks";
                return false;
            }

            // Declared AFTER banks_pin & preload_guard so copy_stream_ always drains before buffer teardown!
            struct CopyStreamDrainGuard {
                void* stream;
                ~CopyStreamDrainGuard() {
                    if (stream) {
                        std::string ignored;
                        (void)cuda_stream_sync(stream, ignored);
                    }
                }
            } drain_guard{active > 0u ? copy_stream_ : nullptr};
            if (active > 0u) {
                if (!cuda_event_create_disable_timing(preload_guard.ev0, err) ||
                    !cuda_event_create_disable_timing(preload_guard.ev1, err))
                    return false;
            }
            bool ev_recorded[2] = {false, false};

            std::vector<std::vector<uint8_t>> comp_bufs(kPreloadChunk, std::vector<uint8_t>(max_rec));
            std::vector<size_t> comp_bytes(kPreloadChunk, 0u);
            struct RamCopyJob {
                uint32_t src_idx;
                uint8_t* dst;
                size_t bytes;
            };
            std::vector<RamCopyJob> ram_copies;
            ram_copies.reserve(kPreloadChunk);
            std::vector<uint32_t> chunk_gids;
            std::vector<uint32_t> next_gids;
            chunk_gids.reserve(kPreloadChunk);
            next_gids.reserve(kPreloadChunk);

            const size_t part_off[4] = {
                layout_.w1_data_off,
                layout_.w1_scale_off,
                layout_.w2_data_off,
                layout_.w2_scale_off,
            };
            const size_t part_sz[4] = {
                static_cast<size_t>(cfg_.moe.expert_hidden_dim) * (cfg_.moe.expert_latent_dim / 2u),
                static_cast<size_t>(cfg_.moe.expert_hidden_dim) * (cfg_.moe.expert_latent_dim / 32u),
                static_cast<size_t>(cfg_.moe.expert_latent_dim) * (cfg_.moe.expert_hidden_dim / 2u),
                static_cast<size_t>(cfg_.moe.expert_latent_dim) * (cfg_.moe.expert_hidden_dim / 32u),
            };
            const size_t packed_end = part_off[3] + part_sz[3];

            auto read_chunk_direct = [&](const std::vector<uint32_t>& gids, uint8_t* bank_base,
                                         std::string& rerr) -> bool {
                std::vector<std::vector<SafeTensorsCopySpan>> by_shard(ar.shards().size());
                for (size_t i = 0u; i < gids.size(); ++i) {
                    const auto& loc = cold_reader_.location(gids[i]);
                    const extensa::kit::TensorSpan sp[4] = {loc.w1_nib, loc.w1_scale, loc.w2_nib, loc.w2_scale};
                    uint8_t* slot_dst = bank_base + i * static_cast<size_t>(layout_.slot_bytes);
                    for (int p = 0; p < 4; ++p) {
                        by_shard[sp[p].shard_index].push_back(
                            SafeTensorsCopySpan{sp[p].file_offset, sp[p].nbytes, slot_dst + part_off[p]});
                    }
                }
                for (uint32_t si = 0u; si < static_cast<uint32_t>(by_shard.size()); ++si) {
                    if (!by_shard[si].empty() &&
                        !ar.read_spans_parallel(si, /*allow_direct=*/true, by_shard[si], 6u, rerr)) {
                        return false;
                    }
                }
                return true;
            };

            auto run_direct_preload_list = [&](const std::vector<uint32_t>& order, bool allow_vram) -> bool {
                size_t cursor = 0u;
                auto fill_next_gids = [&](std::vector<uint32_t>& out) {
                    out.clear();
                    while (cursor < order.size() && out.size() < kPreloadChunk) {
                        const uint32_t id = order[cursor++];
                        if ((allow_vram && vram_slot_for_gid[id] >= 0) || !ram_arena_full)
                            out.push_back(id);
                    }
                };

                fill_next_gids(chunk_gids);
                uint32_t cur_bank = 0u;
                if (!chunk_gids.empty()) {
                    if (ev_recorded[cur_bank]) {
                        void* ev = (cur_bank == 0u) ? preload_guard.ev0 : preload_guard.ev1;
                        if (!cuda_event_sync(ev, err))
                            return false;
                        ev_recorded[cur_bank] = false;
                    }
                    if (!read_chunk_direct(chunk_gids, banks[cur_bank], err))
                        return false;
                }

                while (!chunk_gids.empty()) {
                    const uint32_t cur_cnt = static_cast<uint32_t>(chunk_gids.size());
                    fill_next_gids(next_gids);
                    const uint32_t next_bank = cur_bank ^ 1u;
                    uint8_t* cur_bank_base = banks[cur_bank];

                    std::atomic<bool> work_failed{false};
                    auto process_one = [&](uint32_t idx) {
                        uint8_t* slot_ptr = cur_bank_base + static_cast<size_t>(idx) * layout_.slot_bytes;
                        if (allow_vram && vram_slot_for_gid[chunk_gids[idx]] >= 0) {
                            if (layout_.slot_bytes > packed_end)
                                std::memset(slot_ptr + packed_end, 0, layout_.slot_bytes - packed_end);
                            comp_bytes[idx] = 0u;
                        } else if (!ram_arena_full) {
                            const size_t enc = gpu::compact_mxfp4_encode_parts(
                                slot_ptr + part_off[0], slot_ptr + part_off[1],
                                slot_ptr + part_off[2], slot_ptr + part_off[3],
                                cfg_.moe.expert_latent_dim, cfg_.moe.expert_hidden_dim,
                                comp_bufs[idx].data(), comp_bufs[idx].size());
                            if (enc == 0u)
                                work_failed.store(true, std::memory_order_relaxed);
                            comp_bytes[idx] = enc;
                        } else {
                            comp_bytes[idx] = 0u;
                        }
                    };

                    bool next_io_ok = true;
                    if (!next_gids.empty()) {
                        if (ev_recorded[next_bank]) {
                            void* ev = (next_bank == 0u) ? preload_guard.ev0 : preload_guard.ev1;
                            if (!cuda_event_sync(ev, err))
                                return false;
                            ev_recorded[next_bank] = false;
                        }
                        struct AsyncWaitGuard {
                            extensa::kit::SafetensorsColdReader& reader;
                            ~AsyncWaitGuard() { reader.wait_parallel_async(); }
                        };
                        cold_reader_.launch_parallel_async(cur_cnt, process_one);
                        AsyncWaitGuard wait_guard{cold_reader_};
                        next_io_ok = read_chunk_direct(next_gids, banks[next_bank], err);
                    } else {
                        cold_reader_.parallel_for(cur_cnt, process_one);
                    }
                    if (!next_io_ok)
                        return false;
                    if (work_failed.load(std::memory_order_relaxed)) {
                        err = "init_store(3-tier): compact_mxfp4_encode_parts failed";
                        return false;
                    }

                    uint32_t vram_cnt = 0u;
                    ram_copies.clear();
                    for (uint32_t i = 0u; i < cur_cnt; ++i) {
                        const uint32_t id = chunk_gids[i];
                        if (allow_vram && vram_slot_for_gid[id] >= 0) {
                            const uint8_t* src = cur_bank_base + static_cast<size_t>(i) * layout_.slot_bytes;
                            if (!cuda_copy_h2d_async(const_cast<uint8_t*>(slots_[id]), src, layout_.slot_bytes,
                                                     copy_stream_, err))
                                return false;
                            if (!tier_mgr_.bind_initial_vram(id, static_cast<uint32_t>(vram_slot_for_gid[id]),
                                                             pinned_slot_[id] != 0u)) {
                                err = "init_store(3-tier): bind_initial_vram failed";
                                return false;
                            }
                            ++vram_cnt;
                        } else if (!ram_arena_full && comp_bytes[i] > 0u) {
                            uint8_t* dst_slot = nullptr;
                            if (tier_mgr_.reserve_initial_ram_slot(id, comp_bytes[i], &dst_slot)) {
                                ram_copies.push_back(RamCopyJob{i, dst_slot, comp_bytes[i]});
                                ram_alloc_consec_fails = 0u;
                            } else {
                                // Only declare the arena full once no free capacity remains across
                                // classes (or 32 consecutive experts fail), avoiding premature abort
                                // when one high size class fills while other classes still have slots.
                                if (!tier_mgr_.ram_arena().has_free_capacity() || ++ram_alloc_consec_fails >= 32u) {
                                    ram_arena_full = true;
                                }
                            }
                        }
                    }
                    if (vram_cnt > 0u) {
                        void* ev = (cur_bank == 0u) ? preload_guard.ev0 : preload_guard.ev1;
                        if (!cuda_event_record(ev, copy_stream_, err))
                            return false;
                        ev_recorded[cur_bank] = true;
                    }
                    // Parallel THP page-faulting + memcpy into CompactRamArena (overlaps copy_stream_ H2D!).
                    if (!ram_copies.empty()) {
                        cold_reader_.parallel_for(static_cast<uint32_t>(ram_copies.size()), [&](uint32_t ri) {
                            const auto& job = ram_copies[ri];
                            std::memcpy(job.dst, comp_bufs[job.src_idx].data(), job.bytes);
                        });
                    }

                    chunk_gids.swap(next_gids);
                    cur_bank = next_bank;
                }
                return true;
            };

            if (!run_direct_preload_list(load_order, /*allow_vram=*/true))
                return false;

            // Fast parallel O_DIRECT top-up pass if real experts compressed smaller than estimated.
            const auto& ram_arena = tier_mgr_.ram_arena();
            if (!ram_arena_full && ram_arena.live_count() > 0u &&
                ram_arena.budget_bytes() > ram_arena.allocated_bytes() + ram_arena.chunk_bytes() &&
                ram_selected < static_cast<uint32_t>(cold_count)) {
                const uint64_t rem_bytes = ram_arena.budget_bytes() - ram_arena.allocated_bytes();
                const uint64_t avg_live = std::max<uint64_t>(
                    1024ull, ram_arena.live_payload_bytes() / static_cast<uint64_t>(ram_arena.live_count()));
                const uint32_t extra_want = static_cast<uint32_t>(
                    std::min<uint64_t>(cold_count - ram_selected, (rem_bytes / avg_live) + 64ull));
                std::vector<uint32_t> extra_order;
                extra_order.reserve(extra_want);
                for (uint32_t id : warm_ranked_desc) {
                    if (extra_order.size() >= extra_want)
                        break;
                    if (id < num_slots && vram_slot_for_gid[id] < 0 && !ram_preload[id]) {
                        ram_preload[id] = 1u;
                        extra_order.push_back(id);
                    }
                }
                for (uint32_t n = 0; n < num_slots && extra_order.size() < extra_want; ++n) {
                    const uint32_t id = cfg_.expert_slot_id(n % layers, n / layers);
                    if (id < num_slots && vram_slot_for_gid[id] < 0 && !ram_preload[id]) {
                        ram_preload[id] = 1u;
                        extra_order.push_back(id);
                    }
                }
                std::sort(extra_order.begin(), extra_order.end(), by_shard_offset);
                if (!extra_order.empty() && !run_direct_preload_list(extra_order, /*allow_vram=*/false))
                    return false;
            }
            if (active > 0u && !cuda_stream_sync(copy_stream_, err))
                return false;
        } else {
            // Legacy buffered SafeTensorsArchive preload fallback (EXTENSA_M5_PRELOAD_DIRECT=0).
            constexpr size_t kRamEncodeBatch = 32u;
            std::vector<uint8_t> vram_raw(layout_.slot_bytes);
            std::vector<std::vector<uint8_t>> ram_raw_bufs;
            std::vector<std::vector<uint8_t>> ram_comp_bufs;
            std::vector<uint32_t> ram_batch_gids;
            std::vector<size_t> ram_batch_bytes;
            if (!ram_arena_full) {
                ram_raw_bufs.resize(kRamEncodeBatch, std::vector<uint8_t>(layout_.slot_bytes));
                ram_comp_bufs.resize(kRamEncodeBatch, std::vector<uint8_t>(max_rec));
                ram_batch_gids.reserve(kRamEncodeBatch);
                ram_batch_bytes.resize(kRamEncodeBatch, 0u);
            }

            auto flush_ram_batch = [&]() -> bool {
                const size_t cnt = ram_batch_gids.size();
                if (cnt == 0u)
                    return true;
                std::atomic<bool> enc_failed{false};
                cold_reader_.parallel_for(static_cast<uint32_t>(cnt), [&](uint32_t idx) {
                    const uint8_t* raw = ram_raw_bufs[idx].data();
                    const size_t enc = gpu::compact_mxfp4_encode_parts(
                        raw + layout_.w1_data_off, raw + layout_.w1_scale_off,
                        raw + layout_.w2_data_off, raw + layout_.w2_scale_off,
                        cfg_.moe.expert_latent_dim, cfg_.moe.expert_hidden_dim,
                        ram_comp_bufs[idx].data(), ram_comp_bufs[idx].size());
                    if (enc == 0u)
                        enc_failed.store(true, std::memory_order_relaxed);
                    ram_batch_bytes[idx] = enc;
                });
                if (enc_failed.load(std::memory_order_relaxed)) {
                    err = "init_store(3-tier): compact_mxfp4_encode_parts failed";
                    return false;
                }
                for (size_t idx = 0u; idx < cnt; ++idx) {
                    if (ram_arena_full)
                        break;
                    if (!tier_mgr_.try_admit_initial_ram(ram_batch_gids[idx], ram_comp_bufs[idx].data(),
                                                         ram_batch_bytes[idx])) {
                        ram_arena_full = true;
                        break;
                    }
                }
                ram_batch_gids.clear();
                return true;
            };

            for (uint32_t id : load_order) {
                if (vram_slot_for_gid[id] >= 0) {
                    if (!read_expert_raw_slot(ar, cold_reader_.location(id), layout_, vram_raw.data(), err) ||
                        !cuda_copy_h2d(const_cast<uint8_t*>(slots_[id]), vram_raw.data(), layout_.slot_bytes, err))
                        return false;
                    if (!tier_mgr_.bind_initial_vram(id, static_cast<uint32_t>(vram_slot_for_gid[id]),
                                                     pinned_slot_[id] != 0u)) {
                        err = "init_store(3-tier): bind_initial_vram failed";
                        return false;
                    }
                } else if (!ram_arena_full) {
                    const size_t slot = ram_batch_gids.size();
                    if (!read_expert_raw_slot(ar, cold_reader_.location(id), layout_, ram_raw_bufs[slot].data(), err))
                        return false;
                    ram_batch_gids.push_back(id);
                    if (ram_batch_gids.size() == kRamEncodeBatch && !flush_ram_batch())
                        return false;
                }
            }
            if (!flush_ram_batch())
                return false;
        }

        // Top-up pass (legacy buffered preload only; direct path already runs fast parallel top-up above).
        const auto& ram_arena = tier_mgr_.ram_arena();
        if (!use_direct_preload && !ram_arena_full && ram_arena.live_count() > 0u &&
            ram_arena.budget_bytes() > ram_arena.allocated_bytes() + ram_arena.chunk_bytes() &&
            ram_selected < static_cast<uint32_t>(cold_count)) {
            const uint64_t rem_bytes = ram_arena.budget_bytes() - ram_arena.allocated_bytes();
            const uint64_t avg_live = std::max<uint64_t>(
                1024ull, ram_arena.live_payload_bytes() / static_cast<uint64_t>(ram_arena.live_count()));
            const uint32_t extra_want = static_cast<uint32_t>(
                std::min<uint64_t>(cold_count - ram_selected, (rem_bytes / avg_live) + 64ull));
            std::vector<uint32_t> extra_order;
            extra_order.reserve(extra_want);
            for (uint32_t id : warm_ranked_desc) {
                if (extra_order.size() >= extra_want)
                    break;
                if (id < num_slots && vram_slot_for_gid[id] < 0 && !ram_preload[id]) {
                    ram_preload[id] = 1u;
                    extra_order.push_back(id);
                }
            }
            for (uint32_t n = 0; n < num_slots && extra_order.size() < extra_want; ++n) {
                const uint32_t id = cfg_.expert_slot_id(n % layers, n / layers);
                if (id < num_slots && vram_slot_for_gid[id] < 0 && !ram_preload[id]) {
                    ram_preload[id] = 1u;
                    extra_order.push_back(id);
                }
            }
            std::sort(extra_order.begin(), extra_order.end(), by_shard_offset);
            if (use_direct_preload) {
                uint32_t extra_admitted = 0u;
                if (!tier_mgr_.preload_compact_ram_parallel(cold_reader_, extra_order.data(),
                                                            static_cast<uint32_t>(extra_order.size()), extra_admitted,
                                                            err))
                    return false;
            } else {
                constexpr size_t kTopUpBatch = 32u;
                std::vector<std::vector<uint8_t>> raw_bufs(kTopUpBatch, std::vector<uint8_t>(layout_.slot_bytes));
                std::vector<std::vector<uint8_t>> comp_bufs(kTopUpBatch, std::vector<uint8_t>(max_rec));
                std::vector<uint32_t> gids;
                std::vector<size_t> bytes(kTopUpBatch, 0u);
                gids.reserve(kTopUpBatch);
                auto flush_topup = [&]() -> bool {
                    if (gids.empty())
                        return true;
                    std::atomic<bool> failed{false};
                    cold_reader_.parallel_for(static_cast<uint32_t>(gids.size()), [&](uint32_t idx) {
                        const uint8_t* raw = raw_bufs[idx].data();
                        const size_t enc = gpu::compact_mxfp4_encode_parts(
                            raw + layout_.w1_data_off, raw + layout_.w1_scale_off,
                            raw + layout_.w2_data_off, raw + layout_.w2_scale_off,
                            cfg_.moe.expert_latent_dim, cfg_.moe.expert_hidden_dim,
                            comp_bufs[idx].data(), comp_bufs[idx].size());
                        if (enc == 0u)
                            failed.store(true, std::memory_order_relaxed);
                        bytes[idx] = enc;
                    });
                    if (failed.load(std::memory_order_relaxed)) {
                        err = "init_store(3-tier): top-up compact encode failed";
                        return false;
                    }
                    for (size_t i = 0u; i < gids.size(); ++i) {
                        if (!tier_mgr_.try_admit_initial_ram(gids[i], comp_bufs[i].data(), bytes[i])) {
                            ram_arena_full = true;
                            break;
                        }
                    }
                    gids.clear();
                    return true;
                };
                for (uint32_t id : extra_order) {
                    if (ram_arena_full)
                        break;
                    const size_t slot = gids.size();
                    if (!read_expert_raw_slot(ar, cold_reader_.location(id), layout_, raw_bufs[slot].data(), err))
                        return false;
                    gids.push_back(id);
                    if (gids.size() == kTopUpBatch && !flush_topup())
                        return false;
                }
                if (!flush_topup())
                    return false;
            }
        }

        plan_.host_experts_bytes = tier_mgr_.ram_arena().allocated_bytes();
        warm_profile_out_ = resolved_warm_out;
        prefill_prompt_hits_.assign(num_slots, 0u);
        promo_expand_buf_.resize(layout_.slot_bytes);
        miss_gids_scratch_.reserve(size_t(window_rows()) * k);
        miss_handles_scratch_.reserve(size_t(window_rows()) * k);

        // Decouple 3-tier layer-major bulk prefill from lru_ and !io_base_ (vacate_drop=true, 0 D2H).
        // `vacate_vram_prefix` skips any contiguous pinned prefix [0..pinned_slots) cleanly.
        // With `kBulkRows3Tier = 512`, `bulk_slots(32768)` shrinks from ~567 -> ~469 slots, allowing
        // 32K (1 sweep for 28.5K-30K) and up to 64K (2 sweeps for 109K) on 8 GB VRAM!
        const uint32_t unpinned_active = active > pinned_slots ? (active - pinned_slots) : 0u;
        if (bulk_wanted && unpinned_active >= 4u) {
            uint32_t chosen_tokens = 0u;
            const uint32_t max_lend = std::max<uint32_t>(1u, (unpinned_active * 3u) / 4u);
            for (uint32_t cand : {65536u, 32768u, 16384u, 8192u, 4096u, 2048u, 1024u, 512u, 256u}) {
                const uint32_t t = std::min(cand, max_ctx());
                if (t >= kBulkMinTokens && bulk_slots(t) <= max_lend) {
                    chosen_tokens = t;
                    break;
                }
            }
            if (chosen_tokens >= kBulkMinTokens) {
                const uint64_t pairs = uint64_t(chosen_tokens) * k;
                const uint64_t entries = bulk_entries_cap(chosen_tokens);
                const uint64_t stage_bytes = 2ull * kBulkStage * layout_.slot_bytes;
                if (bulk_host_.init(16ull * pairs + 16ull * entries, false, err) &&
                    bulk_compact_stage_.init(stage_bytes, false, err)) {
                    bool ev_ok = true;
                    for (auto ev : {&bulk_ready_[0], &bulk_ready_[1], &bulk_done_[0], &bulk_done_[1], &down_done_,
                                    &scan_ready_[0], &scan_ready_[1], &scan_done_[0], &scan_done_[1]}) {
                        if (!cuda_event_create_disable_timing(*ev, err)) {
                            ev_ok = false;
                            break;
                        }
                    }
                    if (!ev_ok)
                        return false;
                    bulk_max_ = chosen_tokens;
                    // Optional pinned host ring for continuous layer-ahead multi-thread O_DIRECT SSD
                    // streaming during bulk prefill (4 -> 3 -> 2 -> 0 graceful fallback if RAM is tight).
                    bulk_ssd_ring_slots_ = 0u;
                    for (uint32_t rslots : {4u, 3u, 2u}) {
                        std::string ring_err;
                        const uint64_t ring_bytes =
                            static_cast<uint64_t>(rslots) * kBulkStage * layout_.slot_bytes;
                        if (bulk_ssd_ring_.init(ring_bytes, false, ring_err)) {
                            bulk_ssd_ring_slots_ = rslots;
                            break;
                        }
                    }
                } else {
                    // Non-fatal: fall back to chunked prefill if pinned staging RAM is tight.
                    err.clear();
                    bulk_host_.release();
                    bulk_compact_stage_.release();
                }
            }
        }

        // Physical P+E topology (excluding LP-E cores). Do NOT touch host_.host_base() in 3-tier mode!
        cpu_.init(0);
        return true;
    }

    // -----------------------------------------------------------------------
    // Path B: 2-Tier Pinned RAM / All-VRAM (0 B written to SSD!)
    // -----------------------------------------------------------------------
    three_tier_compact_ = false;
    plan_.host_tier = HostExpertTier::TwoTierRamPinned;

    const uint32_t final_active = active;
    const uint64_t total_cache_bytes = uint64_t(final_active + kv_reserve_slots) * layout_.slot_bytes;
    if (total_cache_bytes > 0ull && !cache_.init(total_cache_bytes, err))
        return false;
    kv_tail_carved_slots_ = 0u;
    kv_tail_first_slot_ = final_active + kv_reserve_slots;

    // Place permanently pinned layers at prefix [0..pinned_slots) and unpinned LRU slots at [pinned_slots..final_active).
    for (uint32_t id = 0; id < num_slots; ++id) {
        if (!pinned_slot_[id])
            continue;
        slots_[id] = static_cast<uint8_t*>(cache_.alloc(layout_.slot_bytes, 1));
    }
    for (auto id : hot) {
        slots_[id] = static_cast<uint8_t*>(cache_.alloc(layout_.slot_bytes, 1));
    }

    const uint64_t final_cold_count = cold_count;
    if (final_cold_count == 0ull) {
        // All experts fit in VRAM: stream directly from safetensors -> VRAM with 0 host expert RAM & 0 disk write.
        std::vector<uint8_t> raw(layout_.slot_bytes);
        std::vector<uint32_t> moe_layer_indices;
        for (const auto& b : cfg_.blocks)
            if (b.ffn == FfnKind::Moe)
                moe_layer_indices.push_back(b.ffn_checkpoint_index);
        std::vector<std::string> shard_paths;
        for (const auto& sh : ar.shards())
            shard_paths.push_back(sh.path);
        extensa::kit::SafetensorsColdReader idx_helper;
        if (!idx_helper.init(shard_paths, num_slots, cfg_.moe.expert_latent_dim, cfg_.moe.expert_hidden_dim, 1u,
                             false, err) ||
            idx_helper.index_mistral5_archive(ar, cfg_.num_moe_layers, E, moe_layer_indices, store_include_mtp, err) !=
                num_slots) {
            if (err.empty())
                err = "init_store(all-vram): failed to index expert tensors";
            return false;
        }
        std::vector<uint32_t> order(num_slots);
        for (uint32_t i = 0; i < num_slots; ++i)
            order[i] = i;
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            const auto& la = idx_helper.location(a);
            const auto& lb = idx_helper.location(b);
            if (la.w1_nib.shard_index != lb.w1_nib.shard_index)
                return la.w1_nib.shard_index < lb.w1_nib.shard_index;
            return la.w1_nib.file_offset < lb.w1_nib.file_offset;
        });
        for (uint32_t id : order) {
            if (!read_expert_raw_slot(ar, idx_helper.location(id), layout_, raw.data(), err) ||
                !cuda_copy_h2d(const_cast<uint8_t*>(slots_[id]), raw.data(), layout_.slot_bytes, err))
                return false;
        }
        plan_.host_experts_bytes = 0ull;
    } else if (avail_ram >= full_raw_bytes + (12ull << 30) || full_raw_bytes < (1ull << 30)) {
        // Full 2-tier host store fits comfortably in RAM.
        plan_.host_experts_bytes = full_raw_bytes;
        if (!host_.init(full_raw_bytes, false, err) ||
            !pack_expert_slots(ar, s, host_.host_base(), full_raw_bytes, 4, err))
            return false;
        for (uint32_t id = 0; id < num_slots; ++id) {
            if (slots_[id] && !host_.copy_h2d(const_cast<uint8_t*>(slots_[id]), id * s.slot_bytes, layout_.slot_bytes, err))
                return false;
        }
    } else {
        // Cold-only 2-tier pinned RAM (e.g. 32 GB GPU + 64 GB RAM): load resident directly to VRAM and
        // ONLY cold experts into pinned host RAM — 0 B written to SSD!
        const uint32_t unpinned_active = final_active > pinned_slots ? (final_active - pinned_slots) : 0u;
        const uint32_t lend = dma_ && bulk_wanted ? bulk_slots(std::min(kBulkTokens, max_ctx())) : 0u;
        const bool bulk = lend > 0u && lend <= unpinned_active && lend <= final_active / 4u &&
                          avail_ram >= (final_cold_count + k + lend) * s.slot_bytes + (10ull << 30);
        const uint64_t host_bytes = (final_cold_count + k + (bulk ? lend : 0u)) * s.slot_bytes;
        if (!host_.init(host_bytes, false, err))
            return false;
        cold_index_.assign(num_slots, 0u);
        uint32_t cidx = 0u;
        for (uint32_t id = 0; id < num_slots; ++id) {
            if (!slots_[id])
                cold_index_[id] = cidx++;
        }
        if (bulk)
            lender_.init_host_parking(lend);

        std::vector<uint32_t> moe_layer_indices;
        for (const auto& b : cfg_.blocks)
            if (b.ffn == FfnKind::Moe)
                moe_layer_indices.push_back(b.ffn_checkpoint_index);
        std::vector<std::string> shard_paths;
        for (const auto& sh : ar.shards())
            shard_paths.push_back(sh.path);
        extensa::kit::SafetensorsColdReader idx_helper;
        if (!idx_helper.init(shard_paths, num_slots, cfg_.moe.expert_latent_dim, cfg_.moe.expert_hidden_dim, 1u,
                             false, err) ||
            idx_helper.index_mistral5_archive(ar, cfg_.num_moe_layers, E, moe_layer_indices, store_include_mtp, err) !=
                num_slots) {
            if (err.empty())
                err = "init_store(cold-only): failed to index expert tensors";
            return false;
        }
        std::vector<uint32_t> order(num_slots);
        for (uint32_t i = 0; i < num_slots; ++i)
            order[i] = i;
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            const auto& la = idx_helper.location(a);
            const auto& lb = idx_helper.location(b);
            if (la.w1_nib.shard_index != lb.w1_nib.shard_index)
                return la.w1_nib.shard_index < lb.w1_nib.shard_index;
            return la.w1_nib.file_offset < lb.w1_nib.file_offset;
        });
        std::vector<uint8_t> raw(layout_.slot_bytes);
        for (uint32_t id : order) {
            if (slots_[id]) {
                if (!read_expert_raw_slot(ar, idx_helper.location(id), layout_, raw.data(), err) ||
                    !cuda_copy_h2d(const_cast<uint8_t*>(slots_[id]), raw.data(), layout_.slot_bytes, err))
                    return false;
            } else {
                uint8_t* dst = host_.host_base() + uint64_t(cold_index_[id]) * s.slot_bytes;
                if (!read_expert_raw_slot(ar, idx_helper.location(id), layout_, dst, err))
                    return false;
            }
        }
        plan_.host_experts_bytes = final_cold_count * s.slot_bytes;
    }

    if (!host_.is_pinned() && !std::getenv("EXTENSA_CPU_OFF_ON_FAST_LINK"))
        dma_ = false;
    const uint32_t unpinned_active = final_active > pinned_slots ? (final_active - pinned_slots) : 0u;
    lru_ = dma_ && host_.is_pinned() && !io_base_ && unpinned_active >= 2 * route && final_active < num_slots;
    if (lru_) {
        spare_vram_.resize(k);
        for (uint32_t j = 0; j < k; ++j)
            spare_vram_[j] = stage_ + j * layout_.slot_bytes;
        if (!cold_index_.empty()) {
            spare_host_.resize(k);
            spare_host_base_ = uint32_t(num_slots - final_active);
            for (uint32_t j = 0; j < k; ++j)
                spare_host_[j] = spare_host_base_ + j;
        }
        swaps_.reserve(E);
        victims_.reserve(E);
        lru_policy_.reset(num_slots, final_active);
        lru_policy_.set_pinned_mask(pinned_slot_);
        for (auto id : hot)
            lru_policy_.insert_mru(id);
        warm_profile_out_ = resolved_warm_out;
        const uint32_t tokens = std::min(kBulkTokens, max_ctx());
        const uint32_t pairs = tokens * k;
        const uint32_t max_lend = std::min<uint32_t>(
            unpinned_active, cold_index_.empty() ? final_active / 4 : lender_.host_parking_capacity());
        if (bulk_wanted && tokens >= kBulkMinTokens && bulk_slots(tokens) <= max_lend) {
            const uint64_t entries = bulk_entries_cap(tokens);
            if (!bulk_host_.init(16ull * pairs + 16ull * entries, false, err))
                return false;
            for (auto ev : {&bulk_ready_[0], &bulk_ready_[1], &bulk_done_[0], &bulk_done_[1], &down_done_,
                            &scan_ready_[0], &scan_ready_[1], &scan_done_[0], &scan_done_[1]})
                if (!cuda_event_create_disable_timing(*ev, err))
                    return false;
            bulk_max_ = tokens;
        }
    }
    gpu_route_ = (lru_ || final_active == num_slots) && route < ops::kRouteMailboxWords;
    const char* cpu_miss_env = std::getenv("EXTENSA_M5_DMA_CPU_MISS");
    dma_cpu_miss_ = dma_ && cpu_miss_env && std::atoi(cpu_miss_env) != 0;
    if (gpu_route_ && lru_ && L1Dma::eligible(dma_, dma_cpu_miss_, three_tier_compact_) &&
        l1_dma_requested()) {
        // DFlash2 verifies several rows together, giving more misses and a longer overlap window.
        const auto limit = static_cast<uint32_t>(
            env::parse_env_i64("EXTENSA_M5_L1_DMA_BUDGET", dflash2_active_ ? 6 : 2, 2, L1Dma::capacity));
        l1_.next_block.assign(layers, UINT32_MAX);
        for (uint32_t j = 1; j < cfg_.blocks.size(); ++j) {
            const auto& prev = cfg_.blocks[j - 1];
            const auto& next = cfg_.blocks[j];
            if (prev.ffn == FfnKind::Moe && next.ffn == FfnKind::Moe &&
                prev.moe_index + 1 < cfg_.num_moe_layers && !fully_resident_[prev.moe_index] &&
                !fully_resident_[next.moe_index]) {
                l1_.next_block[prev.moe_index] = j;
                l1_.budget = limit;
            }
        }
        if (l1_.budget) {
            const uint64_t bytes = uint64_t(window_rows()) * cfg_.dim * sizeof(float);
            // Use runtime reserve after sizing the cache so the LRU has the
            // same capacity and starting order on both sides of the toggle.
            std::string alloc_err;
            if (l1_.arena.init(l1_.budget * layout_.slot_bytes + bytes, alloc_err)) {
                for (uint32_t i = 0; i < l1_.budget; ++i)
                    l1_.buffers[i] = static_cast<uint8_t*>(l1_.arena.alloc(layout_.slot_bytes, 1));
                l1_.input = static_cast<float*>(l1_.arena.alloc(bytes, alignof(float)));
                plan_.workspace_vram_bytes += l1_.arena.capacity();
            } else {
                std::fprintf(stderr, "[m5] L-1 DMA disabled, staging allocation failed (%s)\n", alloc_err.c_str());
                l1_.budget = 0;
            }
        }
    }
    if (gpu_route_) {
        const uint32_t words = ops::kRouteMailboxWords + (l1_.budget ? route : 0u);
        if (!mailbox_.init(layers, words, kMaxQueuedRoutes + layers, err))
            return false;
        const char* env = std::getenv("EXTENSA_DECODE_GRAPH");
        const bool wanted = env && *env ? std::atoi(env) != 0 : vram_total >= (23ull << 30);
        graph_ = wanted && vram_total > (12ull << 30) && !serial_;
        verify_graph_ = graph_;
        if (graph_ && !graphs_.init(kMaxGraphBuckets, err))
            return false;
    }
    if ((!dma_ || dma_cpu_miss_) && final_active < num_slots) {
        cpu_.init(0);
        // Guard dummy warmup on host_.host_base() != nullptr (never dereference null in 3-tier mode).
        if (!three_tier_compact_ && host_.host_base() != nullptr) {
            std::fill(misses_.begin(), misses_.begin() + k, host_.host_base());
            cpu_.compute_experts(misses_.data(), layout_.slot_bytes, miss_weights_.data(), k, host_x_.data(),
                                 partial_.data(), 1, layout_.latent_dim, layout_.expert_hidden_dim,
                                 cfg_.squared_relu_tanh_clamp_scale);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Locked Step 2A/2B helpers: Embeddings, Elastic KV Pager, Prefix Cache State
// ---------------------------------------------------------------------------

bool Mistral5Engine::fetch_embed_row(int32_t token_id, uint16_t* dst_bf16, std::string& err) {
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= cfg_.vocab_size || dst_bf16 == nullptr) {
        err = "token outside vocabulary";
        return false;
    }
    if (hot_embed_active_) {
        return hot_embed_.lookup_bf16(static_cast<uint32_t>(token_id), dst_bf16, err);
    }
    const uint64_t d = cfg_.dim;
    if (embedding_.size() < (static_cast<uint64_t>(token_id) + 1ull) * d) {
        err = "embedding table not initialized";
        return false;
    }
    std::memcpy(dst_bf16, embedding_.data() + static_cast<size_t>(token_id) * d,
                static_cast<size_t>(d) * sizeof(uint16_t));
    return true;
}

bool Mistral5Engine::dflash2_fetch_embed_cb(void* ctx, int32_t token_id, uint16_t* dst_bf16) {
    auto* self = static_cast<Mistral5Engine*>(ctx);
    if (!self)
        return false;
    std::string ignored;
    return self->fetch_embed_row(token_id, dst_bf16, ignored);
}

kernels::DsaKvView Mistral5Engine::block_kv_view(const Block& b, uint32_t dsa_index) const noexcept {
    if (kv_pager_active_)
        return kv_pager_.main_kv_view(dsa_index);
    return b.kv;
}

kernels::DsaIdxKvView Mistral5Engine::block_idx_view(const Block& b, uint32_t dsa_index) const noexcept {
    if (kv_pager_active_)
        return kv_pager_.main_idx_view(dsa_index);
    return b.index;
}

kernels::DsaKvView Mistral5Engine::mtp_kv_view() const noexcept {
    if (kv_pager_active_ && kv_pager_.mtp_enabled())
        return kv_pager_.mtp_kv_view();
    return mtp_.kv;
}

kernels::DsaIdxKvView Mistral5Engine::mtp_idx_view() const noexcept {
    if (kv_pager_active_ && kv_pager_.mtp_enabled())
        return kv_pager_.mtp_idx_view();
    return mtp_.index;
}

bool Mistral5Engine::ensure_kv_pages_for(uint32_t needed_tokens, std::string& err) {
    if (!kv_pager_active_)
        return true;
    if (needed_tokens > max_ctx()) {
        err = "requested KV tokens exceed max_ctx";
        return false;
    }
    const uint32_t needed_pages =
        (needed_tokens + Mistral5KvPager::kPageTokens - 1u) / Mistral5KvPager::kPageTokens;
    if (needed_pages <= kv_pager_.allocated_pages())
        return true;
    // Sync stream_ before any page allocation/eviction/NVMe spill so async KV appends and
    // attention reads complete before a cold page is copied D2H, spilled, or unmapped.
    if (!cuda_stream_sync(stream_, err))
        return false;
    const uint32_t written_tokens = static_cast<uint32_t>(history_.size());
    if (!kv_pager_.ensure_pages_for_tokens(needed_tokens, written_tokens, err))
        return false;
    for (size_t j = 0; j < blocks_.size(); ++j) {
        if (cfg_.blocks[j].mixer == SublayerKind::Dsa) {
            const uint32_t di = cfg_.blocks[j].dsa_index;
            blocks_[j].kv = kv_pager_.main_kv_view(di);
            blocks_[j].index = kv_pager_.main_idx_view(di);
        }
    }
    if (kv_pager_.mtp_enabled()) {
        mtp_.kv = kv_pager_.mtp_kv_view();
        mtp_.index = kv_pager_.mtp_idx_view();
    }
    return true;
}

uint8_t* Mistral5Engine::carve_kv_tail_slots(uint32_t num_slots) {
    if (num_slots == 0u || !cache_.base() || layout_.slot_bytes == 0ull)
        return nullptr;
    if (three_tier_compact_) {
        const uint32_t pinned = static_cast<uint32_t>(
            std::count(pinned_slot_.begin(), pinned_slot_.end(), uint8_t{1u}));
        const uint32_t min_floor = pinned + std::max<uint32_t>(2u * cfg_.moe.top_k, 16u);
        uint32_t first_slot = 0u;
        std::vector<uint32_t> evicted;
        // First try non-overlapping tail carving while any deferred post-ingest refill stays intact;
        // only flush (RAM-only, 0 SSD stall) if the tail carve would collide with the vacated prefix.
        if (!tier_mgr_.carve_vram_tail(num_slots, min_floor, first_slot, &evicted)) {
            if (tier_mgr_.vacated_vram_count() > 0u) {
                std::string rerr;
                tier_mgr_.set_refill_ssd_cap_override(0u);
                (void)finish_3tier_bulk_refill(rerr);
                if (!tier_mgr_.carve_vram_tail(num_slots, min_floor, first_slot, &evicted))
                    return nullptr;
            } else {
                return nullptr;
            }
        }
        std::string ignored;
        if (moe_aux_stream_)
            (void)cuda_stream_sync(moe_aux_stream_, ignored);
        if (stream_)
            (void)cuda_stream_sync(stream_, ignored);
        for (uint32_t gid : evicted) {
            if (gid < slots_.size())
                slots_[gid] = nullptr;
        }
        if (!evicted.empty())
            slots_dirty_ = true;
        kv_tail_carved_slots_ = tier_mgr_.carved_tail_slots();
        kv_tail_first_slot_ = first_slot;
        return cache_.base() + static_cast<uint64_t>(first_slot) * layout_.slot_bytes;
    }

    // 2-tier / all-VRAM mode: carve strictly from the pre-reserved tail past active_expert_slots().
    const uint32_t total_slots = static_cast<uint32_t>(cache_.capacity() / layout_.slot_bytes);
    const uint32_t floor_slot = active_expert_slots();
    const uint32_t cur_top = total_slots > kv_tail_carved_slots_ ? (total_slots - kv_tail_carved_slots_) : 0u;
    if (cur_top < floor_slot || num_slots > (cur_top - floor_slot))
        return nullptr;
    const uint32_t first_slot = cur_top - num_slots;
    kv_tail_carved_slots_ += num_slots;
    kv_tail_first_slot_ = first_slot;
    return cache_.base() + static_cast<uint64_t>(first_slot) * layout_.slot_bytes;
}

void Mistral5Engine::reclaim_kv_tail_slots() {
    if (three_tier_compact_) {
        (void)tier_mgr_.reclaim_vram_tail();
        kv_tail_carved_slots_ = 0u;
        kv_tail_first_slot_ = active_expert_slots();
    } else {
        const uint32_t total_slots =
            layout_.slot_bytes ? static_cast<uint32_t>(cache_.capacity() / layout_.slot_bytes) : 0u;
        kv_tail_carved_slots_ = 0u;
        kv_tail_first_slot_ = total_slots;
    }
}

bool Mistral5Engine::capture_gdp_state_host(std::vector<uint8_t>& out_state, std::string& err) {
    const uint64_t state_b = g_.state_floats() * sizeof(float);
    const uint64_t ring_b = g_.conv_state_floats() * sizeof(float);
    const uint64_t total_b = static_cast<uint64_t>(cfg_.num_gdp_layers) * (state_b + ring_b);
    out_state.resize(static_cast<size_t>(total_b));
    if (total_b == 0ull)
        return true;
    if (!cuda_stream_sync(stream_, err))
        return false;
    uint8_t* dst = out_state.data();
    for (uint32_t l = 0u; l < cfg_.num_gdp_layers; ++l) {
        if (!cuda_copy_d2h_async(dst, gdp_states_base_ + l * gdp_state_stride_, state_b, stream_, err))
            return false;
        dst += state_b;
        if (!cuda_copy_d2h_async(dst, gdp_rings_base_ + l * gdp_ring_stride_, ring_b, stream_, err))
            return false;
        dst += ring_b;
    }
    return cuda_stream_sync(stream_, err);
}

bool Mistral5Engine::restore_gdp_state_host(const uint8_t* state, uint64_t bytes, int32_t /*pos*/, std::string& err) {
    dfly2_state_pos_ = -1;
    dfly2_supp_synced_len_ = 0u;
    if (dfly2_active_ && dfly2_)
        dfly2_->reset_supplement();
    const uint64_t state_b = g_.state_floats() * sizeof(float);
    const uint64_t ring_b = g_.conv_state_floats() * sizeof(float);
    const uint64_t total_b = static_cast<uint64_t>(cfg_.num_gdp_layers) * (state_b + ring_b);
    if (bytes != total_b) {
        err = "Mistral5Engine::restore_gdp_state_host: state byte size mismatch";
        return false;
    }
    if (total_b == 0ull)
        return true;
    if (!cuda_stream_sync(stream_, err))
        return false;
    const uint8_t* src = state;
    for (uint32_t l = 0u; l < cfg_.num_gdp_layers; ++l) {
        if (!cuda_copy_h2d_async(gdp_states_base_ + l * gdp_state_stride_, src, state_b, stream_, err))
            return false;
        src += state_b;
        if (!cuda_copy_h2d_async(gdp_rings_base_ + l * gdp_ring_stride_, src, ring_b, stream_, err))
            return false;
        src += ring_b;
    }
    return cuda_stream_sync(stream_, err);
}

bool Mistral5Engine::capture_dflash_ring_host(std::vector<uint8_t>& out_ring, std::string& err) {
    if (!dflash2_active_ || !dflash2_) {
        out_ring.clear();
        return true;
    }
    if (!dflash2_->flush_pending_commit(stream_, err))
        return false;
    return dflash2_->save_ring_checkpoint(out_ring, stream_, err);
}

bool Mistral5Engine::restore_dflash_ring_host(const uint8_t* data, uint64_t bytes, std::string& err) {
    if (!dflash2_active_ || !dflash2_)
        return true;
    if (bytes == 0ull || data == nullptr)
        return dflash2_->reset(stream_, err);
    std::vector<uint8_t> buf(data, data + bytes);
    return dflash2_->restore_ring_checkpoint(buf, stream_, err);
}

bool Mistral5Engine::reset(std::string& err) {
    if (!initialized_ || !stream_) {
        err = "Mistral5Engine is not initialized";
        return false;
    }
    MutationGuard mut_guard(engine_state_, EngineState::Clean);
    if (cpu_pending_) {
        cpu_.wait();
        cpu_pending_ = false;
    }
    if (doorbell_.promote_in_flight && !drain_pending_promotions(err))
        return false;
    if (!cuda_stream_sync(copy_stream_, err) || !cuda_stream_sync(moe_aux_stream_, err) ||
        !cuda_stream_sync(evict_stream_, err))
        return false;
    if (!suffix_req_buf_.empty()) {
        suffix_cache_.record_output(suffix_req_buf_);
        suffix_req_buf_.clear();
        note_suffix_cache_request_completed();
    }
    history_.clear();
    lookup_drafter_.clear();
    shadow_sam_.reset();
    sam_skip_greedy_.reset();
    sam_skip_stoch_.reset();
    adaptive_.reset();
    spec_cost_greedy_.reset_acceptance();
    spec_cost_stoch_.reset_acceptance();
    gated_ = false;
    timed_rounds_ = 0;
    emitted_ = 0.0;
    cost_ = {};
    mtp_anchor_cached_ = false;
    logits_valid_ = false;
    mtp_kv_ring_len_ = 0u;
    mtp_kv_ring_base_pos_ = 0u;
    live_lcp_ = -1;
    radix_lcp_ = -1;
    if (three_tier_compact_) {
        cpu_.clear_warm_list();
        tier_mgr_.cancel_and_drain_l3_lookahead();
        if (tier_mgr_.vacated_vram_count() > 0u) {
            // Keep vacated VRAM prefix parked across reset() so repeated prefill requests (or
            // --max-tokens 1 / prompt switches) reuse the parked slab with ZERO CompactRamArena
            // drain! Any subsequent decode still sees pending_post_ingest_refill_ = true and
            // lazily refills all vacated slots by decode token 2.
            pending_post_ingest_refill_ = true;
            post_ingest_decode_tokens_ = 0u;
        }
    }
    if (dflash2_active_ && dflash2_ && !dflash2_->reset(stream_, err))
        return false;
    dfly2_state_pos_ = -1;
    dfly2_supp_synced_len_ = 0u;
    if (dfly2_active_ && dfly2_ && !dfly2_->reset(stream_, err))
        return false;
    if (cfg_.num_gdp_layers &&
        (!cuda_memset_zero_async(gdp_states_base_, cfg_.num_gdp_layers * gdp_state_stride_ * 4ull, stream_, err) ||
         !cuda_memset_zero_async(gdp_rings_base_, cfg_.num_gdp_layers * gdp_ring_stride_ * 4ull, stream_, err)))
        return false;
    if (kv_pager_active_) {
        if (!cuda_stream_sync(stream_, err) || !kv_pager_.reset(err))
            return false;
        for (size_t j = 0; j < blocks_.size(); ++j) {
            if (cfg_.blocks[j].mixer == SublayerKind::Dsa) {
                const uint32_t di = cfg_.blocks[j].dsa_index;
                blocks_[j].kv = kv_pager_.main_kv_view(di);
                blocks_[j].index = kv_pager_.main_idx_view(di);
            }
        }
        if (kv_pager_.mtp_enabled()) {
            mtp_.kv = kv_pager_.mtp_kv_view();
            mtp_.index = kv_pager_.mtp_idx_view();
        }
    }
    if (cache_adapter_active_)
        cache_adapter_.invalidate_live_kv();
    mut_guard.commit();
    return true;
}

void Mistral5Engine::configure_suffix_cache_persistence(const std::string& path, uint64_t model_fingerprint) {
    suffix_cache_path_ = path;
    suffix_cache_save_interval_ = extensa::kit::CrossRequestSuffixCache::env_save_interval();
    suffix_cache_.set_model_fingerprint(model_fingerprint);
    if (path.empty())
        return;
    std::string err;
    if (suffix_cache_.load_from_file(path, err)) {
        std::fprintf(stderr, "[m5] suffix-cache: loaded %s (recorded=%llu proposals=%llu)\n",
                     path.c_str(),
                     static_cast<unsigned long long>(suffix_cache_.total_recorded()),
                     static_cast<unsigned long long>(suffix_cache_.total_proposals()));
    } else if (!err.empty() && err.find("does not exist") == std::string::npos) {
        std::fprintf(stderr, "[m5] suffix-cache: %s\n", err.c_str());
    }
}

void Mistral5Engine::flush_suffix_cache() {
    if (!suffix_req_buf_.empty()) {
        suffix_cache_.record_output(suffix_req_buf_);
        suffix_req_buf_.clear();
    }
    if (suffix_cache_path_.empty() || !suffix_cache_.is_dirty())
        return;
    std::string err;
    if (!suffix_cache_.save_to_file(suffix_cache_path_, err)) {
        std::fprintf(stderr, "[m5] suffix-cache: save warning: %s\n", err.c_str());
    }
}

int64_t Mistral5Engine::seed_suffix_cache_from_dir(const std::string& dir,
                                                   const extensa::tokenizer::TiktokenTokenizer& tokenizer) {
    std::string err;
    const int64_t n = extensa::kit::seed_suffix_cache_from_directory(suffix_cache_, tokenizer, dir, err);
    if (n < 0) {
        std::fprintf(stderr, "[m5] suffix-cache: seed warning: %s\n", err.c_str());
        return n;
    }
    if (n > 0) {
        std::fprintf(stderr, "[m5] suffix-cache: seeded %lld files from %s\n",
                     static_cast<long long>(n), dir.c_str());
    }
    return n;
}

void Mistral5Engine::note_suffix_cache_request_completed() {
    if (suffix_cache_path_.empty())
        return;
    if (suffix_cache_.note_request_completed(suffix_cache_save_interval_)) {
        flush_suffix_cache();
    }
}

bool Mistral5Engine::configure_prefix_cache(const DiskPrefixCacheOptions& disk_opts,
                                            uint64_t model_fingerprint,
                                            std::string& err) {
    prefix_cache_opts_ = disk_opts;
    if (model_fingerprint != 0ull)
        model_fingerprint_ = model_fingerprint;
    if (!kv_pager_active_)
        return true;

    Mistral5CacheConfig ccfg{};
    ccfg.ram_budget_bytes = prefix_cache_ram_bytes_;
    ccfg.model_fingerprint = model_fingerprint_;
    ccfg.gdp_state_bytes =
        static_cast<uint64_t>(cfg_.num_gdp_layers) * (g_.state_floats() + g_.conv_state_floats()) * sizeof(float);
    ccfg.dflash_ring_bytes = (dflash2_active_ && dflash2_) ? dflash2_->ring_checkpoint_bytes() : 0ull;
    ccfg.gdp_state_fp16 = false;
    ccfg.include_mtp_in_pages = kv_pager_.mtp_enabled();
    ccfg.min_materialize_tokens = (max_ctx() >= 1024u) ? 256u : 4u;
    ccfg.disk_opts = prefix_cache_opts_;

    Mistral5StateOps sops{};
    sops.ctx = this;
    sops.capture_gdp_state = [](void* raw, std::vector<uint8_t>& out, std::string& e) {
        return static_cast<Mistral5Engine*>(raw)->capture_gdp_state_host(out, e);
    };
    sops.restore_gdp_state = [](void* raw, const uint8_t* data, uint64_t bytes, int32_t pos, std::string& e) {
        return static_cast<Mistral5Engine*>(raw)->restore_gdp_state_host(data, bytes, pos, e);
    };
    sops.capture_dflash_ring = [](void* raw, std::vector<uint8_t>& out, std::string& e) {
        return static_cast<Mistral5Engine*>(raw)->capture_dflash_ring_host(out, e);
    };
    sops.restore_dflash_ring = [](void* raw, const uint8_t* data, uint64_t bytes, std::string& e) {
        return static_cast<Mistral5Engine*>(raw)->restore_dflash_ring_host(data, bytes, e);
    };
    // Called by Mistral5CacheAdapter AFTER pager_->reset(); resets live engine state without
    // re-entering kv_pager_.reset() or invalidating cache_adapter_ mid-lookup.
    sops.reset_live_state = [](void* raw, std::string& e) {
        auto* self = static_cast<Mistral5Engine*>(raw);
        if (self->cpu_pending_) {
            self->cpu_.wait();
            self->cpu_pending_ = false;
        }
        if (self->doorbell_.promote_in_flight && !self->drain_pending_promotions(e))
            return false;
        if (!cuda_stream_sync(self->copy_stream_, e) || !cuda_stream_sync(self->moe_aux_stream_, e) ||
            !cuda_stream_sync(self->evict_stream_, e))
            return false;
        self->history_.clear();
        self->lookup_drafter_.clear();
        self->shadow_sam_.reset();
        self->sam_skip_greedy_.reset();
        self->sam_skip_stoch_.reset();
        self->adaptive_.reset();
        self->spec_cost_greedy_.reset_acceptance();
        self->spec_cost_stoch_.reset_acceptance();
        self->mtp_anchor_cached_ = false;
        self->logits_valid_ = false;
        self->mtp_kv_ring_len_ = 0u;
        self->mtp_kv_ring_base_pos_ = 0u;
        if (self->three_tier_compact_) {
            self->cpu_.clear_warm_list();
            self->tier_mgr_.cancel_and_drain_l3_lookahead();
            if (self->tier_mgr_.vacated_vram_count() > 0u) {
                self->pending_post_ingest_refill_ = true;
                self->post_ingest_decode_tokens_ = 0u;
            }
        }
        if (self->dflash2_active_ && self->dflash2_ && !self->dflash2_->reset(self->stream_, e))
            return false;
        self->dfly2_state_pos_ = -1;
        self->dfly2_supp_synced_len_ = 0u;
        if (self->dfly2_active_ && self->dfly2_ && !self->dfly2_->reset(self->stream_, e))
            return false;
        if (self->cfg_.num_gdp_layers &&
            (!cuda_memset_zero_async(self->gdp_states_base_,
                                     self->cfg_.num_gdp_layers * self->gdp_state_stride_ * 4ull, self->stream_, e) ||
             !cuda_memset_zero_async(self->gdp_rings_base_,
                                     self->cfg_.num_gdp_layers * self->gdp_ring_stride_ * 4ull, self->stream_, e)))
            return false;
        return cuda_stream_sync(self->stream_, e);
    };

    if (!cache_adapter_.configure(ccfg, &kv_pager_, sops, err)) {
        cache_adapter_active_ = false;
        return false;
    }
    cache_adapter_active_ = true;
    return true;
}

bool Mistral5Engine::flush_prefix_cache_for_sleep(std::string& err) {
    if (!cache_adapter_active_)
        return true;
    const bool was_clean = (engine_state_ == EngineState::Clean);
    if (was_clean) {
        cache_adapter_.note_live_history(history_);
    } else {
        // Never materialize or persist half-mutated/dirty live GPU state on sleep;
        // still flush previously captured clean RAM checkpoints to disk.
        cache_adapter_.invalidate_live_kv();
    }
    if (!cache_adapter_.flush_for_idle_sleep(err))
        return false;
    // flush_for_idle_sleep() cleared coordinator live_tokens_/live_image_spans_ and bumped the
    // live KV epoch. Reset live engine state when Clean so a live engine (e.g. after RAM guardrail
    // flush or POST /v1/cache/flush) stays in sync with the coordinator, reclaims live KV pages,
    // and can never re-note stale multimodal history_ as pure text on the next request.
    if (was_clean && !reset(err))
        return false;
    return true;
}

const extensa::tokenizer::TiktokenTokenizer* Mistral5Engine::ensure_shadow_tokenizer() {
    if (shadow_tok_)
        return shadow_tok_.get();
    if (shadow_tok_attempted_ || model_dir_.empty())
        return nullptr;
    shadow_tok_attempted_ = true;
    auto tok = std::make_shared<extensa::tokenizer::TiktokenTokenizer>();
    std::string terr;
    if (!tok->load(model_dir_, terr))
        return nullptr;
    shadow_tok_ = std::move(tok);
    if (suffix_enabled_ && !lookup_drafter_.has_vocab_codec()) {
        std::string cerr;
        (void)extensa::kit::attach_tekken_vocab_codec(lookup_drafter_, *shadow_tok_, cerr);
    }
    return shadow_tok_.get();
}
} // namespace extensa::models::mistral5
