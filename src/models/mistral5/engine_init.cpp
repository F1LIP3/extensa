#include "extensa/models/mistral5/engine.hpp"
#include "extensa/models/mistral5/lookup_drafter.hpp"
#include "extensa/models/mistral5/ops_moe_m5.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/core/runtime_config.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <bit>
#include <string_view>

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

}  // namespace

Mistral5Engine::~Mistral5Engine() {
    flush_suffix_cache();
    save_warm_profile();
    if (cpu_pending_)
        cpu_.wait();
    cpu_.shutdown();
    std::string ignored;
    for (auto s : {stream_, moe_aux_stream_, copy_stream_, evict_stream_, scan_stream_})
        if (s)
            cuda_stream_sync(s, ignored);
    graphs_.release();
    mailbox_.release();
    if (head_.q6.blocks)
        gpu::q6_unregister_bitplane(head_.q6.blocks);
    blas_.release();
    for (auto e : {ready_, done_, copied_, evicted_, bulk_ready_[0], bulk_ready_[1], bulk_done_[0], bulk_done_[1],
                   down_done_, scan_ready_[0], scan_ready_[1], scan_done_[0], scan_done_[1]})
        if (e)
            cuda_event_destroy(e);
    for (auto s : {stream_, moe_aux_stream_, copy_stream_, evict_stream_, scan_stream_})
        if (s) {
            gpu::release_q6_dp4a_scratch(s);
            cuda_stream_destroy(s);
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
    uint64_t b = bulk_n_ ? std::min(bulk_n_, kBulkRows) : chunk_, all = bulk_n_ ? bulk_n_ : chunk_;
    uint64_t dim = cfg_.dim, e = m.num_experts, l = m.expert_latent_dim, i = m.expert_hidden_dim;
    uint32_t pairs = all * m.top_k;
    // These outlive a pass, so bulk prefill keeps the regular allocation.
    auto keep = [&]<class T>(T*& p, uint64_t n) {
        if (!bulk_n_)
            reserve(p, n);
    };
    uint32_t qdim = d.n_heads * d.head_dim;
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
        scratch(wy_, gdp_wy_prefill_scratch_bytes(b, g_));
    else
        wy_ = nullptr;
    if (plan_.mtp_enabled) {
        reserve(concat_, 2 * dim);
        reserve(residual_, dim);
        reserve(draft_hidden_, dim);
        keep(last_hidden_, dim);
        keep(mtp_zero_f32_, 1);
        reserve(trunk_, b * dim);
    }
    if (verify_enabled() && !bulk_n_) {
        uint64_t window = window_rows();
        if (!plan_.mtp_enabled)
            reserve(trunk_, b * dim);
        reserve(shortcut_rows_, window * dim);
        reserve(shared_rows_, window * dim);
        reserve(verify_qkv_, window * cfg_.num_gdp_layers * (g_.qkv_channels() + g_.z_dim()));
        reserve(verify_ab_, window * cfg_.num_gdp_layers * 4 * g_.h_v);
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
        scratch(split_, dsa_decode_splitk_workspace_bytes(window_rows(), d.n_heads, kDsaSplits));
        reserve(device_logits_, uint64_t(cfg_.vocab_size) * window_rows());
    }
    reserve(router_, b * e);
    const uint64_t route_cap = std::max<uint64_t>({pairs, kDraftTopK, uint64_t(window_rows()) * kSampleTopK});
    reserve(routes_, route_cap);
    reserve(route_w_, route_cap);
    reserve(latent_, all * l);
    reserve(gpu_, all * l);
    if (deterministic_prefill_)
        reserve(det_acc_, all * l);
    else
        det_acc_ = nullptr;
    reserve(cpu_out_, l);
    reserve(normalized_, b * l);
    reserve(slot_table_, std::max(e, uint64_t(m.top_k) * window_rows()));
    keep(dev_slots_, cfg_.total_routed_slots(true));
    keep(dev_dummy_mail_, ops::kRouteMailboxWords);
    keep(dev_dummy_ctrl_, 2);
    const uint64_t entries = e;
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
        scratch(routing_, ops::routing_plan_scratch_bytes(pairs, e));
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
        !bulk_n_ ? gpu::mxfp4_decode_tc_scratch_bytes(window_rows(), window_rows() * m.top_k, l, i) : 0ull;
    const uint64_t grouped_bytes =
        gpu::mxfp4_grouped_scratch_bytes(all, bulk_n_ ? std::min(pairs, kBulkPairs) : pairs, l, i, grouped_path);
    scratch(experts_, std::max({gpu::mxfp4_decode_scratch_bytes(m.top_k, l, i), decode_tc_bytes, grouped_bytes}));
    keep(stage_, m.top_k * plan_.expert_slot_bytes);
    ws_elements_ = std::max({dim * (g_.qkv_channels() + g_.z_dim()), dim * cfg_.hidden_dim, dim * i, dim * l,
                             dim * qdim, dim * d.indexer_heads * 128, dim * 4096});
    if (bulk_n_ && prefill_fp8_dense_ != PrefillFp8DenseMode::All)
        ws_elements_ = std::max(ws_elements_, dim * (g_.qkv_channels() + 2 * g_.z_dim()));
    reserve(ws_w_, ws_elements_);
    ws_x_elements_ = b * std::max({dim, i, l, uint64_t(cfg_.hidden_dim), uint64_t(qdim), uint64_t(g_.z_dim())});
    reserve(ws_x_, ws_x_elements_);
    reserve(ws_x_sc_, b);
    if (!bulk_n_ && plan_.dense_mode == DenseQuantMode::HybridQ6MxFp8 && dim % 1024 == 0) {
        const uint32_t topk_batch = std::min<uint32_t>(window_rows(), 8u);
        const uint64_t screen_bytes =
            gpu::gemv_q6_lmhead_screen_scratch_bytes(cfg_.vocab_size, dim, window_rows());
        const uint64_t topk_bytes =
            gpu::gemv_q6_lmhead_topk_scratch_bytes(dim, topk_batch, kSampleTopK);
        scratch(screen_, std::max(screen_bytes, topk_bytes));
    }
    if (!bulk_n_ && plan_.mtp_enabled && plan_.dense_mode == DenseQuantMode::HybridQ6MxFp8 && dim % 1024 == 0)
        scratch(draft_topk_, gpu::gemv_q6_lmhead_topk_scratch_bytes(dim, 1, kDraftTopK));
    if (!bulk_n_ && gpu::m5_q2_lmhead_enabled() && dim % 32 == 0) {
        const uint32_t q2_batch = std::min<uint32_t>(window_rows(), kQ2LmheadMaxBatch);
        const uint32_t q2_max_cand = std::min<uint32_t>(kQ2LmheadMaxCand, cfg_.vocab_size);
        scratch(q2_ws_, gpu::q2_lmhead_pipeline_scratch_bytes(dim, cfg_.vocab_size, q2_batch, q2_max_cand));
    }
    if (!bulk_n_ && dim % 32 == 0) {
        const uint32_t q8_b = std::min<uint32_t>(window_rows(), 8u);
        const uint64_t q8_bytes = gpu::q8_1_vec_total_bytes(q8_b, dim, false);
        scratch(x_q8_buf_, q8_bytes);
        scratch(route_x_q8_buf_, q8_bytes);
    } else {
        x_q8_buf_ = route_x_q8_buf_ = nullptr;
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
            scratch(rows.wy, gdp_wy_prefill_scratch_bytes(b, g_, kBulkRows));
        }
    if (bulk_n_ && cfg_.dsa.fp8_kv_cache)
        reserve(kv_ws_, max_ctx());
    if (bulk_n_)
        reserve(bulk_stage_, 2 * kBulkStage * plan_.expert_slot_bytes);
    return binder.bytes();
}

bool Mistral5Engine::init(const std::string& dir, const EngineOptions& opts, std::string& err) {
    // Lazy loading synchronizes the device at a kernel's first launch. That deadlocks against a routing kernel
    // that waits for the host, so load everything up front. CUDA reads this once, when it starts.
    compat::set_env("CUDA_MODULE_LOADING", "EAGER");
    SafeTensorsArchive ar;
    WeightMap refs;
    if (stream_) {
        err = "engine is already initialized";
        return false;
    }
    if (!load_config(dir, cfg_, err) || !ar.open(dir, err))
        return false;
    auto inventory = validate_checkpoint_tensors(ar, cfg_);
    if (!inventory.ok()) {
        err = inventory.problems.empty() ? "invalid checkpoint" : inventory.problems.front();
        return false;
    }
    if (!build_weight_map(ar, cfg_, refs, err))
        return false;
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
    Mistral5LoraAdapter adapter;
    if (!opts.lora_dir.empty() && !adapter.load(opts.lora_dir, opts.lora_scale, err, opts.lora_partial, &c))
        return false;
    DeviceInfo dev;
    if (!query_device_info(0, dev, err))
        return false;
    gpu::cache_decode_grid_hint();
    if (!cuda_stream_create(stream_, err, -1) ||
        !cuda_stream_create(moe_aux_stream_, err) || !cuda_stream_create(copy_stream_, err) ||
        !cuda_stream_create(evict_stream_, err) || !cuda_stream_create(scan_stream_, err, -1) || !cuda_event_create_disable_timing(copied_, err) ||
        !cuda_event_create_disable_timing(evicted_, err) ||
        !cuda_event_create_disable_timing(ready_, err) || !cuda_event_create_disable_timing(done_, err) ||
        !blas_.init(stream_, err) || !query_vram_usage(dev.vram_free_bytes, dev.vram_total_bytes, err))
        return false;
    if (!std::getenv("EXTENSA_CPU_OFF_ON_FAST_LINK") && dev.cc_major == 12 &&
        dev.pcie_gen >= 5 && dev.pcie_width >= 16 && opts.expert_store.mode == ExpertStoreMode::Ram)
        dma_ = true;
    // Trade a little expert cache for not expanding every up projection on every token.
    expand_up_ = dev.vram_total_bytes >= (23ull << 30);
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
    MemoryPlanOptions o;
    o.ctx_tokens = opts.ctx_tokens;
    o.dense_mode = opts.dense_mode;
    o.gdp_state_fp16 = false;
    o.host_ram_bytes = query_host_mem_available();
    o.vram_headroom_bytes = opts.headroom_bytes;
    automatic_ = !opts.draft_k;
    uint32_t depth =
        opts.draft_k.value_or(std::min(c.mtp.depth, drafter_.default_depth_for_vram(dev.vram_total_bytes)));
    if (depth == UINT32_MAX && c.mtp.depth)
        depth = std::min(c.mtp.depth, drafter_.default_depth_for_vram(dev.vram_total_bytes));
    if (depth && (c.mtp.n_layers != 1 || depth > c.mtp.depth || c.mtp.indexer_dim != 128 || !c.mtp.topk ||
                  !c.mtp.indexer_heads || c.mtp.fp8_kv_cache)) {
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
    o.enable_mtp = depth > 0;
    for (;;) {
        suffix_enabled_ = (suffix_env && *suffix_env) ? suffix_wanted : (o.enable_mtp || suffix_wanted);
        plan_ = compute_memory_plan(c, dev, o);
        auto& p = plan_;
        if (opts.expert_store.mode == ExpertStoreMode::Mmap)
            p.host_tier = HostExpertTier::ThreeTierMmapNvme;
        chunk_ = std::min({std::max(opts.chunk_tokens, window_rows()), max_ctx(), 256u});
        // Budget the exact BF16 router even in all-MXFP8 mode, and the FP32
        // versions of small weights consumed by the recurrent and residual kernels.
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
                           : select_dense_format(eff_mode, t.role, t.cols, t.has_qscale);
            (t.mtp ? p.mtp_dense_vram_bytes : p.dense_vram_bytes) +=
                (dense_format_bytes(fmt, t.rows, t.cols) + 255) & ~255ull;
            if (expand_up_ && fmt != DenseFormat::Bf16 &&
                std::string_view(t.name).ends_with(".routed_expert_up_proj.weight")) {
                (t.mtp ? p.mtp_dense_vram_bytes : p.dense_vram_bytes) +=
                    (dense_format_bytes(DenseFormat::Bf16, t.rows, t.cols) + 255) & ~255ull;
            }
        }
        if (gpu::m5_q2_lmhead_enabled() && c.dim % 32 == 0)
            p.dense_vram_bytes += q2_lmhead_arena_bytes(c.vocab_size, c.dim);
        p.workspace_vram_bytes =
            workspace(nullptr) + 2 * p.kv_pages * sizeof(uint8_t*) + 4096 + 512ull * c.num_blocks();
        if (p.fixed_vram_bytes() <= dev.vram_free_bytes)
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
    if (verify_enabled())
        recent_.reserve(max_ctx() + 4);
    if (suffix_enabled_ && !lookup_drafter_.has_vocab_codec()) {
        std::string codec_err;
        (void)extensa::kit::attach_tekken_vocab_codec(lookup_drafter_, dir, codec_err);
    }
    suffix_cache_.cache_env_setting();
    {
        const std::string env_path = extensa::kit::CrossRequestSuffixCache::env_cache_path();
        if (!env_path.empty() && suffix_cache_path_.empty()) {
            suffix_cache_path_ = env_path;
            suffix_cache_save_interval_ = extensa::kit::CrossRequestSuffixCache::env_save_interval();
        }
    }
    p.expert_cache_slots = std::min<uint64_t>(
        {opts.cache_slots, p.total_expert_slots, (dev.vram_free_bytes - p.fixed_vram_bytes()) / p.expert_slot_bytes});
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
    history_.reserve(max_ctx());
    input_.resize(chunk_ * c.dim);
    order_.resize(c.vocab_size);
    logits_.resize(c.vocab_size);
    ids_.resize(chunk_ * m.top_k);
    weights_.resize(m.top_k);
    host_x_.resize(m.expert_latent_dim);
    partial_.resize(host_x_.size());
    table_.resize(m.num_experts);
    misses_.resize(m.top_k);
    missing_.resize(ids_.size());
    miss_weights_.resize(m.top_k);
    cold_.resize(size_t(m.top_k) * window_rows());
    requests_.resize(m.top_k);
    topk_ids_.resize(size_t(window_rows()) * kSampleTopK);
    topk_vals_.resize(size_t(window_rows()) * kSampleTopK);
    if (gpu::q6_dp4a_enabled()) {
        const uint32_t q8_b = std::min<uint32_t>(window_rows(), 8u);
        const uint32_t max_q6_cols = std::max(
            {c.dim, c.hidden_dim, m.expert_hidden_dim, c.dsa.n_heads * c.dsa.head_dim, g_.z_dim(), 2u * c.dim});
        if (!gpu::ensure_q6_dp4a_scratch(stream_, q8_b, max_q6_cols, err) ||
            !gpu::ensure_q6_dp4a_scratch(moe_aux_stream_, q8_b, c.dim, err))
            return false;
    }
    if (!load_weights(ar, refs, adapter, err) || !adapter.verify_all_applied(err) || !cuda_sync(err) ||
        !kernels::dsa_gvr_init_scratch(err) || !init_store(ar, dir, opts, err))
        return false;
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
    return reset(err);
}

bool Mistral5Engine::load_weights(const SafeTensorsArchive& ar, const WeightMap& r, Mistral5LoraAdapter& adapter,
                                  std::string& err) {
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
        if (!load_bf16_tensor(ar, *t, v, err))
            return false;
        if (!targeted(t))
            return true;
        std::vector<float> fp;
        if (t->shape.size() != 2 || !adapter.merge_to_fp32(t->name, v, t->shape[0], t->shape[1], fp, err))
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
        return load_f32_tensor(ar, *t, v, err) && upload(v, p);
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
    auto pack = [&](HostDenseMatrix& src, Matrix& w, std::span<const float> merged = {}) {
        auto rows = w.rows = src.rows, cols = w.cols = src.cols;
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
        auto data = static_cast<uint8_t*>(arena_.alloc(dense_format_bytes(src.format, rows, cols)));
        if (src.format == DenseFormat::MxFp8) {
            w.mx = {data, data + uint64_t(rows) * cols, rows, cols};
            if (!merged.empty()) {
                Mistral5MxFp8Matrix mx;
                if (!pack_merged_mxfp8(merged, rows, cols, mx, err) ||
                    !cuda_copy_h2d(data, mx.e4m3.data(), mx.e4m3.size(), err) ||
                    !cuda_copy_h2d(w.mx.scales, mx.ue8m0.data(), mx.ue8m0.size(), err))
                    return false;
            } else if (!src.needs_gpu_quant) {
                return cuda_copy_h2d(data, src.e4m3.data(), src.e4m3.size(), err) &&
                       cuda_copy_h2d(w.mx.scales, src.ue8m0.data(), src.ue8m0.size(), err);
            }
        } else
            w.q6 = {data, reinterpret_cast<float*>(data + uint64_t(rows) * (cols / 1024) * 800), rows, cols};
        if (!merged.empty()) {
            if (w.q6.blocks) {
                std::vector<uint8_t> blocks;
                std::vector<float> scales;
                if (!pack_merged_q6(merged, rows, cols, blocks, scales, err) ||
                    !cuda_copy_h2d(data, blocks.data(), blocks.size(), err) ||
                    !cuda_copy_h2d(w.q6.row_scales, scales.data(), rows * sizeof(float), err))
                    return false;
            }
            if (pack_q2) {
                alloc_q2(w.q2, rows, cols);
                std::vector<uint16_t> tile_bf16;
                for (uint64_t row = 0; row < rows;) {
                    uint32_t n = std::min<uint64_t>(rows - row, ws_elements_ / cols);
                    tile_bf16.resize(size_t(n) * cols);
                    std::transform(merged.begin() + row * cols, merged.begin() + (row + n) * cols, tile_bf16.begin(),
                                   round_bf16);
                    if (!n || !cuda_copy_h2d(ws_w_, tile_bf16.data(), 2ull * n * cols, err))
                        return false;
                    gpu::Q2LmheadMatrix slice{w.q2.codes + row * (cols >> 2), w.q2.group_scales + row * (cols >> 5),
                                              w.q2.group_mins + row * (cols >> 5), w.q2.row_scales + row, n, cols};
                    if (!gpu::pack_bf16_to_q2_32(ws_w_, slice, gpu::Q2PackMode::AsymZeroPoint, nullptr, err))
                        return false;
                    row += n;
                }
            }
            return true;
        }
        if (pack_q2)
            alloc_q2(w.q2, rows, cols);
        // Tile the vocabulary matrix to avoid a second full BF16 head in VRAM.
        for (uint64_t row = 0; row < rows;) {
            uint32_t n = std::min<uint64_t>(rows - row, ws_elements_ / cols);
            if (!n || !cuda_copy_h2d(ws_w_, src.bf16.data() + row * cols, 2ull * n * cols, err))
                return false;
            if (w.mx.data) {
                if (!gpu::quantize_bf16_to_mxfp8_block32(ws_w_, data + row * cols, w.mx.scales + row * cols / 32, n,
                                                         cols, err))
                    return false;
            } else if (!gpu::quantize_bf16_to_q6_32(ws_w_, data + row * w.q6.row_bytes(), w.q6.row_scales + row, n,
                                                    cols, err))
                return false;
            if (pack_q2) {
                gpu::Q2LmheadMatrix slice{w.q2.codes + row * (cols >> 2), w.q2.group_scales + row * (cols >> 5),
                                          w.q2.group_mins + row * (cols >> 5), w.q2.row_scales + row, n, cols};
                if (!gpu::pack_bf16_to_q2_32(ws_w_, slice, gpu::Q2PackMode::AsymZeroPoint, nullptr, err))
                    return false;
            }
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
            // Keep the checkpoint format decision, but never read its stale scales.
            h.rows = src.weight->shape[0];
            h.cols = src.weight->shape[1];
            h.format = select_dense_format(eff_mode, DenseRole::Projection, h.cols, src.qscale != nullptr);
            std::vector<float> fp;
            return load_bf16_tensor(ar, *src.weight, h.bf16, err) &&
                   adapter.merge_to_fp32(src.weight->name, h.bf16, h.rows, h.cols, fp, err) &&
                   adapter.was_merged(src.weight->name) && pack(h, w, fp);
        }
        return load_dense_matrix(ar, src, DenseRole::Projection, eff_mode, DynamicQuantSite::Gpu, h, err) &&
               pack(h, w);
    };
    auto connection = [&](const ConnectionRefs& src, const TensorInfo* norm, Connection& dst) {
        return floats(src.read_logit, dst.read) && floats(src.write_logit, dst.write) &&
               floats(src.retention_logit, dst.retention) && floats(norm, dst.norm);
    };
    if (!load_exact(r.tok_embeddings, embedding_) || !matrix(r.lm_head, head_) || !floats(r.readout_logit, readout_) ||
        !floats(r.final_norm, final_norm_))
        return false;
    // GPU quantization runs on the default stream, which does not order kernels on stream_.
    if (head_.q6.blocks && gpu::screened_lmhead_enabled() &&
        (!cuda_sync(err) || !gpu::q6_repack_bitplane_inplace(head_.q6, stream_, err)))
        return false;
    auto pages = [&](uint64_t stride, uint8_t**& dst) {
        std::vector<uint8_t*> ptrs(plan_.kv_pages);
        for (auto& p : ptrs)
            p = static_cast<uint8_t*>(arena_.alloc(stride * cfg_.num_dsa_layers));
        return upload(ptrs, dst);
    };
    uint8_t **kv = nullptr, **idx = nullptr;
    auto ks =
        kKvPageTokens * (cfg_.dsa.fp8_kv_cache ? cfg_.dsa_fp8_kv_bytes_per_tok() : cfg_.dsa_bf16_kv_bytes_per_tok());
    auto is = kKvPageTokens * cfg_.dsa_idx_k_bytes_per_tok();
    if (cfg_.num_dsa_layers && (!pages(ks, kv) || !pages(is, idx)))
        return false;
    auto load_dsa = [&](const DsaRefs& d, Block& b) {
        return matrix(d.wq, b.wq) && matrix(d.wk, b.wk) && matrix(d.wv, b.wv) && matrix(d.wo, b.wo) &&
               matrix(d.idx_wq_b, b.iq) && matrix(d.idx_wk, b.ik) && exact(d.idx_weights_proj, b.idx_weights) &&
               floats(d.idx_q_norm_weight, b.qgamma) && floats(d.idx_q_norm_bias, b.qbias) &&
               floats(d.idx_k_norm_weight, b.kgamma) && floats(d.idx_k_norm_bias, b.kbias);
    };
    // Same values the epilogue would otherwise expand per token.
    auto expand_up = [&](Block& b) {
        if (!expand_up_ || b.up.bf)
            return true;
        b.up_exact = static_cast<uint16_t*>(arena_.alloc(2ull * b.up.rows * b.up.cols));
        return cuda_sync(err) &&
               (b.up.mx.data ? blas_.dequant_mxfp8_to_bf16(b.up.mx, b.up_exact, stream_, err)
                             : blas_.dequant_q6_to_bf16(b.up.q6, b.up_exact, stream_, err)) &&
               cuda_stream_sync(stream_, err);
    };
    auto load_moe = [&](const MoeRefs& m, Block& b) {
        return matrix(m.shared_w1, b.w1) && matrix(m.shared_w2, b.w2) && matrix(m.down_proj, b.down) &&
               matrix(m.up_proj, b.up) && expand_up(b) && exact(m.gate.weight, b.gate) && exact(m.routed_expert_norm, b.latent_norm) &&
               floats(m.router_biases, b.bias);
    };
    if (plan_.mtp_enabled) {
        const auto& layer = r.mtp_layers.front();
        mtp_.kv.format = DsaKvFormat::Bf16_1024;
        mtp_.kv.contiguous = static_cast<uint8_t*>(arena_.alloc(sizeof(DsaBf16KvRow) * max_ctx()));
        mtp_.index.contiguous = static_cast<uint8_t*>(arena_.alloc(sizeof(DsaIdxKRow) * max_ctx()));
        if (!matrix(r.mtp_linear, mtp_linear_) || !floats(r.mtp_norm_e, norm_e_) || !floats(r.mtp_norm_h, norm_h_) ||
            !floats(r.mtp_norm, mtp_norm_) || !floats(layer.attention_norm, mtp_.mix.norm) ||
            !floats(layer.ffn_norm, mtp_.ffn.norm) || !load_dsa(layer.dsa, mtp_) || !load_moe(layer.moe, mtp_) ||
            (cfg_.mtp.shortcut_moe && !floats(layer.moe.shortcut_pre_norm, mtp_.pre_norm)))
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
    for (uint32_t j = 0; j < blocks_.size(); j++) {
        auto& b = blocks_[j];
        auto& ref = r.blocks[j];
        auto& desc = cfg_.blocks[j];
        if (!connection(ref.mixer_connection, ref.mixer_norm, b.mix))
            return false;
        if (desc.mixer == SublayerKind::Gdp) {
            GdpHostWeights h;
            const auto& gd = ref.gdp;
            if (!load_gdp_host(ar, cfg_, gd, plan_.dense_mode, DynamicQuantSite::Gpu, h, err))
                return false;
            std::vector<float> fused;
            auto patch = [&](const TensorInfo* t, uint32_t row, uint32_t heads, uint32_t updates,
                             bool exact_weight = false) {
                if (!targeted(t))
                    return true;
                std::vector<uint16_t> base;
                std::vector<float> merged;
                if (!load_bf16_tensor(ar, *t, base, err) ||
                    !adapter.merge_to_fp32(t->name, base, t->shape[0], cfg_.dim, merged, err))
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
            b.kv = {nullptr,
                    kv,
                    ks,
                    desc.dsa_index,
                    10,
                    kKvPageTokens - 1,
                    cfg_.dsa.fp8_kv_cache ? DsaKvFormat::Fp8_528 : DsaKvFormat::Bf16_1024};
            b.index = {nullptr, idx, is, desc.dsa_index, 10, kKvPageTokens - 1};
            if (!load_dsa(d, b))
                return false;
        }
        if (desc.ffn == FfnKind::None)
            continue;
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
    }
    if (cfg_.num_gdp_layers &&
        (!upload(gdp_conv_ptrs, gdp_conv_ptrs_) || !upload(gdp_alog_ptrs, gdp_alog_ptrs_) ||
         !upload(gdp_dt_ptrs, gdp_dt_ptrs_)))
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
    std::vector<uint32_t> warm, hot;
    hot.reserve(target);
    extensa::kit::WarmProfileV2::Loaded loaded;
    if (!profile.empty() &&
        extensa::kit::WarmProfileV2::load(profile, cfg_.total_routed_slots(true), loaded)) {
        warm = std::move(loaded.lru_order);
    }
    // Keep the most recent valid unpinned IDs. A damaged profile can only cost speed.
    for (size_t j = warm.size(); j-- && hot.size() < target;)
        if (warm[j] < num_slots && !seen[warm[j]]) {
            seen[warm[j]] = 1;
            hot.push_back(warm[j]);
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
    if (!lru_ || warm_profile_out_.empty())
        return;
    std::vector<uint32_t> order;
    lru_policy_.dump_lru_order(order);
    std::string werr;
    if (!extensa::kit::WarmProfileV2::save_atomic_m5lw(warm_profile_out_, order, werr)) {
        std::fprintf(stderr, "[m5] could not save warm expert profile: %s\n", warm_profile_out_.c_str());
    }
}

bool Mistral5Engine::init_store(const SafeTensorsArchive& ar, const std::string& dir, const EngineOptions& opts,
                                std::string& err) {
    const uint32_t layers = cfg_.num_moe_layers + unsigned(plan_.mtp_enabled && cfg_.mtp.is_moe);
    if (!layers)
        return true;
    const char* bulk_env = std::getenv("EXTENSA_M5_BULK_PREFILL");
    const bool bulk_wanted = !bulk_env || !*bulk_env || std::atoi(bulk_env) != 0;
    ExpertStoreSpec s;
    if (!store_spec(ar, cfg_, plan_.mtp_enabled, s, err))
        return false;
    plan_.host_experts_bytes = s.payload_bytes();
    const bool prefer_mmap_store =
        plan_.host_tier == HostExpertTier::ThreeTierMmapNvme ||
        (s.payload_bytes() >= (4ull << 30) && query_host_mem_available() < s.payload_bytes() + (16ull << 30));
    std::string path;
    if (prefer_mmap_store) {
        plan_.host_tier = HostExpertTier::ThreeTierMmapNvme;
        uint64_t fp;
        if (!expert_store_fingerprint(s, fp, err))
            return false;
        path = opts.expert_store.path.empty() ? expert_store_default_path(dir, fp) : opts.expert_store.path;
        std::string why;
        if (!expert_store_is_valid(path, s, fp, why)) {
            // MTP experts are appended after the trunk. Validate the entire
            // existing store before using its prefix for --no-mtp.
            ExpertStoreSpec full;
            uint64_t full_fp;
            std::string ignored;
            const bool prefix = !plan_.mtp_enabled && cfg_.mtp.n_layers == 1 &&
                                store_spec(ar, cfg_, true, full, ignored) &&
                                expert_store_fingerprint(full, full_fp, ignored) &&
                                expert_store_is_valid(path, full, full_fp, why);
            if (!prefix && !expert_store_build(path, s, fp, 4, err))
                return false;
        }
        if (!host_.init_file_backed(path, kExpertStoreHeaderBytes, s.payload_bytes(), MapAdvice::Random, err) ||
            !io_.init({path}, 32, true, err) || !io_buffer_.init(cfg_.moe.top_k * s.slot_bytes + 4096, false, err))
            return false;
        io_base_ =
            reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(io_buffer_.host_base()) + 4095) & ~uintptr_t(4095));
    } else if (!host_.init(s.payload_bytes(), false, err) ||
               !pack_expert_slots(ar, s, host_.host_base(), s.payload_bytes(), 4, err))
        return false;
    // The plan predates CUDA, cuBLAS and MTP runtime allocations. Size the cache to what is really left.
    uint64_t vram_free = 0, vram_total = 0;
    if (!query_vram_usage(vram_free, vram_total, err))
        return false;
    // CUDA graphs and cuBLAS allocate during the first tokens.
    const uint64_t runtime = vram_total < (23ull << 30) ? 0 : (64ull << 20);
    const uint64_t usable = vram_free - std::min(vram_free, opts.headroom_bytes + runtime);
    if (plan_.expert_cache_vram_bytes > usable) {
        plan_.expert_cache_slots = usable / plan_.expert_slot_bytes;
        plan_.expert_cache_vram_bytes = plan_.expert_cache_slots * plan_.expert_slot_bytes;
    }
    if (active_expert_slots() && !cache_.init(plan_.expert_cache_vram_bytes, err))
        return false;
    slots_.resize(s.num_slots);
    const uint32_t E = cfg_.moe.num_experts;
    const uint32_t k = cfg_.moe.top_k;
    const uint32_t active = active_expert_slots();
    // One layer of a verify window can use this many experts, and none of them may be evicted meanwhile.
    const uint32_t route = k * window_rows();
    fully_resident_.assign(layers, 0u);
    pinned_slot_.assign(s.num_slots, 0u);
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
    if (active == s.num_slots) {
        for (uint32_t l = 0; l < layers; ++l)
            pin_layer(l);
    } else if (E > 0 && active > 0) {
        // Reserve enough evictable slots so LRU never starves or evicts experts active in one verify/prefill layer.
        const uint32_t min_evictable = std::max<uint32_t>(2u * route, E);
        const uint32_t max_pinnable = active > min_evictable ? active - min_evictable : 0u;
        // Permanently pin all experts of the MTP layer (layer = cfg_.num_moe_layers) when enabled and slots >= 4096.
        const char* pin_mtp_env = std::getenv("EXTENSA_M5_PIN_MTP_EXPERTS");
        const bool pin_mtp_wanted =
            (pin_mtp_env && *pin_mtp_env) ? (std::atoi(pin_mtp_env) != 0) : (active >= 4096u);
        if (pin_mtp_wanted && plan_.mtp_enabled && cfg_.mtp.is_moe && cfg_.num_moe_layers < layers &&
            pinned_slots + E <= max_pinnable) {
            pin_layer(cfg_.num_moe_layers);
        }
        // Pin early trunk MoE layers (0..N-1): auto up to 2 on 24+ GiB DMA hosts with >= 8000 slots
        // while keeping >= 260 slots/layer for the remaining unpinned layers. Explicit value overrides (0 disables).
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
        } else if (dma_ && vram_total >= (23ull << 30) && active >= kAutoEarlyMinSlots) {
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
    // Allocate unpinned (LRU-managed) experts at the start of cache_ and permanently pinned layers at the end,
    // so bulk prefill's lend_slots() borrows only unpinned slots and never disturbs pinned layers.
    const auto hot = initial_hot_set(s.num_slots, layers, opts.warm_profile_in);
    for (auto id : hot) {
        auto dst = static_cast<uint8_t*>(cache_.alloc(layout_.slot_bytes, 1));
        if (!io_base_ && !host_.copy_h2d(dst, id * s.slot_bytes, layout_.slot_bytes, err))
            return false;
        slots_[id] = dst;
    }
    for (uint32_t id = 0; id < s.num_slots; ++id) {
        if (!pinned_slot_[id])
            continue;
        auto dst = static_cast<uint8_t*>(cache_.alloc(layout_.slot_bytes, 1));
        if (!io_base_ && !host_.copy_h2d(dst, id * s.slot_bytes, layout_.slot_bytes, err))
            return false;
        slots_[id] = dst;
    }
    if (io_base_) {
        // Read in file order. Reuse the aligned decode staging area only after
        // the synchronous VRAM copies for the previous batch have completed.
        std::vector<uint32_t> ids(requests_.size());
        auto load = [&](bool resident) {
            uint32_t count = 0, index = 0;
            for (uint32_t id = 0; id < s.num_slots; ++id) {
                if (bool(slots_[id]) == resident) {
                    auto dst = resident ? io_base_ + count * s.slot_bytes : host_.host_base() + index * s.slot_bytes;
                    if (!resident)
                        cold_index_[id] = index++;
                    ids[count] = id;
                    requests_[count++] = {0, kExpertStoreHeaderBytes + id * s.slot_bytes, uint32_t(s.slot_bytes), dst};
                }
                if (!count || (count < requests_.size() && id + 1 < s.num_slots))
                    continue;
                if (!io_.read_batch(requests_.data(), count, err))
                    return false;
                if (resident)
                    for (uint32_t j = 0; j < count; ++j)
                        if (!cuda_copy_h2d(const_cast<uint8_t*>(slots_[ids[j]]), requests_[j].dst, layout_.slot_bytes, err))
                            return false;
                count = 0;
            }
            return true;
        };
        if (!load(true))
            return false;
        // Respect explicit mmap and keep the disk fallback on small hosts.
        const auto bytes = (s.num_slots - active_expert_slots()) * s.slot_bytes;
        if (opts.expert_store.mode == ExpertStoreMode::Ram && bytes && active_expert_slots() &&
            query_host_mem_available() >= bytes + (16ull << 30)) {
            // Bulk prefill parks the experts it displaces here.
            const uint32_t lend = dma_ && bulk_wanted ? bulk_slots(std::min(kBulkTokens, max_ctx())) : 0;
            const bool bulk = lend && lend <= active_expert_slots() / 4 &&
                              query_host_mem_available() >= bytes + lend * s.slot_bytes + (16ull << 30);
            host_.release();
            // Spare host slots receive evicted experts while the missing ones are still being read.
            if (!host_.init(bytes + (cfg_.moe.top_k + (bulk ? lend : 0)) * s.slot_bytes, false, err))
                return false;
            if (host_.is_pinned() && !(reinterpret_cast<uintptr_t>(host_.host_base()) & 4095)) {
                cold_index_.resize(s.num_slots);
                if (bulk)
                    lender_.init_host_parking(lend);
                if (!load(false))
                    return false;
                io_.close();
                io_buffer_.release();
                io_base_ = nullptr;
                plan_.host_experts_bytes = bytes;
                plan_.host_tier = HostExpertTier::TwoTierRamPinned;
            } else {
                host_.release();
                if (!host_.init_file_backed(path, kExpertStoreHeaderBytes, s.payload_bytes(), MapAdvice::Random, err))
                    return false;
            }
        }
    }
    if (!host_.is_pinned() && !std::getenv("EXTENSA_CPU_OFF_ON_FAST_LINK"))
        dma_ = false;
    const uint32_t unpinned_active = active > pinned_slots ? active - pinned_slots : 0u;
    lru_ = dma_ && host_.is_pinned() && !io_base_ && unpinned_active >= 2 * route && active < s.num_slots;
    if (lru_) {
        spare_vram_.resize(k);
        for (uint32_t j = 0; j < k; ++j)
            spare_vram_[j] = stage_ + j * layout_.slot_bytes;
        if (!cold_index_.empty()) {
            spare_host_.resize(k);
            spare_host_base_ = uint32_t(s.num_slots - active);
            for (uint32_t j = 0; j < k; ++j)
                spare_host_[j] = uint32_t(s.num_slots - active) + j;
        }
        swaps_.reserve(cfg_.moe.num_experts);
        victims_.reserve(cfg_.moe.num_experts);
        // Intrusive O(1) circular LRU managed by kit::LruListPolicy (pinned experts excluded).
        lru_policy_.reset(s.num_slots, active);
        lru_policy_.set_pinned_mask(pinned_slot_);
        for (auto id : hot)
            lru_policy_.insert_mru(id);
        warm_profile_out_ = opts.warm_profile_out;
        const uint32_t tokens = std::min(kBulkTokens, max_ctx()), pairs = tokens * k;
        const uint32_t max_lend = std::min<uint32_t>(
            unpinned_active, cold_index_.empty() ? active / 4 : lender_.host_parking_capacity());
        if (bulk_wanted && tokens >= kBulkMinTokens && bulk_slots(tokens) <= max_lend) {
            const uint64_t entries = cfg_.moe.num_experts;
            if (!bulk_host_.init(16ull * pairs + 16ull * entries, false, err))
                return false;
            for (auto e : {&bulk_ready_[0], &bulk_ready_[1], &bulk_done_[0], &bulk_done_[1], &down_done_,
                           &scan_ready_[0], &scan_ready_[1], &scan_done_[0], &scan_done_[1]})
                if (!cuda_event_create_disable_timing(*e, err))
                    return false;
            bulk_max_ = tokens;
        }
    }
    gpu_route_ = (lru_ || active == s.num_slots) && route < ops::kRouteMailboxWords;
    if (gpu_route_) {
        if (!mailbox_.init(layers, ops::kRouteMailboxWords, kMaxQueuedRoutes + layers, err))
            return false;
        // Replay needs the host-free routing above. Small GPUs always stay eager: graphs regressed there.
        const char* env = std::getenv("EXTENSA_DECODE_GRAPH");
        const bool wanted = env && *env ? std::atoi(env) != 0 : vram_total >= (23ull << 30);
        graph_ = wanted && vram_total > (12ull << 30) && !serial_;
        verify_graph_ = graph_;
        if (graph_ && !graphs_.init(kMaxGraphBuckets, err))
            return false;
    }
    // Hybrid cold-miss execution: DMA mode keeps the pinned host store and the VRAM expert
    // cache, but computes cold misses on the CPU pool instead of stalling on PCIe weight DMA.
    const char* cpu_miss_env = std::getenv("EXTENSA_M5_DMA_CPU_MISS");
    dma_cpu_miss_ = dma_ && cpu_miss_env && std::atoi(cpu_miss_env) != 0;
    if ((!dma_ || dma_cpu_miss_) && active_expert_slots() < s.num_slots) {
        cpu_.init(std::min(8u, std::max(1u, std::thread::hardware_concurrency())));
        // Reserve the pool's per-job storage at the maximum decode shape before generation.
        std::fill(misses_.begin(), misses_.end(), host_.host_base());
        cpu_.compute_experts(misses_.data(), layout_.slot_bytes, miss_weights_.data(), cfg_.moe.top_k, host_x_.data(),
                             partial_.data(), 1, layout_.latent_dim, layout_.expert_hidden_dim,
                             cfg_.squared_relu_tanh_clamp_scale);
        if (io_base_ && slots_[0])
            host_.advise_dontneed(0, s.slot_bytes);
    }
    return true;
}

bool Mistral5Engine::reset(std::string& err) {
    if (cpu_pending_) {
        cpu_.wait();
        cpu_pending_ = false;
    }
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
    adaptive_.reset();
    gated_ = false;
    timed_rounds_ = 0;
    emitted_ = 0.0;
    cost_ = {};
    mtp_anchor_cached_ = false;
    logits_valid_ = false;
    if (cfg_.num_gdp_layers &&
        (!cuda_memset_zero_async(gdp_states_base_, cfg_.num_gdp_layers * gdp_state_stride_ * 4ull, stream_, err) ||
         !cuda_memset_zero_async(gdp_rings_base_, cfg_.num_gdp_layers * gdp_ring_stride_ * 4ull, stream_, err)))
        return false;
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
    model_fingerprint_ = model_fingerprint;
    (void)err;
    return true;
}

bool Mistral5Engine::flush_prefix_cache_for_sleep(std::string& err) {
    if (!cache_adapter_active_) return true;
    return cache_adapter_.flush_for_idle_sleep(err);
}
} // namespace extensa::models::mistral5
