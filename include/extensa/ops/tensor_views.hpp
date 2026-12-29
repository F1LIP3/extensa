#pragma once

#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/gemv_q6_batch32.hpp"

#include <cstdint>
#include <string>
#include <type_traits>

namespace extensa::ops {

enum class WeightFormat : uint8_t { Empty = 0, Bf16, Fp8Row, MxFp8, Q6_32, Nvfp4 };

// Non-owning POD tagged weight view (replaces per-model dense matrix unions and dispatch ladders).
struct DenseWeightView {
    WeightFormat format{WeightFormat::Empty};
    uint32_t rows{0};
    uint32_t cols{0};
    union {
        const uint16_t* bf16;
        Fp8Matrix fp8;
        MxFp8Matrix mxfp8;
        Q6Matrix q6;
        Nvfp4Matrix nvfp4;
    };

    DenseWeightView() noexcept : bf16(nullptr) {}

    bool empty() const noexcept { return format == WeightFormat::Empty; }

    static DenseWeightView from_bf16(const uint16_t* p, uint32_t r, uint32_t c) noexcept {
        DenseWeightView v;
        v.format = p ? WeightFormat::Bf16 : WeightFormat::Empty;
        v.rows = r;
        v.cols = c;
        v.bf16 = p;
        return v;
    }

    static DenseWeightView from_fp8(const Fp8Matrix& m) noexcept {
        DenseWeightView v;
        v.format = (m.data || m.bf16_ref) ? WeightFormat::Fp8Row : WeightFormat::Empty;
        v.rows = m.rows;
        v.cols = m.cols;
        v.fp8 = m;
        return v;
    }

    static DenseWeightView from_mxfp8(const MxFp8Matrix& m) noexcept {
        DenseWeightView v;
        v.format = (m.data || m.bf16_ref) ? WeightFormat::MxFp8 : WeightFormat::Empty;
        v.rows = m.rows;
        v.cols = m.cols;
        v.mxfp8 = m;
        return v;
    }

    static DenseWeightView from_q6(const Q6Matrix& m) noexcept {
        DenseWeightView v;
        v.format = (m.blocks || m.bf16_ref) ? WeightFormat::Q6_32 : WeightFormat::Empty;
        v.rows = m.rows;
        v.cols = m.cols;
        v.q6 = m;
        return v;
    }

    static DenseWeightView from_nvfp4(const Nvfp4Matrix& m) noexcept {
        DenseWeightView v;
        v.format = m.data ? WeightFormat::Nvfp4 : WeightFormat::Empty;
        v.rows = m.rows;
        v.cols = m.cols;
        v.nvfp4 = m;
        return v;
    }
};
static_assert(std::is_trivially_copyable_v<DenseWeightView>);

// Unified grouped-MoE route plan view (shared by nvfp4_experts_batch_grouped, mxfp4_experts_*,
// moe_plan_route_batch, and moe_resolve_and_group_slots).
struct MoeRoutePlanView {
    const uint8_t* const* unique_slots{nullptr};  // [max_unique] VRAM slot pointers
    const uint32_t* unique_off{nullptr};          // [max_unique] start index in pair_*
    const uint32_t* unique_cnt{nullptr};          // [max_unique] token count per unique expert
    const uint32_t* pair_tok{nullptr};            // [total_pairs] token index in [0, batch)
    const float* pair_w{nullptr};                 // [total_pairs] routing weight (or nullptr if using pair_pos + topk_w)
    const uint32_t* pair_pos{nullptr};            // [batch * top_k] optional inverse map for zero-atomic router-order reduce
    const uint32_t* num_unique_dev{nullptr};      // optional GPU-computed unique count (CUDA-graph safe)
    uint32_t max_unique{0};
    uint32_t total_pairs{0};
};
static_assert(std::is_trivially_copyable_v<MoeRoutePlanView>);

// Unified NVFP4 expert slot offsets (replaces 7+ separate uint64_t *_off parameters in gemv_nvfp4.hpp).
struct Nvfp4ExpertLayout {
    uint32_t hidden_size{0};
    uint32_t inter_size{0};
    uint64_t gate_data_off{0};
    uint64_t gate_scale_off{0};
    uint64_t up_data_off{0};
    uint64_t up_scale_off{0};
    uint64_t down_data_off{0};
    uint64_t down_scale_off{0};
    uint64_t meta_off{0};
    uint64_t slot_bytes{0};
    float gate_softcap{0.0f};
    float up_softcap{0.0f};
};
static_assert(std::is_trivially_copyable_v<Nvfp4ExpertLayout>);

// Unified decode/verify/prefill dense linear dispatch modes and scratch views.
enum class LinearMode : uint8_t { Decode = 0, VerifyExact = 1, VerifyTcB32 = 2, PrefillBlas = 3 };

struct LinearScratch {
    BlasContext* blas{nullptr};
    uint16_t* w_bf16{nullptr};
    uint16_t* x_bf16{nullptr};
    const Q8_1Vec* x_q8{nullptr};     // optional pre-quantized Q8_1 for zero-SMEM dp4a Q6
    const uint16_t* x_f16{nullptr};   // optional pre-converted FP16
};
static_assert(std::is_trivially_copyable_v<LinearScratch>);

inline bool linear_dispatch(const DenseWeightView& w,
                            const float* x_dev,
                            float* y_dev,
                            uint32_t batch,
                            LinearMode mode,
                            const LinearScratch& sc,
                            void* stream,
                            std::string& err) {
    if (w.empty() || batch == 0) {
        err = "linear_dispatch: empty weight or zero batch";
        return false;
    }

    if (mode == LinearMode::PrefillBlas && batch > 1u) {
        if (!sc.blas || !sc.x_bf16) {
            err = "linear_dispatch(PrefillBlas): requires BlasContext and x_bf16 scratch";
            return false;
        }
        switch (w.format) {
            case WeightFormat::Bf16:
                return sc.blas->gemm_bf16_batch(w.bf16, x_dev, y_dev, batch, w.rows, w.cols, sc.x_bf16, stream, err);
            case WeightFormat::Fp8Row:
                if (!sc.w_bf16) { err = "linear_dispatch(PrefillBlas/Fp8Row): requires w_bf16 scratch"; return false; }
                return sc.blas->gemm_fp8_batch(w.fp8, x_dev, y_dev, batch, sc.w_bf16, sc.x_bf16, stream, err);
            case WeightFormat::MxFp8:
                if (!sc.w_bf16) { err = "linear_dispatch(PrefillBlas/MxFp8): requires w_bf16 scratch"; return false; }
                return sc.blas->gemm_mxfp8_batch(w.mxfp8, x_dev, y_dev, batch, sc.w_bf16, sc.x_bf16, stream, err);
            case WeightFormat::Q6_32:
                if (!sc.w_bf16) { err = "linear_dispatch(PrefillBlas/Q6_32): requires w_bf16 scratch"; return false; }
                return sc.blas->gemm_q6_batch(w.q6, x_dev, y_dev, batch, sc.w_bf16, sc.x_bf16, stream, err);
            case WeightFormat::Nvfp4:
                if (!sc.w_bf16) { err = "linear_dispatch(PrefillBlas/Nvfp4): requires w_bf16 scratch"; return false; }
                return sc.blas->gemm_nvfp4_batch(w.nvfp4, x_dev, y_dev, batch, sc.w_bf16, sc.x_bf16, stream, err);
            case WeightFormat::Empty:
                break;
        }
        err = "linear_dispatch: unsupported weight format";
        return false;
    }

    if (batch == 1u) {
        switch (w.format) {
            case WeightFormat::Bf16:
                return gemv_bf16(w.bf16, x_dev, y_dev, w.rows, w.cols, stream, err);
            case WeightFormat::Fp8Row:
                return gemv_fp8(w.fp8, x_dev, y_dev, stream, err);
            case WeightFormat::MxFp8:
                return gemv_mxfp8(w.mxfp8, x_dev, y_dev, stream, err);
            case WeightFormat::Q6_32:
                if (sc.x_q8 && sc.x_q8->q && w.q6.blocks && !q6_is_bitplane(w.q6) && q6_dp4a_enabled()) {
                    return gemv_q6_dp4a_prequant(w.q6, *sc.x_q8, y_dev, 1u, stream, err);
                }
                return gemv_q6(w.q6, x_dev, y_dev, stream, err);
            case WeightFormat::Nvfp4:
#if defined(EXTENSA_OPS_NVFP4_MOE)
                return gemv_nvfp4(w.nvfp4, x_dev, y_dev, stream, err);
#else
                err = "linear_dispatch(Nvfp4): requires EXTENSA_OPS_NVFP4_MOE";
                return false;
#endif
            case WeightFormat::Empty:
                break;
        }
        err = "linear_dispatch: unsupported weight format";
        return false;
    }

    // Batched decode / verify paths (B >= 2).
#if defined(EXTENSA_OPS_Q6_B32)
    if (mode == LinearMode::VerifyTcB32) {
        if (w.format == WeightFormat::Bf16) {
            return gemv_bf16_verify_tc_b32(w.bf16, x_dev, y_dev, batch, w.rows, w.cols, stream, err);
        }
        if (w.format == WeightFormat::Q6_32) {
            return gemv_q6_verify_tc_b32(w.q6, x_dev, y_dev, batch, stream, err);
        }
    }
#endif

    switch (w.format) {
        case WeightFormat::Bf16:
            return (mode == LinearMode::VerifyExact || mode == LinearMode::VerifyTcB32)
                       ? gemv_bf16_batch_exact(w.bf16, x_dev, y_dev, batch, w.rows, w.cols, stream, err)
                       : gemv_bf16_batch(w.bf16, x_dev, y_dev, batch, w.rows, w.cols, stream, err);
        case WeightFormat::Fp8Row:
            return gemv_fp8_batch(w.fp8, x_dev, y_dev, batch, stream, err);
        case WeightFormat::MxFp8:
            if (w.rows <= 512u && w.cols >= 2048u) {
                for (uint32_t r = 0; r < batch; ++r) {
                    if (!gemv_mxfp8(w.mxfp8, x_dev + static_cast<size_t>(r) * w.cols,
                                    y_dev + static_cast<size_t>(r) * w.rows, stream, err)) {
                        return false;
                    }
                }
                return true;
            }
            return gemv_mxfp8_batch(w.mxfp8, x_dev, y_dev, batch, stream, err);
        case WeightFormat::Q6_32:
            if (mode == LinearMode::VerifyExact || mode == LinearMode::VerifyTcB32) {
                if (sc.x_q8 && sc.x_q8->q && w.q6.blocks && !q6_is_bitplane(w.q6) && q6_dp4a_enabled()) {
                    return gemv_q6_dp4a_prequant(w.q6, *sc.x_q8, y_dev, batch, stream, err);
                }
                return gemv_q6_batch_exact(w.q6, x_dev, y_dev, batch, stream, err);
            }
            return gemv_q6_batch(w.q6, x_dev, y_dev, batch, stream, err, sc.x_f16);
        case WeightFormat::Nvfp4:
#if defined(EXTENSA_OPS_NVFP4_MOE)
            return gemv_nvfp4_batch(w.nvfp4, x_dev, y_dev, batch, stream, err);
#else
            err = "linear_dispatch(Nvfp4): requires EXTENSA_OPS_NVFP4_MOE";
            return false;
#endif
        case WeightFormat::Empty:
            break;
    }
    err = "linear_dispatch: unsupported weight format";
    return false;
}

}  // namespace extensa::ops
