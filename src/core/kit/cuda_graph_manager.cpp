#include "extensa/kit/cuda_graph_manager.hpp"

#include <cstring>

namespace extensa::kit::detail {

bool capture_linear_graph(void* stream, CaptureStepFn fn, void* ctx, void*& out_exec, std::string& err) {
    out_exec = nullptr;
    if (!cuda_stream_begin_capture(stream, err)) return false;

    const bool ok = fn ? fn(ctx, err) : true;
    std::string end_err;
    void* exec = nullptr;
    const bool end_ok = cuda_stream_end_capture_instantiate(stream, exec, end_err);
    if (!ok) {
        cuda_graph_exec_destroy(exec);
        return false;
    }
    if (!end_ok) {
        err = end_err;
        return false;
    }
    out_exec = exec;
    return true;
}

bool capture_conditional_graph(void* stream,
                               CaptureStepFn pre_fn,
                               void* pre_ctx,
                               const uint32_t* branch1_cond_dev,
                               CaptureStepFn b1_true_fn,
                               void* b1_true_ctx,
                               CaptureStepFn b1_false_fn,
                               void* b1_false_ctx,
                               CaptureStepFn mid_fn,
                               void* mid_ctx,
                               const uint32_t* branch2_cond_dev,
                               CaptureStepFn b2_true_fn,
                               void* b2_true_ctx,
                               CaptureStepFn b2_false_fn,
                               void* b2_false_ctx,
                               void*& out_exec,
                               std::string& err) {
    out_exec = nullptr;
    void* graph = nullptr;
    if (!cuda_graph_create(graph, err)) return false;

    auto cleanup_graph = [&]() {
        cuda_graph_destroy(graph);
        graph = nullptr;
    };

    auto capture_segment = [&](void* target_graph, CaptureStepFn fn, void* ctx) -> bool {
        if (fn == nullptr) return true;
        if (!cuda_stream_begin_capture_to_graph(stream, target_graph, err)) return false;
        const bool ok = fn(ctx, err);
        std::string end_err;
        const bool end_ok = cuda_stream_end_capture_to_graph(stream, end_err);
        if (!ok) return false;
        if (!end_ok) {
            err = end_err;
            return false;
        }
        return true;
    };

    if (!capture_segment(graph, pre_fn, pre_ctx)) {
        cleanup_graph();
        return false;
    }

    if (branch1_cond_dev != nullptr) {
        void* true_graph = nullptr;
        void* false_graph = nullptr;
        if (!cuda_graph_add_if_node(graph, branch1_cond_dev, /*want_else=*/true,
                                    true_graph, false_graph, err)) {
            cleanup_graph();
            return false;
        }
        if (!capture_segment(true_graph, b1_true_fn, b1_true_ctx) ||
            !capture_segment(false_graph, b1_false_fn, b1_false_ctx)) {
            cleanup_graph();
            return false;
        }
        if (!capture_segment(graph, mid_fn, mid_ctx)) {
            cleanup_graph();
            return false;
        }
    }

    if (branch2_cond_dev != nullptr && b2_true_fn != nullptr && b2_false_fn != nullptr) {
        void* true_graph = nullptr;
        void* false_graph = nullptr;
        if (!cuda_graph_add_if_node(graph, branch2_cond_dev, /*want_else=*/true,
                                    true_graph, false_graph, err)) {
            cleanup_graph();
            return false;
        }
        if (!capture_segment(true_graph, b2_true_fn, b2_true_ctx) ||
            !capture_segment(false_graph, b2_false_fn, b2_false_ctx)) {
            cleanup_graph();
            return false;
        }
    } else if (b2_true_fn != nullptr) {
        if (!capture_segment(graph, b2_true_fn, b2_true_ctx)) {
            cleanup_graph();
            return false;
        }
    }

    const bool inst_ok = cuda_graph_instantiate(graph, out_exec, err);
    cleanup_graph();
    return inst_ok;
}

bool ParamRingBuffer::init(size_t param_bytes, size_t param_align, std::string& err) {
    release();
    const size_t align = (param_align > 64u) ? param_align : 64u;
    slot_stride_ = static_cast<size_t>(align_up(static_cast<uint64_t>(param_bytes), static_cast<uint64_t>(align)));
    const uint64_t vram_bytes = std::max<uint64_t>(256ull, static_cast<uint64_t>(slot_stride_));
    if (!vram_.init(vram_bytes, err)) return false;

    d_params_ = vram_.alloc(slot_stride_, align);
    void* hp = nullptr;
    if (!cuda_alloc_pinned_small(hp, slot_stride_ * kSlots, err)) {
        vram_.release();
        d_params_ = nullptr;
        return false;
    }
    h_params_ = static_cast<uint8_t*>(hp);
    std::memset(h_params_, 0, slot_stride_ * kSlots);
    ring_idx_ = 0u;

    for (size_t i = 0; i < kSlots; ++i) {
        if (!cuda_event_create_disable_timing(events_[i], err)) {
            release();
            return false;
        }
        recorded_[i] = false;
    }
    if (!cuda_copy_h2d(d_params_, h_params_, param_bytes, err)) {
        release();
        return false;
    }
    use_conditionals_ = cuda_graph_conditionals_supported();
    return true;
}

void ParamRingBuffer::release() {
    if (h_params_ != nullptr) {
        cuda_free_pinned_small(h_params_);
        h_params_ = nullptr;
    }
    vram_.release();
    d_params_ = nullptr;
    slot_stride_ = 0u;
    for (size_t i = 0; i < kSlots; ++i) {
        if (events_[i] != nullptr) cuda_event_destroy(events_[i]);
        events_[i] = nullptr;
        recorded_[i] = false;
    }
    ring_idx_ = 0u;
    use_conditionals_ = false;
}

bool ParamRingBuffer::update_async(const void* src, size_t param_bytes, void* stream, std::string& err) {
    if (!is_initialized()) {
        err = "CudaGraphManager not initialized";
        return false;
    }
    EXTENSA_ASSERT(param_bytes <= slot_stride_);
    const uint32_t slot = ring_idx_;
    ring_idx_ = (ring_idx_ + 1u) % static_cast<uint32_t>(kSlots);
    if (recorded_[slot] && !cuda_event_sync(events_[slot], err)) return false;
    uint8_t* dst = h_params_ + static_cast<size_t>(slot) * slot_stride_;
    std::memcpy(dst, src, param_bytes);
    if (!cuda_copy_h2d_async(d_params_, dst, param_bytes, stream, err)) return false;
    if (!cuda_event_record(events_[slot], stream, err)) return false;
    recorded_[slot] = true;
    return true;
}

}  // namespace extensa::kit::detail
