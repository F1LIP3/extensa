#include "extensa/models/mistral5/vision.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace extensa::models::mistral5::vision_ops {

namespace {

inline bool check_launch(const char* name, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("mistral5 vision kernel ") + name + " failed: " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16u;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    const uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16u) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16u);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__global__ void rmsnorm_bf16w_to_bf16_kernel(const float* __restrict__ x,
                                             const uint16_t* __restrict__ w,
                                             uint16_t* __restrict__ out,
                                             uint32_t dim,
                                             float eps) {
    const uint32_t row = blockIdx.x;
    const float* x_row = x + static_cast<uint64_t>(row) * dim;
    uint16_t* out_row = out + static_cast<uint64_t>(row) * dim;

    float sum_sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
        const float v = x_row[c];
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float smem[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    if (lane == 0u) smem[warp] = sum_sq;
    __syncthreads();

    if (warp == 0u) {
        float val = (lane < (blockDim.x >> 5u)) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0u) smem[0] = rsqrtf(val / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
        const float y = x_row[c] * inv_rms * bf16_bits_to_f32(w[c]);
        out_row[c] = f32_to_bf16_bits(y);
    }
}

__global__ void rmsnorm_bf16w_inplace_f32_kernel(float* __restrict__ x,
                                                 const uint16_t* __restrict__ w,
                                                 uint32_t dim,
                                                 float eps) {
    const uint32_t row = blockIdx.x;
    float* x_row = x + static_cast<uint64_t>(row) * dim;

    float sum_sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
        const float v = x_row[c];
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float smem[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    if (lane == 0u) smem[warp] = sum_sq;
    __syncthreads();

    if (warp == 0u) {
        float val = (lane < (blockDim.x >> 5u)) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0u) smem[0] = rsqrtf(val / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
        x_row[c] = x_row[c] * inv_rms * bf16_bits_to_f32(w[c]);
    }
}

__global__ void f32_to_bf16_vec_kernel(const float* __restrict__ in,
                                       uint16_t* __restrict__ out,
                                       uint64_t numel) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < numel) {
        out[idx] = f32_to_bf16_bits(in[idx]);
    }
}

__global__ void apply_rope_2d_pack_kernel(const float* __restrict__ in_f32,
                                          uint16_t* __restrict__ out_h_bf16,
                                          uint32_t row_offset,
                                          uint32_t row_count,
                                          uint32_t total_rows,
                                          uint32_t grid_w,
                                          uint32_t num_heads,
                                          uint32_t head_dim,
                                          float rope_theta,
                                          float scale) {
    const uint32_t half_hd = head_dim >> 1u;
    const uint32_t quarter_hd = half_hd >> 1u;
    const uint64_t pairs_per_row = static_cast<uint64_t>(num_heads) * half_hd;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total_pairs = static_cast<uint64_t>(row_count) * pairs_per_row;
    if (tid >= total_pairs) return;

    const uint32_t local_row = static_cast<uint32_t>(tid / pairs_per_row);
    const uint32_t rem = static_cast<uint32_t>(tid - static_cast<uint64_t>(local_row) * pairs_per_row);
    const uint32_t head = rem / half_hd;
    const uint32_t pair = rem - head * half_hd;

    const uint32_t global_row = row_offset + local_row;
    const uint32_t py = global_row / grid_w;
    const uint32_t px = global_row - py * grid_w;

    const bool is_width = (pair >= quarter_hd);
    const uint32_t j = is_width ? (pair - quarter_hd) : pair;
    const uint32_t freq_idx = is_width ? (2u * j + 1u) : (2u * j);
    const float exponent = -static_cast<float>(2u * freq_idx) / static_cast<float>(head_dim);
    const float inv_freq = __powf(rope_theta, exponent);
    const float angle = static_cast<float>(is_width ? px : py) * inv_freq;
    float s = 0.0f, c = 1.0f;
    __sincosf(angle, &s, &c);

    const uint64_t dim = static_cast<uint64_t>(num_heads) * head_dim;
    const uint64_t src_off = static_cast<uint64_t>(local_row) * dim +
                             static_cast<uint64_t>(head) * head_dim + 2u * pair;
    const float x0 = in_f32[src_off];
    const float x1 = in_f32[src_off + 1u];
    const float y0 = (x0 * c - x1 * s) * scale;
    const float y1 = (x0 * s + x1 * c) * scale;

    const uint64_t dst_off = (static_cast<uint64_t>(head) * total_rows + global_row) * head_dim + 2u * pair;
    out_h_bf16[dst_off] = f32_to_bf16_bits(y0);
    out_h_bf16[dst_off + 1u] = f32_to_bf16_bits(y1);
}

__global__ void pack_v_head_transposed_kernel(const float* __restrict__ v_f32,
                                              uint16_t* __restrict__ v_ht_bf16,
                                              uint32_t row_offset,
                                              uint32_t row_count,
                                              uint32_t total_rows,
                                              uint32_t num_heads,
                                              uint32_t head_dim) {
    const uint64_t dim = static_cast<uint64_t>(num_heads) * head_dim;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(row_count) * dim;
    if (tid >= total) return;

    const uint32_t local_row = static_cast<uint32_t>(tid / dim);
    const uint32_t col = static_cast<uint32_t>(tid - static_cast<uint64_t>(local_row) * dim);
    const uint32_t head = col / head_dim;
    const uint32_t d = col - head * head_dim;
    const uint32_t global_row = row_offset + local_row;

    const uint64_t dst = (static_cast<uint64_t>(head) * head_dim + d) * total_rows + global_row;
    v_ht_bf16[dst] = f32_to_bf16_bits(v_f32[tid]);
}

__global__ void softmax_rows_f32_to_bf16_kernel(const float* __restrict__ scores,
                                                uint16_t* __restrict__ probs,
                                                uint32_t cols) {
    const uint32_t row = blockIdx.x;
    const float* s_row = scores + static_cast<uint64_t>(row) * cols;
    uint16_t* p_row = probs + static_cast<uint64_t>(row) * cols;

    float local_max = -1e38f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        local_max = fmaxf(local_max, s_row[c]);
    }
    local_max = warp_reduce_max(local_max);

    __shared__ float smem[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    if (lane == 0u) smem[warp] = local_max;
    __syncthreads();

    if (warp == 0u) {
        float m = (lane < (blockDim.x >> 5u)) ? smem[lane] : -1e38f;
        m = warp_reduce_max(m);
        if (lane == 0u) smem[0] = m;
    }
    __syncthreads();
    const float row_max = smem[0];

    float local_sum = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        local_sum += __expf(s_row[c] - row_max);
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0u) smem[warp] = local_sum;
    __syncthreads();

    if (warp == 0u) {
        float s = (lane < (blockDim.x >> 5u)) ? smem[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0u) smem[0] = (s > 0.0f) ? (1.0f / s) : 0.0f;
    }
    __syncthreads();
    const float inv_sum = smem[0];

    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        p_row[c] = f32_to_bf16_bits(__expf(s_row[c] - row_max) * inv_sum);
    }
}

__global__ void scatter_head_out_bf16_kernel(const float* __restrict__ head_tile,
                                             uint16_t* __restrict__ out_bf16,
                                             uint32_t q0,
                                             uint32_t bq,
                                             uint32_t head_idx,
                                             uint32_t num_heads,
                                             uint32_t head_dim) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(bq) * head_dim;
    if (tid >= total) return;

    const uint32_t r = static_cast<uint32_t>(tid / head_dim);
    const uint32_t d = static_cast<uint32_t>(tid - static_cast<uint64_t>(r) * head_dim);
    const uint64_t dst = static_cast<uint64_t>(q0 + r) * (static_cast<uint64_t>(num_heads) * head_dim) +
                         static_cast<uint64_t>(head_idx) * head_dim + d;
    out_bf16[dst] = f32_to_bf16_bits(head_tile[tid]);
}

__global__ void add_residual_f32_kernel(float* __restrict__ dst,
                                        const float* __restrict__ src,
                                        uint64_t numel) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < numel) {
        dst[idx] += src[idx];
    }
}

__global__ void swiglu_f32_to_bf16_kernel(const float* __restrict__ gate,
                                          const float* __restrict__ up,
                                          uint16_t* __restrict__ out,
                                          uint64_t numel) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < numel) {
        const float g = gate[idx];
        const float silu = g / (1.0f + __expf(-g));
        out[idx] = f32_to_bf16_bits(silu * up[idx]);
    }
}

__global__ void patch_merge_unfold_bf16_kernel(const float* __restrict__ x,
                                               uint16_t* __restrict__ out,
                                               uint32_t grid_w,
                                               uint32_t merged_h,
                                               uint32_t merged_w,
                                               uint32_t merge_size,
                                               uint32_t dim) {
    const uint32_t s2 = merge_size * merge_size;
    const uint64_t unfold_cols = static_cast<uint64_t>(dim) * s2;
    const uint64_t total_merged = static_cast<uint64_t>(merged_h) * merged_w;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = total_merged * unfold_cols;
    if (tid >= total) return;

    const uint32_t mp = static_cast<uint32_t>(tid / unfold_cols);
    const uint32_t col = static_cast<uint32_t>(tid - static_cast<uint64_t>(mp) * unfold_cols);
    const uint32_t my = mp / merged_w;
    const uint32_t mx = mp - my * merged_w;

    const uint32_t c = col / s2;
    const uint32_t k_rem = col - c * s2;
    const uint32_t kh = k_rem / merge_size;
    const uint32_t kw = k_rem - kh * merge_size;

    const uint32_t iy = my * merge_size + kh;
    const uint32_t ix = mx * merge_size + kw;
    const uint64_t src_off = static_cast<uint64_t>(iy * grid_w + ix) * dim + c;
    out[tid] = f32_to_bf16_bits(x[src_off]);
}

__global__ void gelu_tanh_f32_to_bf16_kernel(const float* __restrict__ in,
                                             uint16_t* __restrict__ out,
                                             uint64_t numel) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < numel) {
        const float x = in[idx];
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
        const float y = 0.5f * x * (1.0f + tanhf(inner));
        out[idx] = f32_to_bf16_bits(y);
    }
}

}  // namespace

bool rmsnorm_bf16w_to_bf16(const float* x_f32,
                           const uint16_t* w_bf16,
                           uint16_t* out_bf16,
                           uint32_t rows,
                           uint32_t dim,
                           float eps,
                           void* stream,
                           std::string& err) {
    if (rows == 0 || dim == 0) return true;
    rmsnorm_bf16w_to_bf16_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_f32, w_bf16, out_bf16, dim, eps);
    return check_launch("rmsnorm_bf16w_to_bf16", err);
}

bool rmsnorm_bf16w_inplace_f32(float* x_f32,
                               const uint16_t* w_bf16,
                               uint32_t rows,
                               uint32_t dim,
                               float eps,
                               void* stream,
                               std::string& err) {
    if (rows == 0 || dim == 0) return true;
    rmsnorm_bf16w_inplace_f32_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_f32, w_bf16, dim, eps);
    return check_launch("rmsnorm_bf16w_inplace_f32", err);
}

bool f32_to_bf16_vec(const float* in_f32,
                     uint16_t* out_bf16,
                     uint64_t numel,
                     void* stream,
                     std::string& err) {
    if (numel == 0) return true;
    const uint32_t blocks = static_cast<uint32_t>((numel + 255ull) / 256ull);
    f32_to_bf16_vec_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(in_f32, out_bf16, numel);
    return check_launch("f32_to_bf16_vec", err);
}

bool apply_rope_2d_pack_q_bf16(const float* q_f32,
                               uint16_t* q_h_bf16,
                               uint32_t row_offset,
                               uint32_t row_count,
                               uint32_t total_rows,
                               uint32_t grid_w,
                               uint32_t num_heads,
                               uint32_t head_dim,
                               float rope_theta,
                               float inv_sqrt_d,
                               void* stream,
                               std::string& err) {
    const uint64_t total_pairs = static_cast<uint64_t>(row_count) * num_heads * (head_dim >> 1u);
    if (total_pairs == 0) return true;
    const uint32_t blocks = static_cast<uint32_t>((total_pairs + 255ull) / 256ull);
    apply_rope_2d_pack_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        q_f32, q_h_bf16, row_offset, row_count, total_rows, grid_w, num_heads, head_dim, rope_theta, inv_sqrt_d);
    return check_launch("apply_rope_2d_pack_q_bf16", err);
}

bool apply_rope_2d_pack_k_bf16(const float* k_f32,
                               uint16_t* k_h_bf16,
                               uint32_t row_offset,
                               uint32_t row_count,
                               uint32_t total_rows,
                               uint32_t grid_w,
                               uint32_t num_heads,
                               uint32_t head_dim,
                               float rope_theta,
                               void* stream,
                               std::string& err) {
    const uint64_t total_pairs = static_cast<uint64_t>(row_count) * num_heads * (head_dim >> 1u);
    if (total_pairs == 0) return true;
    const uint32_t blocks = static_cast<uint32_t>((total_pairs + 255ull) / 256ull);
    apply_rope_2d_pack_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        k_f32, k_h_bf16, row_offset, row_count, total_rows, grid_w, num_heads, head_dim, rope_theta, 1.0f);
    return check_launch("apply_rope_2d_pack_k_bf16", err);
}

bool pack_v_head_transposed_bf16(const float* v_f32,
                                 uint16_t* v_ht_bf16,
                                 uint32_t row_offset,
                                 uint32_t row_count,
                                 uint32_t total_rows,
                                 uint32_t num_heads,
                                 uint32_t head_dim,
                                 void* stream,
                                 std::string& err) {
    const uint64_t total = static_cast<uint64_t>(row_count) * num_heads * head_dim;
    if (total == 0) return true;
    const uint32_t blocks = static_cast<uint32_t>((total + 255ull) / 256ull);
    pack_v_head_transposed_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        v_f32, v_ht_bf16, row_offset, row_count, total_rows, num_heads, head_dim);
    return check_launch("pack_v_head_transposed_bf16", err);
}

bool softmax_rows_f32_to_bf16(const float* scores_f32,
                              uint16_t* probs_bf16,
                              uint32_t rows,
                              uint32_t cols,
                              void* stream,
                              std::string& err) {
    if (rows == 0 || cols == 0) return true;
    softmax_rows_f32_to_bf16_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(scores_f32, probs_bf16, cols);
    return check_launch("softmax_rows_f32_to_bf16", err);
}

bool scatter_head_out_bf16(const float* head_tile_f32,
                           uint16_t* out_bf16,
                           uint32_t q0,
                           uint32_t bq,
                           uint32_t head_idx,
                           uint32_t num_heads,
                           uint32_t head_dim,
                           void* stream,
                           std::string& err) {
    const uint64_t total = static_cast<uint64_t>(bq) * head_dim;
    if (total == 0) return true;
    const uint32_t blocks = static_cast<uint32_t>((total + 255ull) / 256ull);
    scatter_head_out_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        head_tile_f32, out_bf16, q0, bq, head_idx, num_heads, head_dim);
    return check_launch("scatter_head_out_bf16", err);
}

bool add_residual_f32(float* dst_f32,
                      const float* src_f32,
                      uint64_t numel,
                      void* stream,
                      std::string& err) {
    if (numel == 0) return true;
    const uint32_t blocks = static_cast<uint32_t>((numel + 255ull) / 256ull);
    add_residual_f32_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(dst_f32, src_f32, numel);
    return check_launch("add_residual_f32", err);
}

bool swiglu_f32_to_bf16(const float* gate_f32,
                        const float* up_f32,
                        uint16_t* out_bf16,
                        uint64_t numel,
                        void* stream,
                        std::string& err) {
    if (numel == 0) return true;
    const uint32_t blocks = static_cast<uint32_t>((numel + 255ull) / 256ull);
    swiglu_f32_to_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        gate_f32, up_f32, out_bf16, numel);
    return check_launch("swiglu_f32_to_bf16", err);
}

bool patch_merge_unfold_bf16(const float* x_f32,
                             uint16_t* out_bf16,
                             uint32_t grid_h,
                             uint32_t grid_w,
                             uint32_t merge_size,
                             uint32_t dim,
                             void* stream,
                             std::string& err) {
    const uint32_t mh = grid_h / merge_size;
    const uint32_t mw = grid_w / merge_size;
    const uint64_t total = static_cast<uint64_t>(mh) * mw * dim * merge_size * merge_size;
    if (total == 0) return true;
    const uint32_t blocks = static_cast<uint32_t>((total + 255ull) / 256ull);
    patch_merge_unfold_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_f32, out_bf16, grid_w, mh, mw, merge_size, dim);
    return check_launch("patch_merge_unfold_bf16", err);
}

bool gelu_tanh_f32_to_bf16(const float* in_f32,
                           uint16_t* out_bf16,
                           uint64_t numel,
                           void* stream,
                           std::string& err) {
    if (numel == 0) return true;
    const uint32_t blocks = static_cast<uint32_t>((numel + 255ull) / 256ull);
    gelu_tanh_f32_to_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(in_f32, out_bf16, numel);
    return check_launch("gelu_tanh_f32_to_bf16", err);
}

}  // namespace extensa::models::mistral5::vision_ops
