// Module: Shared NVFP4 (E2M1 code + E4M3 group scale) KV-cache helpers for Qwen4 QSA.
// Siblings: ops_qsa_common.cuh (shared QSA helpers), ops_qsa_decode.cu, ops_qsa_prefill.cu.
// Arithmetic mirrors the proven reference engine (basalt kv_fp4.cuh) exactly:
//   * FWHT-256 orthonormal rotation (self-inverse, x0.0625) spreads a head's outlier channels
//     over all 256 dims so 4-bit E2M1 codes stay usable (PolyStrata "rotation makes 4 bits usable").
//   * Per-16-dim group scale = E4M3(amax/6) with a 2^-9 floor; code = E2M1(clamp(v/scale, +-6)).
//   * E2M1 code -> value is exact in fp32 (<= 6 significant bits: 2-bit magnitude x 4-bit E4M3 scale).
// NVFP4 reuses the INT4 page geometry byte-for-byte (kQ4KDataOff/kQ4KScaleOff/...): 144 B per
// token-head = 128 B E2M1 codes + 16 B E4M3 scales. Geometry keys off q4_kv; this flag only swaps
// the quantize/dequantize arithmetic.
// Targets: sm_61..sm_120a. E2M1/E4M3 conversion is arithmetic + cuda_fp8.h intrinsics (portable);
// no sm_100-only PTX (cvt.rn.f16x2.e2m1x2) is used.

#pragma once

#include "ops_qsa_common.cuh"

namespace extensa::models::qwen4_moe::kernels {

// ---- E4M3 group-scale codec (cuda_fp8.h, portable all archs) ----
__device__ __forceinline__ uint8_t nvfp4_e4m3_code(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float nvfp4_e4m3_value(uint8_t q) {
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(q), __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
}

// ---- E2M1 codebook: magnitudes {0,.5,1,1.5,2,3,4,6}, bit 3 = sign, ties-to-even ----
// Thresholds match the reference engine exactly (0.25/0.75/1.25/1.75/2.5/3.5/5.0 midpoints,
// ties resolved to the even code).
__device__ __forceinline__ uint8_t nvfp4_e2m1_code(float v) {
    const float a = fabsf(v);
    uint8_t mag;
    if (a <= 0.25f)      mag = 0;
    else if (a < 0.75f)  mag = 1;
    else if (a <= 1.25f) mag = 2;
    else if (a < 1.75f)  mag = 3;
    else if (a <= 2.5f)  mag = 4;
    else if (a < 3.5f)   mag = 5;
    else if (a <= 5.0f)  mag = 6;
    else                 mag = 7;
    const uint8_t sign = static_cast<uint8_t>((__float_as_uint(v) >> 31) << 3);
    return static_cast<uint8_t>(mag | sign);
}

// E2M1 code -> value x 2^-14, exact via half bit-assembly (sign<<12 | mag<<9).
__device__ __forceinline__ float nvfp4_e2m1_value14(uint8_t c) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>((static_cast<uint32_t>(c & 8u) << 12) |
                                                                     ((c & 7u) << 9))));
}

// E2M1 code -> value (exact: {0,.5,1,1.5,2,3,4,6}).
__device__ __forceinline__ float nvfp4_e2m1_value(uint8_t c) {
    return nvfp4_e2m1_value14(c) * 16384.0f;
}

// ---- 16-lane amax reduction (consecutive dims = consecutive tids within a 16-group) ----
__device__ __forceinline__ float nvfp4_amax16(float v) {
    float a = fabsf(v);
#pragma unroll
    for (uint32_t off = 8; off > 0; off >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off, 16));
    }
    return a;
}

// ---- Group scale / code (scale floor 2^-9 so a zero group does not produce a NaN scale) ----
__device__ __forceinline__ uint8_t nvfp4_group_scale(float amax) {
    // amax/6 with a 6*2^-9 floor == max(amax, 6*2^-9)/6.
    return nvfp4_e4m3_code(fmaxf(amax, 6.0f * 0.001953125f) * (1.0f / 6.0f));
}

__device__ __forceinline__ uint8_t nvfp4_group_code(float v, float scale) {
    return nvfp4_e2m1_code(fminf(fmaxf(v / scale, -6.0f), 6.0f));
}

// ---- FWHT-256 orthonormal Hadamard rotation (self-inverse). All 256 threads of a block call it.
// xs must be __shared__ float[256]. Returns the rotated dim `tid`, scaled by 1/16 (0.0625).
__device__ __forceinline__ float nvfp4_fwht256(float v, uint32_t tid, float* xs) {
    xs[tid] = v;
    __syncthreads();
#pragma unroll
    for (uint32_t h = 1; h < 256u; h <<= 1) {
        const float a = xs[tid];
        const float b = xs[tid ^ h];
        __syncthreads();
        xs[tid] = (tid & h) ? (b - a) : (a + b);
        __syncthreads();
    }
    return xs[tid] * 0.0625f;
}

// ---- Quantize 256 dims (256 threads) to NVFP4: 16 groups of 16 dims.
// Caller must have already FWHT-rotated `val` (see nvfp4_fwht256). Writes 128 B codes + 16 B
// E4M3 scales for one token-head. Packing matches the INT4 convention: even dim -> low nibble,
// odd dim -> high nibble, byte index = tid >> 1. Zero extra __syncthreads() (shfl within 16-group).
__device__ __forceinline__ void quantize_256_nvfp4_group16(const float val,
                                                           uint32_t tid,
                                                           uint8_t* dst_q4,
                                                           uint8_t* dst_sc) {
    const float amax = nvfp4_amax16(val);
    const uint8_t sc_byte = nvfp4_group_scale(amax);
    const float sc = nvfp4_e4m3_value(sc_byte);
    const uint32_t code = static_cast<uint32_t>(nvfp4_group_code(val, sc));
    const uint32_t code_hi = __shfl_down_sync(0xffffffffu, code, 1);  // odd lane's code (same 16-group)
    if ((tid & 1u) == 0u) {
        dst_q4[tid >> 1] = static_cast<uint8_t>((code_hi << 4) | (code & 0xFu));
    }
    if ((tid & 15u) == 0u) {
        dst_sc[tid >> 4] = sc_byte;  // 16 scale bytes, one per 16-dim group
    }
}

// ---- Dequantize one lane's 8 E2M1 codes (packed in a uint32, dim d = nibble d) x E4M3 scale.
// Exact in fp32 (each code x scale <= 6 significant bits). out[0..7] correspond to dims d0..d0+7.
__device__ __forceinline__ void dequant_nvfp4_u32(uint32_t codes, float scale, float out[8]) {
#pragma unroll
    for (uint32_t d = 0; d < 8u; ++d) {
        const uint8_t code = static_cast<uint8_t>((codes >> (4u * d)) & 0xFu);
        out[d] = nvfp4_e2m1_value(code) * scale;
    }
}

// Unscaled variant: out[d] = E2M1 value only. The SIMT decode kernels apply the group scale
// themselves (K: multiplied into the partial dot; V: folded into the online-softmax v_sc), so the
// per-cell scale stays separate from the code value exactly as in the INT8/INT4 paths.
__device__ __forceinline__ void dequant_nvfp4_u32_unscaled(uint32_t codes, float out[8]) {
#pragma unroll
    for (uint32_t d = 0; d < 8u; ++d) {
        out[d] = nvfp4_e2m1_value(static_cast<uint8_t>((codes >> (4u * d)) & 0xFu));
    }
}

}  // namespace extensa::models::qwen4_moe::kernels
