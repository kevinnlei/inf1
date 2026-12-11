#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace custom_infer {

// ---------------------------------------------------------------------------
// PTX lop3.b32 primitive: computes (a & b) | c in a single instruction.
// Truth table: A=0xF0, B=0xCC, C=0xAA => (A & B) | C = 0xEA.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm volatile(
        "lop3.b32 %0, %1, %2, %3, 0xEA;\n"
        : "=r"(d)
        : "r"(a), "r"(b), "r"(c));
    return d;
}

// ---------------------------------------------------------------------------
// Fast PTX lop3.b32 GPTQ-Int4 -> FP16 dequantization.
//
// Input `q` packs 8 unsigned 4-bit integers in nibbles [0..7]:
//   nibble i = (q >> (4 * i)) & 0xF.
//
// IEEE-754 FP16 magic constant 0x6400 == 1024.0h (exponent=25, bias=15).
// For n in [0..15], (0x6400 | n) == exact FP16(1024.0 + n).
// Subtracting (1024.0 + zero_point) in FP16 yields exact FP16(n - zero_point)
// for zero_point in [0..16], then scaling gives (n - zero_point) * scale.
//
// Outputs 4 x __half2 in paired nibble order:
//   out[0] = (w0, w4)
//   out[1] = (w1, w5)
//   out[2] = (w2, w6)
//   out[3] = (w3, w7)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dequant_int4x8_to_fp16_pairs(
    uint32_t q,
    __half scale,
    float zero_point,
    __half2 out[4]) {
    constexpr uint32_t MASK = 0x000F000Fu;
    constexpr uint32_t FP16_EXPONENT_MAGIC = 0x64006400u;  // (1024.0h, 1024.0h)

    const __half bias_h = __float2half_rn(1024.0f + zero_point);
    const __half2 bias2 = __half2half2(bias_h);
    const __half2 scale2 = __half2half2(scale);

    uint32_t d0 = lop3_and_or(q, MASK, FP16_EXPONENT_MAGIC);
    uint32_t d1 = lop3_and_or(q >> 4, MASK, FP16_EXPONENT_MAGIC);
    uint32_t d2 = lop3_and_or(q >> 8, MASK, FP16_EXPONENT_MAGIC);
    uint32_t d3 = lop3_and_or(q >> 12, MASK, FP16_EXPONENT_MAGIC);

    out[0] = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&d0), bias2), scale2);
    out[1] = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&d1), bias2), scale2);
    out[2] = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&d2), bias2), scale2);
    out[3] = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&d3), bias2), scale2);
}

// ---------------------------------------------------------------------------
// Fast PTX lop3.b32 GPTQ-Int4 -> BF16 dequantization.
//
// IEEE-754 BF16 magic constant 0x4300 == 128.0bf16 (exponent=134, bias=127).
// For n in [0..15], (0x4300 | n) == exact BF16(128.0 + n).
// Subtracting (128.0 + zero_point) in BF16 yields exact BF16(n - zero_point)
// for zero_point in [0..16], then scaling gives (n - zero_point) * scale.
//
// Outputs 4 x __nv_bfloat162 in paired nibble order:
//   out[0] = (w0, w4), out[1] = (w1, w5), out[2] = (w2, w6), out[3] = (w3, w7)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dequant_int4x8_to_bf16_pairs(
    uint32_t q,
    __nv_bfloat16 scale,
    float zero_point,
    __nv_bfloat162 out[4]) {
    constexpr uint32_t MASK = 0x000F000Fu;
    constexpr uint32_t BF16_EXPONENT_MAGIC = 0x43004300u;  // (128.0bf, 128.0bf)

    uint32_t d0 = lop3_and_or(q, MASK, BF16_EXPONENT_MAGIC);
    uint32_t d1 = lop3_and_or(q >> 4, MASK, BF16_EXPONENT_MAGIC);
    uint32_t d2 = lop3_and_or(q >> 8, MASK, BF16_EXPONENT_MAGIC);
    uint32_t d3 = lop3_and_or(q >> 12, MASK, BF16_EXPONENT_MAGIC);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat16 bias_b = __float2bfloat16_rn(128.0f + zero_point);
    const __nv_bfloat162 bias2 = __bfloat162bfloat162(bias_b);
    const __nv_bfloat162 scale2 = __bfloat162bfloat162(scale);

    out[0] = __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&d0), bias2), scale2);
    out[1] = __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&d1), bias2), scale2);
    out[2] = __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&d2), bias2), scale2);
    out[3] = __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&d3), bias2), scale2);
#else
    const float bias = 128.0f + zero_point;
    const float s = __bfloat162float(scale);
    uint32_t ds[4] = {d0, d1, d2, d3};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float lo = (__uint_as_float(ds[i] << 16) - bias) * s;
        float hi = (__uint_as_float(ds[i] & 0xFFFF0000u) - bias) * s;
        out[i] = __float22bfloat162_rn(make_float2(lo, hi));
    }
#endif
}

// ---------------------------------------------------------------------------
// Fast PTX lop3.b32 GPTQ-Int4 -> unscaled FP32 (n - zero_point) in order [0..7].
// Bit-exact for all n in [0..15] and integer/half-integer zero_point in [0..16].
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dequant_int4x8_unscaled_to_fp32(
    uint32_t q,
    float zero_point,
    float out[8]) {
    constexpr uint32_t MASK = 0x000F000Fu;
    constexpr uint32_t BF16_EXPONENT_MAGIC = 0x43004300u;

    const float bias = 128.0f + zero_point;

    uint32_t d0 = lop3_and_or(q, MASK, BF16_EXPONENT_MAGIC);
    uint32_t d1 = lop3_and_or(q >> 4, MASK, BF16_EXPONENT_MAGIC);
    uint32_t d2 = lop3_and_or(q >> 8, MASK, BF16_EXPONENT_MAGIC);
    uint32_t d3 = lop3_and_or(q >> 12, MASK, BF16_EXPONENT_MAGIC);

    out[0] = __uint_as_float(d0 << 16) - bias;
    out[4] = __uint_as_float(d0 & 0xFFFF0000u) - bias;
    out[1] = __uint_as_float(d1 << 16) - bias;
    out[5] = __uint_as_float(d1 & 0xFFFF0000u) - bias;
    out[2] = __uint_as_float(d2 << 16) - bias;
    out[6] = __uint_as_float(d2 & 0xFFFF0000u) - bias;
    out[3] = __uint_as_float(d3 << 16) - bias;
    out[7] = __uint_as_float(d3 & 0xFFFF0000u) - bias;
}

// ---------------------------------------------------------------------------
// Fast PTX lop3.b32 GPTQ-Int4 -> scaled FP32 in logical order [0..7].
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dequant_int4x8_to_fp32(
    uint32_t q,
    float scale,
    float zero_point,
    float out[8]) {
    dequant_int4x8_unscaled_to_fp32(q, zero_point, out);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] *= scale;
    }
}

// Extract unsigned 4-bit zero point for column `col` from GPTQ packed qzeros word.
__device__ __forceinline__ float unpack_qzero_nibble(
    uint32_t packed_qzero, int col_in_word, float zero_offset) {
    uint32_t raw = (packed_qzero >> (col_in_word * 4)) & 0xFu;
    return static_cast<float>(raw) + zero_offset;
}

}  // namespace custom_infer
