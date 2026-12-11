#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace custom_infer {

// ---------------------------------------------------------------------------
// Scalar <-> Float conversion helpers
// ---------------------------------------------------------------------------

template <typename T>
__device__ __forceinline__ float to_float(T v);

template <>
__device__ __forceinline__ float to_float<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float to_float<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T from_float(float v);

template <>
__device__ __forceinline__ float from_float<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ __half from_float<__half>(float v) {
    return __float2half_rn(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}

// ---------------------------------------------------------------------------
// Fast FP32 activations (NaN/Inf-safe under --use_fast_math)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float fast_sigmoid(float x) {
    // Clamp to [-80, 80] so __expf(-x) never overflows to +Inf -> NaN under fast math.
    float cx = fmaxf(-80.0f, fminf(80.0f, x));
    return 1.0f / (1.0f + __expf(-cx));
}

__device__ __forceinline__ float fast_silu(float x) {
    return x * fast_sigmoid(x);
}

__device__ __forceinline__ float fast_softplus(float x, float beta, float threshold) {
    float bx = beta * x;
    if (bx > threshold) {
        return x;
    }
    return log1pf(__expf(bx)) / beta;
}

// ---------------------------------------------------------------------------
// Dynamic-dtype scalar load helper (for low-frequency metadata tensors)
// dtype_code: 0 = fp32, 1 = fp16, 2 = bf16
// ---------------------------------------------------------------------------

__device__ __forceinline__ float load_scalar_as_float(
    const void* __restrict__ ptr, int dtype_code, int64_t idx) {
    if (dtype_code == 0) {
        return __ldg(reinterpret_cast<const float*>(ptr) + idx);
    } else if (dtype_code == 1) {
        return __half2float(__ldg(reinterpret_cast<const __half*>(ptr) + idx));
    } else {
        return __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(ptr) + idx));
    }
}

// Dynamic-dtype index load helper (int32 or int64)
__device__ __forceinline__ int64_t load_index_i64(
    const void* __restrict__ ptr, bool is_i64, int64_t idx) {
    if (is_i64) {
        return __ldg(reinterpret_cast<const int64_t*>(ptr) + idx);
    }
    return static_cast<int64_t>(__ldg(reinterpret_cast<const int32_t*>(ptr) + idx));
}

// ---------------------------------------------------------------------------
// Vectorized 64-bit (uint2) & 128-bit (uint4 / float4) load/store helpers
// ---------------------------------------------------------------------------

// Load 4 elements of T (fp32 / fp16 / bf16) into float4.
template <typename T>
__device__ __forceinline__ float4 load4_as_float4(const T* __restrict__ ptr);

template <>
__device__ __forceinline__ float4 load4_as_float4<float>(const float* __restrict__ ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

template <>
__device__ __forceinline__ float4 load4_as_float4<__half>(const __half* __restrict__ ptr) {
    uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <>
__device__ __forceinline__ float4 load4_as_float4<__nv_bfloat16>(
    const __nv_bfloat16* __restrict__ ptr) {
    uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    float2 f0 = __bfloat1622float2(b0);
    float2 f1 = __bfloat1622float2(b1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

// Unaligned-safe fallback for loading 4 elements of T into float4.
template <typename T>
__device__ __forceinline__ float4 load4_as_float4_safe(const T* __restrict__ ptr) {
    constexpr uintptr_t align_mask = sizeof(T) * 4 - 1;
    if ((reinterpret_cast<uintptr_t>(ptr) & align_mask) == 0) {
        return load4_as_float4<T>(ptr);
    }
    return make_float4(
        to_float(ptr[0]),
        to_float(ptr[1]),
        to_float(ptr[2]),
        to_float(ptr[3]));
}

// Store float4 as 4 elements of T (fp32 / fp16 / bf16).
template <typename T>
__device__ __forceinline__ void store4_from_float4(T* __restrict__ ptr, float4 v);

template <>
__device__ __forceinline__ void store4_from_float4<float>(float* __restrict__ ptr, float4 v) {
    *reinterpret_cast<float4*>(ptr) = v;
}

template <>
__device__ __forceinline__ void store4_from_float4<__half>(__half* __restrict__ ptr, float4 v) {
    __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
    __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
    uint2 raw;
    raw.x = *reinterpret_cast<const uint32_t*>(&h0);
    raw.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(ptr) = raw;
}

template <>
__device__ __forceinline__ void store4_from_float4<__nv_bfloat16>(
    __nv_bfloat16* __restrict__ ptr, float4 v) {
    __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v.x, v.y));
    __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v.z, v.w));
    uint2 raw;
    raw.x = *reinterpret_cast<const uint32_t*>(&b0);
    raw.y = *reinterpret_cast<const uint32_t*>(&b1);
    *reinterpret_cast<uint2*>(ptr) = raw;
}

// Load 8 elements of T (16-byte uint4 for fp16/bf16, 2 x float4 for fp32) into float[8].
template <typename T>
__device__ __forceinline__ void load8_as_floats(const T* __restrict__ ptr, float out[8]);

template <>
__device__ __forceinline__ void load8_as_floats<float>(const float* __restrict__ ptr, float out[8]) {
    float4 a = *reinterpret_cast<const float4*>(ptr);
    float4 b = *reinterpret_cast<const float4*>(ptr + 4);
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}

template <>
__device__ __forceinline__ void load8_as_floats<__half>(const __half* __restrict__ ptr, float out[8]) {
    uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
    float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
}

template <>
__device__ __forceinline__ void load8_as_floats<__nv_bfloat16>(
    const __nv_bfloat16* __restrict__ ptr, float out[8]) {
    uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
}

// Store float[8] as 8 elements of T via a single 16-byte uint4 (for fp16/bf16).
template <typename T>
__device__ __forceinline__ void store8_from_floats(T* __restrict__ ptr, const float in[8]);

template <>
__device__ __forceinline__ void store8_from_floats<float>(float* __restrict__ ptr, const float in[8]) {
    *reinterpret_cast<float4*>(ptr) = make_float4(in[0], in[1], in[2], in[3]);
    *reinterpret_cast<float4*>(ptr + 4) = make_float4(in[4], in[5], in[6], in[7]);
}

template <>
__device__ __forceinline__ void store8_from_floats<__half>(__half* __restrict__ ptr, const float in[8]) {
    __half2 h0 = __float22half2_rn(make_float2(in[0], in[1]));
    __half2 h1 = __float22half2_rn(make_float2(in[2], in[3]));
    __half2 h2 = __float22half2_rn(make_float2(in[4], in[5]));
    __half2 h3 = __float22half2_rn(make_float2(in[6], in[7]));
    uint4 raw;
    raw.x = *reinterpret_cast<const uint32_t*>(&h0);
    raw.y = *reinterpret_cast<const uint32_t*>(&h1);
    raw.z = *reinterpret_cast<const uint32_t*>(&h2);
    raw.w = *reinterpret_cast<const uint32_t*>(&h3);
    *reinterpret_cast<uint4*>(ptr) = raw;
}

template <>
__device__ __forceinline__ void store8_from_floats<__nv_bfloat16>(
    __nv_bfloat16* __restrict__ ptr, const float in[8]) {
    __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(in[0], in[1]));
    __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(in[2], in[3]));
    __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(in[4], in[5]));
    __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(in[6], in[7]));
    uint4 raw;
    raw.x = *reinterpret_cast<const uint32_t*>(&b0);
    raw.y = *reinterpret_cast<const uint32_t*>(&b1);
    raw.z = *reinterpret_cast<const uint32_t*>(&b2);
    raw.w = *reinterpret_cast<const uint32_t*>(&b3);
    *reinterpret_cast<uint4*>(ptr) = raw;
}

// ---------------------------------------------------------------------------
// Warp & Half-Warp Shuffle Reductions
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float half_warp_reduce_sum(float val) {
    // Reduces independently within lanes [0..15] and lanes [16..31].
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

// ---------------------------------------------------------------------------
// SM80+ cp.async helpers (global -> shared memory asynchronous copy)
// ---------------------------------------------------------------------------

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_cg_16B(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr)
        : "memory");
}

__device__ __forceinline__ void cp_async_ca_16B(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr)
        : "memory");
}

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::: "memory");
}
#else
__device__ __forceinline__ void cp_async_cg_16B(void* smem_ptr, const void* gmem_ptr) {
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
}

__device__ __forceinline__ void cp_async_ca_16B(void* smem_ptr, const void* gmem_ptr) {
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
}

__device__ __forceinline__ void cp_async_commit_group() {}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {}

__device__ __forceinline__ void cp_async_wait_all() {}
#endif

}  // namespace custom_infer
