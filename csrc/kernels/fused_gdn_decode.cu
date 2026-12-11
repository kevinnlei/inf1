#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <optional>

#include "cuda_compat.cuh"

namespace custom_infer {

namespace {

inline int scalar_dtype_code(at::ScalarType dt) {
    if (dt == at::kFloat) return 0;
    if (dt == at::kHalf) return 1;
    if (dt == at::kBFloat16) return 2;
    TORCH_CHECK(false, "Unsupported scalar dtype for GDN gate/metadata tensor: ", dt);
}

struct GdnParams {
    const void* A_log;
    const void* a;
    const void* b;
    const void* dt_bias;
    const void* q;
    const void* k;
    const void* v;
    const void* h0;
    void* ht;
    void* o;

    const void* cu_seqlens;
    const void* ssm_state_indices;
    const void* num_accepted_tokens;

    int A_log_dtype;
    int a_dtype;
    int b_dtype;
    int dt_bias_dtype;

    bool cu_seqlens_i64;
    bool indices_i64;
    bool num_acc_i64;
    bool inplace_final_state;

    int64_t B;
    int64_t T;
    int64_t N;
    int64_t H;
    int64_t HV;
    int64_t K;
    int64_t V;

    int64_t a_sb, a_st, a_sh;
    int64_t b_sb, b_st, b_sh;
    int64_t q_sb, q_st, q_sh;
    int64_t k_sb, k_st, k_sh;
    int64_t v_sb, v_st, v_sh;
    int64_t o_sb, o_st, o_sh;

    int64_t h0_s0, h0_s1, h0_s2;
    int64_t ht_s0, ht_s1, ht_s2;

    int64_t stride_indices_seq;
    int64_t stride_indices_tok;

    float beta_softplus;
    float threshold;
    float scale;
    float beta_scale;
};

// ---------------------------------------------------------------------------
// Fast SM80/SM90 v2 kernels for K == 128 (exact Qwen3.5 head_k_dim).
//
// Hypothesis A upgrades over v1:
// 1. Grid order (NV, HV, N): blockIdx.x = i_v keeps contiguous dv slices of
//    the same (sequence, head) hot in A100's 40 MB L2 cache across waves.
// 2. Reduced CTA over-launch (BV=16 for N<=2, BV=32 for N>=3): cuts redundant
//    q/k L2-norm + exp/log1p/sigmoid work by 4x vs v1's BV=8.
// 3. Single-token (seq_len == 1) software-pipelined 2-row double buffering:
//    streams 4-8 rows per warp/half-warp using ~40 regs (0 spills, 0 smem,
//    0 barriers), hiding HBM2 latency behind warp-shuffle reductions.
// 4. Half-warp (16-lane) 128-bit uint4 vectorization for FP16/BF16 states:
//    each lane loads/stores 8 elements (16B) and reduces in 4 XOR shuffles
//    instead of 5, saturating A100 HBM2 bus width on FP16 GDN states.
// ---------------------------------------------------------------------------

template <typename ScalarT, typename StateT, bool USE_L2NORM, int ROWS_PER_WARP>
__global__ __launch_bounds__(128, 6) void fused_gdn_decode_k128_fp32_kernel(const GdnParams p) {
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int ROWS_PER_CTA = WARPS_PER_BLOCK * ROWS_PER_WARP;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int64_t i_v_blk = static_cast<int64_t>(blockIdx.x);
    const int64_t i_hv = static_cast<int64_t>(blockIdx.y);
    const int64_t i_n = static_cast<int64_t>(blockIdx.z);
    const int64_t v_start = i_v_blk * ROWS_PER_CTA + static_cast<int64_t>(warp_id) * ROWS_PER_WARP;
    if (v_start >= p.V) {
        return;
    }
    const int64_t i_h = i_hv / (p.HV / p.H);
    const int64_t k_off = static_cast<int64_t>(lane) * 4;

    int64_t bos = 0;
    int64_t seq_len = p.T;
    int64_t i_b = i_n;
    if (p.cu_seqlens != nullptr) {
        bos = load_index_i64(p.cu_seqlens, p.cu_seqlens_i64, i_n);
        const int64_t eos = load_index_i64(p.cu_seqlens, p.cu_seqlens_i64, i_n + 1);
        seq_len = eos - bos;
        i_b = 0;
    }
    if (seq_len <= 0) {
        return;
    }

    ScalarT* o_base = reinterpret_cast<ScalarT*>(p.o);
    const StateT* h0_base = reinterpret_cast<const StateT*>(p.h0);
    StateT* ht_base = reinterpret_cast<StateT*>(p.ht);

    int64_t init_slot = i_n;
    if (p.ssm_state_indices != nullptr) {
        int64_t i_t_init = 0;
        if (p.num_accepted_tokens != nullptr) {
            i_t_init = load_index_i64(p.num_accepted_tokens, p.num_acc_i64, i_n) - 1;
            if (i_t_init < 0) i_t_init = 0;
        }
        init_slot = load_index_i64(
            p.ssm_state_indices,
            p.indices_i64,
            i_n * p.stride_indices_seq + i_t_init * p.stride_indices_tok);
        if (init_slot <= 0) {
            if (lane == 0) {
                const ScalarT zero_val = from_float<ScalarT>(0.0f);
                for (int64_t i_t = 0; i_t < seq_len; ++i_t) {
                    const int64_t tok_t = bos + i_t;
                    const int64_t o_off = i_b * p.o_sb + tok_t * p.o_st + i_hv * p.o_sh;
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_WARP; ++r) {
                        const int64_t vr = v_start + r;
                        if (vr < p.V) {
                            o_base[o_off + vr] = zero_val;
                        }
                    }
                }
            }
            return;
        }
    }

    const float A_log_val = load_scalar_as_float(p.A_log, p.A_log_dtype, i_hv);
    const float neg_exp_A = -__expf(A_log_val);
    const float dt_bias_val = load_scalar_as_float(p.dt_bias, p.dt_bias_dtype, i_hv);

    const ScalarT* q_base = reinterpret_cast<const ScalarT*>(p.q);
    const ScalarT* k_base = reinterpret_cast<const ScalarT*>(p.k);
    const ScalarT* v_base = reinterpret_cast<const ScalarT*>(p.v);
    const int64_t h0_head_off = init_slot * p.h0_s0 + i_hv * p.h0_s1;

    // Fast single-token decode path: software-pipelined 2-row double buffering.
    if (seq_len == 1) {
        const int64_t tok_t = bos;
        const float a_val = load_scalar_as_float(
            p.a, p.a_dtype, i_b * p.a_sb + tok_t * p.a_st + i_hv * p.a_sh);
        const float b_val = load_scalar_as_float(
            p.b, p.b_dtype, i_b * p.b_sb + tok_t * p.b_st + i_hv * p.b_sh);
        const float softplus_x = fast_softplus(a_val + dt_bias_val, p.beta_softplus, p.threshold);
        const float decay = __expf(neg_exp_A * softplus_x);
        const float b_beta = fast_sigmoid(b_val) * p.beta_scale;

        const ScalarT* q_row = q_base + i_b * p.q_sb + tok_t * p.q_st + i_h * p.q_sh;
        const ScalarT* k_row = k_base + i_b * p.k_sb + tok_t * p.k_st + i_h * p.k_sh;
        float4 q_reg = load4_as_float4_safe<ScalarT>(q_row + k_off);
        float4 k_reg = load4_as_float4_safe<ScalarT>(k_row + k_off);

        if constexpr (USE_L2NORM) {
            const float q_sq =
                q_reg.x * q_reg.x + q_reg.y * q_reg.y + q_reg.z * q_reg.z + q_reg.w * q_reg.w;
            const float k_sq =
                k_reg.x * k_reg.x + k_reg.y * k_reg.y + k_reg.z * k_reg.z + k_reg.w * k_reg.w;
            const float q_mul = rsqrtf(warp_reduce_sum(q_sq) + 1e-6f) * p.scale;
            const float k_mul = rsqrtf(warp_reduce_sum(k_sq) + 1e-6f);
            q_reg.x *= q_mul; q_reg.y *= q_mul; q_reg.z *= q_mul; q_reg.w *= q_mul;
            k_reg.x *= k_mul; k_reg.y *= k_mul; k_reg.z *= k_mul; k_reg.w *= k_mul;
        } else {
            q_reg.x *= p.scale; q_reg.y *= p.scale; q_reg.z *= p.scale; q_reg.w *= p.scale;
        }

        int64_t ht_head_off = -1;
        if (p.inplace_final_state) {
            if (p.ssm_state_indices != nullptr) {
                const int64_t final_idx = load_index_i64(
                    p.ssm_state_indices, p.indices_i64, i_n * p.stride_indices_seq);
                if (final_idx > 0) {
                    ht_head_off = final_idx * p.ht_s0 + i_hv * p.ht_s1;
                }
            } else {
                ht_head_off = i_n * p.ht_s0 + i_hv * p.ht_s1;
            }
        } else {
            const int64_t flat_tok = (p.cu_seqlens != nullptr) ? tok_t : (i_n * p.T);
            ht_head_off = flat_tok * p.ht_s0 + i_hv * p.ht_s1;
        }

        const int64_t v_off = i_b * p.v_sb + tok_t * p.v_st + i_hv * p.v_sh;
        const int64_t o_off = i_b * p.o_sb + tok_t * p.o_st + i_hv * p.o_sh;

        float4 h_cur = load4_as_float4<StateT>(h0_base + h0_head_off + v_start * p.h0_s2 + k_off);
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int64_t vr = v_start + r;
            if (vr >= p.V) break;
            float4 h_nxt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r + 1 < ROWS_PER_WARP && (vr + 1) < p.V) {
                h_nxt = load4_as_float4<StateT>(
                    h0_base + h0_head_off + (vr + 1) * p.h0_s2 + k_off);
            }

            h_cur.x *= decay;
            h_cur.y *= decay;
            h_cur.z *= decay;
            h_cur.w *= decay;

            const float kv_dot = warp_reduce_sum(
                h_cur.x * k_reg.x + h_cur.y * k_reg.y +
                h_cur.z * k_reg.z + h_cur.w * k_reg.w);
            const float v_val = to_float<ScalarT>(__ldg(v_base + v_off + vr));
            const float v_delta = (v_val - kv_dot) * b_beta;

            h_cur.x = fmaf(v_delta, k_reg.x, h_cur.x);
            h_cur.y = fmaf(v_delta, k_reg.y, h_cur.y);
            h_cur.z = fmaf(v_delta, k_reg.z, h_cur.z);
            h_cur.w = fmaf(v_delta, k_reg.w, h_cur.w);

            const float out_v = warp_reduce_sum(
                h_cur.x * q_reg.x + h_cur.y * q_reg.y +
                h_cur.z * q_reg.z + h_cur.w * q_reg.w);
            if (lane == 0) {
                o_base[o_off + vr] = from_float<ScalarT>(out_v);
            }
            if (ht_head_off >= 0) {
                store4_from_float4<StateT>(
                    ht_base + ht_head_off + vr * p.ht_s2 + k_off, h_cur);
            }
            h_cur = h_nxt;
        }
        return;
    }

    // Multi-token path (MTP verify / short prefill): process 2 register-resident rows at a time.
    for (int r_blk = 0; r_blk < ROWS_PER_WARP; r_blk += 2) {
        const int64_t v0 = v_start + r_blk;
        if (v0 >= p.V) break;
        const int64_t v1 = v0 + 1;
        const bool has_row1 = (r_blk + 1 < ROWS_PER_WARP) && (v1 < p.V);

        float4 h_reg0 = load4_as_float4<StateT>(h0_base + h0_head_off + v0 * p.h0_s2 + k_off);
        float4 h_reg1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (has_row1) {
            h_reg1 = load4_as_float4<StateT>(h0_base + h0_head_off + v1 * p.h0_s2 + k_off);
        }

        for (int64_t i_t = 0; i_t < seq_len; ++i_t) {
            const int64_t tok_t = bos + i_t;
            const float a_val = load_scalar_as_float(
                p.a, p.a_dtype, i_b * p.a_sb + tok_t * p.a_st + i_hv * p.a_sh);
            const float b_val = load_scalar_as_float(
                p.b, p.b_dtype, i_b * p.b_sb + tok_t * p.b_st + i_hv * p.b_sh);

            const float softplus_x = fast_softplus(
                a_val + dt_bias_val, p.beta_softplus, p.threshold);
            const float decay = __expf(neg_exp_A * softplus_x);
            const float b_beta = fast_sigmoid(b_val) * p.beta_scale;

            const ScalarT* q_row = q_base + i_b * p.q_sb + tok_t * p.q_st + i_h * p.q_sh;
            const ScalarT* k_row = k_base + i_b * p.k_sb + tok_t * p.k_st + i_h * p.k_sh;
            float4 q_reg = load4_as_float4_safe<ScalarT>(q_row + k_off);
            float4 k_reg = load4_as_float4_safe<ScalarT>(k_row + k_off);

            if constexpr (USE_L2NORM) {
                const float q_sq =
                    q_reg.x * q_reg.x + q_reg.y * q_reg.y + q_reg.z * q_reg.z + q_reg.w * q_reg.w;
                const float k_sq =
                    k_reg.x * k_reg.x + k_reg.y * k_reg.y + k_reg.z * k_reg.z + k_reg.w * k_reg.w;
                const float q_mul = rsqrtf(warp_reduce_sum(q_sq) + 1e-6f) * p.scale;
                const float k_mul = rsqrtf(warp_reduce_sum(k_sq) + 1e-6f);
                q_reg.x *= q_mul; q_reg.y *= q_mul; q_reg.z *= q_mul; q_reg.w *= q_mul;
                k_reg.x *= k_mul; k_reg.y *= k_mul; k_reg.z *= k_mul; k_reg.w *= k_mul;
            } else {
                q_reg.x *= p.scale; q_reg.y *= p.scale; q_reg.z *= p.scale; q_reg.w *= p.scale;
            }

            const int64_t v_off = i_b * p.v_sb + tok_t * p.v_st + i_hv * p.v_sh;
            const int64_t o_off = i_b * p.o_sb + tok_t * p.o_st + i_hv * p.o_sh;

            {
                h_reg0.x *= decay; h_reg0.y *= decay; h_reg0.z *= decay; h_reg0.w *= decay;
                const float kv_dot0 = warp_reduce_sum(
                    h_reg0.x * k_reg.x + h_reg0.y * k_reg.y +
                    h_reg0.z * k_reg.z + h_reg0.w * k_reg.w);
                const float v_delta0 =
                    (to_float<ScalarT>(__ldg(v_base + v_off + v0)) - kv_dot0) * b_beta;
                h_reg0.x = fmaf(v_delta0, k_reg.x, h_reg0.x);
                h_reg0.y = fmaf(v_delta0, k_reg.y, h_reg0.y);
                h_reg0.z = fmaf(v_delta0, k_reg.z, h_reg0.z);
                h_reg0.w = fmaf(v_delta0, k_reg.w, h_reg0.w);
                const float out0 = warp_reduce_sum(
                    h_reg0.x * q_reg.x + h_reg0.y * q_reg.y +
                    h_reg0.z * q_reg.z + h_reg0.w * q_reg.w);
                if (lane == 0) o_base[o_off + v0] = from_float<ScalarT>(out0);
            }

            if (has_row1) {
                h_reg1.x *= decay; h_reg1.y *= decay; h_reg1.z *= decay; h_reg1.w *= decay;
                const float kv_dot1 = warp_reduce_sum(
                    h_reg1.x * k_reg.x + h_reg1.y * k_reg.y +
                    h_reg1.z * k_reg.z + h_reg1.w * k_reg.w);
                const float v_delta1 =
                    (to_float<ScalarT>(__ldg(v_base + v_off + v1)) - kv_dot1) * b_beta;
                h_reg1.x = fmaf(v_delta1, k_reg.x, h_reg1.x);
                h_reg1.y = fmaf(v_delta1, k_reg.y, h_reg1.y);
                h_reg1.z = fmaf(v_delta1, k_reg.z, h_reg1.z);
                h_reg1.w = fmaf(v_delta1, k_reg.w, h_reg1.w);
                const float out1 = warp_reduce_sum(
                    h_reg1.x * q_reg.x + h_reg1.y * q_reg.y +
                    h_reg1.z * q_reg.z + h_reg1.w * q_reg.w);
                if (lane == 0) o_base[o_off + v1] = from_float<ScalarT>(out1);
            }

            if (p.inplace_final_state) {
                if (p.ssm_state_indices != nullptr) {
                    if (p.stride_indices_tok != 0 || i_t == seq_len - 1) {
                        const int64_t final_idx = load_index_i64(
                            p.ssm_state_indices,
                            p.indices_i64,
                            i_n * p.stride_indices_seq + i_t * p.stride_indices_tok);
                        if (final_idx > 0) {
                            const int64_t ht_head_off = final_idx * p.ht_s0 + i_hv * p.ht_s1;
                            store4_from_float4<StateT>(
                                ht_base + ht_head_off + v0 * p.ht_s2 + k_off, h_reg0);
                            if (has_row1) {
                                store4_from_float4<StateT>(
                                    ht_base + ht_head_off + v1 * p.ht_s2 + k_off, h_reg1);
                            }
                        }
                    }
                } else if (i_t == seq_len - 1) {
                    const int64_t ht_head_off = i_n * p.ht_s0 + i_hv * p.ht_s1;
                    store4_from_float4<StateT>(
                        ht_base + ht_head_off + v0 * p.ht_s2 + k_off, h_reg0);
                    if (has_row1) {
                        store4_from_float4<StateT>(
                            ht_base + ht_head_off + v1 * p.ht_s2 + k_off, h_reg1);
                    }
                }
            } else {
                const int64_t flat_tok = (p.cu_seqlens != nullptr) ? tok_t : (i_n * p.T + i_t);
                const int64_t ht_head_off = flat_tok * p.ht_s0 + i_hv * p.ht_s1;
                store4_from_float4<StateT>(
                    ht_base + ht_head_off + v0 * p.ht_s2 + k_off, h_reg0);
                if (has_row1) {
                    store4_from_float4<StateT>(
                        ht_base + ht_head_off + v1 * p.ht_s2 + k_off, h_reg1);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Half-warp (16-lane) 128-bit uint4 specialized kernel for K == 128 & 16-bit
// state storage (FP16 / BF16).
// - 8 half-warps (128 threads) per CTA, 16 lanes x 8 elems (16B uint4) = 128.
// - 4-step half_warp_reduce_sum (zero shared memory, zero barriers).
// - Streams ROWS_PER_HW rows with 2-row double buffering for seq_len == 1.
// ---------------------------------------------------------------------------
template <typename ScalarT, typename StateT, bool USE_L2NORM, int ROWS_PER_HW>
__global__ __launch_bounds__(128, 6) void fused_gdn_decode_k128_halfwarp16_kernel(const GdnParams p) {
    constexpr int HALF_WARPS_PER_BLOCK = 8;
    constexpr int ROWS_PER_CTA = HALF_WARPS_PER_BLOCK * ROWS_PER_HW;

    const int hw_id = threadIdx.x >> 4;   // 0..7
    const int hw_lane = threadIdx.x & 15; // 0..15

    const int64_t i_v_blk = static_cast<int64_t>(blockIdx.x);
    const int64_t i_hv = static_cast<int64_t>(blockIdx.y);
    const int64_t i_n = static_cast<int64_t>(blockIdx.z);
    const int64_t v_start = i_v_blk * ROWS_PER_CTA + static_cast<int64_t>(hw_id) * ROWS_PER_HW;
    if (v_start >= p.V) {
        return;
    }
    const int64_t i_h = i_hv / (p.HV / p.H);
    const int64_t k_off = static_cast<int64_t>(hw_lane) * 8;

    int64_t bos = 0;
    int64_t seq_len = p.T;
    int64_t i_b = i_n;
    if (p.cu_seqlens != nullptr) {
        bos = load_index_i64(p.cu_seqlens, p.cu_seqlens_i64, i_n);
        const int64_t eos = load_index_i64(p.cu_seqlens, p.cu_seqlens_i64, i_n + 1);
        seq_len = eos - bos;
        i_b = 0;
    }
    if (seq_len <= 0) {
        return;
    }

    ScalarT* o_base = reinterpret_cast<ScalarT*>(p.o);
    const StateT* h0_base = reinterpret_cast<const StateT*>(p.h0);
    StateT* ht_base = reinterpret_cast<StateT*>(p.ht);

    int64_t init_slot = i_n;
    if (p.ssm_state_indices != nullptr) {
        int64_t i_t_init = 0;
        if (p.num_accepted_tokens != nullptr) {
            i_t_init = load_index_i64(p.num_accepted_tokens, p.num_acc_i64, i_n) - 1;
            if (i_t_init < 0) i_t_init = 0;
        }
        init_slot = load_index_i64(
            p.ssm_state_indices,
            p.indices_i64,
            i_n * p.stride_indices_seq + i_t_init * p.stride_indices_tok);
        if (init_slot <= 0) {
            if (hw_lane == 0) {
                const ScalarT zero_val = from_float<ScalarT>(0.0f);
                for (int64_t i_t = 0; i_t < seq_len; ++i_t) {
                    const int64_t tok_t = bos + i_t;
                    const int64_t o_off = i_b * p.o_sb + tok_t * p.o_st + i_hv * p.o_sh;
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_HW; ++r) {
                        const int64_t vr = v_start + r;
                        if (vr < p.V) {
                            o_base[o_off + vr] = zero_val;
                        }
                    }
                }
            }
            return;
        }
    }

    const float A_log_val = load_scalar_as_float(p.A_log, p.A_log_dtype, i_hv);
    const float neg_exp_A = -__expf(A_log_val);
    const float dt_bias_val = load_scalar_as_float(p.dt_bias, p.dt_bias_dtype, i_hv);

    const ScalarT* q_base = reinterpret_cast<const ScalarT*>(p.q);
    const ScalarT* k_base = reinterpret_cast<const ScalarT*>(p.k);
    const ScalarT* v_base = reinterpret_cast<const ScalarT*>(p.v);
    const int64_t h0_head_off = init_slot * p.h0_s0 + i_hv * p.h0_s1;

    auto load_qk8 = [&](const ScalarT* row_ptr, float out8[8]) {
        if ((reinterpret_cast<uintptr_t>(row_ptr + k_off) & 15u) == 0u) {
            load8_as_floats<ScalarT>(row_ptr + k_off, out8);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                out8[j] = to_float<ScalarT>(row_ptr[k_off + j]);
            }
        }
    };

    if (seq_len == 1) {
        const int64_t tok_t = bos;
        const float a_val = load_scalar_as_float(
            p.a, p.a_dtype, i_b * p.a_sb + tok_t * p.a_st + i_hv * p.a_sh);
        const float b_val = load_scalar_as_float(
            p.b, p.b_dtype, i_b * p.b_sb + tok_t * p.b_st + i_hv * p.b_sh);
        const float softplus_x = fast_softplus(a_val + dt_bias_val, p.beta_softplus, p.threshold);
        const float decay = __expf(neg_exp_A * softplus_x);
        const float b_beta = fast_sigmoid(b_val) * p.beta_scale;

        float q_reg[8], k_reg[8];
        load_qk8(q_base + i_b * p.q_sb + tok_t * p.q_st + i_h * p.q_sh, q_reg);
        load_qk8(k_base + i_b * p.k_sb + tok_t * p.k_st + i_h * p.k_sh, k_reg);

        if constexpr (USE_L2NORM) {
            float q_sq = 0.0f, k_sq = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                q_sq = fmaf(q_reg[j], q_reg[j], q_sq);
                k_sq = fmaf(k_reg[j], k_reg[j], k_sq);
            }
            const float q_mul = rsqrtf(half_warp_reduce_sum(q_sq) + 1e-6f) * p.scale;
            const float k_mul = rsqrtf(half_warp_reduce_sum(k_sq) + 1e-6f);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                q_reg[j] *= q_mul;
                k_reg[j] *= k_mul;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                q_reg[j] *= p.scale;
            }
        }

        int64_t ht_head_off = -1;
        if (p.inplace_final_state) {
            if (p.ssm_state_indices != nullptr) {
                const int64_t final_idx = load_index_i64(
                    p.ssm_state_indices, p.indices_i64, i_n * p.stride_indices_seq);
                if (final_idx > 0) {
                    ht_head_off = final_idx * p.ht_s0 + i_hv * p.ht_s1;
                }
            } else {
                ht_head_off = i_n * p.ht_s0 + i_hv * p.ht_s1;
            }
        } else {
            const int64_t flat_tok = (p.cu_seqlens != nullptr) ? tok_t : (i_n * p.T);
            ht_head_off = flat_tok * p.ht_s0 + i_hv * p.ht_s1;
        }

        const int64_t v_off = i_b * p.v_sb + tok_t * p.v_st + i_hv * p.v_sh;
        const int64_t o_off = i_b * p.o_sb + tok_t * p.o_st + i_hv * p.o_sh;

        float h_cur[8], h_nxt[8];
        load8_as_floats<StateT>(h0_base + h0_head_off + v_start * p.h0_s2 + k_off, h_cur);

        #pragma unroll
        for (int r = 0; r < ROWS_PER_HW; ++r) {
            const int64_t vr = v_start + r;
            if (vr >= p.V) break;
            if (r + 1 < ROWS_PER_HW && (vr + 1) < p.V) {
                load8_as_floats<StateT>(
                    h0_base + h0_head_off + (vr + 1) * p.h0_s2 + k_off, h_nxt);
            }

            float kv_part = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                h_cur[j] *= decay;
                kv_part = fmaf(h_cur[j], k_reg[j], kv_part);
            }
            const float kv_dot = half_warp_reduce_sum(kv_part);
            const float v_val = to_float<ScalarT>(__ldg(v_base + v_off + vr));
            const float v_delta = (v_val - kv_dot) * b_beta;

            float o_part = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                h_cur[j] = fmaf(v_delta, k_reg[j], h_cur[j]);
                o_part = fmaf(h_cur[j], q_reg[j], o_part);
            }
            const float out_v = half_warp_reduce_sum(o_part);
            if (hw_lane == 0) {
                o_base[o_off + vr] = from_float<ScalarT>(out_v);
            }
            if (ht_head_off >= 0) {
                store8_from_floats<StateT>(
                    ht_base + ht_head_off + vr * p.ht_s2 + k_off, h_cur);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                h_cur[j] = h_nxt[j];
            }
        }
        return;
    }

    // Multi-token path (MTP verify): register-resident 1 row per half-warp loop.
    for (int r = 0; r < ROWS_PER_HW; ++r) {
        const int64_t vr = v_start + r;
        if (vr >= p.V) break;
        float h_reg[8];
        load8_as_floats<StateT>(h0_base + h0_head_off + vr * p.h0_s2 + k_off, h_reg);

        for (int64_t i_t = 0; i_t < seq_len; ++i_t) {
            const int64_t tok_t = bos + i_t;
            const float a_val = load_scalar_as_float(
                p.a, p.a_dtype, i_b * p.a_sb + tok_t * p.a_st + i_hv * p.a_sh);
            const float b_val = load_scalar_as_float(
                p.b, p.b_dtype, i_b * p.b_sb + tok_t * p.b_st + i_hv * p.b_sh);
            const float softplus_x = fast_softplus(
                a_val + dt_bias_val, p.beta_softplus, p.threshold);
            const float decay = __expf(neg_exp_A * softplus_x);
            const float b_beta = fast_sigmoid(b_val) * p.beta_scale;

            float q_reg[8], k_reg[8];
            load_qk8(q_base + i_b * p.q_sb + tok_t * p.q_st + i_h * p.q_sh, q_reg);
            load_qk8(k_base + i_b * p.k_sb + tok_t * p.k_st + i_h * p.k_sh, k_reg);

            if constexpr (USE_L2NORM) {
                float q_sq = 0.0f, k_sq = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    q_sq = fmaf(q_reg[j], q_reg[j], q_sq);
                    k_sq = fmaf(k_reg[j], k_reg[j], k_sq);
                }
                const float q_mul = rsqrtf(half_warp_reduce_sum(q_sq) + 1e-6f) * p.scale;
                const float k_mul = rsqrtf(half_warp_reduce_sum(k_sq) + 1e-6f);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    q_reg[j] *= q_mul;
                    k_reg[j] *= k_mul;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    q_reg[j] *= p.scale;
                }
            }

            const int64_t v_off = i_b * p.v_sb + tok_t * p.v_st + i_hv * p.v_sh;
            const int64_t o_off = i_b * p.o_sb + tok_t * p.o_st + i_hv * p.o_sh;

            float kv_part = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                h_reg[j] *= decay;
                kv_part = fmaf(h_reg[j], k_reg[j], kv_part);
            }
            const float kv_dot = half_warp_reduce_sum(kv_part);
            const float v_delta =
                (to_float<ScalarT>(__ldg(v_base + v_off + vr)) - kv_dot) * b_beta;

            float o_part = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                h_reg[j] = fmaf(v_delta, k_reg[j], h_reg[j]);
                o_part = fmaf(h_reg[j], q_reg[j], o_part);
            }
            const float out_v = half_warp_reduce_sum(o_part);
            if (hw_lane == 0) {
                o_base[o_off + vr] = from_float<ScalarT>(out_v);
            }

            if (p.inplace_final_state) {
                if (p.ssm_state_indices != nullptr) {
                    if (p.stride_indices_tok != 0 || i_t == seq_len - 1) {
                        const int64_t final_idx = load_index_i64(
                            p.ssm_state_indices,
                            p.indices_i64,
                            i_n * p.stride_indices_seq + i_t * p.stride_indices_tok);
                        if (final_idx > 0) {
                            const int64_t ht_head_off = final_idx * p.ht_s0 + i_hv * p.ht_s1;
                            store8_from_floats<StateT>(
                                ht_base + ht_head_off + vr * p.ht_s2 + k_off, h_reg);
                        }
                    }
                } else if (i_t == seq_len - 1) {
                    const int64_t ht_head_off = i_n * p.ht_s0 + i_hv * p.ht_s1;
                    store8_from_floats<StateT>(
                        ht_base + ht_head_off + vr * p.ht_s2 + k_off, h_reg);
                }
            } else {
                const int64_t flat_tok = (p.cu_seqlens != nullptr) ? tok_t : (i_n * p.T + i_t);
                const int64_t ht_head_off = flat_tok * p.ht_s0 + i_hv * p.ht_s1;
                store8_from_floats<StateT>(
                    ht_base + ht_head_off + vr * p.ht_s2 + k_off, h_reg);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Generic kernel for arbitrary K <= 256 (1 warp per v_idx, 128 threads/CTA).
// ---------------------------------------------------------------------------
template <typename ScalarT, typename StateT, bool USE_L2NORM>
__global__ __launch_bounds__(128, 4) void fused_gdn_decode_generic_kernel(const GdnParams p) {
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int MAX_K_ITERS = 8;  // supports K up to 32 * 8 = 256

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int64_t i_n = static_cast<int64_t>(blockIdx.x);
    const int64_t i_hv = static_cast<int64_t>(blockIdx.y);
    const int64_t v_idx = static_cast<int64_t>(blockIdx.z) * WARPS_PER_BLOCK + warp_id;
    if (v_idx >= p.V) {
        return;
    }
    const int64_t i_h = i_hv / (p.HV / p.H);

    int64_t bos = 0;
    int64_t seq_len = p.T;
    int64_t i_b = i_n;
    if (p.cu_seqlens != nullptr) {
        bos = load_index_i64(p.cu_seqlens, p.cu_seqlens_i64, i_n);
        const int64_t eos = load_index_i64(p.cu_seqlens, p.cu_seqlens_i64, i_n + 1);
        seq_len = eos - bos;
        i_b = 0;
    }
    if (seq_len <= 0) {
        return;
    }

    ScalarT* o_base = reinterpret_cast<ScalarT*>(p.o);
    const StateT* h0_base = reinterpret_cast<const StateT*>(p.h0);
    StateT* ht_base = reinterpret_cast<StateT*>(p.ht);

    int64_t init_slot = i_n;
    if (p.ssm_state_indices != nullptr) {
        int64_t i_t_init = 0;
        if (p.num_accepted_tokens != nullptr) {
            i_t_init = load_index_i64(p.num_accepted_tokens, p.num_acc_i64, i_n) - 1;
            if (i_t_init < 0) i_t_init = 0;
        }
        init_slot = load_index_i64(
            p.ssm_state_indices,
            p.indices_i64,
            i_n * p.stride_indices_seq + i_t_init * p.stride_indices_tok);
        if (init_slot <= 0) {
            if (lane == 0) {
                const ScalarT zero_val = from_float<ScalarT>(0.0f);
                for (int64_t i_t = 0; i_t < seq_len; ++i_t) {
                    const int64_t tok_t = bos + i_t;
                    o_base[i_b * p.o_sb + tok_t * p.o_st + i_hv * p.o_sh + v_idx] = zero_val;
                }
            }
            return;
        }
    }

    float h_buf[MAX_K_ITERS];
    const int64_t h0_row_off = init_slot * p.h0_s0 + i_hv * p.h0_s1 + v_idx * p.h0_s2;
    #pragma unroll
    for (int it = 0; it < MAX_K_ITERS; ++it) {
        const int64_t k_idx = lane + it * 32;
        h_buf[it] = (k_idx < p.K) ? to_float<StateT>(h0_base[h0_row_off + k_idx]) : 0.0f;
    }

    const float A_log_val = load_scalar_as_float(p.A_log, p.A_log_dtype, i_hv);
    const float neg_exp_A = -__expf(A_log_val);
    const float dt_bias_val = load_scalar_as_float(p.dt_bias, p.dt_bias_dtype, i_hv);

    const ScalarT* q_base = reinterpret_cast<const ScalarT*>(p.q);
    const ScalarT* k_base = reinterpret_cast<const ScalarT*>(p.k);
    const ScalarT* v_base = reinterpret_cast<const ScalarT*>(p.v);

    for (int64_t i_t = 0; i_t < seq_len; ++i_t) {
        const int64_t tok_t = bos + i_t;
        const float a_val = load_scalar_as_float(
            p.a, p.a_dtype, i_b * p.a_sb + tok_t * p.a_st + i_hv * p.a_sh);
        const float b_val = load_scalar_as_float(
            p.b, p.b_dtype, i_b * p.b_sb + tok_t * p.b_st + i_hv * p.b_sh);

        const float softplus_x = fast_softplus(
            a_val + dt_bias_val, p.beta_softplus, p.threshold);
        const float decay = __expf(neg_exp_A * softplus_x);
        const float b_beta = fast_sigmoid(b_val) * p.beta_scale;

        const ScalarT* q_row = q_base + i_b * p.q_sb + tok_t * p.q_st + i_h * p.q_sh;
        const ScalarT* k_row = k_base + i_b * p.k_sb + tok_t * p.k_st + i_h * p.k_sh;

        float q_buf[MAX_K_ITERS];
        float k_buf[MAX_K_ITERS];
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        #pragma unroll
        for (int it = 0; it < MAX_K_ITERS; ++it) {
            const int64_t k_idx = lane + it * 32;
            if (k_idx < p.K) {
                q_buf[it] = to_float<ScalarT>(__ldg(q_row + k_idx));
                k_buf[it] = to_float<ScalarT>(__ldg(k_row + k_idx));
                q_sq += q_buf[it] * q_buf[it];
                k_sq += k_buf[it] * k_buf[it];
            } else {
                q_buf[it] = 0.0f;
                k_buf[it] = 0.0f;
            }
        }

        const float q_mul = USE_L2NORM ? (rsqrtf(warp_reduce_sum(q_sq) + 1e-6f) * p.scale) : p.scale;
        const float k_mul = USE_L2NORM ? rsqrtf(warp_reduce_sum(k_sq) + 1e-6f) : 1.0f;

        float kv_partial = 0.0f;
        #pragma unroll
        for (int it = 0; it < MAX_K_ITERS; ++it) {
            q_buf[it] *= q_mul;
            k_buf[it] *= k_mul;
            h_buf[it] *= decay;
            kv_partial += h_buf[it] * k_buf[it];
        }
        const float kv_dot = warp_reduce_sum(kv_partial);
        const float v_val = to_float<ScalarT>(
            __ldg(v_base + i_b * p.v_sb + tok_t * p.v_st + i_hv * p.v_sh + v_idx));
        const float v_delta = (v_val - kv_dot) * b_beta;

        float out_partial = 0.0f;
        #pragma unroll
        for (int it = 0; it < MAX_K_ITERS; ++it) {
            h_buf[it] = fmaf(v_delta, k_buf[it], h_buf[it]);
            out_partial += h_buf[it] * q_buf[it];
        }
        const float out_val = warp_reduce_sum(out_partial);
        if (lane == 0) {
            o_base[i_b * p.o_sb + tok_t * p.o_st + i_hv * p.o_sh + v_idx] =
                from_float<ScalarT>(out_val);
        }

        bool should_write = false;
        int64_t write_slot = -1;
        if (p.inplace_final_state) {
            if (p.ssm_state_indices != nullptr) {
                if (p.stride_indices_tok != 0 || i_t == seq_len - 1) {
                    write_slot = load_index_i64(
                        p.ssm_state_indices,
                        p.indices_i64,
                        i_n * p.stride_indices_seq + i_t * p.stride_indices_tok);
                    should_write = (write_slot > 0);
                }
            } else if (i_t == seq_len - 1) {
                write_slot = i_n;
                should_write = true;
            }
        } else {
            write_slot = (p.cu_seqlens != nullptr) ? tok_t : (i_n * p.T + i_t);
            should_write = true;
        }

        if (should_write) {
            const int64_t ht_row_off = write_slot * p.ht_s0 + i_hv * p.ht_s1 + v_idx * p.ht_s2;
            #pragma unroll
            for (int it = 0; it < MAX_K_ITERS; ++it) {
                const int64_t k_idx = lane + it * 32;
                if (k_idx < p.K) {
                    ht_base[ht_row_off + k_idx] = from_float<StateT>(h_buf[it]);
                }
            }
        }
    }
}

template <typename ScalarT, typename StateT>
void launch_gdn_typed(const GdnParams& p, bool use_qk_l2norm, cudaStream_t stream) {
    const dim3 block(128);
    if constexpr (sizeof(StateT) == 2) {
        const bool aligned_k128_u4 =
            (p.K == 128) &&
            ((p.h0_s0 & 7) == 0) && ((p.h0_s1 & 7) == 0) && ((p.h0_s2 & 7) == 0) &&
            ((p.ht_s0 & 7) == 0) && ((p.ht_s1 & 7) == 0) && ((p.ht_s2 & 7) == 0);
        if (aligned_k128_u4) {
            if (p.N <= 2) {
                constexpr int ROWS_PER_HW = 2;  // 8 half-warps * 2 = 16 rows/CTA -> 256 CTAs @ N=1
                constexpr int ROWS_PER_CTA = 8 * ROWS_PER_HW;
                const dim3 grid(
                    static_cast<unsigned int>((p.V + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
                    static_cast<unsigned int>(p.HV),
                    static_cast<unsigned int>(p.N));
                if (use_qk_l2norm) {
                    fused_gdn_decode_k128_halfwarp16_kernel<ScalarT, StateT, true, ROWS_PER_HW>
                        <<<grid, block, 0, stream>>>(p);
                } else {
                    fused_gdn_decode_k128_halfwarp16_kernel<ScalarT, StateT, false, ROWS_PER_HW>
                        <<<grid, block, 0, stream>>>(p);
                }
            } else {
                constexpr int ROWS_PER_HW = 4;  // 8 half-warps * 4 = 32 rows/CTA -> NV=4 (4x fewer CTAs)
                constexpr int ROWS_PER_CTA = 8 * ROWS_PER_HW;
                const dim3 grid(
                    static_cast<unsigned int>((p.V + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
                    static_cast<unsigned int>(p.HV),
                    static_cast<unsigned int>(p.N));
                if (use_qk_l2norm) {
                    fused_gdn_decode_k128_halfwarp16_kernel<ScalarT, StateT, true, ROWS_PER_HW>
                        <<<grid, block, 0, stream>>>(p);
                } else {
                    fused_gdn_decode_k128_halfwarp16_kernel<ScalarT, StateT, false, ROWS_PER_HW>
                        <<<grid, block, 0, stream>>>(p);
                }
            }
            return;
        }
    } else {
        const bool aligned_k128_f4 =
            (p.K == 128) &&
            ((p.h0_s0 & 3) == 0) && ((p.h0_s1 & 3) == 0) && ((p.h0_s2 & 3) == 0) &&
            ((p.ht_s0 & 3) == 0) && ((p.ht_s1 & 3) == 0) && ((p.ht_s2 & 3) == 0);
        if (aligned_k128_f4) {
            if (p.N <= 2) {
                constexpr int ROWS_PER_WARP = 4;  // 4 warps * 4 = 16 rows/CTA -> 256 CTAs @ N=1
                constexpr int ROWS_PER_CTA = 4 * ROWS_PER_WARP;
                const dim3 grid(
                    static_cast<unsigned int>((p.V + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
                    static_cast<unsigned int>(p.HV),
                    static_cast<unsigned int>(p.N));
                if (use_qk_l2norm) {
                    fused_gdn_decode_k128_fp32_kernel<ScalarT, StateT, true, ROWS_PER_WARP>
                        <<<grid, block, 0, stream>>>(p);
                } else {
                    fused_gdn_decode_k128_fp32_kernel<ScalarT, StateT, false, ROWS_PER_WARP>
                        <<<grid, block, 0, stream>>>(p);
                }
            } else {
                constexpr int ROWS_PER_WARP = 8;  // 4 warps * 8 = 32 rows/CTA -> NV=4 (4x fewer CTAs)
                constexpr int ROWS_PER_CTA = 4 * ROWS_PER_WARP;
                const dim3 grid(
                    static_cast<unsigned int>((p.V + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
                    static_cast<unsigned int>(p.HV),
                    static_cast<unsigned int>(p.N));
                if (use_qk_l2norm) {
                    fused_gdn_decode_k128_fp32_kernel<ScalarT, StateT, true, ROWS_PER_WARP>
                        <<<grid, block, 0, stream>>>(p);
                } else {
                    fused_gdn_decode_k128_fp32_kernel<ScalarT, StateT, false, ROWS_PER_WARP>
                        <<<grid, block, 0, stream>>>(p);
                }
            }
            return;
        }
    }

    TORCH_CHECK(p.K <= 256, "fused_gdn_decode supports K <= 256, got K=", p.K);
    constexpr int ROWS_PER_CTA = 4;
    const dim3 grid(
        static_cast<unsigned int>(p.N),
        static_cast<unsigned int>(p.HV),
        static_cast<unsigned int>((p.V + ROWS_PER_CTA - 1) / ROWS_PER_CTA));
    if (use_qk_l2norm) {
        fused_gdn_decode_generic_kernel<ScalarT, StateT, true><<<grid, block, 0, stream>>>(p);
    } else {
        fused_gdn_decode_generic_kernel<ScalarT, StateT, false><<<grid, block, 0, stream>>>(p);
    }
}

template <typename ScalarT>
void dispatch_gdn_state_dtype(
    at::ScalarType state_dtype, const GdnParams& p, bool use_qk_l2norm, cudaStream_t stream) {
    if (state_dtype == at::kFloat) {
        launch_gdn_typed<ScalarT, float>(p, use_qk_l2norm, stream);
    } else if (state_dtype == at::kHalf) {
        launch_gdn_typed<ScalarT, __half>(p, use_qk_l2norm, stream);
    } else if (state_dtype == at::kBFloat16) {
        launch_gdn_typed<ScalarT, __nv_bfloat16>(p, use_qk_l2norm, stream);
    } else {
        TORCH_CHECK(false, "fused_gdn_decode: unsupported state dtype ", state_dtype);
    }
}

}  // namespace

at::Tensor fused_gdn_decode_cuda(
    const at::Tensor& A_log,
    const at::Tensor& a_in,
    const at::Tensor& b_in,
    const at::Tensor& dt_bias,
    const at::Tensor& q_in,
    const at::Tensor& k_in,
    const at::Tensor& v_in,
    at::Tensor& h0,
    std::optional<at::Tensor> ht_opt,
    std::optional<at::Tensor> cu_seqlens_opt,
    std::optional<at::Tensor> ssm_state_indices_opt,
    std::optional<at::Tensor> num_accepted_tokens_opt,
    double beta_softplus,
    double threshold,
    double scale,
    bool inplace_final_state,
    bool use_qk_l2norm,
    double beta_scale) {
    TORCH_CHECK(q_in.is_cuda(), "q must be a CUDA tensor");
    TORCH_CHECK(q_in.dim() == 4 && k_in.dim() == 4 && v_in.dim() == 4,
                "q, k, v must be 4D [B, T, H/HV, K/V]");
    TORCH_CHECK(h0.dim() == 4, "h0 must be 4D [num_slots, HV, V, K]");

    const at::cuda::CUDAGuard device_guard(q_in.device());

    // Ensure innermost stride == 1 only when needed (avoids unnecessary copies).
    at::Tensor A_log_c = A_log.is_contiguous() ? A_log : A_log.contiguous();
    at::Tensor dt_bias_c = dt_bias.is_contiguous() ? dt_bias : dt_bias.contiguous();
    at::Tensor q = (q_in.stride(3) == 1) ? q_in : q_in.contiguous();
    at::Tensor k = (k_in.stride(3) == 1) ? k_in : k_in.contiguous();
    at::Tensor v = (v_in.stride(3) == 1) ? v_in : v_in.contiguous();
    at::Tensor a = (a_in.dim() == 2) ? a_in.unsqueeze(0) : a_in;
    at::Tensor b = (b_in.dim() == 2) ? b_in.unsqueeze(0) : b_in;

    TORCH_CHECK(a.dim() == 3 && b.dim() == 3, "a and b must be 3D [B, T, HV]");
    TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(),
                "q, k, v must share the same dtype");
    TORCH_CHECK(h0.stride(3) == 1, "h0 must be contiguous along the last (K) dimension");

    const int64_t B = q.size(0);
    const int64_t T = q.size(1);
    const int64_t H = q.size(2);
    const int64_t K = q.size(3);
    const int64_t HV = v.size(2);
    const int64_t V = v.size(3);
    TORCH_CHECK(HV % H == 0, "HV must be divisible by H");

    at::Tensor ht;
    if (ht_opt.has_value()) {
        ht = ht_opt.value();
    } else {
        TORCH_CHECK(inplace_final_state,
                    "ht must be provided when inplace_final_state=False");
        ht = h0;
    }
    TORCH_CHECK(ht.is_cuda() && ht.dim() == 4 && ht.stride(3) == 1,
                "ht must be a 4D CUDA tensor with stride(-1) == 1");
    TORCH_CHECK(ht.scalar_type() == h0.scalar_type(),
                "ht and h0 must have the same dtype");

    at::Tensor o = at::empty({B, T, HV, V}, v.options());
    if (B == 0 || T == 0) {
        return o;
    }

    int64_t N = B;
    const void* cu_seqlens_ptr = nullptr;
    bool cu_seqlens_i64 = false;
    at::Tensor cu_c;
    if (cu_seqlens_opt.has_value()) {
        cu_c = cu_seqlens_opt.value().is_contiguous()
                   ? cu_seqlens_opt.value()
                   : cu_seqlens_opt.value().contiguous();
        TORCH_CHECK(B == 1, "cu_seqlens requires B == 1");
        TORCH_CHECK(cu_c.dim() == 1 && cu_c.size(0) >= 1, "cu_seqlens must be 1D");
        N = cu_c.size(0) - 1;
        if (N <= 0) {
            return o;
        }
        cu_seqlens_i64 = (cu_c.scalar_type() == at::kLong);
        TORCH_CHECK(cu_seqlens_i64 || cu_c.scalar_type() == at::kInt,
                    "cu_seqlens must be int32 or int64");
        cu_seqlens_ptr = cu_c.data_ptr();
    }

    const void* indices_ptr = nullptr;
    bool indices_i64 = false;
    int64_t stride_indices_seq = 0;
    int64_t stride_indices_tok = 0;
    if (ssm_state_indices_opt.has_value()) {
        const at::Tensor& idx = ssm_state_indices_opt.value();
        TORCH_CHECK(idx.dim() == 1 || idx.dim() == 2,
                    "ssm_state_indices must be 1D or 2D");
        indices_i64 = (idx.scalar_type() == at::kLong);
        TORCH_CHECK(indices_i64 || idx.scalar_type() == at::kInt,
                    "ssm_state_indices must be int32 or int64");
        indices_ptr = idx.data_ptr();
        stride_indices_seq = idx.stride(0);
        stride_indices_tok = (idx.dim() == 2) ? idx.stride(1) : 0;
    }

    const void* num_acc_ptr = nullptr;
    bool num_acc_i64 = false;
    at::Tensor na_c;
    if (num_accepted_tokens_opt.has_value()) {
        na_c = num_accepted_tokens_opt.value().is_contiguous()
                   ? num_accepted_tokens_opt.value()
                   : num_accepted_tokens_opt.value().contiguous();
        TORCH_CHECK(na_c.dim() == 1, "num_accepted_tokens must be 1D");
        num_acc_i64 = (na_c.scalar_type() == at::kLong);
        TORCH_CHECK(num_acc_i64 || na_c.scalar_type() == at::kInt,
                    "num_accepted_tokens must be int32 or int64");
        num_acc_ptr = na_c.data_ptr();
    }

    GdnParams p{};
    p.A_log = A_log_c.data_ptr();
    p.a = a.data_ptr();
    p.b = b.data_ptr();
    p.dt_bias = dt_bias_c.data_ptr();
    p.q = q.data_ptr();
    p.k = k.data_ptr();
    p.v = v.data_ptr();
    p.h0 = h0.data_ptr();
    p.ht = ht.data_ptr();
    p.o = o.data_ptr();

    p.cu_seqlens = cu_seqlens_ptr;
    p.ssm_state_indices = indices_ptr;
    p.num_accepted_tokens = num_acc_ptr;

    p.A_log_dtype = scalar_dtype_code(A_log.scalar_type());
    p.a_dtype = scalar_dtype_code(a.scalar_type());
    p.b_dtype = scalar_dtype_code(b.scalar_type());
    p.dt_bias_dtype = scalar_dtype_code(dt_bias.scalar_type());

    p.cu_seqlens_i64 = cu_seqlens_i64;
    p.indices_i64 = indices_i64;
    p.num_acc_i64 = num_acc_i64;
    p.inplace_final_state = inplace_final_state;

    p.B = B;
    p.T = T;
    p.N = N;
    p.H = H;
    p.HV = HV;
    p.K = K;
    p.V = V;

    p.a_sb = a.stride(0); p.a_st = a.stride(1); p.a_sh = a.stride(2);
    p.b_sb = b.stride(0); p.b_st = b.stride(1); p.b_sh = b.stride(2);
    p.q_sb = q.stride(0); p.q_st = q.stride(1); p.q_sh = q.stride(2);
    p.k_sb = k.stride(0); p.k_st = k.stride(1); p.k_sh = k.stride(2);
    p.v_sb = v.stride(0); p.v_st = v.stride(1); p.v_sh = v.stride(2);
    p.o_sb = o.stride(0); p.o_st = o.stride(1); p.o_sh = o.stride(2);

    p.h0_s0 = h0.stride(0); p.h0_s1 = h0.stride(1); p.h0_s2 = h0.stride(2);
    p.ht_s0 = ht.stride(0); p.ht_s1 = ht.stride(1); p.ht_s2 = ht.stride(2);

    p.stride_indices_seq = stride_indices_seq;
    p.stride_indices_tok = stride_indices_tok;

    p.beta_softplus = static_cast<float>(beta_softplus);
    p.threshold = static_cast<float>(threshold);
    p.scale = static_cast<float>(scale);
    p.beta_scale = static_cast<float>(beta_scale);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (q.scalar_type() == at::kBFloat16) {
        dispatch_gdn_state_dtype<__nv_bfloat16>(h0.scalar_type(), p, use_qk_l2norm, stream);
    } else if (q.scalar_type() == at::kHalf) {
        dispatch_gdn_state_dtype<__half>(h0.scalar_type(), p, use_qk_l2norm, stream);
    } else {
        TORCH_CHECK(false, "fused_gdn_decode: q/k/v must be bfloat16 or float16, got ",
                    q.scalar_type());
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return o;
}

}  // namespace custom_infer
