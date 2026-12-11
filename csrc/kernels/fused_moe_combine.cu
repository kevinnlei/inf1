#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <optional>
#include <tuple>

#include "cuda_compat.cuh"

namespace custom_infer {

namespace {

inline int moe_dtype_code(at::ScalarType dt) {
    if (dt == at::kFloat) return 0;
    if (dt == at::kHalf) return 1;
    if (dt == at::kBFloat16) return 2;
    TORCH_CHECK(false, "Unsupported gate dtype for fused_moe_combine: ", dt);
}

// ---------------------------------------------------------------------------
// Single-pass vectorized MoE + shared expert combine:
//   out = routed_out + sigmoid(shared_gate) * shared_out (+ residual)
// Uses 128-bit `uint4` loads/stores (8 BF16/FP16 values per thread).
// ---------------------------------------------------------------------------
template <typename ScalarT, bool HAS_RESIDUAL, bool GATE_PER_ELEM>
__global__ __launch_bounds__(256, 4) void fused_moe_combine_vec8_kernel(
    const ScalarT* __restrict__ routed,
    const ScalarT* __restrict__ shared,
    const void* __restrict__ gate,
    int gate_dtype,
    const ScalarT* __restrict__ residual,
    ScalarT* __restrict__ out,
    int64_t total_vec8,
    int64_t H_vec8) {
    const int64_t vec_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vec_idx >= total_vec8) {
        return;
    }

    const int64_t elem_off = vec_idx * 8;
    const int64_t row = vec_idx / H_vec8;

    float r[8];
    float s[8];
    load8_as_floats<ScalarT>(routed + elem_off, r);
    load8_as_floats<ScalarT>(shared + elem_off, s);

    float res[8];
    if constexpr (HAS_RESIDUAL) {
        load8_as_floats<ScalarT>(residual + elem_off, res);
    }

    float ov[8];
    if constexpr (GATE_PER_ELEM) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float g = fast_sigmoid(load_scalar_as_float(gate, gate_dtype, elem_off + i));
            float val = fmaf(g, s[i], r[i]);
            if constexpr (HAS_RESIDUAL) {
                val += res[i];
            }
            ov[i] = val;
        }
    } else {
        const float g = fast_sigmoid(load_scalar_as_float(gate, gate_dtype, row));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float val = fmaf(g, s[i], r[i]);
            if constexpr (HAS_RESIDUAL) {
                val += res[i];
            }
            ov[i] = val;
        }
    }

    store8_from_floats<ScalarT>(out + elem_off, ov);
}

template <typename ScalarT, bool HAS_RESIDUAL, bool GATE_PER_ELEM>
__global__ void fused_moe_combine_scalar_kernel(
    const ScalarT* __restrict__ routed,
    const ScalarT* __restrict__ shared,
    const void* __restrict__ gate,
    int gate_dtype,
    const ScalarT* __restrict__ residual,
    ScalarT* __restrict__ out,
    int64_t total_elems,
    int64_t H) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) {
        return;
    }
    const int64_t gate_idx = GATE_PER_ELEM ? idx : (idx / H);
    const float g = fast_sigmoid(load_scalar_as_float(gate, gate_dtype, gate_idx));
    float val = fmaf(g, to_float<ScalarT>(shared[idx]), to_float<ScalarT>(routed[idx]));
    if constexpr (HAS_RESIDUAL) {
        val += to_float<ScalarT>(residual[idx]);
    }
    out[idx] = from_float<ScalarT>(val);
}

// ---------------------------------------------------------------------------
// Single-pass vectorized MoE combine + residual add + (Gemma/standard) RMSNorm
// specialized for H == 2048 (256 threads * 8 elems/thread = 2048 exact!).
//
// Keeps the combined hidden state `h[8]` in registers across RMS reduction:
// zero second HBM2 read of `h`, writing both `updated_residual` and `normed_out`
// in one coalesced 128-bit `uint4` pass!
// ---------------------------------------------------------------------------
template <typename ScalarT, typename WeightT, bool HAS_RESIDUAL, bool GATE_PER_ELEM, bool GEMMA_STYLE>
__global__ __launch_bounds__(256, 4) void fused_moe_combine_rmsnorm_h2048_kernel(
    const ScalarT* __restrict__ routed,
    const ScalarT* __restrict__ shared,
    const void* __restrict__ gate,
    int gate_dtype,
    const ScalarT* __restrict__ residual,
    const WeightT* __restrict__ norm_weight,
    ScalarT* __restrict__ normed_out,
    ScalarT* __restrict__ updated_residual,
    float eps) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int NUM_WARPS = BLOCK_SIZE / 32;  // 8 warps

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t col_off = static_cast<int64_t>(tid) * 8;
    const int64_t elem_off = row * 2048 + col_off;

    float r[8], s[8], w[8];
    load8_as_floats<ScalarT>(routed + elem_off, r);
    load8_as_floats<ScalarT>(shared + elem_off, s);
    load8_as_floats<WeightT>(norm_weight + col_off, w);

    float res[8];
    if constexpr (HAS_RESIDUAL) {
        load8_as_floats<ScalarT>(residual + elem_off, res);
    }

    float h[8];
    float local_sq = 0.0f;
    if constexpr (GATE_PER_ELEM) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float g = fast_sigmoid(load_scalar_as_float(gate, gate_dtype, elem_off + i));
            float val = fmaf(g, s[i], r[i]);
            if constexpr (HAS_RESIDUAL) {
                val += res[i];
            }
            h[i] = val;
            local_sq = fmaf(val, val, local_sq);
        }
    } else {
        const float g = fast_sigmoid(load_scalar_as_float(gate, gate_dtype, row));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float val = fmaf(g, s[i], r[i]);
            if constexpr (HAS_RESIDUAL) {
                val += res[i];
            }
            h[i] = val;
            local_sq = fmaf(val, val, local_sq);
        }
    }

    store8_from_floats<ScalarT>(updated_residual + elem_off, h);

    float warp_sum = warp_reduce_sum(local_sq);
    __shared__ float s_warp[NUM_WARPS];
    if (lane == 0) {
        s_warp[warp_id] = warp_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        float block_sum = (lane < NUM_WARPS) ? s_warp[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            s_warp[0] = rsqrtf(block_sum * (1.0f / 2048.0f) + eps);
        }
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    float ov[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float scale_w = GEMMA_STYLE ? (1.0f + w[i]) : w[i];
        ov[i] = h[i] * inv_rms * scale_w;
    }
    store8_from_floats<ScalarT>(normed_out + elem_off, ov);
}

// Generic MoE combine + RMSNorm for arbitrary H != 2048.
template <typename ScalarT, typename WeightT, bool HAS_RESIDUAL, bool GATE_PER_ELEM, bool GEMMA_STYLE>
__global__ void fused_moe_combine_rmsnorm_generic_kernel(
    const ScalarT* __restrict__ routed,
    const ScalarT* __restrict__ shared,
    const void* __restrict__ gate,
    int gate_dtype,
    const ScalarT* __restrict__ residual,
    const WeightT* __restrict__ norm_weight,
    ScalarT* __restrict__ normed_out,
    ScalarT* __restrict__ updated_residual,
    int64_t H,
    float eps) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int NUM_WARPS = BLOCK_SIZE / 32;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t row_off = row * H;

    const float row_gate =
        GATE_PER_ELEM ? 0.0f : fast_sigmoid(load_scalar_as_float(gate, gate_dtype, row));

    float local_sq = 0.0f;
    for (int64_t c = tid; c < H; c += BLOCK_SIZE) {
        const float g = GATE_PER_ELEM
                            ? fast_sigmoid(load_scalar_as_float(gate, gate_dtype, row_off + c))
                            : row_gate;
        float val = fmaf(g, to_float<ScalarT>(shared[row_off + c]),
                         to_float<ScalarT>(routed[row_off + c]));
        if constexpr (HAS_RESIDUAL) {
            val += to_float<ScalarT>(residual[row_off + c]);
        }
        updated_residual[row_off + c] = from_float<ScalarT>(val);
        local_sq = fmaf(val, val, local_sq);
    }

    float warp_sum = warp_reduce_sum(local_sq);
    __shared__ float s_warp[NUM_WARPS];
    if (lane == 0) {
        s_warp[warp_id] = warp_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        float block_sum = (lane < NUM_WARPS) ? s_warp[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            s_warp[0] = rsqrtf(block_sum / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    for (int64_t c = tid; c < H; c += BLOCK_SIZE) {
        const float h_val = to_float<ScalarT>(updated_residual[row_off + c]);
        const float w_val = to_float<WeightT>(norm_weight[c]);
        const float scale_w = GEMMA_STYLE ? (1.0f + w_val) : w_val;
        normed_out[row_off + c] = from_float<ScalarT>(h_val * inv_rms * scale_w);
    }
}

template <typename ScalarT, bool HAS_RESIDUAL, bool GATE_PER_ELEM>
void launch_moe_combine_typed(
    const ScalarT* routed,
    const ScalarT* shared,
    const void* gate,
    int gate_dtype,
    const ScalarT* residual,
    ScalarT* out,
    int64_t M,
    int64_t H,
    cudaStream_t stream) {
    const bool vec8_ok =
        ((H & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(routed) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(shared) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(out) & 15) == 0) &&
        (!HAS_RESIDUAL || ((reinterpret_cast<uintptr_t>(residual) & 15) == 0));

    if (vec8_ok) {
        const int64_t H_vec8 = H >> 3;
        const int64_t total_vec8 = M * H_vec8;
        constexpr int BLOCK = 256;
        const int64_t grid = (total_vec8 + BLOCK - 1) / BLOCK;
        fused_moe_combine_vec8_kernel<ScalarT, HAS_RESIDUAL, GATE_PER_ELEM>
            <<<static_cast<unsigned int>(grid), BLOCK, 0, stream>>>(
                routed, shared, gate, gate_dtype, residual, out, total_vec8, H_vec8);
    } else {
        const int64_t total_elems = M * H;
        constexpr int BLOCK = 256;
        const int64_t grid = (total_elems + BLOCK - 1) / BLOCK;
        fused_moe_combine_scalar_kernel<ScalarT, HAS_RESIDUAL, GATE_PER_ELEM>
            <<<static_cast<unsigned int>(grid), BLOCK, 0, stream>>>(
                routed, shared, gate, gate_dtype, residual, out, total_elems, H);
    }
}

template <typename ScalarT>
void dispatch_moe_combine(
    const at::Tensor& routed,
    const at::Tensor& shared,
    const at::Tensor& gate,
    const ScalarT* residual_ptr,
    at::Tensor& out,
    int64_t M,
    int64_t H,
    bool gate_per_elem,
    cudaStream_t stream) {
    const ScalarT* r_ptr = reinterpret_cast<const ScalarT*>(routed.data_ptr());
    const ScalarT* s_ptr = reinterpret_cast<const ScalarT*>(shared.data_ptr());
    const void* g_ptr = gate.data_ptr();
    const int g_dt = moe_dtype_code(gate.scalar_type());
    ScalarT* o_ptr = reinterpret_cast<ScalarT*>(out.data_ptr());

    if (residual_ptr != nullptr) {
        if (gate_per_elem) {
            launch_moe_combine_typed<ScalarT, true, true>(
                r_ptr, s_ptr, g_ptr, g_dt, residual_ptr, o_ptr, M, H, stream);
        } else {
            launch_moe_combine_typed<ScalarT, true, false>(
                r_ptr, s_ptr, g_ptr, g_dt, residual_ptr, o_ptr, M, H, stream);
        }
    } else {
        if (gate_per_elem) {
            launch_moe_combine_typed<ScalarT, false, true>(
                r_ptr, s_ptr, g_ptr, g_dt, nullptr, o_ptr, M, H, stream);
        } else {
            launch_moe_combine_typed<ScalarT, false, false>(
                r_ptr, s_ptr, g_ptr, g_dt, nullptr, o_ptr, M, H, stream);
        }
    }
}

template <typename ScalarT, typename WeightT, bool HAS_RESIDUAL, bool GATE_PER_ELEM, bool GEMMA_STYLE>
void launch_moe_combine_rmsnorm_typed(
    const ScalarT* routed,
    const ScalarT* shared,
    const void* gate,
    int gate_dtype,
    const ScalarT* residual,
    const WeightT* norm_weight,
    ScalarT* normed_out,
    ScalarT* updated_residual,
    int64_t M,
    int64_t H,
    float eps,
    cudaStream_t stream) {
    const bool fast_h2048 =
        (H == 2048) &&
        ((reinterpret_cast<uintptr_t>(routed) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(shared) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(norm_weight) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(normed_out) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(updated_residual) & 15) == 0) &&
        (!HAS_RESIDUAL || ((reinterpret_cast<uintptr_t>(residual) & 15) == 0));

    if (fast_h2048) {
        fused_moe_combine_rmsnorm_h2048_kernel<
            ScalarT, WeightT, HAS_RESIDUAL, GATE_PER_ELEM, GEMMA_STYLE>
            <<<static_cast<unsigned int>(M), 256, 0, stream>>>(
                routed, shared, gate, gate_dtype, residual, norm_weight,
                normed_out, updated_residual, eps);
    } else {
        fused_moe_combine_rmsnorm_generic_kernel<
            ScalarT, WeightT, HAS_RESIDUAL, GATE_PER_ELEM, GEMMA_STYLE>
            <<<static_cast<unsigned int>(M), 256, 0, stream>>>(
                routed, shared, gate, gate_dtype, residual, norm_weight,
                normed_out, updated_residual, H, eps);
    }
}

template <typename ScalarT, typename WeightT>
void dispatch_moe_rmsnorm_flags(
    const ScalarT* routed,
    const ScalarT* shared,
    const void* gate,
    int gate_dtype,
    const ScalarT* residual,
    const WeightT* norm_weight,
    ScalarT* normed_out,
    ScalarT* updated_residual,
    int64_t M,
    int64_t H,
    float eps,
    bool gate_per_elem,
    bool gemma_style,
    cudaStream_t stream) {
#define DISPATCH_INNER(HR, GP, GS) \
    launch_moe_combine_rmsnorm_typed<ScalarT, WeightT, HR, GP, GS>( \
        routed, shared, gate, gate_dtype, residual, norm_weight, \
        normed_out, updated_residual, M, H, eps, stream)

    if (residual != nullptr) {
        if (gate_per_elem) {
            if (gemma_style) { DISPATCH_INNER(true, true, true); }
            else             { DISPATCH_INNER(true, true, false); }
        } else {
            if (gemma_style) { DISPATCH_INNER(true, false, true); }
            else             { DISPATCH_INNER(true, false, false); }
        }
    } else {
        if (gate_per_elem) {
            if (gemma_style) { DISPATCH_INNER(false, true, true); }
            else             { DISPATCH_INNER(false, true, false); }
        } else {
            if (gemma_style) { DISPATCH_INNER(false, false, true); }
            else             { DISPATCH_INNER(false, false, false); }
        }
    }
#undef DISPATCH_INNER
}

template <typename ScalarT>
void dispatch_moe_rmsnorm_weight(
    const at::Tensor& routed,
    const at::Tensor& shared,
    const at::Tensor& gate,
    const ScalarT* residual_ptr,
    const at::Tensor& norm_weight,
    at::Tensor& normed_out,
    at::Tensor& updated_residual,
    int64_t M,
    int64_t H,
    float eps,
    bool gate_per_elem,
    bool gemma_style,
    cudaStream_t stream) {
    const ScalarT* r_ptr = reinterpret_cast<const ScalarT*>(routed.data_ptr());
    const ScalarT* s_ptr = reinterpret_cast<const ScalarT*>(shared.data_ptr());
    const void* g_ptr = gate.data_ptr();
    const int g_dt = moe_dtype_code(gate.scalar_type());
    ScalarT* no_ptr = reinterpret_cast<ScalarT*>(normed_out.data_ptr());
    ScalarT* ur_ptr = reinterpret_cast<ScalarT*>(updated_residual.data_ptr());

    if (norm_weight.scalar_type() == routed.scalar_type()) {
        dispatch_moe_rmsnorm_flags<ScalarT, ScalarT>(
            r_ptr, s_ptr, g_ptr, g_dt, residual_ptr,
            reinterpret_cast<const ScalarT*>(norm_weight.data_ptr()),
            no_ptr, ur_ptr, M, H, eps, gate_per_elem, gemma_style, stream);
    } else if (norm_weight.scalar_type() == at::kFloat) {
        dispatch_moe_rmsnorm_flags<ScalarT, float>(
            r_ptr, s_ptr, g_ptr, g_dt, residual_ptr,
            reinterpret_cast<const float*>(norm_weight.data_ptr()),
            no_ptr, ur_ptr, M, H, eps, gate_per_elem, gemma_style, stream);
    } else {
        TORCH_CHECK(false, "fused_moe_combine_rmsnorm: norm_weight dtype must match routed or be float32");
    }
}

}  // namespace

at::Tensor fused_moe_combine_cuda(
    const at::Tensor& routed_in,
    const at::Tensor& shared_in,
    const at::Tensor& gate_in,
    std::optional<at::Tensor> residual_opt) {
    TORCH_CHECK(routed_in.is_cuda(), "routed_out must be a CUDA tensor");
    TORCH_CHECK(routed_in.sizes() == shared_in.sizes(), "routed_out and shared_out shapes must match");
    TORCH_CHECK(routed_in.scalar_type() == shared_in.scalar_type(),
                "routed_out and shared_out dtypes must match");

    const at::cuda::CUDAGuard device_guard(routed_in.device());

    at::Tensor routed = routed_in.is_contiguous() ? routed_in : routed_in.contiguous();
    at::Tensor shared = shared_in.is_contiguous() ? shared_in : shared_in.contiguous();
    at::Tensor gate = gate_in.is_contiguous() ? gate_in : gate_in.contiguous();
    at::Tensor out = at::empty_like(routed);

    if (routed.numel() == 0) {
        return out;
    }

    const int64_t H = routed.size(-1);
    const int64_t M = routed.numel() / H;
    const int64_t g_numel = gate.numel();
    TORCH_CHECK(g_numel == M || g_numel == M * H,
                "shared_gate numel (", g_numel, ") must equal M (", M, ") or M*H (", M * H, ")");
    const bool gate_per_elem = (g_numel == M * H && H > 1);

    at::Tensor res;
    const void* res_ptr = nullptr;
    if (residual_opt.has_value()) {
        res = residual_opt.value().is_contiguous()
                  ? residual_opt.value()
                  : residual_opt.value().contiguous();
        TORCH_CHECK(res.sizes() == routed.sizes(), "residual shape must match routed_out");
        TORCH_CHECK(res.scalar_type() == routed.scalar_type(), "residual dtype must match routed_out");
        res_ptr = res.data_ptr();
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (routed.scalar_type() == at::kBFloat16) {
        dispatch_moe_combine<__nv_bfloat16>(
            routed, shared, gate, reinterpret_cast<const __nv_bfloat16*>(res_ptr),
            out, M, H, gate_per_elem, stream);
    } else if (routed.scalar_type() == at::kHalf) {
        dispatch_moe_combine<__half>(
            routed, shared, gate, reinterpret_cast<const __half*>(res_ptr),
            out, M, H, gate_per_elem, stream);
    } else {
        TORCH_CHECK(false, "fused_moe_combine: routed_out must be bfloat16 or float16");
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::tuple<at::Tensor, at::Tensor> fused_moe_combine_rmsnorm_cuda(
    const at::Tensor& routed_in,
    const at::Tensor& shared_in,
    const at::Tensor& gate_in,
    std::optional<at::Tensor> residual_opt,
    const at::Tensor& norm_weight_in,
    double eps,
    bool gemma_style) {
    TORCH_CHECK(routed_in.is_cuda(), "routed_out must be a CUDA tensor");
    TORCH_CHECK(routed_in.sizes() == shared_in.sizes(), "routed_out and shared_out shapes must match");
    TORCH_CHECK(routed_in.scalar_type() == shared_in.scalar_type(),
                "routed_out and shared_out dtypes must match");

    const at::cuda::CUDAGuard device_guard(routed_in.device());

    at::Tensor routed = routed_in.is_contiguous() ? routed_in : routed_in.contiguous();
    at::Tensor shared = shared_in.is_contiguous() ? shared_in : shared_in.contiguous();
    at::Tensor gate = gate_in.is_contiguous() ? gate_in : gate_in.contiguous();
    at::Tensor norm_weight = norm_weight_in.is_contiguous() ? norm_weight_in : norm_weight_in.contiguous();

    at::Tensor normed_out = at::empty_like(routed);
    at::Tensor updated_residual = at::empty_like(routed);

    if (routed.numel() == 0) {
        return std::make_tuple(normed_out, updated_residual);
    }

    const int64_t H = routed.size(-1);
    const int64_t M = routed.numel() / H;
    TORCH_CHECK(norm_weight.numel() == H,
                "norm_weight numel (", norm_weight.numel(), ") must equal H (", H, ")");

    const int64_t g_numel = gate.numel();
    TORCH_CHECK(g_numel == M || g_numel == M * H,
                "shared_gate numel (", g_numel, ") must equal M (", M, ") or M*H (", M * H, ")");
    const bool gate_per_elem = (g_numel == M * H && H > 1);

    at::Tensor res;
    const void* res_ptr = nullptr;
    if (residual_opt.has_value()) {
        res = residual_opt.value().is_contiguous()
                  ? residual_opt.value()
                  : residual_opt.value().contiguous();
        TORCH_CHECK(res.sizes() == routed.sizes(), "residual shape must match routed_out");
        TORCH_CHECK(res.scalar_type() == routed.scalar_type(), "residual dtype must match routed_out");
        res_ptr = res.data_ptr();
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (routed.scalar_type() == at::kBFloat16) {
        dispatch_moe_rmsnorm_weight<__nv_bfloat16>(
            routed, shared, gate, reinterpret_cast<const __nv_bfloat16*>(res_ptr),
            norm_weight, normed_out, updated_residual, M, H,
            static_cast<float>(eps), gate_per_elem, gemma_style, stream);
    } else if (routed.scalar_type() == at::kHalf) {
        dispatch_moe_rmsnorm_weight<__half>(
            routed, shared, gate, reinterpret_cast<const __half*>(res_ptr),
            norm_weight, normed_out, updated_residual, M, H,
            static_cast<float>(eps), gate_per_elem, gemma_style, stream);
    } else {
        TORCH_CHECK(false, "fused_moe_combine_rmsnorm: routed_out must be bfloat16 or float16");
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(normed_out, updated_residual);
}

}  // namespace custom_infer
