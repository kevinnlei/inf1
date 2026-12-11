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

__device__ __forceinline__ float apply_gate_act(float z, int activation_id) {
    // 0 = silu (swish), 1 = sigmoid
    return (activation_id == 0) ? fast_silu(z) : fast_sigmoid(z);
}

// ---------------------------------------------------------------------------
// Fast SM80/SM90 Half-Warp Kernel for group_size == 128 (Qwen3.5 head_v_dim).
//
// Design:
// - 16 lanes (half-warp) per group/head; each lane loads 8 contiguous BF16/FP16
//   values as a single 16-byte `uint4` load (16 * 8 = 128).
// - All 32 lanes of every warp process 2 heads concurrently with zero idle lanes.
// - Reduction uses only 4 `__shfl_xor_sync(0xffffffff, val, 8/4/2/1)` steps
//   with zero shared memory and zero `__syncthreads()`.
// ---------------------------------------------------------------------------
template <typename ScalarT, typename WeightT, bool HAS_Z, bool NORM_BEFORE_GATE>
__global__ __launch_bounds__(128, 8) void fused_rmsnorm_gated_g128_kernel(
    const ScalarT* __restrict__ x,
    const ScalarT* __restrict__ z,
    const WeightT* __restrict__ weight,
    ScalarT* __restrict__ out,
    int64_t total_groups,
    int64_t num_groups_per_row,
    bool weight_per_channel,
    float eps,
    int activation_id) {
    const int half_warp_in_block = threadIdx.x >> 4;
    const int sub_lane = threadIdx.x & 15;
    const int half_warps_per_block = blockDim.x >> 4;

    const int64_t group_idx =
        static_cast<int64_t>(blockIdx.x) * half_warps_per_block + half_warp_in_block;
    const bool active = (group_idx < total_groups);

    float xv[8];
    float zv[8];
    float wv[8];
    float local_sq = 0.0f;

    if (active) {
        const int64_t base_off = group_idx * 128 + static_cast<int64_t>(sub_lane) * 8;
        load8_as_floats<ScalarT>(x + base_off, xv);

        const int64_t w_group = weight_per_channel ? (group_idx % num_groups_per_row) : 0;
        const int64_t w_off = w_group * 128 + static_cast<int64_t>(sub_lane) * 8;
        load8_as_floats<WeightT>(weight + w_off, wv);

        if constexpr (HAS_Z) {
            load8_as_floats<ScalarT>(z + base_off, zv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                zv[i] = apply_gate_act(zv[i], activation_id);
            }
            if constexpr (!NORM_BEFORE_GATE) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    xv[i] *= zv[i];
                }
            }
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            local_sq = fmaf(xv[i], xv[i], local_sq);
        }
    }

    // All 32 lanes participate unconditionally to avoid any shuffle mask divergence.
    const float sum_sq = half_warp_reduce_sum(local_sq);

    if (active) {
        const float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);
        float ov[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float y = xv[i] * inv_rms * wv[i];
            if constexpr (HAS_Z && NORM_BEFORE_GATE) {
                y *= zv[i];
            }
            ov[i] = y;
        }
        const int64_t base_off = group_idx * 128 + static_cast<int64_t>(sub_lane) * 8;
        store8_from_floats<ScalarT>(out + base_off, ov);
    }
}

// ---------------------------------------------------------------------------
// Generic kernel for arbitrary group_size (1 CTA of 128 threads per group).
// ---------------------------------------------------------------------------
template <typename ScalarT, typename WeightT, bool HAS_Z, bool NORM_BEFORE_GATE>
__global__ void fused_rmsnorm_gated_generic_kernel(
    const ScalarT* __restrict__ x,
    const ScalarT* __restrict__ z,
    const WeightT* __restrict__ weight,
    ScalarT* __restrict__ out,
    int64_t group_size,
    int64_t num_groups_per_row,
    bool weight_per_channel,
    float eps,
    int activation_id) {
    constexpr int BLOCK_SIZE = 128;
    constexpr int NUM_WARPS = BLOCK_SIZE / 32;

    const int64_t group_idx = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t row_off = group_idx * group_size;
    const int64_t w_off = weight_per_channel ? ((group_idx % num_groups_per_row) * group_size) : 0;

    float local_sq = 0.0f;
    for (int64_t i = tid; i < group_size; i += BLOCK_SIZE) {
        float xv = to_float<ScalarT>(x[row_off + i]);
        if constexpr (HAS_Z && !NORM_BEFORE_GATE) {
            float zv = to_float<ScalarT>(z[row_off + i]);
            xv *= apply_gate_act(zv, activation_id);
        }
        local_sq = fmaf(xv, xv, local_sq);
    }

    float warp_sum = warp_reduce_sum(local_sq);
    __shared__ float s_warp[NUM_WARPS];
    if (lane == 0) {
        s_warp[warp_id] = warp_sum;
    }
    __syncthreads();

    float total_sq = 0.0f;
    if (warp_id == 0) {
        total_sq = (lane < NUM_WARPS) ? s_warp[lane] : 0.0f;
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0) {
            s_warp[0] = rsqrtf(total_sq / static_cast<float>(group_size) + eps);
        }
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    for (int64_t i = tid; i < group_size; i += BLOCK_SIZE) {
        float xv = to_float<ScalarT>(x[row_off + i]);
        float wv = to_float<WeightT>(weight[w_off + i]);
        if constexpr (HAS_Z) {
            float gz = apply_gate_act(to_float<ScalarT>(z[row_off + i]), activation_id);
            float y = NORM_BEFORE_GATE ? ((xv * inv_rms * wv) * gz) : ((xv * gz) * inv_rms * wv);
            out[row_off + i] = from_float<ScalarT>(y);
        } else {
            out[row_off + i] = from_float<ScalarT>(xv * inv_rms * wv);
        }
    }
}

template <typename ScalarT, typename WeightT, bool HAS_Z, bool NORM_BEFORE_GATE>
void launch_rmsnorm_gated_impl(
    const ScalarT* x_ptr,
    const ScalarT* z_ptr,
    const WeightT* w_ptr,
    ScalarT* out_ptr,
    int64_t total_groups,
    int64_t group_size,
    int64_t num_groups_per_row,
    bool weight_per_channel,
    float eps,
    int activation_id,
    cudaStream_t stream) {
    const bool aligned_g128 =
        (group_size == 128) &&
        ((reinterpret_cast<uintptr_t>(x_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_ptr) & 15) == 0) &&
        (!HAS_Z || ((reinterpret_cast<uintptr_t>(z_ptr) & 15) == 0));

    if (aligned_g128) {
        // 16 lanes per group: use 32 threads (2 groups/CTA) for small batches to maximize SM spread,
        // and 128 threads (8 groups/CTA) for larger batches.
        const int block_threads = (total_groups <= 256) ? 32 : 128;
        const int groups_per_cta = block_threads >> 4;
        const int64_t grid_x = (total_groups + groups_per_cta - 1) / groups_per_cta;
        fused_rmsnorm_gated_g128_kernel<ScalarT, WeightT, HAS_Z, NORM_BEFORE_GATE>
            <<<static_cast<unsigned int>(grid_x), static_cast<unsigned int>(block_threads), 0, stream>>>(
                x_ptr, z_ptr, w_ptr, out_ptr, total_groups, num_groups_per_row,
                weight_per_channel, eps, activation_id);
    } else {
        fused_rmsnorm_gated_generic_kernel<ScalarT, WeightT, HAS_Z, NORM_BEFORE_GATE>
            <<<static_cast<unsigned int>(total_groups), 128, 0, stream>>>(
                x_ptr, z_ptr, w_ptr, out_ptr, group_size, num_groups_per_row,
                weight_per_channel, eps, activation_id);
    }
}

template <typename ScalarT, typename WeightT>
void dispatch_rmsnorm_gated_flags(
    const ScalarT* x_ptr,
    const ScalarT* z_ptr,
    const WeightT* w_ptr,
    ScalarT* out_ptr,
    int64_t total_groups,
    int64_t group_size,
    int64_t num_groups_per_row,
    bool weight_per_channel,
    float eps,
    bool norm_before_gate,
    int activation_id,
    cudaStream_t stream) {
    if (z_ptr != nullptr) {
        if (norm_before_gate) {
            launch_rmsnorm_gated_impl<ScalarT, WeightT, true, true>(
                x_ptr, z_ptr, w_ptr, out_ptr, total_groups, group_size,
                num_groups_per_row, weight_per_channel, eps, activation_id, stream);
        } else {
            launch_rmsnorm_gated_impl<ScalarT, WeightT, true, false>(
                x_ptr, z_ptr, w_ptr, out_ptr, total_groups, group_size,
                num_groups_per_row, weight_per_channel, eps, activation_id, stream);
        }
    } else {
        launch_rmsnorm_gated_impl<ScalarT, WeightT, false, true>(
            x_ptr, nullptr, w_ptr, out_ptr, total_groups, group_size,
            num_groups_per_row, weight_per_channel, eps, activation_id, stream);
    }
}

template <typename ScalarT>
void dispatch_rmsnorm_gated_weight(
    const at::Tensor& x,
    const ScalarT* z_ptr,
    const at::Tensor& weight,
    at::Tensor& out,
    int64_t total_groups,
    int64_t group_size,
    int64_t num_groups_per_row,
    bool weight_per_channel,
    float eps,
    bool norm_before_gate,
    int activation_id,
    cudaStream_t stream) {
    const ScalarT* x_ptr = reinterpret_cast<const ScalarT*>(x.data_ptr());
    ScalarT* out_ptr = reinterpret_cast<ScalarT*>(out.data_ptr());

    if (weight.scalar_type() == x.scalar_type()) {
        dispatch_rmsnorm_gated_flags<ScalarT, ScalarT>(
            x_ptr, z_ptr, reinterpret_cast<const ScalarT*>(weight.data_ptr()), out_ptr,
            total_groups, group_size, num_groups_per_row, weight_per_channel,
            eps, norm_before_gate, activation_id, stream);
    } else if (weight.scalar_type() == at::kFloat) {
        dispatch_rmsnorm_gated_flags<ScalarT, float>(
            x_ptr, z_ptr, reinterpret_cast<const float*>(weight.data_ptr()), out_ptr,
            total_groups, group_size, num_groups_per_row, weight_per_channel,
            eps, norm_before_gate, activation_id, stream);
    } else {
        TORCH_CHECK(false, "fused_rmsnorm_gated: weight dtype must match x or be float32, got ",
                    weight.scalar_type());
    }
}

}  // namespace

at::Tensor fused_rmsnorm_gated_cuda(
    const at::Tensor& x_in,
    std::optional<at::Tensor> z_opt,
    const at::Tensor& weight_in,
    double eps,
    int64_t group_size,
    bool norm_before_gate,
    int64_t activation_id) {
    TORCH_CHECK(x_in.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x_in.dim() >= 1, "x must have at least 1 dimension");
    TORCH_CHECK(activation_id == 0 || activation_id == 1,
                "activation_id must be 0 (silu) or 1 (sigmoid)");

    const at::cuda::CUDAGuard device_guard(x_in.device());

    at::Tensor x = x_in.is_contiguous() ? x_in : x_in.contiguous();
    at::Tensor weight = weight_in.is_contiguous() ? weight_in : weight_in.contiguous();
    at::Tensor out = at::empty_like(x);

    if (x.numel() == 0) {
        return out;
    }

    const int64_t D = x.size(-1);
    const int64_t M = x.numel() / D;
    const int64_t eff_group_size = (group_size <= 0) ? D : group_size;
    TORCH_CHECK(D % eff_group_size == 0,
                "Last dim D=", D, " must be divisible by group_size=", eff_group_size);
    const int64_t num_groups_per_row = D / eff_group_size;
    const int64_t total_groups = M * num_groups_per_row;

    const int64_t w_numel = weight.numel();
    TORCH_CHECK(w_numel == D || w_numel == eff_group_size,
                "weight numel (", w_numel, ") must equal D (", D,
                ") or group_size (", eff_group_size, ")");
    const bool weight_per_channel = (w_numel == D && num_groups_per_row > 1);

    at::Tensor z;
    const void* z_void_ptr = nullptr;
    if (z_opt.has_value()) {
        z = z_opt.value().is_contiguous() ? z_opt.value() : z_opt.value().contiguous();
        TORCH_CHECK(z.sizes() == x.sizes(), "z must have the same shape as x");
        TORCH_CHECK(z.scalar_type() == x.scalar_type(), "z must have the same dtype as x");
        z_void_ptr = z.data_ptr();
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (x.scalar_type() == at::kBFloat16) {
        dispatch_rmsnorm_gated_weight<__nv_bfloat16>(
            x, reinterpret_cast<const __nv_bfloat16*>(z_void_ptr), weight, out,
            total_groups, eff_group_size, num_groups_per_row, weight_per_channel,
            static_cast<float>(eps), norm_before_gate, static_cast<int>(activation_id), stream);
    } else if (x.scalar_type() == at::kHalf) {
        dispatch_rmsnorm_gated_weight<__half>(
            x, reinterpret_cast<const __half*>(z_void_ptr), weight, out,
            total_groups, eff_group_size, num_groups_per_row, weight_per_channel,
            static_cast<float>(eps), norm_before_gate, static_cast<int>(activation_id), stream);
    } else {
        TORCH_CHECK(false, "fused_rmsnorm_gated: x must be bfloat16 or float16, got ",
                    x.scalar_type());
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace custom_infer
