#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <optional>

#include "cuda_compat.cuh"
#include "ptx_dequant.cuh"

namespace custom_infer {

namespace {

// ---------------------------------------------------------------------------
// SM80/SM90 Split-K W4A16 GPTQ-Int4 GEMV Kernel
//
// Memory layout (standard AutoGPTQ / vLLM GPTQ-Int4):
//   x       : [M, K]                (BF16 or FP16)
//   qweight : [K / 8, N]            (int32; 8 x 4-bit unsigned ints packed along K)
//   scales  : [K / group_size, N]   (BF16 or FP16)
//   qzeros  : [K / group_size, N/8] (int32, optional; 8 x 4-bit unsigned ints along N)
//
// Mapping:
// - BLOCK_N = 128 threads (4 warps): thread `tid` owns column `col = blockIdx.x * 128 + tid`.
//   Every warp reads 32 contiguous int32 qweight words = 128B exact cache-line coalescing.
// - Activations `x` are tiled in K_TILE = 128 into shared memory `s_x[M_STATIC][128]` so
//   all 128 threads broadcast `x` with zero redundant HBM2 reads and zero bank conflicts.
// - Weights are unpacked on-the-fly with PTX `lop3.b32` (`dequant_int4x8_unscaled_to_fp32`),
//   factoring per-group `scale` outside the 8-element inner dot product.
// - Split-K across `grid.y` saturates all 108 A100 SMs even at M=1 and small N (e.g. N=512).
// ---------------------------------------------------------------------------
template <typename ScalarT, int M_STATIC, bool HAS_QZEROS, bool WRITE_DIRECT>
__global__ __launch_bounds__(128, 4) void sm80_w4a16_gemv_kernel(
    const ScalarT* __restrict__ x,
    const int32_t* __restrict__ qweight,
    const ScalarT* __restrict__ scales,
    const int32_t* __restrict__ qzeros,
    void* __restrict__ out,  // ScalarT* if WRITE_DIRECT else float* [split_k, M, N]
    int64_t M,
    int64_t K,
    int64_t N,
    int64_t group_size,
    int64_t split_k,
    float zero_offset) {
    constexpr int BLOCK_N = 128;
    constexpr int K_TILE = 128;
    constexpr int K_PACKS_PER_TILE = K_TILE / 8;  // 16

    const int tid = threadIdx.x;
    const int64_t col = static_cast<int64_t>(blockIdx.x) * BLOCK_N + tid;
    const int64_t split_idx = static_cast<int64_t>(blockIdx.y);
    const int64_t m_base = static_cast<int64_t>(blockIdx.z) * M_STATIC;

    int m_count = M_STATIC;
    if (m_base + m_count > M) {
        m_count = static_cast<int>(M - m_base);
    }
    if (m_count <= 0) {
        return;
    }

    const int64_t total_k_tiles = (K + K_TILE - 1) / K_TILE;
    const int64_t k_tile_start = (split_idx * total_k_tiles) / split_k;
    const int64_t k_tile_end = ((split_idx + 1) * total_k_tiles) / split_k;

    const int64_t total_k_packs = K >> 3;
    const int64_t qzeros_stride = N >> 3;
    const int64_t col_word = col >> 3;
    const int col_nibble = static_cast<int>(col & 7);
    const bool valid_col = (col < N);

    __shared__ float s_x[M_STATIC][K_TILE];

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        acc[m] = 0.0f;
    }

    const bool one_group_per_tile = (group_size >= K_TILE) && ((group_size % K_TILE) == 0);

    for (int64_t kt = k_tile_start; kt < k_tile_end; ++kt) {
        const int64_t k_base = kt * K_TILE;
        const int64_t k_elem = k_base + tid;

        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < m_count && k_elem < K) {
                s_x[m][tid] = to_float<ScalarT>(__ldg(x + (m_base + m) * K + k_elem));
            } else {
                s_x[m][tid] = 0.0f;
            }
        }
        __syncthreads();

        if (valid_col) {
            float scale = 0.0f;
            float zp = 8.0f;
            int64_t cached_group = -1;

            if (one_group_per_tile) {
                const int64_t g = k_base / group_size;
                scale = to_float<ScalarT>(__ldg(scales + g * N + col));
                if constexpr (HAS_QZEROS) {
                    const uint32_t qz = static_cast<uint32_t>(
                        __ldg(qzeros + g * qzeros_stride + col_word));
                    zp = unpack_qzero_nibble(qz, col_nibble, zero_offset);
                }
                cached_group = g;
            }

            const int64_t kp_base = kt * K_PACKS_PER_TILE;
            #pragma unroll 4
            for (int kp = 0; kp < K_PACKS_PER_TILE; ++kp) {
                const int64_t k_pack = kp_base + kp;
                if (k_pack >= total_k_packs) {
                    break;
                }

                if (!one_group_per_tile) {
                    const int64_t g = (k_pack << 3) / group_size;
                    if (g != cached_group) {
                        scale = to_float<ScalarT>(__ldg(scales + g * N + col));
                        if constexpr (HAS_QZEROS) {
                            const uint32_t qz = static_cast<uint32_t>(
                                __ldg(qzeros + g * qzeros_stride + col_word));
                            zp = unpack_qzero_nibble(qz, col_nibble, zero_offset);
                        }
                        cached_group = g;
                    }
                }

                const uint32_t qw = static_cast<uint32_t>(__ldg(qweight + k_pack * N + col));
                float w[8];
                dequant_int4x8_unscaled_to_fp32(qw, zp, w);

                const int k_local = kp * 8;
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    if (m < m_count) {
                        float dot = s_x[m][k_local + 0] * w[0];
                        dot = fmaf(s_x[m][k_local + 1], w[1], dot);
                        dot = fmaf(s_x[m][k_local + 2], w[2], dot);
                        dot = fmaf(s_x[m][k_local + 3], w[3], dot);
                        dot = fmaf(s_x[m][k_local + 4], w[4], dot);
                        dot = fmaf(s_x[m][k_local + 5], w[5], dot);
                        dot = fmaf(s_x[m][k_local + 6], w[6], dot);
                        dot = fmaf(s_x[m][k_local + 7], w[7], dot);
                        acc[m] = fmaf(dot, scale, acc[m]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_col) {
        if constexpr (WRITE_DIRECT) {
            ScalarT* y_ptr = reinterpret_cast<ScalarT*>(out);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < m_count) {
                    y_ptr[(m_base + m) * N + col] = from_float<ScalarT>(acc[m]);
                }
            }
        } else {
            float* p_ptr = reinterpret_cast<float*>(out);
            const int64_t split_off = split_idx * M * N;
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < m_count) {
                    p_ptr[split_off + (m_base + m) * N + col] = acc[m];
                }
            }
        }
    }
}

// Deterministic Split-K reduction: sums partial [split_k, M, N] FP32 -> out [M, N] ScalarT.
template <typename ScalarT>
__global__ __launch_bounds__(256, 4) void w4a16_splitk_reduce_kernel(
    const float* __restrict__ partial,
    ScalarT* __restrict__ out,
    int64_t split_k,
    int64_t total_elems) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) {
        return;
    }
    float sum = 0.0f;
    for (int64_t s = 0; s < split_k; ++s) {
        sum += __ldg(partial + s * total_elems + idx);
    }
    out[idx] = from_float<ScalarT>(sum);
}

template <typename ScalarT, int M_STATIC, bool HAS_QZEROS>
void launch_w4a16_gemv_split(
    const ScalarT* x_ptr,
    const int32_t* qw_ptr,
    const ScalarT* scales_ptr,
    const int32_t* qz_ptr,
    at::Tensor& out,
    int64_t M,
    int64_t K,
    int64_t N,
    int64_t group_size,
    int64_t split_k,
    float zero_offset,
    cudaStream_t stream) {
    constexpr int BLOCK_N = 128;
    const dim3 grid(
        static_cast<unsigned int>((N + BLOCK_N - 1) / BLOCK_N),
        static_cast<unsigned int>(split_k),
        static_cast<unsigned int>((M + M_STATIC - 1) / M_STATIC));
    const dim3 block(BLOCK_N);

    if (split_k == 1) {
        sm80_w4a16_gemv_kernel<ScalarT, M_STATIC, HAS_QZEROS, true>
            <<<grid, block, 0, stream>>>(
                x_ptr, qw_ptr, scales_ptr, qz_ptr, out.data_ptr(),
                M, K, N, group_size, split_k, zero_offset);
    } else {
        at::Tensor partial = at::empty(
            {split_k, M, N}, out.options().dtype(at::kFloat));
        sm80_w4a16_gemv_kernel<ScalarT, M_STATIC, HAS_QZEROS, false>
            <<<grid, block, 0, stream>>>(
                x_ptr, qw_ptr, scales_ptr, qz_ptr, partial.data_ptr(),
                M, K, N, group_size, split_k, zero_offset);

        const int64_t total_elems = M * N;
        constexpr int REDUCE_BLOCK = 256;
        const int64_t reduce_grid = (total_elems + REDUCE_BLOCK - 1) / REDUCE_BLOCK;
        w4a16_splitk_reduce_kernel<ScalarT>
            <<<static_cast<unsigned int>(reduce_grid), REDUCE_BLOCK, 0, stream>>>(
                partial.data_ptr<float>(),
                reinterpret_cast<ScalarT*>(out.data_ptr()),
                split_k,
                total_elems);
    }
}

template <typename ScalarT, bool HAS_QZEROS>
void dispatch_w4a16_m(
    const ScalarT* x_ptr,
    const int32_t* qw_ptr,
    const ScalarT* scales_ptr,
    const int32_t* qz_ptr,
    at::Tensor& out,
    int64_t M,
    int64_t K,
    int64_t N,
    int64_t group_size,
    int64_t split_k,
    float zero_offset,
    cudaStream_t stream) {
    if (M == 1) {
        launch_w4a16_gemv_split<ScalarT, 1, HAS_QZEROS>(
            x_ptr, qw_ptr, scales_ptr, qz_ptr, out, M, K, N, group_size, split_k, zero_offset, stream);
    } else if (M == 2) {
        launch_w4a16_gemv_split<ScalarT, 2, HAS_QZEROS>(
            x_ptr, qw_ptr, scales_ptr, qz_ptr, out, M, K, N, group_size, split_k, zero_offset, stream);
    } else if (M <= 4) {
        launch_w4a16_gemv_split<ScalarT, 4, HAS_QZEROS>(
            x_ptr, qw_ptr, scales_ptr, qz_ptr, out, M, K, N, group_size, split_k, zero_offset, stream);
    } else {
        launch_w4a16_gemv_split<ScalarT, 8, HAS_QZEROS>(
            x_ptr, qw_ptr, scales_ptr, qz_ptr, out, M, K, N, group_size, split_k, zero_offset, stream);
    }
}

template <typename ScalarT>
void dispatch_w4a16_qzeros(
    const at::Tensor& x,
    const at::Tensor& qweight,
    const at::Tensor& scales,
    const int32_t* qz_ptr,
    at::Tensor& out,
    int64_t M,
    int64_t K,
    int64_t N,
    int64_t group_size,
    int64_t split_k,
    float zero_offset,
    cudaStream_t stream) {
    const ScalarT* x_ptr = reinterpret_cast<const ScalarT*>(x.data_ptr());
    const int32_t* qw_ptr = qweight.data_ptr<int32_t>();
    const ScalarT* s_ptr = reinterpret_cast<const ScalarT*>(scales.data_ptr());

    if (qz_ptr != nullptr) {
        dispatch_w4a16_m<ScalarT, true>(
            x_ptr, qw_ptr, s_ptr, qz_ptr, out, M, K, N, group_size, split_k, zero_offset, stream);
    } else {
        dispatch_w4a16_m<ScalarT, false>(
            x_ptr, qw_ptr, s_ptr, nullptr, out, M, K, N, group_size, split_k, zero_offset, stream);
    }
}

}  // namespace

at::Tensor sm80_w4a16_gemv_cuda(
    const at::Tensor& x_in,
    const at::Tensor& qweight_in,
    const at::Tensor& scales_in,
    std::optional<at::Tensor> qzeros_opt,
    int64_t group_size,
    int64_t zero_offset) {
    TORCH_CHECK(x_in.is_cuda() && qweight_in.is_cuda() && scales_in.is_cuda(),
                "x, qweight, scales must be CUDA tensors");
    TORCH_CHECK(x_in.dim() == 2, "x must be 2D [M, K]");
    TORCH_CHECK(qweight_in.dim() == 2 && qweight_in.scalar_type() == at::kInt,
                "qweight must be 2D int32 [K/8, N]");
    TORCH_CHECK(scales_in.dim() == 2, "scales must be 2D [K/group_size, N]");

    const at::cuda::CUDAGuard device_guard(x_in.device());

    at::Tensor x = x_in.is_contiguous() ? x_in : x_in.contiguous();
    at::Tensor qweight = qweight_in.is_contiguous() ? qweight_in : qweight_in.contiguous();
    at::Tensor scales = scales_in.is_contiguous() ? scales_in : scales_in.contiguous();

    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    const int64_t N = qweight.size(1);
    TORCH_CHECK(K % 8 == 0 && qweight.size(0) == K / 8,
                "qweight shape must be [K/8, N], got [", qweight.size(0), ", ", N,
                "] for K=", K);
    TORCH_CHECK(group_size >= 8 && (group_size % 8 == 0) && (K % group_size == 0),
                "group_size must be a multiple of 8 dividing K, got group_size=",
                group_size, " K=", K);
    TORCH_CHECK(scales.size(0) == K / group_size && scales.size(1) == N,
                "scales shape must be [K/group_size, N]");
    TORCH_CHECK(scales.scalar_type() == x.scalar_type(),
                "scales dtype must match x dtype");

    at::Tensor out = at::empty({M, N}, x.options());
    if (M == 0 || N == 0) {
        return out;
    }

    at::Tensor qzeros;
    const int32_t* qz_ptr = nullptr;
    if (qzeros_opt.has_value()) {
        qzeros = qzeros_opt.value().is_contiguous()
                     ? qzeros_opt.value()
                     : qzeros_opt.value().contiguous();
        TORCH_CHECK(qzeros.is_cuda() && qzeros.dim() == 2 && qzeros.scalar_type() == at::kInt,
                    "qzeros must be 2D int32 [K/group_size, N/8]");
        TORCH_CHECK(N % 8 == 0 && qzeros.size(0) == K / group_size && qzeros.size(1) == N / 8,
                    "qzeros shape must be [K/group_size, N/8]");
        qz_ptr = qzeros.data_ptr<int32_t>();
    }

    // Choose split_k to saturate ~216 CTAs (2 waves on A100's 108 SMs) without over-splitting.
    const int64_t num_n_blocks = (N + 127) / 128;
    const int64_t num_k_tiles = (K + 127) / 128;
    const int64_t m_blocks = (M + 7) / 8;
    const int64_t base_blocks = num_n_blocks * m_blocks;
    int64_t split_k = 1;
    if (base_blocks < 216 && num_k_tiles > 1) {
        split_k = std::min<int64_t>(
            std::min<int64_t>(num_k_tiles, 16),
            (216 + base_blocks - 1) / base_blocks);
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (x.scalar_type() == at::kBFloat16) {
        dispatch_w4a16_qzeros<__nv_bfloat16>(
            x, qweight, scales, qz_ptr, out, M, K, N, group_size, split_k,
            static_cast<float>(zero_offset), stream);
    } else if (x.scalar_type() == at::kHalf) {
        dispatch_w4a16_qzeros<__half>(
            x, qweight, scales, qz_ptr, out, M, K, N, group_size, split_k,
            static_cast<float>(zero_offset), stream);
    } else {
        TORCH_CHECK(false, "sm80_w4a16_gemv: x must be bfloat16 or float16, got ",
                    x.scalar_type());
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace custom_infer
