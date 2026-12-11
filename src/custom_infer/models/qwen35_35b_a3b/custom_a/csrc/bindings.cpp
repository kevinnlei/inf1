#include <ATen/ATen.h>
#include <pybind11/stl.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <cstdint>
#include <optional>
#include <tuple>

namespace custom_infer {

// Forward declarations of CUDA implementations (defined in csrc/kernels/*.cu)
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
    double beta_scale);

at::Tensor fused_rmsnorm_gated_cuda(
    const at::Tensor& x_in,
    std::optional<at::Tensor> z_opt,
    const at::Tensor& weight_in,
    double eps,
    int64_t group_size,
    bool norm_before_gate,
    int64_t activation_id);

at::Tensor fused_moe_combine_cuda(
    const at::Tensor& routed_in,
    const at::Tensor& shared_in,
    const at::Tensor& gate_in,
    std::optional<at::Tensor> residual_opt);

std::tuple<at::Tensor, at::Tensor> fused_moe_combine_rmsnorm_cuda(
    const at::Tensor& routed_in,
    const at::Tensor& shared_in,
    const at::Tensor& gate_in,
    std::optional<at::Tensor> residual_opt,
    const at::Tensor& norm_weight_in,
    double eps,
    bool gemma_style);

at::Tensor sm80_w4a16_gemv_cuda(
    const at::Tensor& x_in,
    const at::Tensor& qweight_in,
    const at::Tensor& scales_in,
    std::optional<at::Tensor> qzeros_opt,
    int64_t group_size,
    int64_t zero_offset);

// ---------------------------------------------------------------------------
// Meta / FakeTensor implementations for torch.compile / vLLM Dynamo tracing
// ---------------------------------------------------------------------------

at::Tensor fused_gdn_decode_meta(
    const at::Tensor& /*A_log*/,
    const at::Tensor& /*a_in*/,
    const at::Tensor& /*b_in*/,
    const at::Tensor& /*dt_bias*/,
    const at::Tensor& /*q_in*/,
    const at::Tensor& /*k_in*/,
    const at::Tensor& v_in,
    at::Tensor& /*h0*/,
    std::optional<at::Tensor> /*ht_opt*/,
    std::optional<at::Tensor> /*cu_seqlens_opt*/,
    std::optional<at::Tensor> /*ssm_state_indices_opt*/,
    std::optional<at::Tensor> /*num_accepted_tokens_opt*/,
    double /*beta_softplus*/,
    double /*threshold*/,
    double /*scale*/,
    bool /*inplace_final_state*/,
    bool /*use_qk_l2norm*/,
    double /*beta_scale*/) {
    return at::empty_like(v_in);
}

at::Tensor fused_rmsnorm_gated_meta(
    const at::Tensor& x_in,
    std::optional<at::Tensor> /*z_opt*/,
    const at::Tensor& /*weight_in*/,
    double /*eps*/,
    int64_t /*group_size*/,
    bool /*norm_before_gate*/,
    int64_t /*activation_id*/) {
    return at::empty_like(x_in);
}

at::Tensor fused_moe_combine_meta(
    const at::Tensor& routed_in,
    const at::Tensor& /*shared_in*/,
    const at::Tensor& /*gate_in*/,
    std::optional<at::Tensor> /*residual_opt*/) {
    return at::empty_like(routed_in);
}

std::tuple<at::Tensor, at::Tensor> fused_moe_combine_rmsnorm_meta(
    const at::Tensor& routed_in,
    const at::Tensor& /*shared_in*/,
    const at::Tensor& /*gate_in*/,
    std::optional<at::Tensor> /*residual_opt*/,
    const at::Tensor& /*norm_weight_in*/,
    double /*eps*/,
    bool /*gemma_style*/) {
    return std::make_tuple(at::empty_like(routed_in), at::empty_like(routed_in));
}

at::Tensor sm80_w4a16_gemv_meta(
    const at::Tensor& x_in,
    const at::Tensor& qweight_in,
    const at::Tensor& /*scales_in*/,
    std::optional<at::Tensor> /*qzeros_opt*/,
    int64_t /*group_size*/,
    int64_t /*zero_offset*/) {
    return at::empty({x_in.size(0), qweight_in.size(1)}, x_in.options());
}

}  // namespace custom_infer

// ---------------------------------------------------------------------------
// PyTorch Operator Registration (torch.ops.custom_infer.*)
// ---------------------------------------------------------------------------

TORCH_LIBRARY(custom_infer, m) {
    m.def(
        "fused_gdn_decode("
        "Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, "
        "Tensor q, Tensor k, Tensor v, "
        "Tensor(a!) h0, Tensor(b!)? ht=None, "
        "Tensor? cu_seqlens=None, Tensor? ssm_state_indices=None, "
        "Tensor? num_accepted_tokens=None, "
        "float beta_softplus=1.0, float threshold=20.0, "
        "float scale=0.08838834764831845, bool inplace_final_state=True, "
        "bool use_qk_l2norm=True, float beta_scale=1.0) -> Tensor");

    m.def(
        "fused_rmsnorm_gated("
        "Tensor x, Tensor? z, Tensor weight, "
        "float eps=1e-6, int group_size=0, "
        "bool norm_before_gate=True, int activation_id=0) -> Tensor");

    m.def(
        "fused_moe_combine("
        "Tensor routed_out, Tensor shared_out, Tensor shared_gate, "
        "Tensor? residual=None) -> Tensor");

    m.def(
        "fused_moe_combine_rmsnorm("
        "Tensor routed_out, Tensor shared_out, Tensor shared_gate, "
        "Tensor? residual, Tensor norm_weight, "
        "float eps=1e-6, bool gemma_style=True) -> (Tensor, Tensor)");

    m.def(
        "sm80_w4a16_gemv("
        "Tensor x, Tensor qweight, Tensor scales, "
        "Tensor? qzeros=None, int group_size=128, int zero_offset=1) -> Tensor");
}

TORCH_LIBRARY_IMPL(custom_infer, CUDA, m) {
    m.impl("fused_gdn_decode", &custom_infer::fused_gdn_decode_cuda);
    m.impl("fused_rmsnorm_gated", &custom_infer::fused_rmsnorm_gated_cuda);
    m.impl("fused_moe_combine", &custom_infer::fused_moe_combine_cuda);
    m.impl("fused_moe_combine_rmsnorm", &custom_infer::fused_moe_combine_rmsnorm_cuda);
    m.impl("sm80_w4a16_gemv", &custom_infer::sm80_w4a16_gemv_cuda);
}

TORCH_LIBRARY_IMPL(custom_infer, Meta, m) {
    m.impl("fused_gdn_decode", &custom_infer::fused_gdn_decode_meta);
    m.impl("fused_rmsnorm_gated", &custom_infer::fused_rmsnorm_gated_meta);
    m.impl("fused_moe_combine", &custom_infer::fused_moe_combine_meta);
    m.impl("fused_moe_combine_rmsnorm", &custom_infer::fused_moe_combine_rmsnorm_meta);
    m.impl("sm80_w4a16_gemv", &custom_infer::sm80_w4a16_gemv_meta);
}

// ---------------------------------------------------------------------------
// Direct Pybind11 Module (import custom_infer._C)
// ---------------------------------------------------------------------------

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Bare-metal SM80/SM90 CUDA C++ kernels for Qwen3.5-35B-A3B inference";

    m.def("fused_gdn_decode", &custom_infer::fused_gdn_decode_cuda,
          "Fused Gated DeltaNet decode recurrence (SM80/SM90)");
    m.def("fused_rmsnorm_gated", &custom_infer::fused_rmsnorm_gated_cuda,
          "Fused RMSNormGated with half-warp uint4 specialization for group_size=128");
    m.def("fused_moe_combine", &custom_infer::fused_moe_combine_cuda,
          "Fused MoE routed + sigmoid(gate)*shared (+ residual) combine");
    m.def("fused_moe_combine_rmsnorm", &custom_infer::fused_moe_combine_rmsnorm_cuda,
          "Fused MoE combine + residual add + Gemma/standard RMSNorm");
    m.def("sm80_w4a16_gemv", &custom_infer::sm80_w4a16_gemv_cuda,
          "SM80 Split-K W4A16 GPTQ-Int4 GEMV with PTX lop3.b32 dequantization");
}
