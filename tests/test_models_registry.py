"""Unit tests for the namespaced model implementation registry, ops shim, and scaffolding."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from custom_infer.core.schemas import ModelImplInfo
from custom_infer.models import registry
from custom_infer.models.base import LaunchSpec, ModelImplementation


def test_discover_implementations_finds_stock_and_custom_a() -> None:
    impls = registry.discover_implementations()
    keys = [impl.spec.key for impl in impls]

    assert "qwen35_35b_a3b/vllm_stock" in keys
    assert "qwen35_35b_a3b/custom_a" in keys
    assert keys == sorted(keys)
    assert all(isinstance(impl, ModelImplementation) for impl in impls)

    # Full key lookup and unique short impl_id lookup both resolve cleanly
    stock_by_key = registry.get_implementation("qwen35_35b_a3b/vllm_stock")
    stock_by_short = registry.get_implementation("vllm_stock")
    custom_by_key = registry.get_implementation("qwen35_35b_a3b/custom_a")
    custom_by_short = registry.get_implementation("custom_a")

    assert stock_by_key is not None and stock_by_short is not None
    assert stock_by_key.spec.key == stock_by_short.spec.key == "qwen35_35b_a3b/vllm_stock"
    assert custom_by_key is not None and custom_by_short is not None
    assert custom_by_key.spec.key == custom_by_short.spec.key == "qwen35_35b_a3b/custom_a"
    assert registry.get_implementation("nonexistent/impl") is None
    assert registry.get_implementation("") is None


def test_model_impl_info_fields_for_stock_and_custom_a() -> None:
    infos = registry.list_impl_infos()
    by_key = {info.key: info for info in infos}

    assert "qwen35_35b_a3b/vllm_stock" in by_key
    assert "qwen35_35b_a3b/custom_a" in by_key

    stock = by_key["qwen35_35b_a3b/vllm_stock"]
    custom = by_key["qwen35_35b_a3b/custom_a"]

    assert isinstance(stock, ModelImplInfo)
    assert isinstance(custom, ModelImplInfo)

    # Stock baseline metadata
    assert stock.model_id == "qwen35_35b_a3b"
    assert stock.impl_id == "vllm_stock"
    assert stock.status == "baseline"
    assert stock.engine == "vllm"
    assert stock.has_custom_kernels is False
    assert stock.kernel_files == []
    assert {"a100_40gb", "a100_80gb", "h100_80gb"}.issubset(set(stock.profiles))
    assert set(stock.sim_profile.keys()) >= {"ttft_ms", "tpot_ms", "concurrency_slope"}

    # Custom SM80/SM90 metadata
    assert custom.model_id == "qwen35_35b_a3b"
    assert custom.impl_id == "custom_a"
    assert custom.status == "production"
    assert custom.engine == "vllm"
    assert custom.has_custom_kernels is True
    assert set(custom.kernel_files) == {
        "fused_gdn_decode.cu",
        "fused_moe_combine.cu",
        "fused_rmsnorm_gated.cu",
        "sm80_w4a16_gemv.cu",
    }
    assert {"a100_40gb", "a100_80gb", "h100_80gb"}.issubset(set(custom.profiles))
    assert set(custom.sim_profile.keys()) >= {"ttft_ms", "tpot_ms", "concurrency_slope"}

    # Custom A calibrated decode profile should be faster than stock baseline
    assert custom.sim_profile["tpot_ms"] < stock.sim_profile["tpot_ms"]
    assert custom.sim_profile["concurrency_slope"] < stock.sim_profile["concurrency_slope"]


def test_build_launch_spec_for_stock_and_custom_a() -> None:
    stock = registry.get_implementation("qwen35_35b_a3b/vllm_stock")
    custom = registry.get_implementation("qwen35_35b_a3b/custom_a")
    assert stock is not None and custom is not None

    stock_spec = stock.build_launch_spec(
        hardware_target="a100_40gb",
        port=8101,
        host="0.0.0.0",
        api_key="test-secret",
    )
    assert isinstance(stock_spec, LaunchSpec)
    assert stock_spec.argv[:2] == ["vllm", "serve"]
    assert "--port" in stock_spec.argv and "8101" in stock_spec.argv
    assert "--host" in stock_spec.argv and "0.0.0.0" in stock_spec.argv
    assert "--api-key" in stock_spec.argv and "test-secret" in stock_spec.argv
    assert "--speculative-config" not in stock_spec.argv
    assert stock_spec.env["CUSTOM_INFER_ENABLE"] == "0"
    assert stock_spec.env["CUSTOM_INFER_IMPL"] == "qwen35_35b_a3b/vllm_stock"
    assert stock_spec.serve_mode == "baseline"
    assert stock_spec.hardware_target == "a100_40gb"
    assert stock_spec.profile_path is not None and stock_spec.profile_path.is_file()

    custom_spec = custom.build_launch_spec(
        hardware_target="a100_40gb",
        port=8102,
        host="127.0.0.1",
        model_override="Qwen/Override-Model",
        api_key="EMPTY",
    )
    assert isinstance(custom_spec, LaunchSpec)
    assert custom_spec.argv[:3] == ["vllm", "serve", "Qwen/Override-Model"]
    assert custom_spec.served_model_id == "Qwen/Override-Model"
    assert "--port" in custom_spec.argv and "8102" in custom_spec.argv
    assert "--api-key" not in custom_spec.argv
    assert "--mamba-ssm-cache-dtype" in custom_spec.argv
    assert "--speculative-config" in custom_spec.argv
    spec_idx = custom_spec.argv.index("--speculative-config")
    spec_payload = json.loads(custom_spec.argv[spec_idx + 1])
    assert spec_payload["method"] == "mtp"
    assert spec_payload["num_speculative_tokens"] >= 1
    assert custom_spec.env["CUSTOM_INFER_ENABLE"] == "1"
    assert custom_spec.env["CUSTOM_INFER_IMPL"] == "qwen35_35b_a3b/custom_a"
    assert custom_spec.env["CUSTOM_INFER_GDN"] == "1"
    assert custom_spec.env["CUSTOM_INFER_RMSNORM_GATED"] == "1"
    assert custom_spec.env["CUSTOM_INFER_MOE_COMBINE"] == "1"
    assert custom_spec.env["CUSTOM_INFER_W4A16_GEMV"] == "1"
    assert custom_spec.serve_mode == "custom"
    assert custom_spec.profile_path is not None and custom_spec.profile_path.is_file()


def test_namespaced_ops_and_plugin_register_on_cpu_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import custom_infer.models.qwen35_35b_a3b.custom_a.ops as ops
    from custom_infer.plugin import register as plugin_register

    expected_exports = {
        "_load_cuda_ext",
        "is_cuda_ext_available",
        "get_cuda_ext_error",
        "fused_gdn_decode",
        "reference_gdn_decode",
        "fused_rmsnorm_gated",
        "reference_rmsnorm_gated",
        "fused_moe_combine",
        "fused_moe_combine_rmsnorm",
        "reference_moe_combine",
        "reference_moe_combine_rmsnorm",
        "sm80_w4a16_gemv",
        "reference_w4a16_gemv",
        "pack_gptq_int4",
        "dequantize_gptq_int4",
    }
    for name in expected_exports:
        assert hasattr(ops, name), f"Missing compatibility export: {name}"

    # On a CPU-only host without a compiled CUDA .so, availability returns False cleanly
    assert isinstance(ops.is_cuda_ext_available(), bool)

    # 1. Disabled via env
    monkeypatch.setattr(plugin_register, "_REGISTERED", False)
    monkeypatch.setenv("CUSTOM_INFER_ENABLE", "0")
    plugin_register.register_plugin()
    assert plugin_register._REGISTERED is True

    # 2. Enabled with custom_a (gracefully logs and returns without crashing when CUDA ext unavailable)
    monkeypatch.setattr(plugin_register, "_REGISTERED", False)
    monkeypatch.setenv("CUSTOM_INFER_ENABLE", "1")
    monkeypatch.setenv("CUSTOM_INFER_IMPL", "qwen35_35b_a3b/custom_a")
    plugin_register.register_plugin()
    assert plugin_register._REGISTERED is True

    # 3. Enabled with vllm_stock (returns [] hooks)
    monkeypatch.setattr(plugin_register, "_REGISTERED", False)
    monkeypatch.setenv("CUSTOM_INFER_IMPL", "qwen35_35b_a3b/vllm_stock")
    plugin_register.register_plugin()
    assert plugin_register._REGISTERED is True

    # 4. Enabled with unknown impl (warns cleanly without raising)
    monkeypatch.setattr(plugin_register, "_REGISTERED", False)
    monkeypatch.setenv("CUSTOM_INFER_IMPL", "qwen35_35b_a3b/does_not_exist")
    plugin_register.register_plugin()
    assert plugin_register._REGISTERED is True


def test_scaffold_implementation_clones_and_rewrites_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_models_root = registry.MODELS_ROOT
    temp_models_root = tmp_path / "models"
    src_custom_a = real_models_root / "qwen35_35b_a3b" / "custom_a"
    dst_seed_custom_a = temp_models_root / "qwen35_35b_a3b" / "custom_a"
    shutil.copytree(
        src_custom_a,
        dst_seed_custom_a,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.so"),
    )
    (temp_models_root / "qwen35_35b_a3b" / "__init__.py").write_text(
        '"""Temp model family."""\n', encoding="utf-8"
    )

    monkeypatch.setattr(registry, "MODELS_ROOT", temp_models_root)

    # Clone from custom_a into isolated custom_b_exp
    created_dir = registry.scaffold_implementation(
        "qwen35_35b_a3b",
        "custom_b_exp",
        from_impl_id="custom_a",
    )
    assert created_dir == temp_models_root / "qwen35_35b_a3b" / "custom_b_exp"
    assert created_dir.is_dir()

    # Verify bindings.cpp TORCH_LIBRARY namespace is rewritten and isolated
    expected_ns = "custom_infer_qwen35_35b_a3b_custom_b_exp"
    bindings_cpp = (created_dir / "csrc" / "bindings.cpp").read_text(encoding="utf-8")
    assert f"TORCH_LIBRARY({expected_ns}, m)" in bindings_cpp
    assert f"TORCH_LIBRARY_IMPL({expected_ns}, CUDA, m)" in bindings_cpp
    assert f"TORCH_LIBRARY_IMPL({expected_ns}, Meta, m)" in bindings_cpp
    assert "TORCH_LIBRARY(custom_infer," not in bindings_cpp
    assert "TORCH_LIBRARY_IMPL(custom_infer," not in bindings_cpp

    # Verify impl.py has rewritten impl_id, experimental status, and package imports
    impl_py = (created_dir / "impl.py").read_text(encoding="utf-8")
    assert 'impl_id="custom_b_exp"' in impl_py
    assert 'status="experimental"' in impl_py
    assert "custom_infer.models.qwen35_35b_a3b.custom_b_exp" in impl_py
    assert "custom_infer.models.qwen35_35b_a3b.custom_a" not in impl_py
    compile(impl_py, str(created_dir / "impl.py"), "exec")

    # Verify ops/__init__.py is isolated (no fallback aliasing to legacy custom_infer._C)
    ops_init = (created_dir / "ops" / "__init__.py").read_text(encoding="utf-8")
    assert "custom_infer.models.qwen35_35b_a3b.custom_b_exp" in ops_init
    assert "import custom_infer._C" not in ops_init
    compile(ops_init, str(created_dir / "ops" / "__init__.py"), "exec")

    # Verify duplicate raises FileExistsError and invalid names raise ValueError
    with pytest.raises(FileExistsError):
        registry.scaffold_implementation("qwen35_35b_a3b", "custom_b_exp", from_impl_id="custom_a")
    with pytest.raises(ValueError):
        registry.scaffold_implementation("qwen35_35b_a3b", "123-bad-name")
    with pytest.raises(ValueError):
        registry.scaffold_implementation("class", "valid_impl")

    # Verify blank template scaffold also generates valid experimental impl
    blank_dir = registry.scaffold_implementation("llama4_scout", "blank_exp")
    assert (blank_dir / "impl.py").is_file()
    assert (blank_dir / "plugin.py").is_file()
    assert (blank_dir / "profiles" / "a100_40gb.env").is_file()
    blank_impl_py = (blank_dir / "impl.py").read_text(encoding="utf-8")
    assert 'model_id="llama4_scout"' in blank_impl_py
    assert 'impl_id="blank_exp"' in blank_impl_py
    assert 'status="experimental"' in blank_impl_py
    compile(blank_impl_py, str(blank_dir / "impl.py"), "exec")

    # Ensure sys.modules wasn't polluted with temp packages
    assert "custom_infer.models.qwen35_35b_a3b.custom_b_exp" not in sys.modules
