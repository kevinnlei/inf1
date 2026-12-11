"""Auto-discovery registry and scaffolding CLI for namespaced model implementations.

Implementations live at:
    src/custom_infer/models/<model_id>/<impl_id>/impl.py
and export an `IMPL` instance satisfying `ModelImplementation`.
"""

from __future__ import annotations

import argparse
import importlib
import json
import keyword
import logging
import re
import shutil
import sys
from pathlib import Path
from typing import Sequence

from custom_infer.core.schemas import ModelImplInfo
from custom_infer.models.base import ModelImplementation

logger = logging.getLogger("custom_infer.models.registry")

MODELS_ROOT = Path(__file__).resolve().parent
_VALID_IDENT_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]*$")
_TORCH_LIB_RE = re.compile(r"TORCH_LIBRARY\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,")


def _validate_identifier(value: str, label: str) -> str:
    clean = value.strip()
    if not clean or not _VALID_IDENT_RE.match(clean) or keyword.iskeyword(clean):
        raise ValueError(
            f"Invalid {label} {value!r}: must match [a-zA-Z][a-zA-Z0-9_]* and not be a Python keyword."
        )
    return clean


def discover_implementations() -> list[ModelImplementation]:
    """Auto-discover all implementations under src/custom_infer/models/<model>/<impl>/impl.py."""
    importlib.invalidate_caches()
    found: list[ModelImplementation] = []

    if not MODELS_ROOT.is_dir():
        return found

    for model_dir in sorted(MODELS_ROOT.iterdir()):
        if not model_dir.is_dir() or model_dir.name.startswith(("_", ".")):
            continue
        model_id = model_dir.name
        for impl_dir in sorted(model_dir.iterdir()):
            if not impl_dir.is_dir() or impl_dir.name.startswith(("_", ".")):
                continue
            impl_file = impl_dir / "impl.py"
            if not impl_file.is_file():
                continue
            impl_id = impl_dir.name
            mod_name = f"custom_infer.models.{model_id}.{impl_id}.impl"
            try:
                mod = importlib.import_module(mod_name)
            except Exception as exc:
                logger.warning("Failed to import model implementation %s: %s", mod_name, exc)
                continue
            impl = getattr(mod, "IMPL", None)
            if impl is None or not isinstance(impl, ModelImplementation):
                logger.warning("Module %s does not expose a valid IMPL object.", mod_name)
                continue
            found.append(impl)

    found.sort(key=lambda item: item.spec.key)
    return found


def list_impl_infos() -> list[ModelImplInfo]:
    """Return Pydantic metadata models for all discovered implementations."""
    return [impl.spec.to_info() for impl in discover_implementations()]


def get_implementation(key: str) -> ModelImplementation | None:
    """Resolve an implementation by '<model_id>/<impl_id>' or unique '<impl_id>'."""
    clean = key.strip()
    if not clean:
        return None
    impls = discover_implementations()
    for impl in impls:
        if impl.spec.key == clean:
            return impl
    if "/" not in clean:
        matches = [impl for impl in impls if impl.spec.impl_id == clean]
        if len(matches) == 1:
            return matches[0]
    return None


def _rewrite_cloned_implementation(
    dst_dir: Path,
    *,
    model_id: str,
    from_impl_id: str,
    new_impl_id: str,
) -> None:
    old_pkg = f"custom_infer.models.{model_id}.{from_impl_id}"
    new_pkg = f"custom_infer.models.{model_id}.{new_impl_id}"
    new_torch_ns = f"custom_infer_{model_id}_{new_impl_id}"
    old_torch_ns: str | None = None

    bindings_path = dst_dir / "csrc" / "bindings.cpp"
    if bindings_path.is_file():
        cpp = bindings_path.read_text(encoding="utf-8")
        match = _TORCH_LIB_RE.search(cpp)
        if match:
            old_torch_ns = match.group(1)
            cpp = re.sub(
                rf"(TORCH_LIBRARY(?:_IMPL)?\(\s*){re.escape(old_torch_ns)}(\s*,)",
                rf"\1{new_torch_ns}\2",
                cpp,
            )
            cpp = cpp.replace(f"torch.ops.{old_torch_ns}.", f"torch.ops.{new_torch_ns}.")
            bindings_path.write_text(cpp, encoding="utf-8")

    for py_file in sorted(dst_dir.rglob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        updated = text.replace(old_pkg, new_pkg)
        if old_torch_ns:
            updated = updated.replace(f"torch.ops.{old_torch_ns}.", f"torch.ops.{new_torch_ns}.")
        if py_file == dst_dir / "ops" / "__init__.py":
            # Ensure cloned ops load only their own namespaced _C extension (no aliasing to legacy _C).
            updated = re.sub(
                r"except Exception as primary_exc:.*?return None",
                "except Exception as exc:\n        _EXT_MODULE = None\n        _EXT_ERROR = exc\n        return None",
                updated,
                flags=re.DOTALL,
            )
        if py_file == dst_dir / "impl.py":
            updated = re.sub(
                rf'(impl_id\s*=\s*["\']){re.escape(from_impl_id)}(["\'])',
                rf"\1{new_impl_id}\2",
                updated,
            )
            updated = re.sub(
                r'(status\s*=\s*["\'])(?:production|baseline|experimental)(["\'])',
                r"\1experimental\2",
                updated,
            )
            updated = re.sub(
                r'(display_name\s*=\s*["\'])([^"\']+)(["\'])',
                lambda m: f'{m.group(1)}{m.group(2)} [{new_impl_id}]{m.group(3)}',
                updated,
                count=1,
            )
        if updated != text:
            py_file.write_text(updated, encoding="utf-8")


def _write_blank_template(dst_dir: Path, *, model_id: str, new_impl_id: str) -> None:
    (dst_dir / "profiles").mkdir(parents=True, exist_ok=True)

    (dst_dir / "__init__.py").write_text(
        f'"""Experimental implementation {model_id}/{new_impl_id}."""\n\n'
        f"from custom_infer.models.{model_id}.{new_impl_id}.impl import IMPL, SPEC\n\n"
        '__all__ = ["IMPL", "SPEC"]\n',
        encoding="utf-8",
    )

    (dst_dir / "plugin.py").write_text(
        f'"""vLLM hook registration for {model_id}/{new_impl_id}."""\n\n'
        "from __future__ import annotations\n\n"
        "def register_hooks() -> list[str]:\n"
        '    """Register custom vLLM hooks for this implementation."""\n'
        "    return []\n",
        encoding="utf-8",
    )

    (dst_dir / "profiles" / "a100_40gb.env").write_text(
        f"# Profile template for {model_id}/{new_impl_id} on A100-40GB\n"
        'PROFILE_NAME="a100_40gb"\n'
        'CUDA_ARCH="80"\n'
        'MODEL_ID="Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"\n'
        'MAX_MODEL_LEN="32768"\n'
        'GPU_MEM_UTIL="0.90"\n'
        'LANGUAGE_MODEL_ONLY="1"\n'
        'ENABLE_PREFIX_CACHING="1"\n'
        'ENABLE_MTP="0"\n'
        'DISABLE_LOG_REQUESTS="1"\n',
        encoding="utf-8",
    )

    class_prefix = "".join(part.capitalize() for part in f"{model_id}_{new_impl_id}".split("_"))
    (dst_dir / "impl.py").write_text(
        f'"""Experimental implementation {model_id}/{new_impl_id}."""\n\n'
        "from __future__ import annotations\n\n"
        "from pathlib import Path\n\n"
        "from custom_infer.models.base import LaunchSpec, ModelImplSpec, load_env_file\n\n"
        "PACKAGE_DIR = Path(__file__).resolve().parent\n\n"
        "SPEC = ModelImplSpec(\n"
        f'    model_id="{model_id}",\n'
        f'    impl_id="{new_impl_id}",\n'
        f'    display_name="{model_id} ({new_impl_id})",\n'
        '    description="Experimental custom model implementation",\n'
        '    engine="vllm",\n'
        '    status="experimental",\n'
        '    supported_hardware=("a100_40gb", "a100_80gb", "h100_80gb"),\n'
        '    default_served_model="Qwen/Qwen3.5-35B-A3B-GPTQ-Int4",\n'
        '    serve_mode="custom",\n'
        "    package_dir=PACKAGE_DIR,\n"
        '    sim_profile={"ttft_ms": 205.0, "tpot_ms": 5.0, "concurrency_slope": 0.35},\n'
        ")\n\n\n"
        f"class {class_prefix}Impl:\n"
        "    spec: ModelImplSpec = SPEC\n\n"
        "    def register_vllm_hooks(self) -> list[str]:\n"
        f"        from custom_infer.models.{model_id}.{new_impl_id}.plugin import register_hooks\n\n"
        "        return register_hooks()\n\n"
        "    def build_launch_spec(\n"
        "        self,\n"
        "        *,\n"
        '        hardware_target: str = "a100_40gb",\n'
        "        port: int = 8000,\n"
        '        host: str = "127.0.0.1",\n'
        "        model_override: str | None = None,\n"
        "        api_key: str | None = None,\n"
        "    ) -> LaunchSpec:\n"
        '        profile_path = self.spec.package_dir / "profiles" / f"{hardware_target}.env"\n'
        "        cfg = load_env_file(profile_path)\n"
        '        model_id = model_override or cfg.get("MODEL_ID", self.spec.default_served_model)\n'
        '        max_model_len = cfg.get("MAX_MODEL_LEN", "32768")\n'
        "        argv: list[str] = [\n"
        '            "vllm",\n'
        '            "serve",\n'
        "            model_id,\n"
        '            "--host",\n'
        "            host,\n"
        '            "--port",\n'
        "            str(port),\n"
        '            "--tensor-parallel-size",\n'
        '            "1",\n'
        '            "--max-model-len",\n'
        "            max_model_len,\n"
        '            "--enable-prefix-caching",\n'
        '            "--trust-remote-code",\n'
        "        ]\n"
        '        gpu_mem = cfg.get("GPU_MEM_UTIL", "").strip()\n'
        "        if gpu_mem:\n"
        '            argv += ["--gpu-memory-utilization", gpu_mem]\n'
        '        if cfg.get("LANGUAGE_MODEL_ONLY", "0") == "1":\n'
        '            argv.append("--language-model-only")\n'
        '        if api_key and api_key != "EMPTY":\n'
        '            argv += ["--api-key", api_key]\n'
        "        env = {\n"
        '            "CUSTOM_INFER_ENABLE": "1",\n'
        '            "CUSTOM_INFER_IMPL": self.spec.key,\n'
        "        }\n"
        "        return LaunchSpec(\n"
        "            argv=argv,\n"
        "            env=env,\n"
        "            served_model_id=model_id,\n"
        "            hardware_target=hardware_target,\n"
        "            serve_mode=self.spec.serve_mode,\n"
        "            profile_path=profile_path if profile_path.is_file() else None,\n"
        "        )\n\n\n"
        f"IMPL = {class_prefix}Impl()\n",
        encoding="utf-8",
    )


def scaffold_implementation(
    model_id: str,
    new_impl_id: str,
    from_impl_id: str | None = None,
) -> Path:
    """Scaffold a new isolated implementation namespace under src/custom_infer/models/."""
    clean_model = _validate_identifier(model_id, "model_id")
    clean_impl = _validate_identifier(new_impl_id, "new_impl_id")
    clean_from = (
        _validate_identifier(from_impl_id, "from_impl_id") if from_impl_id is not None else None
    )

    model_dir = MODELS_ROOT / clean_model
    dst_dir = model_dir / clean_impl
    if dst_dir.exists():
        raise FileExistsError(f"Implementation directory already exists: {dst_dir}")

    model_dir.mkdir(parents=True, exist_ok=True)
    model_init = model_dir / "__init__.py"
    if not model_init.exists():
        model_init.write_text(
            f'"""Namespaced model implementations for {clean_model}."""\n',
            encoding="utf-8",
        )

    if clean_from is not None:
        src_dir = model_dir / clean_from
        if not src_dir.is_dir():
            raise FileNotFoundError(
                f"Base implementation not found: {clean_model}/{clean_from} ({src_dir})"
            )
        shutil.copytree(
            src_dir,
            dst_dir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.so", ".DS_Store", "._*"),
        )
        _rewrite_cloned_implementation(
            dst_dir,
            model_id=clean_model,
            from_impl_id=clean_from,
            new_impl_id=clean_impl,
        )
    else:
        dst_dir.mkdir(parents=True, exist_ok=False)
        _write_blank_template(dst_dir, model_id=clean_model, new_impl_id=clean_impl)

    importlib.invalidate_caches()
    return dst_dir


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="custom-infer-models",
        description="Discover and scaffold namespaced custom model implementations.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List discovered model implementations.")
    p_list.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    p_scaffold = sub.add_parser("scaffold", help="Scaffold a new isolated model implementation.")
    p_scaffold.add_argument("model_id", help="Logical model family (e.g. qwen35_35b_a3b).")
    p_scaffold.add_argument("new_impl_id", help="New implementation namespace (e.g. custom_b).")
    p_scaffold.add_argument(
        "--from",
        dest="from_impl_id",
        default=None,
        help="Optional base implementation to clone (e.g. custom_a).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "list":
        infos = list_impl_infos()
        if args.as_json:
            print(json.dumps([info.model_dump() for info in infos], indent=2))
            return 0
        if not infos:
            print("No model implementations discovered.")
            return 0
        for info in infos:
            kernels = f"{len(info.kernel_files)} CUDA kernels" if info.has_custom_kernels else "no custom kernels"
            print(f"{info.key:28s} [{info.status:12s}] ({info.engine}, {kernels}) - {info.display_name}")
        return 0

    if args.command == "scaffold":
        try:
            created = scaffold_implementation(
                args.model_id,
                args.new_impl_id,
                from_impl_id=args.from_impl_id,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(f"Scaffolded {args.model_id}/{args.new_impl_id} at {created}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
