"""Namespaced custom model implementations and discovery registry."""

from custom_infer.models.base import LaunchSpec, ModelImplementation, ModelImplSpec
from custom_infer.models.registry import (
    discover_implementations,
    get_implementation,
    list_impl_infos,
    scaffold_implementation,
)

__all__ = [
    "LaunchSpec",
    "ModelImplSpec",
    "ModelImplementation",
    "discover_implementations",
    "list_impl_infos",
    "get_implementation",
    "scaffold_implementation",
]
