"""Deployment lifecycle manager and calibrated local inference simulator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from custom_infer.deploy.manager import DeploymentManager
    from custom_infer.deploy.simulator import (
        DEFAULT_SIM_PROFILES,
        SimulatorState,
        create_simulator_app,
        resolve_default_sim_profile,
    )

__all__ = [
    "DEFAULT_SIM_PROFILES",
    "DeploymentManager",
    "SimulatorState",
    "create_simulator_app",
    "resolve_default_sim_profile",
]


def __getattr__(name: str) -> Any:
    if name == "DeploymentManager":
        from custom_infer.deploy.manager import DeploymentManager

        return DeploymentManager
    if name in (
        "DEFAULT_SIM_PROFILES",
        "SimulatorState",
        "create_simulator_app",
        "resolve_default_sim_profile",
    ):
        from custom_infer.deploy import simulator

        return getattr(simulator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
