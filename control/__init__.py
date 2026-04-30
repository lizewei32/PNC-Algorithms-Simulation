"""
control/__init__.py
"""
from .base_controller import BaseController, ControlCommand
from .pid_controller import PIDController
from .pure_pursuit import PurePursuitController
from .stanley import StanleyController
from .mpc_controller import MPCController

__all__ = [
    "BaseController", "ControlCommand",
    "PIDController",
    "PurePursuitController",
    "StanleyController",
    "MPCController",
]

CONTROLLER_REGISTRY = {
    "pid":          PIDController,
    "pure_pursuit": PurePursuitController,
    "stanley":      StanleyController,
    "mpc":          MPCController,
}


def get_controller(name: str) -> type:
    if name not in CONTROLLER_REGISTRY:
        raise ValueError(f"未知控制器: {name!r}. 可选: {list(CONTROLLER_REGISTRY.keys())}")
    return CONTROLLER_REGISTRY[name]
