"""
control/base_controller.py
控制器抽象基类
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from common.robot_state import RobotState
from common.path import Path


@dataclass
class ControlCommand:
    """控制指令"""
    linear_vel: float = 0.0     # 线速度 (m/s)
    angular_vel: float = 0.0    # 角速度 (rad/s)  差分驱动使用
    steer_angle: float = 0.0    # 转向角 (rad)    Ackermann 使用
    acceleration: float = 0.0   # 加速度 (m/s²)

    def clamp(
        self,
        max_v: float = 2.0,
        min_v: float = -0.5,
        max_omega: float = 1.5,
        max_steer: float = 0.6,
    ) -> "ControlCommand":
        self.linear_vel = max(min_v, min(max_v, self.linear_vel))
        self.angular_vel = max(-max_omega, min(max_omega, self.angular_vel))
        self.steer_angle = max(-max_steer, min(max_steer, self.steer_angle))
        return self

    def __repr__(self) -> str:
        return (
            f"ControlCommand(v={self.linear_vel:.3f} m/s, "
            f"ω={self.angular_vel:.3f} rad/s, "
            f"δ={self.steer_angle:.3f} rad)"
        )


class BaseController(ABC):
    """控制器抽象基类"""

    def __init__(self, params: dict = None):
        self.params = params or {}
        self._current_target_idx: int = 0

    def compute(
        self,
        state: RobotState,
        path: Path,
        dt: float = 0.05,
    ) -> ControlCommand:
        """
        计算控制指令

        Args:
            state : 当前机器人状态
            path  : 参考路径
            dt    : 控制周期 (s)

        Returns:
            ControlCommand
        """
        return self._compute(state, path, dt)

    @abstractmethod
    def _compute(
        self,
        state: RobotState,
        path: Path,
        dt: float,
    ) -> ControlCommand:
        ...

    def reset(self) -> None:
        """重置控制器内部状态"""
        self._current_target_idx = 0

    @property
    def name(self) -> str:
        return self.__class__.__name__
