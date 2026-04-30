"""
control/pid_controller.py
PID 控制器

分别对线速度误差（到目标距离）和角速度误差（朝向误差）进行 PID 控制。
"""
import math
from typing import Optional

from .base_controller import BaseController, ControlCommand
from common.robot_state import RobotState
from common.path import Path
from common.geometry import normalize_angle


class _PID:
    """单轴 PID"""

    def __init__(self, kp: float, ki: float, kd: float,
                 max_out: float = float("inf"), min_out: float = float("-inf")):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_out = max_out
        self.min_out = min_out
        self._integral = 0.0
        self._prev_error = 0.0

    def compute(self, error: float, dt: float) -> float:
        self._integral += error * dt
        derivative = (error - self._prev_error) / max(dt, 1e-6)
        output = self.kp * error + self.ki * self._integral + self.kd * derivative
        self._prev_error = error
        return max(self.min_out, min(self.max_out, output))

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error = 0.0


class PIDController(BaseController):
    """
    双 PID 控制器

    线速度 PID: 误差 = 距离目标点距离
    角速度 PID: 误差 = 目标朝向 - 当前朝向
    """

    def __init__(self, params: dict = None):
        super().__init__(params)
        lin = self.params.get("linear", {})
        ang = self.params.get("angular", {})
        self._lin_pid = _PID(
            kp=lin.get("kp", 1.2), ki=lin.get("ki", 0.01), kd=lin.get("kd", 0.05),
            max_out=lin.get("max_output", 2.0), min_out=lin.get("min_output", -0.5),
        )
        self._ang_pid = _PID(
            kp=ang.get("kp", 2.0), ki=ang.get("ki", 0.005), kd=ang.get("kd", 0.1),
            max_out=ang.get("max_output", 1.5), min_out=ang.get("min_output", -1.5),
        )
        self._goal_tolerance = params.get("goal_tolerance", 0.3) if params else 0.3

    def _compute(
        self,
        state: RobotState,
        path: Path,
        dt: float = 0.05,
    ) -> ControlCommand:
        if path.is_empty():
            return ControlCommand()

        # 找到最近的目标路点
        idx = path.closest_waypoint_index(state.x, state.y)
        # 往前看一个路点，避免振荡
        idx = min(idx + 1, len(path) - 1)
        self._current_target_idx = idx
        target = path[idx]

        dist = math.hypot(target.x - state.x, target.y - state.y)
        target_yaw = math.atan2(target.y - state.y, target.x - state.x)
        yaw_error = normalize_angle(target_yaw - state.yaw)

        linear_cmd = self._lin_pid.compute(dist, dt)
        angular_cmd = self._ang_pid.compute(yaw_error, dt)

        return ControlCommand(
            linear_vel=linear_cmd,
            angular_vel=angular_cmd,
        )

    def reset(self) -> None:
        super().reset()
        self._lin_pid.reset()
        self._ang_pid.reset()
