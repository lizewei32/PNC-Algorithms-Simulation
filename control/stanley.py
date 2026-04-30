"""
control/stanley.py
Stanley 横向控制器

斯坦福大学 DARPA 无人车比赛中使用的路径跟踪控制器。
转向角 = 朝向误差 + arctan(k * 横向误差 / v)
"""
import math
from typing import Optional

from .base_controller import BaseController, ControlCommand
from common.robot_state import RobotState
from common.path import Path
from common.geometry import normalize_angle, point_to_line_distance


class StanleyController(BaseController):
    """
    Stanley 控制器

    适用于 Ackermann 运动学模型（前轮转向），
    也可近似用于差分驱动机器人。
    """

    def __init__(self, params: dict = None):
        super().__init__(params)
        self.k_gain = self.params.get("k_gain", 1.0)
        self.ks_gain = self.params.get("ks_gain", 0.1)     # 软速度约束
        self.target_speed = self.params.get("target_speed", 1.5)
        self.max_steer = self.params.get("max_steer", 0.6)

    def _find_front_axle_target(
        self, state: RobotState, path: Path
    ) -> int:
        """找到距离机器人前轴最近的路点索引"""
        # 前轴位置（用当前位置近似）
        fx = state.x + 0.15 * math.cos(state.yaw)
        fy = state.y + 0.15 * math.sin(state.yaw)
        min_dist = float("inf")
        best_idx = 0
        for i, wp in enumerate(path.waypoints):
            d = math.hypot(fx - wp.x, fy - wp.y)
            if d < min_dist:
                min_dist = d
                best_idx = i
        return best_idx

    def _compute(
        self,
        state: RobotState,
        path: Path,
        dt: float = 0.05,
    ) -> ControlCommand:
        if path.is_empty():
            return ControlCommand()

        idx = self._find_front_axle_target(state, path)
        self._current_target_idx = idx
        target = path[idx]

        # 1. 朝向误差 (heading error)
        path_yaw = target.yaw
        heading_error = normalize_angle(path_yaw - state.yaw)

        # 2. 横向误差 (cross-track error)
        # 前轴坐标
        fx = state.x + 0.15 * math.cos(state.yaw)
        fy = state.y + 0.15 * math.sin(state.yaw)

        # 计算前轴到路径最近线段的有符号距离
        if idx > 0:
            cte = point_to_line_distance(
                (fx, fy),
                (path[idx - 1].x, path[idx - 1].y),
                (target.x, target.y),
            )
        else:
            cte = math.hypot(fx - target.x, fy - target.y)

        # Stanley 公式
        v = max(abs(state.v), self.ks_gain)   # 软约束，防止零速度奇异
        cte_term = math.atan2(self.k_gain * cte, v)
        steer = normalize_angle(heading_error + cte_term)
        steer = max(-self.max_steer, min(self.max_steer, steer))

        # 等效角速度
        angular_vel = self.target_speed * math.tan(steer) / 0.3  # L=0.3

        return ControlCommand(
            linear_vel=self.target_speed,
            angular_vel=angular_vel,
            steer_angle=steer,
        )
