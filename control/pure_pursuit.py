"""
control/pure_pursuit.py
Pure Pursuit 纯追踪控制器

通过前视距离在参考路径上找到前视点，计算曲率并转化为转向角/角速度指令。
"""
import math
from typing import Optional, Tuple

from .base_controller import BaseController, ControlCommand
from common.robot_state import RobotState
from common.path import Path
from common.geometry import circle_line_intersection


class PurePursuitController(BaseController):
    """
    Pure Pursuit 控制器

    前视距离根据当前速度自适应调整:
        L_d = clamp(k * v, L_min, L_max)
    """

    def __init__(self, params: dict = None):
        super().__init__(params)
        self.lookahead_min = self.params.get("lookahead_min", 0.5)
        self.lookahead_max = self.params.get("lookahead_max", 3.0)
        self.k_lookahead = self.params.get("k_lookahead", 0.5)
        self.target_speed = self.params.get("target_speed", 1.5)
        self.wheelbase = self.params.get("wheelbase", 0.3)

    def _get_lookahead_distance(self, speed: float) -> float:
        return max(self.lookahead_min,
                   min(self.lookahead_max, self.k_lookahead * abs(speed)))

    def _find_lookahead_point(
        self, state: RobotState, path: Path, lookahead: float
    ) -> Optional[Tuple[float, float]]:
        """在路径上搜索前视点（圆与路径线段的交点）"""
        cx, cy = state.x, state.y
        # 从当前最近点开始向前搜索
        start_idx = path.closest_waypoint_index(cx, cy)

        for i in range(start_idx, len(path) - 1):
            p1 = (path[i].x, path[i].y)
            p2 = (path[i + 1].x, path[i + 1].y)
            pts = circle_line_intersection(cx, cy, lookahead, p1, p2)
            if pts:
                # 选择前方的交点
                best = None
                best_proj = -float("inf")
                for pt in pts:
                    # 检查交点是否在机器人前方
                    dx = pt[0] - cx
                    dy = pt[1] - cy
                    proj = dx * math.cos(state.yaw) + dy * math.sin(state.yaw)
                    if proj > best_proj:
                        best_proj = proj
                        best = pt
                if best is not None and best_proj > 0:
                    self._current_target_idx = i + 1
                    return best

        # 若未找到，返回路径末尾点
        last = path[-1]
        return (last.x, last.y)

    def _compute(
        self,
        state: RobotState,
        path: Path,
        dt: float = 0.05,
    ) -> ControlCommand:
        if path.is_empty():
            return ControlCommand()

        lookahead = self._get_lookahead_distance(state.v if state.v > 0.1 else self.target_speed)
        lp = self._find_lookahead_point(state, path, lookahead)

        if lp is None:
            return ControlCommand()

        # 前视点在机器人局部坐标系下的横向偏差
        dx = lp[0] - state.x
        dy = lp[1] - state.y
        alpha = math.atan2(dy, dx) - state.yaw

        # Pure Pursuit 曲率公式: κ = 2*sin(α) / L_d
        curvature = 2.0 * math.sin(alpha) / lookahead

        # Ackermann 转向角: δ = arctan(κ * L)
        steer = math.atan2(curvature * self.wheelbase, 1.0)

        # 差分驱动等效角速度: ω = v * κ
        angular_vel = self.target_speed * curvature

        return ControlCommand(
            linear_vel=self.target_speed,
            angular_vel=angular_vel,
            steer_angle=steer,
        )
