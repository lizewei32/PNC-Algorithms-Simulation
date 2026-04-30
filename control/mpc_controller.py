"""
control/mpc_controller.py
MPC（模型预测控制）控制器

使用车辆运动学模型在预测时域内滚动优化控制序列，
最小化轨迹跟踪误差并满足输入/状态约束。

依赖: casadi (可选) 或 scipy.optimize (备用)
"""
import math
import warnings
from typing import Optional, List, Tuple

import numpy as np
from scipy.optimize import minimize

from .base_controller import BaseController, ControlCommand
from common.robot_state import RobotState
from common.path import Path
from common.geometry import normalize_angle


class MPCController(BaseController):
    """
    基于 scipy.optimize 的 MPC 控制器（线性化车辆模型）

    状态: [x, y, yaw, v]
    控制: [加速度 a, 转向角速率 δ_dot]
    """

    def __init__(self, params: dict = None):
        super().__init__(params)
        self.horizon = self.params.get("horizon", 10)
        self.dt_mpc = self.params.get("dt", 0.1)
        self.target_speed = self.params.get("target_speed", 1.5)
        self.wheelbase = self.params.get("wheelbase", 0.3)

        # 权重
        Q_diag = self.params.get("Q", [10.0, 10.0, 5.0, 1.0])
        Qf_diag = self.params.get("Qf", [20.0, 20.0, 10.0, 2.0])
        R_diag = self.params.get("R", [0.1, 0.1])
        Rd_diag = self.params.get("Rd", [1.0, 1.0])

        self.Q = np.diag(Q_diag)
        self.Qf = np.diag(Qf_diag)
        self.R = np.diag(R_diag)
        self.Rd = np.diag(Rd_diag)

        # 约束
        self.max_accel = self.params.get("max_accel", 1.0)
        self.min_accel = self.params.get("min_accel", -1.0)
        self.max_steer = self.params.get("max_steer", 0.6)
        self.min_steer = self.params.get("min_steer", -0.6)
        self.max_steer_rate = self.params.get("max_steer_rate", 0.5)

        self._prev_steer: float = 0.0
        self._prev_accel: float = 0.0

    # ------------------------------------------------------------------
    # 车辆运动学模型（单步离散化）
    # ------------------------------------------------------------------

    def _kinematic_step(
        self, state: np.ndarray, u: np.ndarray
    ) -> np.ndarray:
        """
        state: [x, y, yaw, v, steer]
        u    : [accel, steer_rate]
        """
        x, y, yaw, v, steer = state
        a, dsteer = u

        new_steer = np.clip(steer + dsteer * self.dt_mpc,
                            self.min_steer, self.max_steer)
        new_v = np.clip(v + a * self.dt_mpc, -0.5, 2.0)

        new_x = x + new_v * math.cos(yaw) * self.dt_mpc
        new_y = y + new_v * math.sin(yaw) * self.dt_mpc
        new_yaw = normalize_angle(
            yaw + new_v / self.wheelbase * math.tan(new_steer) * self.dt_mpc
        )

        return np.array([new_x, new_y, new_yaw, new_v, new_steer])

    # ------------------------------------------------------------------
    # 参考轨迹采样
    # ------------------------------------------------------------------

    def _sample_reference(
        self, state: RobotState, path: Path
    ) -> List[np.ndarray]:
        """从参考路径采样 horizon+1 个参考状态"""
        ref = []
        idx = path.closest_waypoint_index(state.x, state.y)
        cum = path._get_cum_lengths()
        s_cur = cum[idx]

        for k in range(self.horizon + 1):
            s_target = s_cur + k * self.target_speed * self.dt_mpc
            s_target = min(s_target, cum[-1])
            # 插值
            rx = float(np.interp(s_target, cum, path.xs))
            ry = float(np.interp(s_target, cum, path.ys))
            ryaw = float(np.interp(s_target, cum, path.yaws))
            ref.append(np.array([rx, ry, ryaw, self.target_speed]))

        return ref

    # ------------------------------------------------------------------
    # 目标函数
    # ------------------------------------------------------------------

    def _cost_function(
        self,
        u_flat: np.ndarray,
        init_state: np.ndarray,
        ref_states: List[np.ndarray],
    ) -> float:
        U = u_flat.reshape(self.horizon, 2)
        state = init_state.copy()
        cost = 0.0

        for k in range(self.horizon):
            state = self._kinematic_step(state, U[k])
            err = state[:4] - ref_states[k + 1]
            err[2] = normalize_angle(err[2])

            if k < self.horizon - 1:
                cost += float(err @ self.Q @ err)
            else:
                cost += float(err @ self.Qf @ err)

            cost += float(U[k] @ self.R @ U[k])
            if k > 0:
                dU = U[k] - U[k - 1]
                cost += float(dU @ self.Rd @ dU)

        return cost

    # ------------------------------------------------------------------
    # 主接口
    # ------------------------------------------------------------------

    def _compute(
        self,
        state: RobotState,
        path: Path,
        dt: float = 0.05,
    ) -> ControlCommand:
        if path.is_empty():
            return ControlCommand()

        ref_states = self._sample_reference(state, path)
        init_state = np.array([state.x, state.y, state.yaw, state.v, state.steer])
        u0 = np.zeros(self.horizon * 2)

        bounds = []
        for _ in range(self.horizon):
            bounds.append((self.min_accel, self.max_accel))       # accel
            bounds.append((-self.max_steer_rate, self.max_steer_rate))  # steer_rate

        try:
            result = minimize(
                self._cost_function,
                u0,
                args=(init_state, ref_states),
                method="SLSQP",
                bounds=bounds,
                options={"maxiter": 50, "ftol": 1e-4},
            )
            U_opt = result.x.reshape(self.horizon, 2)
        except Exception as e:
            warnings.warn(f"[MPC] 优化失败: {e}")
            return ControlCommand(linear_vel=self.target_speed)

        accel = float(U_opt[0, 0])
        steer_rate = float(U_opt[0, 1])
        new_steer = float(np.clip(
            state.steer + steer_rate * self.dt_mpc,
            self.min_steer, self.max_steer
        ))
        new_v = float(np.clip(state.v + accel * self.dt_mpc, -0.5, 2.0))
        angular_vel = new_v / self.wheelbase * math.tan(new_steer)

        self._prev_steer = new_steer
        self._prev_accel = accel

        return ControlCommand(
            linear_vel=new_v,
            angular_vel=angular_vel,
            steer_angle=new_steer,
            acceleration=accel,
        )

    def reset(self) -> None:
        super().reset()
        self._prev_steer = 0.0
        self._prev_accel = 0.0
