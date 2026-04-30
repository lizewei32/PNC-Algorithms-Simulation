"""
visualization/visualizer.py
Real-time simulation visualizer (Matplotlib-based)
"""
import math
import time
import warnings
from typing import Optional, List

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation

# ---------- 中文字体配置（macOS / Linux 通用）----------
def _setup_chinese_font():
    """尝试加载系统中文字体，失败则静默忽略"""
    candidates = [
        "PingFang SC", "Hiragino Sans GB", "STHeiti",   # macOS
        "WenQuanYi Micro Hei", "Noto Sans CJK SC",       # Linux
        "Microsoft YaHei", "SimHei",                      # Windows
    ]
    import matplotlib.font_manager as fm
    available = {f.name for f in fm.fontManager.ttflist}
    for font in candidates:
        if font in available:
            matplotlib.rcParams["font.family"] = font
            return
    # 没有中文字体则抑制 Glyph 警告
    warnings.filterwarnings("ignore", message="Glyph.*missing from font")

_setup_chinese_font()
# -------------------------------------------------------

from maps.grid_map import GridMap
from common.path import Path
from common.robot_state import RobotState
from .plot_utils import plot_map, plot_path, _draw_obstacle


class SimVisualizer:
    """
    仿真实时可视化器

    用法:
        viz = SimVisualizer(grid_map)
        viz.set_planned_path(path)
        viz.update(state, cmd, actual_path)
        viz.show()  # 或在循环中调用 viz.step()
    """

    def __init__(
        self,
        grid_map: GridMap,
        title: str = "PNC Simulation",
        figsize=(12, 10),
        show_grid: bool = False,
    ):
        self.grid_map = grid_map
        self.title = title

        matplotlib.use("TkAgg") if _has_tkinter() else None

        # ── 2×2 布局 ──────────────────────────────────────────────
        # [0,0] 地图          [0,1] 信息面板
        # [1,0] 线速度         [1,1] 角速度
        # ──────────────────────────────────────────────────────────
        self.fig = plt.figure(figsize=figsize)
        gs = self.fig.add_gridspec(
            2, 2,
            height_ratios=[3, 1],
            hspace=0.40, wspace=0.32,
        )
        self.ax_main  = self.fig.add_subplot(gs[0, 0])   # 地图
        self.ax_info  = self.fig.add_subplot(gs[0, 1])   # 信息面板
        self.ax_speed = self.fig.add_subplot(gs[1, 0])   # 线速度
        self.ax_omega = self.fig.add_subplot(gs[1, 1])   # 角速度

        self.fig.suptitle(title, fontsize=14, fontweight="bold")
        self._init_axes()

        # 数据记录
        self._time_log:  List[float] = []
        self._speed_log: List[float] = []   # v (m/s)
        self._omega_log: List[float] = []   # omega (rad/s)
        self._accel_log: List[float] = []   # a (m/s²) 差分计算
        self._actual_xs: List[float] = []
        self._actual_ys: List[float] = []

        # 控制统计峰值（累计）
        self._peak_v:     float = 0.0
        self._peak_accel: float = 0.0
        self._peak_omega: float = 0.0
        self._travel_time: float = 0.0   # 实际行走时间（v>0 的累计秒数）
        self._dt_est:     float = 0.05   # 估计控制周期，update 时自动更新
        self._last_t:     float = 0.0

        # 图形元素句柄
        self._planned_path_line = None
        self._actual_path_line = None
        self._robot_patch = None
        self._robot_arrow = None
        self._target_point = None

        self._start_time = time.time()
        plt.ion()

    # ------------------------------------------------------------------

    def _init_axes(self):
        """初始化各子图"""
        plot_map(self.grid_map, ax=self.ax_main, show_grid=False)
        self.ax_main.set_title("Map & Planned Path")

        self.ax_speed.set_title("Linear Velocity  v (m/s)")
        self.ax_speed.set_xlabel("Time (s)")
        self.ax_speed.set_ylabel("v (m/s)", color="#16a085")
        self.ax_speed.tick_params(axis="y", labelcolor="#16a085")
        self.ax_speed.grid(True, alpha=0.4)

        self.ax_omega.set_title("Angular Velocity  ω (rad/s)")
        self.ax_omega.set_xlabel("Time (s)")
        self.ax_omega.set_ylabel("ω (rad/s)", color="#e74c3c")
        self.ax_omega.tick_params(axis="y", labelcolor="#e74c3c")
        self.ax_omega.grid(True, alpha=0.4)

        self.ax_info.axis("off")
        self.ax_info.set_title("Simulation Info")

    def set_planned_path(self, path: Path) -> None:
        """设置规划路径（蓝色）"""
        if self._planned_path_line is not None:
            self._planned_path_line.remove()
        if not path.is_empty():
            (self._planned_path_line,) = self.ax_main.plot(
                path.xs, path.ys,
                color="#2980b9", linewidth=2.0, label="Planned Path", zorder=4,
            )
            self.ax_main.legend(loc="upper left", fontsize=8)

    def update(
        self,
        state: RobotState,
        cmd_v: float = 0.0,
        cmd_steer: float = 0.0,
        target_point: Optional[tuple] = None,
        planner_name: str = "",
        controller_name: str = "",
        planner_stats: Optional[dict] = None,
        robot_min_obs_dist: float = -1.0,
    ) -> None:
        """更新仿真状态（每控制步调用一次）"""
        t = time.time() - self._start_time

        # ── 加速度差分计算 ──────────────────────────────────────────
        dt_step = (t - self._last_t) if self._last_t > 0 else 0.05
        dt_step = max(dt_step, 1e-4)
        if self._speed_log:
            accel = (state.v - self._speed_log[-1]) / dt_step
        else:
            accel = 0.0
        self._last_t = t

        # ── 行走时间累计（v > 0.02 视为运动中）───────────────────────
        if abs(state.v) > 0.02:
            self._travel_time += dt_step

        # ── 峰值统计 ────────────────────────────────────────────────
        self._peak_v     = max(self._peak_v,     abs(state.v))
        self._peak_omega = max(self._peak_omega, abs(state.omega))
        self._peak_accel = max(self._peak_accel, abs(accel))

        # ── 数据追加 ────────────────────────────────────────────────
        self._time_log.append(t)
        self._speed_log.append(state.v)
        self._omega_log.append(state.omega)
        self._accel_log.append(accel)
        self._actual_xs.append(state.x)
        self._actual_ys.append(state.y)

        # -- 更新实际轨迹 --
        if self._actual_path_line is not None:
            self._actual_path_line.remove()
        (self._actual_path_line,) = self.ax_main.plot(
            self._actual_xs, self._actual_ys,
            color="#e67e22", linewidth=1.5, linestyle="--",
            label="Actual Path", zorder=4,
        )

        # -- 更新机器人图形 --
        self._draw_robot(state)

        # -- 更新前视/目标点 --
        if self._target_point is not None:
            self._target_point.remove()
            self._target_point = None
        if target_point:
            (self._target_point,) = self.ax_main.plot(
                *target_point, "mx", markersize=10, zorder=6,
            )

        # ── 线速度子图 ────────────────────────────────────────────
        self.ax_speed.cla()
        self.ax_speed.plot(self._time_log, self._speed_log,
                           color="#16a085", linewidth=1.5, label="v (m/s)")
        self.ax_speed.set_title("Linear Velocity  v (m/s)", fontsize=9)
        self.ax_speed.set_xlabel("Time (s)", fontsize=8)
        self.ax_speed.set_ylabel("v (m/s)", color="#16a085", fontsize=8)
        self.ax_speed.tick_params(axis="y", labelcolor="#16a085", labelsize=7)
        self.ax_speed.grid(True, alpha=0.35)

        # ── 角速度子图 ────────────────────────────────────────────
        self.ax_omega.cla()
        self.ax_omega.plot(self._time_log, self._omega_log,
                           color="#e74c3c", linewidth=1.5, label="ω (rad/s)")
        self.ax_omega.axhline(0, color="#bdc3c7", linewidth=0.7, linestyle=":")
        self.ax_omega.set_title("Angular Velocity  ω (rad/s)", fontsize=9)
        self.ax_omega.set_xlabel("Time (s)", fontsize=8)
        self.ax_omega.set_ylabel("ω (rad/s)", color="#e74c3c", fontsize=8)
        self.ax_omega.tick_params(axis="y", labelcolor="#e74c3c", labelsize=7)
        self.ax_omega.grid(True, alpha=0.35)

        # ── 信息面板 ─────────────────────────────────────────────
        self.ax_info.cla()
        self.ax_info.axis("off")

        ps = planner_stats or {}
        obs_path_str  = f"{ps['min_obs_dist']:.2f} m" if ps.get("min_obs_dist", -1) >= 0 else "N/A"
        robot_obs_str = f"{robot_min_obs_dist:.2f} m"  if robot_min_obs_dist >= 0 else "N/A"

        planner_block = (
            f"===== Planner: {planner_name} =====\n"
            f"  Path Length     : {ps.get('path_length', 0):.2f} m\n"
            f"  Waypoints       : {ps.get('n_waypoints', 0)}\n"
            f"  Plan Time       : {ps.get('plan_time_ms', 0):.1f} ms\n"
            f"  Min Obs Dist    : {obs_path_str}\n"
            f"  Max Yaw Change  : {ps.get('max_yaw_change', 0):.1f} deg\n"
            f"  Total Yaw Change: {ps.get('total_yaw_change', 0):.1f} deg\n"
        )

        ctrl_block = (
            f"\n===== Controller: {controller_name} =====\n"
            # f"  Sim Time        : {t:.1f} s\n"
            f"  Travel Time     : {self._travel_time:.1f} s\n"
            f"  Peak v          : {self._peak_v:.3f} m/s\n"
            f"  Peak accel      : {self._peak_accel:.3f} m/s2\n"
            f"  Peak omega      : {self._peak_omega:.3f} rad/s\n"
        )

        state_block = (
            f"\n----- Robot State -----\n"
            f"  Pos    : ({state.x:.2f}, {state.y:.2f})\n"
            f"  Yaw    : {math.degrees(state.yaw):.1f} deg\n"
            f"  v      : {state.v:.3f} m/s\n"
            f"  accel  : {accel:.3f} m/s2\n"
            f"  omega  : {state.omega:.3f} rad/s\n"
            f"  ObsDist: {robot_obs_str}\n"
        )

        self.ax_info.text(
            0.04, 0.98, planner_block + ctrl_block + state_block,
            transform=self.ax_info.transAxes,
            verticalalignment="top",
            fontsize=8.5,
            fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="#dfe6e9", alpha=0.85),
        )

        self.fig.canvas.draw_idle()
        plt.pause(0.001)

    def _draw_robot(self, state: RobotState) -> None:
        """绘制机器人轮廓"""
        if self._robot_patch is not None:
            self._robot_patch.remove()
            self._robot_patch = None
        if self._robot_arrow is not None:
            self._robot_arrow.remove()
            self._robot_arrow = None

        L, W = 0.5, 0.4
        hw, hl = W / 2, L / 2
        corners = np.array([
            [hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]
        ])
        c, s = math.cos(state.yaw), math.sin(state.yaw)
        R_mat = np.array([[c, -s], [s, c]])
        corners_g = corners @ R_mat.T + np.array([state.x, state.y])
        self._robot_patch = patches.Polygon(
            corners_g, closed=True, color="#27ae60", alpha=0.85, zorder=6,
        )
        self.ax_main.add_patch(self._robot_patch)
        self._robot_arrow = self.ax_main.annotate(
            "", xy=(state.x + hl * c, state.y + hl * s),
            xytext=(state.x, state.y),
            arrowprops=dict(arrowstyle="->", color="white", lw=2),
            zorder=7,
        )

    def show(self) -> None:
        plt.ioff()
        plt.show()

    def reset(self) -> None:
        self._time_log.clear()
        self._speed_log.clear()
        self._omega_log.clear()
        self._accel_log.clear()
        self._actual_xs.clear()
        self._actual_ys.clear()
        self._peak_v     = 0.0
        self._peak_accel = 0.0
        self._peak_omega = 0.0
        self._travel_time = 0.0
        self._last_t     = 0.0
        self._start_time = time.time()

    def close(self) -> None:
        plt.close(self.fig)


def _has_tkinter() -> bool:
    try:
        import tkinter  # noqa
        return True
    except ImportError:
        return False
