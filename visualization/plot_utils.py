"""
visualization/plot_utils.py
绘图工具函数（非实时，用于静态结果展示）
"""
from typing import Optional, List
import math
import warnings

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.figure
import numpy as np

warnings.filterwarnings("ignore", message="Glyph.*missing from font")

from maps.grid_map import GridMap
from maps.obstacle import Obstacle, ObstacleType
from common.path import Path
from common.robot_state import RobotState


def _draw_obstacle(ax: plt.Axes, obs: Obstacle, color: str = "#e74c3c", alpha: float = 0.6):
    if obs.obs_type == ObstacleType.CIRCLE:
        circle = patches.Circle(
            (obs.cx, obs.cy), obs.radius,
            color=color, alpha=alpha, zorder=3,
        )
        ax.add_patch(circle)
    elif obs.obs_type == ObstacleType.RECTANGLE:
        rect = patches.Rectangle(
            (obs.cx - obs.width / 2, obs.cy - obs.height / 2),
            obs.width, obs.height,
            angle=math.degrees(obs.angle),
            rotation_point="center",
            color=color, alpha=alpha, zorder=3,
        )
        ax.add_patch(rect)
    elif obs.obs_type == ObstacleType.POLYGON and obs.vertices:
        poly = patches.Polygon(
            obs.vertices, closed=True,
            color=color, alpha=alpha, zorder=3,
        )
        ax.add_patch(poly)


def plot_map(
    grid_map: GridMap,
    ax: Optional[plt.Axes] = None,
    show_grid: bool = False,
    figsize=(8, 8),
) -> plt.Axes:
    """绘制地图（障碍物 + 边界）"""
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    ox, oy = grid_map.origin
    # 绘制边界
    rect = patches.Rectangle(
        (ox, oy), grid_map.width, grid_map.height,
        linewidth=2, edgecolor="#2c3e50", facecolor="#ecf0f1", zorder=1,
    )
    ax.add_patch(rect)

    # 绘制栅格（可选）
    if show_grid:
        ax.imshow(
            grid_map.grid,
            origin="lower",
            extent=[ox, ox + grid_map.width, oy, oy + grid_map.height],
            cmap="Greys", alpha=0.3, zorder=2,
        )

    # 绘制障碍物
    for obs in grid_map.obstacles:
        _draw_obstacle(ax, obs)

    # 起点 / 终点
    if grid_map.start:
        ax.plot(*grid_map.start, "go", markersize=10, label="Start", zorder=5)
    if grid_map.goal:
        ax.plot(*grid_map.goal, "r*", markersize=14, label="Goal", zorder=5)
    ax.set_xlim(ox - 0.5, ox + grid_map.width + 0.5)
    ax.set_ylim(oy - 0.5, oy + grid_map.height + 0.5)
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    return ax


def plot_path(
    path: Path,
    ax: Optional[plt.Axes] = None,
    color: str = "#2980b9",
    label: str = "Path",
    linewidth: float = 2.0,
    show_waypoints: bool = False,
) -> plt.Axes:
    """在坐标轴上绘制路径"""
    if ax is None:
        _, ax = plt.subplots()

    if path.is_empty():
        return ax

    ax.plot(path.xs, path.ys, color=color, linewidth=linewidth,
            label=label, zorder=4)
    if show_waypoints:
        ax.scatter(path.xs, path.ys, color=color, s=10, zorder=4, alpha=0.6)

    return ax


def plot_robot(
    state: RobotState,
    ax: plt.Axes,
    length: float = 0.5,
    width: float = 0.4,
    color: str = "#27ae60",
) -> None:
    """绘制机器人矩形轮廓"""
    # 机器人四角（局部坐标）
    hw, hl = width / 2, length / 2
    corners_local = np.array([
        [hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]
    ])
    c, s = math.cos(state.yaw), math.sin(state.yaw)
    R = np.array([[c, -s], [s, c]])
    corners_global = corners_local @ R.T + np.array([state.x, state.y])
    poly = patches.Polygon(corners_global, closed=True,
                            color=color, alpha=0.7, zorder=6)
    ax.add_patch(poly)
    # 朝向箭头
    ax.annotate(
        "", xy=(state.x + hl * c, state.y + hl * s),
        xytext=(state.x, state.y),
        arrowprops=dict(arrowstyle="->", color="white", lw=2),
        zorder=7,
    )


def save_figure(fig: plt.Figure, filepath: str, dpi: int = 150) -> None:
    fig.savefig(filepath, dpi=dpi, bbox_inches="tight")
    print(f"[Plot] 已保存图片: {filepath}")
