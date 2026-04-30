"""
common/path.py
路径与路点数据结构
"""
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np


@dataclass
class Waypoint:
    """单个路点"""
    x: float
    y: float
    yaw: float = 0.0        # 朝向角 (rad)
    speed: float = 0.0      # 期望速度 (m/s)
    curvature: float = 0.0  # 曲率 (1/m)

    def position(self) -> np.ndarray:
        return np.array([self.x, self.y])

    def __repr__(self) -> str:
        return f"Waypoint(x={self.x:.2f}, y={self.y:.2f}, yaw={np.degrees(self.yaw):.1f}°)"


class Path:
    """
    路径类，由有序的路点序列组成
    提供路径长度、插值、最近点查询等功能
    """

    def __init__(self, waypoints: Optional[List[Waypoint]] = None):
        self.waypoints: List[Waypoint] = waypoints or []
        self._cum_lengths: Optional[np.ndarray] = None  # 累积弧长缓存

    # ------------------------------------------------------------------
    # 构建与修改
    # ------------------------------------------------------------------

    def append(self, wp: Waypoint) -> None:
        self.waypoints.append(wp)
        self._cum_lengths = None  # 使缓存失效

    def clear(self) -> None:
        self.waypoints.clear()
        self._cum_lengths = None

    @classmethod
    def from_xy(cls, xs: List[float], ys: List[float]) -> "Path":
        """从 x/y 坐标列表构建路径（自动计算朝向角）"""
        wps = [Waypoint(x=x, y=y) for x, y in zip(xs, ys)]
        path = cls(wps)
        path._compute_yaw()
        return path

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "Path":
        """从 Nx2 或 Nx3 数组构建路径"""
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError("输入数组需为 Nx2 或 Nx3 格式")
        wps = [Waypoint(x=arr[i, 0], y=arr[i, 1]) for i in range(len(arr))]
        if arr.shape[1] >= 3:
            for i, wp in enumerate(wps):
                wp.yaw = arr[i, 2]
        path = cls(wps)
        if arr.shape[1] < 3:
            path._compute_yaw()
        return path

    # ------------------------------------------------------------------
    # 属性
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.waypoints)

    def __getitem__(self, idx):
        return self.waypoints[idx]

    def is_empty(self) -> bool:
        return len(self.waypoints) == 0

    @property
    def xs(self) -> np.ndarray:
        return np.array([wp.x for wp in self.waypoints])

    @property
    def ys(self) -> np.ndarray:
        return np.array([wp.y for wp in self.waypoints])

    @property
    def yaws(self) -> np.ndarray:
        return np.array([wp.yaw for wp in self.waypoints])

    @property
    def total_length(self) -> float:
        lengths = self._get_cum_lengths()
        return float(lengths[-1]) if len(lengths) > 0 else 0.0

    # ------------------------------------------------------------------
    # 核心功能
    # ------------------------------------------------------------------

    def _get_cum_lengths(self) -> np.ndarray:
        if self._cum_lengths is None or len(self._cum_lengths) != len(self.waypoints):
            if len(self.waypoints) < 2:
                self._cum_lengths = np.zeros(max(1, len(self.waypoints)))
            else:
                xs = self.xs
                ys = self.ys
                diffs = np.hypot(np.diff(xs), np.diff(ys))
                self._cum_lengths = np.concatenate([[0.0], np.cumsum(diffs)])
        return self._cum_lengths

    def _compute_yaw(self) -> None:
        """根据路点位置自动计算朝向角"""
        n = len(self.waypoints)
        if n < 2:
            return
        for i in range(n - 1):
            dx = self.waypoints[i + 1].x - self.waypoints[i].x
            dy = self.waypoints[i + 1].y - self.waypoints[i].y
            self.waypoints[i].yaw = np.arctan2(dy, dx)
        self.waypoints[-1].yaw = self.waypoints[-2].yaw

    def closest_waypoint_index(self, x: float, y: float) -> int:
        """返回距离 (x, y) 最近的路点索引"""
        dists = np.hypot(self.xs - x, self.ys - y)
        return int(np.argmin(dists))

    def closest_distance(self, x: float, y: float) -> float:
        """返回到路径的最短距离"""
        idx = self.closest_waypoint_index(x, y)
        wp = self.waypoints[idx]
        return float(np.hypot(x - wp.x, y - wp.y))

    def interpolate(self, step: float) -> "Path":
        """按弧长等间距插值路径"""
        if len(self.waypoints) < 2:
            return self
        total = self.total_length
        s_vals = np.arange(0.0, total, step)
        cum = self._get_cum_lengths()
        new_xs = np.interp(s_vals, cum, self.xs)
        new_ys = np.interp(s_vals, cum, self.ys)
        return Path.from_xy(new_xs.tolist(), new_ys.tolist())

    def __repr__(self) -> str:
        return f"Path(n_waypoints={len(self.waypoints)}, length={self.total_length:.2f} m)"
