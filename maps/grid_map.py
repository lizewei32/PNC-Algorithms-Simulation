"""
maps/grid_map.py
栅格地图实现
"""
from typing import List, Tuple
import math
import numpy as np

from .map_base import MapBase
from .obstacle import Obstacle, ObstacleType


class GridMap(MapBase):
    """
    二维栅格地图

    resolution: 每个栅格的边长 (m)
    grid[row][col] = 0: 自由空间, 1: 障碍物
    栅格坐标 (col, row) 对应世界坐标 (x, y)
    """

    # 8 邻域方向 (dx, dy, cost)
    _DIRECTIONS_8 = [
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)),
        (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2)),
    ]

    def __init__(
        self,
        width: float,
        height: float,
        resolution: float = 0.1,
        origin: Tuple[float, float] = (0.0, 0.0),
        name: str = "grid_map",
    ):
        super().__init__(width, height, origin, name)
        self.resolution = resolution
        self.cols = int(math.ceil(width / resolution))
        self.rows = int(math.ceil(height / resolution))
        self.grid = np.zeros((self.rows, self.cols), dtype=np.uint8)

    # ------------------------------------------------------------------
    # 坐标转换
    # ------------------------------------------------------------------

    def world_to_grid(self, wx: float, wy: float) -> Tuple[int, int]:
        """世界坐标 -> 栅格坐标 (col, row)"""
        col = int((wx - self.origin[0]) / self.resolution)
        row = int((wy - self.origin[1]) / self.resolution)
        return col, row

    def grid_to_world(self, col: int, row: int) -> Tuple[float, float]:
        """栅格坐标 (col, row) -> 世界坐标（栅格中心）"""
        wx = self.origin[0] + (col + 0.5) * self.resolution
        wy = self.origin[1] + (row + 0.5) * self.resolution
        return wx, wy

    def _in_grid(self, col: int, row: int) -> bool:
        return 0 <= col < self.cols and 0 <= row < self.rows

    # ------------------------------------------------------------------
    # 地图构建
    # ------------------------------------------------------------------

    def rasterize_obstacles(self, safety_margin: float = 0.0) -> None:
        """将障碍物列表光栅化到栅格地图"""
        self.grid[:] = 0
        for obs in self.obstacles:
            # 获取障碍物包围盒
            pts = obs.get_boundary_points(64)
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            min_col, min_row = self.world_to_grid(min(xs), min(ys))
            max_col, max_row = self.world_to_grid(max(xs), max(ys))
            # 膨胀 safety_margin
            margin_cells = int(math.ceil(safety_margin / self.resolution))
            min_col = max(0, min_col - margin_cells)
            min_row = max(0, min_row - margin_cells)
            max_col = min(self.cols - 1, max_col + margin_cells)
            max_row = min(self.rows - 1, max_row + margin_cells)

            for r in range(min_row, max_row + 1):
                for c in range(min_col, max_col + 1):
                    wx, wy = self.grid_to_world(c, r)
                    if obs.contains_point(wx, wy, margin=safety_margin):
                        self.grid[r, c] = 1

    def set_cell(self, col: int, row: int, value: int) -> None:
        if self._in_grid(col, row):
            self.grid[row, col] = value

    def get_cell(self, col: int, row: int) -> int:
        if self._in_grid(col, row):
            return int(self.grid[row, col])
        return 1  # 越界视为障碍

    def is_free_grid(self, col: int, row: int) -> bool:
        return self.get_cell(col, row) == 0

    # ------------------------------------------------------------------
    # MapBase 接口实现
    # ------------------------------------------------------------------

    def get_neighbors(
        self, node: Tuple[float, float], safety_margin: float = 0.0
    ) -> List[Tuple[float, float]]:
        col, row = self.world_to_grid(node[0], node[1])
        neighbors = []
        for dc, dr, _ in self._DIRECTIONS_8:
            nc, nr = col + dc, row + dr
            if self._in_grid(nc, nr) and self.is_free_grid(nc, nr):
                wx, wy = self.grid_to_world(nc, nr)
                neighbors.append((wx, wy))
        return neighbors

    def cost(
        self, from_node: Tuple[float, float], to_node: Tuple[float, float]
    ) -> float:
        return math.hypot(to_node[0] - from_node[0], to_node[1] - from_node[1])

    # ------------------------------------------------------------------
    # 序列化
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        d = super().to_dict()
        d["resolution"] = self.resolution
        d["map_type"] = "grid"
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "GridMap":
        m = cls(
            width=d["width"],
            height=d["height"],
            resolution=d.get("resolution", 0.1),
            origin=tuple(d.get("origin", [0.0, 0.0])),
            name=d.get("name", "grid_map"),
        )
        m._load_from_dict(d)
        m.rasterize_obstacles()
        return m

    @classmethod
    def load_from_file(cls, filepath: str) -> "GridMap":
        d = cls.load(filepath)
        return cls.from_dict(d)
