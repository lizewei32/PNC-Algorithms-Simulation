"""
maps/obstacle.py
障碍物数据结构定义
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Tuple
import math
import numpy as np


class ObstacleType(Enum):
    """障碍物类型"""
    CIRCLE = "circle"       # 圆形障碍物
    RECTANGLE = "rectangle" # 矩形障碍物
    POLYGON = "polygon"     # 多边形障碍物


@dataclass
class Obstacle:
    """
    障碍物描述

    circle    : center=(cx, cy), radius=r
    rectangle : center=(cx, cy), width, height, angle(rad)
    polygon   : vertices=[(x0,y0), (x1,y1), ...]
    """
    obs_type: ObstacleType
    cx: float = 0.0
    cy: float = 0.0
    radius: float = 0.5         # 圆形专用
    width: float = 1.0          # 矩形专用
    height: float = 1.0         # 矩形专用
    angle: float = 0.0          # 矩形旋转角 (rad)
    vertices: List[Tuple[float, float]] = field(default_factory=list)  # 多边形专用

    # ------------------------------------------------------------------
    # 碰撞检测
    # ------------------------------------------------------------------

    def contains_point(self, x: float, y: float, margin: float = 0.0) -> bool:
        """判断点 (x, y) 是否在障碍物内（含安全裕量）"""
        if self.obs_type == ObstacleType.CIRCLE:
            return math.hypot(x - self.cx, y - self.cy) <= (self.radius + margin)

        elif self.obs_type == ObstacleType.RECTANGLE:
            # 转到矩形局部坐标系
            c, s = math.cos(-self.angle), math.sin(-self.angle)
            dx, dy = x - self.cx, y - self.cy
            lx = c * dx - s * dy
            ly = s * dx + c * dy
            hw = self.width / 2 + margin
            hh = self.height / 2 + margin
            return abs(lx) <= hw and abs(ly) <= hh

        elif self.obs_type == ObstacleType.POLYGON:
            return self._point_in_polygon(x, y, margin)

        return False

    def _point_in_polygon(self, x: float, y: float, margin: float = 0.0) -> bool:
        """射线法判断点是否在多边形内"""
        verts = self.vertices
        n = len(verts)
        if n < 3:
            return False
        inside = False
        j = n - 1
        for i in range(n):
            xi, yi = verts[i]
            xj, yj = verts[j]
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
                inside = not inside
            j = i
        return inside

    def get_boundary_points(self, n_pts: int = 36) -> List[Tuple[float, float]]:
        """获取障碍物边界离散点（用于可视化/碰撞检测）"""
        if self.obs_type == ObstacleType.CIRCLE:
            angles = np.linspace(0, 2 * math.pi, n_pts, endpoint=False)
            return [(self.cx + self.radius * math.cos(a),
                     self.cy + self.radius * math.sin(a)) for a in angles]
        elif self.obs_type == ObstacleType.RECTANGLE:
            hw, hh = self.width / 2, self.height / 2
            corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
            c, s = math.cos(self.angle), math.sin(self.angle)
            return [(self.cx + c * lx - s * ly, self.cy + s * lx + c * ly)
                    for lx, ly in corners]
        elif self.obs_type == ObstacleType.POLYGON:
            return list(self.vertices)
        return []

    def to_dict(self) -> dict:
        return {
            "type": self.obs_type.value,
            "cx": self.cx,
            "cy": self.cy,
            "radius": self.radius,
            "width": self.width,
            "height": self.height,
            "angle": self.angle,
            "vertices": list(self.vertices),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Obstacle":
        obs_type = ObstacleType(d["type"])
        return cls(
            obs_type=obs_type,
            cx=d.get("cx", 0.0),
            cy=d.get("cy", 0.0),
            radius=d.get("radius", 0.5),
            width=d.get("width", 1.0),
            height=d.get("height", 1.0),
            angle=d.get("angle", 0.0),
            vertices=[tuple(v) for v in d.get("vertices", [])],
        )
