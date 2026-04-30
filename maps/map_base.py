"""
maps/map_base.py
地图基类，定义地图通用接口
"""
from abc import ABC, abstractmethod
from typing import List, Tuple, Optional
import json
import os

from .obstacle import Obstacle


class MapBase(ABC):
    """地图抽象基类"""

    def __init__(
        self,
        width: float,
        height: float,
        origin: Tuple[float, float] = (0.0, 0.0),
        name: str = "default_map",
    ):
        self.width = width          # 地图宽度 (m)
        self.height = height        # 地图高度 (m)
        self.origin = origin        # 地图左下角坐标
        self.name = name
        self.obstacles: List[Obstacle] = []
        self.start: Optional[Tuple[float, float]] = None
        self.goal: Optional[Tuple[float, float]] = None

    # ------------------------------------------------------------------
    # 障碍物管理
    # ------------------------------------------------------------------

    def add_obstacle(self, obs: Obstacle) -> None:
        self.obstacles.append(obs)

    def remove_obstacle(self, idx: int) -> None:
        if 0 <= idx < len(self.obstacles):
            self.obstacles.pop(idx)

    def clear_obstacles(self) -> None:
        self.obstacles.clear()

    def is_collision(self, x: float, y: float, margin: float = 0.0) -> bool:
        """判断点 (x, y) 是否碰撞任意障碍物或越界"""
        # 边界检测
        if not self._in_bounds(x, y):
            return True
        # 障碍物碰撞检测
        return any(obs.contains_point(x, y, margin) for obs in self.obstacles)

    def _in_bounds(self, x: float, y: float) -> bool:
        ox, oy = self.origin
        return (ox <= x <= ox + self.width) and (oy <= y <= oy + self.height)

    # ------------------------------------------------------------------
    # 抽象方法（子类实现）
    # ------------------------------------------------------------------

    @abstractmethod
    def get_neighbors(
        self, node: Tuple[float, float], safety_margin: float = 0.0
    ) -> List[Tuple[float, float]]:
        """返回节点的可通行邻居列表"""
        ...

    @abstractmethod
    def cost(
        self, from_node: Tuple[float, float], to_node: Tuple[float, float]
    ) -> float:
        """两节点之间的移动代价"""
        ...

    # ------------------------------------------------------------------
    # 序列化 / 反序列化
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "origin": list(self.origin),
            "start": list(self.start) if self.start else None,
            "goal": list(self.goal) if self.goal else None,
            "obstacles": [obs.to_dict() for obs in self.obstacles],
        }

    def _load_from_dict(self, d: dict) -> None:
        self.name = d.get("name", self.name)
        self.width = d.get("width", self.width)
        self.height = d.get("height", self.height)
        self.origin = tuple(d.get("origin", list(self.origin)))
        start = d.get("start")
        goal = d.get("goal")
        self.start = tuple(start) if start else None
        self.goal = tuple(goal) if goal else None
        self.obstacles = [Obstacle.from_dict(o) for o in d.get("obstacles", [])]

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"[Map] 已保存地图: {filepath}")

    @classmethod
    def load(cls, filepath: str) -> dict:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(name={self.name!r}, "
            f"size={self.width}x{self.height}, "
            f"obstacles={len(self.obstacles)})"
        )
