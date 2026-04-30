"""
planning/rrt.py
RRT (Rapidly-exploring Random Tree) 路径规划算法
"""
import math
import random
from typing import Optional, Tuple, List

import numpy as np

from .base_planner import BasePlanner
from common.path import Path, Waypoint
from maps.map_base import MapBase


class _Node:
    __slots__ = ("x", "y", "parent", "cost")

    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y
        self.parent: Optional["_Node"] = None
        self.cost: float = 0.0


class RRTPlanner(BasePlanner):
    """
    RRT 算法

    通过随机采样快速探索构型空间，适用于高维/复杂环境。

    搜索快照格式（type="tree"）：
      new_node : (x, y) 本次新加节点的世界坐标
      new_edge : (px, py, x, y) 新边（父节点 -> 新节点）
      nodes    : [(x, y), ...] 当前树中所有节点
      edges    : [(px, py, x, y), ...] 当前树所有边
    """

    _record_interval: int = 40   # RRT 迭代多，间隔设大些

    def __init__(self, params: dict = None):
        super().__init__(params)
        self.max_iter = self.params.get("max_iter", 5000)
        self.step_size = self.params.get("step_size", 0.5)
        self.goal_sample_rate = self.params.get("goal_sample_rate", 0.1)
        self.goal_tolerance = self.params.get("goal_tolerance", 0.5)

    # ------------------------------------------------------------------

    def _random_sample(
        self,
        goal: Tuple[float, float],
        grid_map: MapBase,
    ) -> Tuple[float, float]:
        if random.random() < self.goal_sample_rate:
            return goal
        rx = random.uniform(grid_map.origin[0], grid_map.origin[0] + grid_map.width)
        ry = random.uniform(grid_map.origin[1], grid_map.origin[1] + grid_map.height)
        return (rx, ry)

    @staticmethod
    def _nearest(nodes: List[_Node], x: float, y: float) -> _Node:
        dists = [(math.hypot(n.x - x, n.y - y), n) for n in nodes]
        return min(dists, key=lambda d: d[0])[1]

    def _steer(self, from_node: _Node, tx: float, ty: float) -> _Node:
        dx, dy = tx - from_node.x, ty - from_node.y
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return _Node(from_node.x, from_node.y)
        ratio = min(self.step_size / dist, 1.0)
        new_node = _Node(from_node.x + dx * ratio, from_node.y + dy * ratio)
        new_node.parent = from_node
        new_node.cost = from_node.cost + dist * ratio
        return new_node

    def _collision_free(
        self, from_node: _Node, to_node: _Node, grid_map: MapBase, n_check: int = 5
    ) -> bool:
        for i in range(n_check + 1):
            t = i / n_check
            x = from_node.x + t * (to_node.x - from_node.x)
            y = from_node.y + t * (to_node.y - from_node.y)
            if grid_map.is_collision(x, y):
                return False
        return True

    def _snapshot_tree(self, nodes: List[_Node]) -> List:
        """提取树的所有节点坐标（供快照使用）"""
        return [(n.x, n.y) for n in nodes]

    def _plan(
        self,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        grid_map: MapBase,
    ) -> Optional[Path]:
        start_node = _Node(*start)
        goal_node = _Node(*goal)
        nodes: List[_Node] = [start_node]

        self._iterations = 0
        pending_nodes: list = []   # 收集自上次快照以来新加入的节点
        pending_edges: list = []   # 收集自上次快照以来新增的边 (px, py, cx, cy)
        for _ in range(self.max_iter):
            self._iterations += 1
            rx, ry = self._random_sample(goal, grid_map)
            nearest = self._nearest(nodes, rx, ry)
            new_node = self._steer(nearest, rx, ry)

            if self._collision_free(nearest, new_node, grid_map):
                nodes.append(new_node)
                pending_nodes.append((new_node.x, new_node.y))
                pending_edges.append((nearest.x, nearest.y, new_node.x, new_node.y))

                # 记录搜索过程快照（增量批量）
                if self._should_record(self._iterations):
                    self._record_step({
                        "type":            "tree",
                        "new_nodes_batch": list(pending_nodes),
                        "new_edges_batch": list(pending_edges),
                    })
                    pending_nodes.clear()
                    pending_edges.clear()

                # 检查是否到达目标
                if math.hypot(new_node.x - goal[0], new_node.y - goal[1]) <= self.goal_tolerance:
                    goal_node.parent = new_node
                    goal_node.cost = new_node.cost + math.hypot(
                        new_node.x - goal[0], new_node.y - goal[1]
                    )
                    print(f"[RRT] 规划成功 (迭代 {self._iterations} 次)")
                    return self._extract_path(goal_node)

        print(f"[RRT] 规划失败，超过最大迭代次数 {self.max_iter}")
        return None

    def _extract_path(self, end_node: _Node) -> Path:
        waypoints = []
        node = end_node
        while node is not None:
            waypoints.append(Waypoint(x=node.x, y=node.y))
            node = node.parent
        waypoints.reverse()
        path = Path(waypoints)
        path._compute_yaw()
        return path
