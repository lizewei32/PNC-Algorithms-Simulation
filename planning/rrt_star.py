"""
planning/rrt_star.py
RRT* 路径规划算法（渐近最优）
"""
import math
import random
from typing import Optional, Tuple, List

from .rrt import RRTPlanner, _Node
from common.path import Path, Waypoint
from maps.map_base import MapBase


class RRTStarPlanner(RRTPlanner):
    """
    RRT* 算法

    在 RRT 基础上增加 rewire 步骤，随迭代次数增加逐渐逼近最优路径。

    搜索快照格式与 RRT 相同（type="tree"）。
    """

    _record_interval: int = 40   # RRT* 每10次迭代更重，间隔更大

    def __init__(self, params: dict = None):
        super().__init__(params)
        self.search_radius = self.params.get("search_radius", 1.5)

    # ------------------------------------------------------------------

    def _near_nodes(
        self, nodes: List[_Node], x: float, y: float, radius: float
    ) -> List[_Node]:
        return [n for n in nodes if math.hypot(n.x - x, n.y - y) <= radius]

    def _choose_parent(
        self,
        near_nodes: List[_Node],
        nearest: _Node,
        new_node: _Node,
        grid_map: MapBase,
    ) -> _Node:
        """从近邻中选择代价最小的父节点"""
        best_node = nearest
        best_cost = nearest.cost + math.hypot(nearest.x - new_node.x, nearest.y - new_node.y)

        for near in near_nodes:
            d = math.hypot(near.x - new_node.x, near.y - new_node.y)
            cost = near.cost + d
            if cost < best_cost and self._collision_free(near, new_node, grid_map):
                best_cost = cost
                best_node = near

        new_node.parent = best_node
        new_node.cost = best_cost
        return new_node

    def _rewire(
        self,
        nodes: List[_Node],
        near_nodes: List[_Node],
        new_node: _Node,
        grid_map: MapBase,
    ) -> None:
        """尝试通过 new_node 改善近邻节点的代价"""
        for near in near_nodes:
            d = math.hypot(near.x - new_node.x, near.y - new_node.y)
            new_cost = new_node.cost + d
            if new_cost < near.cost and self._collision_free(new_node, near, grid_map):
                near.parent = new_node
                near.cost = new_cost

    def _plan(
        self,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        grid_map: MapBase,
    ) -> Optional[Path]:
        start_node = _Node(*start)
        nodes: List[_Node] = [start_node]
        best_goal_node: Optional[_Node] = None

        self._iterations = 0
        pending_nodes: list = []
        pending_edges: list = []
        for _ in range(self.max_iter):
            self._iterations += 1
            rx, ry = self._random_sample(goal, grid_map)
            nearest = self._nearest(nodes, rx, ry)
            new_node = self._steer(nearest, rx, ry)

            if not self._collision_free(nearest, new_node, grid_map):
                continue

            # 动态搜索半径 (γ * sqrt(log(n)/n))
            n = len(nodes)
            radius = min(
                self.search_radius * math.sqrt(math.log(n + 1) / (n + 1)),
                self.step_size * 3,
            )
            near_nodes = self._near_nodes(nodes, new_node.x, new_node.y, radius)

            new_node = self._choose_parent(near_nodes, nearest, new_node, grid_map)
            nodes.append(new_node)
            self._rewire(nodes, near_nodes, new_node, grid_map)
            pending_nodes.append((new_node.x, new_node.y))
            if new_node.parent:
                pending_edges.append((
                    new_node.parent.x, new_node.parent.y,
                    new_node.x, new_node.y,
                ))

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
            dist_to_goal = math.hypot(new_node.x - goal[0], new_node.y - goal[1])
            if dist_to_goal <= self.goal_tolerance:
                goal_cost = new_node.cost + dist_to_goal
                if best_goal_node is None or goal_cost < best_goal_node.cost:
                    goal_node = _Node(*goal)
                    goal_node.parent = new_node
                    goal_node.cost = goal_cost
                    best_goal_node = goal_node
                break  # RRT* 允许继续迭代以优化路径，但这里先找到可行解就返回

        if best_goal_node is not None:
            print(f"[RRT*] 规划成功 (迭代 {self._iterations} 次, 代价={best_goal_node.cost:.2f})")
            return self._extract_path(best_goal_node)

        print(f"[RRT*] 规划失败，超过最大迭代次数 {self.max_iter}")
        return None
