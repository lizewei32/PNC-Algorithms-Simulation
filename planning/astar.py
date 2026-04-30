"""
planning/astar.py
A* 路径规划算法
"""
import heapq
import math
from typing import Optional, Tuple, Dict, List

import numpy as np

from .base_planner import BasePlanner
from common.path import Path, Waypoint
from maps.grid_map import GridMap
from maps.map_base import MapBase


class AStarPlanner(BasePlanner):
    """
    A* 算法

    在栅格地图上进行最优路径搜索，支持 8 邻域扩展。
    启发函数: euclidean / manhattan / diagonal

    搜索快照格式（type="grid"）：
      current : (col, row) 当前扩展节点
      open    : [(col, row), ...] open set 节点列表
      closed  : [(col, row), ...] closed set 节点列表
    """

    _record_interval: int = 40   # 每20次迭代记录一帧，平衡帧数与性能

    def __init__(self, params: dict = None):
        super().__init__(params)
        self.heuristic = self.params.get("heuristic", "euclidean")
        self.allow_diagonal = self.params.get("allow_diagonal", True)
        self.diagonal_cost = self.params.get("diagonal_cost", math.sqrt(2))
        self.weight_h = self.params.get("weight_h", 3.0)  # 启发函数权重，默认为5.0，增加启发引导性

    # ------------------------------------------------------------------

    def _heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        dx = abs(a[0] - b[0])
        dy = abs(a[1] - b[1])
        if self.heuristic == "manhattan":
            return dx + dy
        elif self.heuristic == "diagonal":
            return max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy)
        else:  # euclidean
            return math.hypot(dx, dy)

    def _get_neighbors(
        self, col: int, row: int, grid_map: GridMap
    ) -> List[Tuple[int, int, float]]:
        directions = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        ]
        if self.allow_diagonal:
            directions += [
                (1, 1, self.diagonal_cost), (1, -1, self.diagonal_cost),
                (-1, 1, self.diagonal_cost), (-1, -1, self.diagonal_cost),
            ]
        result = []
        for dc, dr, cost in directions:
            nc, nr = col + dc, row + dr
            if grid_map._in_grid(nc, nr) and grid_map.is_free_grid(nc, nr):
                result.append((nc, nr, cost))
        return result

    def _plan(
        self,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        grid_map: MapBase,
    ) -> Optional[Path]:
        if not isinstance(grid_map, GridMap):
            raise TypeError("AStarPlanner 需要 GridMap 类型的地图")

        sc, sr = grid_map.world_to_grid(*start)
        gc, gr = grid_map.world_to_grid(*goal)

        if not grid_map._in_grid(sc, sr) or not grid_map._in_grid(gc, gr):
            print("[A*] 起点或终点超出地图范围")
            return None

        # open_set: (f, g, col, row)
        open_set = []
        heapq.heappush(open_set, (0.0, 0.0, sc, sr))

        parent_node: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {(sc, sr): None}
        g_score: Dict[Tuple[int, int], float] = {(sc, sr): 0.0}

        self._iterations = 0
        closed_set: set = set()
        pending_closed: list = []   # 收集自上次快照以来新加入 closed 的节点

        while open_set:
            self._iterations += 1
            _, g, col, row = heapq.heappop(open_set)
            if (col, row) in closed_set:
                continue
            closed_set.add((col, row))
            pending_closed.append((col, row))

            # 记录搜索过程快照（增量批量：本批次新增的所有 closed 节点）
            if self._should_record(self._iterations):
                self._record_step({
                    "type":              "grid",
                    "new_closed_batch":  list(pending_closed),
                    "current":           (col, row),
                    "open":              [(item[2], item[3]) for item in open_set],
                })
                pending_closed.clear()

            if (col, row) == (gc, gr):
                return self._reconstruct_path(parent_node, (gc, gr), grid_map)

            if g > g_score.get((col, row), float("inf")):
                continue  # 过期节点

            for nc, nr, step_cost in self._get_neighbors(col, row, grid_map):
                new_g = g_score[(col, row)] + step_cost
                if new_g < g_score.get((nc, nr), float("inf")):
                    g_score[(nc, nr)] = new_g
                    parent_node[(nc, nr)] = (col, row)
                    h = self._heuristic((nc, nr), (gc, gr))
                    heapq.heappush(open_set, (new_g + self.weight_h*h, new_g, nc, nr))

        print(f"[A*] 规划失败，未找到路径 (迭代 {self._iterations} 次)")
        return None

    def _reconstruct_path(
        self,
        parent_node: Dict,
        end: Tuple[int, int],
        grid_map: GridMap,
    ) -> Path:
        nodes = []
        cur = end
        while cur is not None:
            nodes.append(cur)
            cur = parent_node[cur]
        nodes.reverse()
        waypoints = []
        for c, r in nodes:
            wx, wy = grid_map.grid_to_world(c, r)
            waypoints.append(Waypoint(x=wx, y=wy))
        path = Path(waypoints)
        path._compute_yaw()
        print(f"[A*] 规划成功: {len(waypoints)} 路点")
        return path
