"""
planning/dijkstra.py
Dijkstra 路径规划算法
"""
import heapq
import math
from typing import Optional, Tuple, Dict, List

from .base_planner import BasePlanner
from common.path import Path, Waypoint
from maps.grid_map import GridMap
from maps.map_base import MapBase


class DijkstraPlanner(BasePlanner):
    """
    Dijkstra 算法（均匀代价搜索）

    等同于 A* 令 h=0，保证最优但搜索范围更广。

    搜索快照格式（type="grid"）：
      current : (col, row) 当前扩展节点
      open    : [(col, row), ...] open set 节点列表
      closed  : [(col, row), ...] closed set 节点列表
    """

    _record_interval: int = 40

    def __init__(self, params: dict = None):
        super().__init__(params)
        self.allow_diagonal = self.params.get("allow_diagonal", True)
        self.diagonal_cost = self.params.get("diagonal_cost", math.sqrt(2))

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
            raise TypeError("DijkstraPlanner 需要 GridMap 类型的地图")

        sc, sr = grid_map.world_to_grid(*start)
        gc, gr = grid_map.world_to_grid(*goal)

        if not grid_map._in_grid(sc, sr) or not grid_map._in_grid(gc, gr):
            print("[Dijkstra] 起点或终点超出地图范围")
            return None

        open_set = [(0.0, sc, sr)]
        parent_node: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {(sc, sr): None}
        dist: Dict[Tuple[int, int], float] = {(sc, sr): 0.0}
        closed_set: set = set()
        self._iterations = 0

        pending_closed: list = []

        while open_set:
            self._iterations += 1
            d, col, row = heapq.heappop(open_set)
            if (col, row) in closed_set:
                continue
            closed_set.add((col, row))
            pending_closed.append((col, row))

            # 记录搜索过程快照（增量批量）
            if self._should_record(self._iterations):
                self._record_step({
                    "type":             "grid",
                    "new_closed_batch": list(pending_closed),
                    "current":          (col, row),
                    "open":             [(item[1], item[2]) for item in open_set],
                })
                pending_closed.clear()

            if (col, row) == (gc, gr):
                return self._reconstruct_path(parent_node, (gc, gr), grid_map)

            if d > dist.get((col, row), float("inf")):
                continue

            for nc, nr, step_cost in self._get_neighbors(col, row, grid_map):
                new_d = dist[(col, row)] + step_cost
                if new_d < dist.get((nc, nr), float("inf")):
                    dist[(nc, nr)] = new_d
                    parent_node[(nc, nr)] = (col, row)
                    heapq.heappush(open_set, (new_d, nc, nr))

        print(f"[Dijkstra] 规划失败 (迭代 {self._iterations} 次)")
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
        waypoints = [Waypoint(*grid_map.grid_to_world(c, r)) for c, r in nodes]
        path = Path(waypoints)
        path._compute_yaw()
        print(f"[Dijkstra] 规划成功: {len(waypoints)} 路点, 耗时 {self._plan_time*1000:.1f} ms")
        return path
