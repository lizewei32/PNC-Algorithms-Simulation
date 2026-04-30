"""
planning/bidirectional_astar.py
双向 A* 路径规划算法

从起点和终点同时展开搜索，两端相遇时合并路径，
搜索空间约为单向 A* 的一半，速度更快。

搜索快照格式（type="grid"）：
  current_fwd : (col, row)   正向当前扩展节点
  current_bwd : (col, row)   反向当前扩展节点
  open_fwd    : [(col, row), ...]
  open_bwd    : [(col, row), ...]
  new_closed_batch_fwd : [(col, row), ...]  本帧新增正向 closed
  new_closed_batch_bwd : [(col, row), ...]  本帧新增反向 closed
"""
import heapq
import math
from typing import Optional, Tuple, Dict, List

from .base_planner import BasePlanner
from common.path import Path, Waypoint
from maps.grid_map import GridMap
from maps.map_base import MapBase


class BidirectionalAStarPlanner(BasePlanner):
    """
    双向 A* 算法

    正向搜索：起点 → 终点（以终点为启发目标）
    反向搜索：终点 → 起点（以起点为启发目标）
    终止条件：从 open_set 弹出的节点已被对侧 closed_set 访问过，
              此时通过相遇节点合并两侧路径。
    """

    _record_interval: int = 40

    def __init__(self, params: dict = None):
        super().__init__(params)
        self.heuristic = self.params.get("heuristic", "euclidean")
        self.allow_diagonal = self.params.get("allow_diagonal", True)
        self.diagonal_cost = self.params.get("diagonal_cost", math.sqrt(2))
        self.weight_h = self.params.get("weight_h", 3.0)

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

    # ------------------------------------------------------------------

    def _plan(
        self,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        grid_map: MapBase,
    ) -> Optional[Path]:
        if not isinstance(grid_map, GridMap):
            raise TypeError("BidirectionalAStarPlanner 需要 GridMap 类型的地图")

        sc, sr = grid_map.world_to_grid(*start)
        gc, gr = grid_map.world_to_grid(*goal)

        if not grid_map._in_grid(sc, sr) or not grid_map._in_grid(gc, gr):
            print("[双向A*] 起点或终点超出地图范围")
            return None

        # ── 正向 ──────────────────────────────────────────────────────
        open_fwd: list = []
        heapq.heappush(open_fwd, (0.0, 0.0, sc, sr))
        parent_fwd: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {(sc, sr): None}
        g_fwd: Dict[Tuple[int, int], float] = {(sc, sr): 0.0}
        closed_fwd: set = set()

        # ── 反向 ──────────────────────────────────────────────────────
        open_bwd: list = []
        heapq.heappush(open_bwd, (0.0, 0.0, gc, gr))
        parent_bwd: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {(gc, gr): None}
        g_bwd: Dict[Tuple[int, int], float] = {(gc, gr): 0.0}
        closed_bwd: set = set()

        best_cost = float("inf")
        meet_node: Optional[Tuple[int, int]] = None

        self._iterations = 0
        pending_fwd: list = []
        pending_bwd: list = []

        while open_fwd or open_bwd:
            # ── 正向展开一步 ──────────────────────────────────────────
            if open_fwd:
                self._iterations += 1
                _, g, col, row = heapq.heappop(open_fwd)
                node = (col, row)
                if node not in closed_fwd:
                    closed_fwd.add(node)
                    pending_fwd.append(node)

                    # 检查相遇
                    if node in closed_bwd:
                        total = g_fwd.get(node, float("inf")) + g_bwd.get(node, float("inf"))
                        if total < best_cost:
                            best_cost = total
                            meet_node = node

                    if meet_node is not None:
                        # 一旦找到相遇节点，检查终止条件
                        fwd_min = open_fwd[0][1] if open_fwd else float("inf")
                        bwd_min = open_bwd[0][1] if open_bwd else float("inf")
                        if fwd_min + bwd_min >= best_cost:
                            break

                    for nc, nr, step_cost in self._get_neighbors(col, row, grid_map):
                        new_g = g_fwd[node] + step_cost
                        if new_g < g_fwd.get((nc, nr), float("inf")):
                            g_fwd[(nc, nr)] = new_g
                            parent_fwd[(nc, nr)] = node
                            h = self._heuristic((nc, nr), (gc, gr))
                            heapq.heappush(open_fwd, (new_g + self.weight_h*h, new_g, nc, nr))

            # ── 反向展开一步 ──────────────────────────────────────────
            if open_bwd:
                self._iterations += 1
                _, g, col, row = heapq.heappop(open_bwd)
                node = (col, row)
                if node not in closed_bwd:
                    closed_bwd.add(node)
                    pending_bwd.append(node)

                    if node in closed_fwd:
                        total = g_fwd.get(node, float("inf")) + g_bwd.get(node, float("inf"))
                        if total < best_cost:
                            best_cost = total
                            meet_node = node

                    if meet_node is not None:
                        fwd_min = open_fwd[0][1] if open_fwd else float("inf")
                        bwd_min = open_bwd[0][1] if open_bwd else float("inf")
                        if fwd_min + bwd_min >= best_cost:
                            break

                    for nc, nr, step_cost in self._get_neighbors(col, row, grid_map):
                        new_g = g_bwd[node] + step_cost
                        if new_g < g_bwd.get((nc, nr), float("inf")):
                            g_bwd[(nc, nr)] = new_g
                            parent_bwd[(nc, nr)] = node
                            h = self._heuristic((nc, nr), (sc, sr))
                            heapq.heappush(open_bwd, (new_g + self.weight_h*h, new_g, nc, nr))

            # ── 记录快照 ──────────────────────────────────────────────
            if self._should_record(self._iterations):
                self._record_step({
                    "type":                  "grid",
                    "new_closed_batch":      list(pending_fwd) + list(pending_bwd),
                    "current":               pending_fwd[-1] if pending_fwd else None,
                    "open":                  [(item[2], item[3]) for item in open_fwd],
                    # 额外字段（供前端扩展显示）
                    "current_bwd":           pending_bwd[-1] if pending_bwd else None,
                    "open_bwd":              [(item[2], item[3]) for item in open_bwd],
                    "new_closed_batch_fwd":  list(pending_fwd),
                    "new_closed_batch_bwd":  list(pending_bwd),
                })
                pending_fwd.clear()
                pending_bwd.clear()

        if meet_node is None:
            print(f"[双向A*] 规划失败，未找到路径 (迭代 {self._iterations} 次)")
            return None

        return self._merge_path(parent_fwd, parent_bwd, meet_node, grid_map)

    # ------------------------------------------------------------------

    def _merge_path(
        self,
        parent_fwd: Dict,
        parent_bwd: Dict,
        meet: Tuple[int, int],
        grid_map: GridMap,
    ) -> Path:
        # 正向路径: start → meet
        nodes_fwd = []
        cur = meet
        while cur is not None:
            nodes_fwd.append(cur)
            cur = parent_fwd.get(cur)
        nodes_fwd.reverse()

        # 反向路径: meet → goal
        nodes_bwd = []
        cur = parent_bwd.get(meet)  # 跳过 meet（已在 fwd 中）
        while cur is not None:
            nodes_bwd.append(cur)
            cur = parent_bwd.get(cur)

        nodes = nodes_fwd + nodes_bwd
        waypoints = []
        for c, r in nodes:
            wx, wy = grid_map.grid_to_world(c, r)
            waypoints.append(Waypoint(x=wx, y=wy))
        path = Path(waypoints)
        path._compute_yaw()
        print(f"[双向A*] 规划成功: {len(waypoints)} 路点，迭代 {self._iterations} 次")
        return path
