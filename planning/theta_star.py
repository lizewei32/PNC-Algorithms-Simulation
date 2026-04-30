"""
planning/theta_star.py
Theta* 任意角度路径规划算法

Theta* 是 A* 的扩展，利用视线检测（Line-of-Sight）让父节点跨越多个栅格，
从而生成比 A* 更平滑的"任意角度"路径，无需后处理平滑。

核心思想（与 A* 的区别）：
  - A*：邻居节点的父节点只能是当前节点
  - Theta*：若当前节点的父节点与邻居节点之间存在视线，
            直接将父节点设为邻居的父节点（路径更短且更平滑）

视线检测：Bresenham 直线算法逐格检查是否全部可通行

搜索快照格式（type="grid"）：
  current          : (col, row)  当前扩展节点
  open             : [(col, row), ...]
  new_closed_batch : [(col, row), ...]
"""
import heapq
import math
from typing import Optional, Tuple, Dict, List

from .base_planner import BasePlanner
from common.path import Path, Waypoint
from maps.grid_map import GridMap
from maps.map_base import MapBase


class ThetaStarPlanner(BasePlanner):
    """
    Theta* 算法（任意角度路径规划）

    相比 A*：
    - 路径更平滑，转折点更少
    - 代价更低（路径更短）
    - 计算开销略高（每次松弛需视线检测）

    参数
    ----
    heuristic    : "euclidean" | "diagonal"（默认 euclidean）
    weight_h     : 启发函数权重（默认 1.0，>1 为 Weighted Theta*）
    allow_diagonal : 是否允许斜向扩展（默认 True）
    """

    _record_interval: int = 40

    def __init__(self, params: dict = None):
        super().__init__(params)
        self.heuristic  = self.params.get("heuristic", "euclidean")
        self.weight_h   = self.params.get("weight_h", 3.0)
        self.allow_diagonal = self.params.get("allow_diagonal", True)
        self.diagonal_cost  = math.sqrt(2)

    # ------------------------------------------------------------------
    # 启发函数
    # ------------------------------------------------------------------

    def _heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        dx = abs(a[0] - b[0])
        dy = abs(a[1] - b[1])
        if self.heuristic == "diagonal":
            return max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy)
        else:  # euclidean
            return math.hypot(dx, dy)

    # ------------------------------------------------------------------
    # 视线检测（Bresenham）
    # ------------------------------------------------------------------

    def _line_of_sight(
        self,
        c0: int, r0: int,
        c1: int, r1: int,
        grid_map: GridMap,
    ) -> bool:
        """
        检查从 (c0, r0) 到 (c1, r1) 的直线路径是否全部可通行。
        使用 Bresenham 直线算法遍历中间格点。
        """
        dc = abs(c1 - c0)
        dr = abs(r1 - r0)
        sc = 1 if c1 > c0 else -1
        sr = 1 if r1 > r0 else -1
        c, r = c0, r0

        if dc > dr:
            err = dc / 2
            while c != c1:
                if not grid_map._in_grid(c, r) or not grid_map.is_free_grid(c, r):
                    return False
                err -= dr
                if err < 0:
                    r += sr
                    err += dc
                c += sc
        else:
            err = dr / 2
            while r != r1:
                if not grid_map._in_grid(c, r) or not grid_map.is_free_grid(c, r):
                    return False
                err -= dc
                if err < 0:
                    c += sc
                    err += dr
                r += sr

        # 检查终点
        return grid_map._in_grid(c1, r1) and grid_map.is_free_grid(c1, r1)

    # ------------------------------------------------------------------
    # 邻居扩展
    # ------------------------------------------------------------------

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
    # 主搜索
    # ------------------------------------------------------------------

    def _plan(
        self,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        grid_map: MapBase,
    ) -> Optional[Path]:
        if not isinstance(grid_map, GridMap):
            raise TypeError("ThetaStarPlanner 需要 GridMap 类型的地图")

        sc, sr = grid_map.world_to_grid(*start)
        gc, gr = grid_map.world_to_grid(*goal)

        if not grid_map._in_grid(sc, sr) or not grid_map._in_grid(gc, gr):
            print("[Theta*] 起点或终点超出地图范围")
            return None

        # open_set: (f, g, col, row)
        open_set: list = []
        heapq.heappush(open_set, (0.0, 0.0, sc, sr))

        parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {(sc, sr): None}
        g_score: Dict[Tuple[int, int], float] = {(sc, sr): 0.0}
        closed_set: set = set()

        self._iterations = 0
        pending_closed: list = []

        while open_set:
            self._iterations += 1
            _, g, col, row = heapq.heappop(open_set)
            node = (col, row)

            if node in closed_set:
                continue
            closed_set.add(node)
            pending_closed.append(node)

            # 记录快照
            if self._should_record(self._iterations):
                self._record_step({
                    "type":             "grid",
                    "new_closed_batch": list(pending_closed),
                    "current":          node,
                    "open":             [(item[2], item[3]) for item in open_set],
                })
                pending_closed.clear()

            if node == (gc, gr):
                return self._reconstruct_path(parent, node, grid_map)

            p = parent[node]  # 当前节点的父节点

            for nc, nr, _ in self._get_neighbors(col, row, grid_map):
                nb = (nc, nr)
                if nb in closed_set:
                    continue

                # ── Theta* 核心：视线松弛 ──────────────────────────
                # 路径 2（跨越当前节点，直连祖父节点）
                if p is not None and self._line_of_sight(p[0], p[1], nc, nr, grid_map):
                    # g(parent) + dist(parent, neighbor)
                    g2 = g_score[p] + math.hypot(nc - p[0], nr - p[1])
                    if g2 < g_score.get(nb, float("inf")):
                        g_score[nb] = g2
                        parent[nb] = p
                        h = self._heuristic(nb, (gc, gr))
                        heapq.heappush(open_set, (g2 + self.weight_h * h, g2, nc, nr))
                        continue  # 已用路径2更新，跳过路径1

                # ── 路径 1（标准 A* 松弛）─────────────────────────
                step = math.hypot(nc - col, nr - row)
                g1 = g_score[node] + step
                if g1 < g_score.get(nb, float("inf")):
                    g_score[nb] = g1
                    parent[nb] = node
                    h = self._heuristic(nb, (gc, gr))
                    heapq.heappush(open_set, (g1 + self.weight_h * h, g1, nc, nr))

        print(f"[Theta*] 规划失败，未找到路径 (迭代 {self._iterations} 次)")
        return None

    # ------------------------------------------------------------------
    # 路径重建
    # ------------------------------------------------------------------

    def _reconstruct_path(
        self,
        parent: Dict,
        end: Tuple[int, int],
        grid_map: GridMap,
    ) -> Path:
        nodes: List[Tuple[int, int]] = []
        cur = end
        while cur is not None:
            nodes.append(cur)
            cur = parent.get(cur)
        nodes.reverse()

        waypoints = []
        for c, r in nodes:
            wx, wy = grid_map.grid_to_world(c, r)
            waypoints.append(Waypoint(x=wx, y=wy))
        path = Path(waypoints)
        path._compute_yaw()
        print(f"[Theta*] 规划成功: {len(waypoints)} 路点，迭代 {self._iterations} 次")
        return path
