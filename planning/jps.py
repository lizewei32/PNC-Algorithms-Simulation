"""
planning/jps.py
Jump Point Search (JPS) 路径规划算法

JPS 是对 A* 在均匀代价栅格地图上的加速版本，
利用对称性裁剪大量冗余节点，仅保留"跳跃点"进行扩展。
仅支持 8 邻域、均匀代价（直线=1, 斜线=√2）。

搜索快照格式（type="grid"）：
  current          : (col, row)   当前跳跃点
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


class JPSPlanner(BasePlanner):
    """
    Jump Point Search（JPS）算法

    参考文献：Harabor & Grastien, "Online Graph Pruning for
    Pathfinding On Grid Maps", AAAI 2011.
    """

    _record_interval: int = 1

    def __init__(self, params: Optional[dict] = None):
        super().__init__(params)
        self.diagonal_cost = math.sqrt(2)
        self.weight_h = self.params.get("weight_h", 3.0)
        # 搜索时缓存（由 _plan 填充，供跳跃函数内联使用）
        self._grid: bytes = b""
        self._cols: int = 0
        self._rows: int = 0
        # 跳跃扫描格点缓冲（可视化用，逐帧清空）
        self._scan_buf: List[Tuple[int, int]] = []

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------

    @staticmethod
    def _sign(x: int) -> int:
        return 0 if x == 0 else (1 if x > 0 else -1)

    def _is_free(self, col: int, row: int) -> bool:
        """直接索引缓存的 bytes grid，无 Python 方法调用开销"""
        return (0 <= col < self._cols and
                0 <= row < self._rows and
                self._grid[row * self._cols + col] == 0)

    # ------------------------------------------------------------------
    # 强制邻居与裁剪邻居
    # ------------------------------------------------------------------

    def _natural_neighbors(
        self, col: int, row: int, parent: Optional[Tuple[int, int]], grid_map: GridMap
    ) -> List[Tuple[int, int]]:
        """按 JPS 剪枝规则返回自然邻居（含强制邻居）"""
        if parent is None:
            # 起点：返回所有可通行邻居
            dirs = [
                (1, 0), (-1, 0), (0, 1), (0, -1),
                (1, 1), (1, -1), (-1, 1), (-1, -1),
            ]
            return [(col + dc, row + dr) for dc, dr in dirs
                    if self._is_free(col + dc, row + dr)]

        pc, pr = parent
        dc = self._sign(col - pc)
        dr = self._sign(row - pr)
        neighbors = []

        if dc != 0 and dr != 0:
            # 斜向移动
            if self._is_free(col + dc, row):
                neighbors.append((col + dc, row))
            if self._is_free(col, row + dr):
                neighbors.append((col, row + dr))
            if self._is_free(col + dc, row + dr):
                neighbors.append((col + dc, row + dr))
            # 强制邻居（斜向）
            if not self._is_free(col - dc, row) and self._is_free(col - dc, row + dr):
                neighbors.append((col - dc, row + dr))
            if not self._is_free(col, row - dr) and self._is_free(col + dc, row - dr):
                neighbors.append((col + dc, row - dr))
        elif dc != 0:
            # 水平移动
            if self._is_free(col + dc, row):
                neighbors.append((col + dc, row))
            # 强制邻居
            if not self._is_free(col, row + 1) and self._is_free(col + dc, row + 1):
                neighbors.append((col + dc, row + 1))
            if not self._is_free(col, row - 1) and self._is_free(col + dc, row - 1):
                neighbors.append((col + dc, row - 1))
        else:
            # 垂直移动
            if self._is_free(col, row + dr):
                neighbors.append((col, row + dr))
            # 强制邻居
            if not self._is_free(col + 1, row) and self._is_free(col + 1, row + dr):
                neighbors.append((col + 1, row + dr))
            if not self._is_free(col - 1, row) and self._is_free(col - 1, row + dr):
                neighbors.append((col - 1, row + dr))

        return neighbors

    # ------------------------------------------------------------------
    # 跳跃函数（全部迭代，无递归）
    # ------------------------------------------------------------------

    def _jump_straight(
        self,
        col: int, row: int,
        dc: int, dr: int,
        gc: int, gr: int,
        grid_map: GridMap,
    ) -> Optional[Tuple[int, int]]:
        """水平或垂直方向迭代跳跃（dc==0 或 dr==0）"""
        nc, nr = col, row
        while True:
            nc += dc
            nr += dr
            if not self._is_free(nc, nr):
                return None
            self._scan_buf.append((nc, nr))
            if nc == gc and nr == gr:
                return (nc, nr)
            if dc != 0:   # 水平：检查上下强制邻居
                if ((not self._is_free(nc, nr + 1) and self._is_free(nc + dc, nr + 1)) or
                        (not self._is_free(nc, nr - 1) and self._is_free(nc + dc, nr - 1))):
                    return (nc, nr)
            else:          # 垂直：检查左右强制邻居
                if ((not self._is_free(nc + 1, nr) and self._is_free(nc + 1, nr + dr)) or
                        (not self._is_free(nc - 1, nr) and self._is_free(nc - 1, nr + dr))):
                    return (nc, nr)

    def _jump_diagonal(
        self,
        col: int, row: int,
        dc: int, dr: int,
        gc: int, gr: int,
        grid_map: GridMap,
    ) -> Optional[Tuple[int, int]]:
        """斜向迭代跳跃（dc!=0 且 dr!=0）

        每步沿斜向前进一格，同时用迭代直线跳跃检测水平/垂直分量，
        完全消除递归，避免 Python 深层调用栈开销。
        """
        nc, nr = col, row
        while True:
            nc += dc
            nr += dr
            if not self._is_free(nc, nr):
                return None
            self._scan_buf.append((nc, nr))
            if nc == gc and nr == gr:
                return (nc, nr)
            # 斜向强制邻居
            if ((not self._is_free(nc - dc, nr) and self._is_free(nc - dc, nr + dr)) or
                    (not self._is_free(nc, nr - dr) and self._is_free(nc + dc, nr - dr))):
                return (nc, nr)
            # 水平 / 垂直子跳跃（迭代）
            if (self._jump_straight(nc, nr, dc, 0, gc, gr, grid_map) is not None or
                    self._jump_straight(nc, nr, 0, dr, gc, gr, grid_map) is not None):
                return (nc, nr)

    def _jump(
        self,
        col: int, row: int,
        dc: int, dr: int,
        gc: int, gr: int,
        grid_map: GridMap,
    ) -> Optional[Tuple[int, int]]:
        """统一跳跃入口"""
        if dc == 0 or dr == 0:
            return self._jump_straight(col, row, dc, dr, gc, gr, grid_map)
        return self._jump_diagonal(col, row, dc, dr, gc, gr, grid_map)

    # ------------------------------------------------------------------
    # 主搜索
    # ------------------------------------------------------------------

    def _heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
        return max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy)  # diagonal

    def _plan(
        self,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        grid_map: MapBase,
    ) -> Optional[Path]:
        if not isinstance(grid_map, GridMap):
            raise TypeError("JPSPlanner 需要 GridMap 类型的地图")

        self._cols = grid_map.cols
        self._rows = grid_map.rows
        self._grid = bytes(grid_map.grid.flatten())

        sc, sr = grid_map.world_to_grid(*start)
        gc, gr = grid_map.world_to_grid(*goal)

        if not grid_map._in_grid(sc, sr) or not grid_map._in_grid(gc, gr):
            print("[JPS] 起点或终点超出地图范围")
            return None

        open_set: list = []
        heapq.heappush(open_set, (0.0, 0.0, sc, sr))
        parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {(sc, sr): None}
        g_score: Dict[Tuple[int, int], float] = {(sc, sr): 0.0}
        closed_set: set = set()

        self._iterations = 0
        pending_closed: list = []
        self._scan_buf = []

        while open_set:
            self._iterations += 1
            _, g, col, row = heapq.heappop(open_set)
            node = (col, row)

            if node in closed_set:
                continue
            closed_set.add(node)
            pending_closed.append(node)

            if self._should_record(self._iterations):
                self._record_step({
                    "type":             "jps",
                    "new_closed_batch": list(pending_closed),
                    "new_scan_batch":   list(self._scan_buf),
                    "current":          node,
                    "open":             [(item[2], item[3]) for item in open_set],
                })
                pending_closed.clear()
                self._scan_buf.clear()

            if node == (gc, gr):
                return self._reconstruct_path(parent, node, grid_map)

            # 获取自然邻居后，沿各方向跳跃
            p = parent[node]
            for nb in self._natural_neighbors(col, row, p, grid_map):
                dc = self._sign(nb[0] - col)
                dr = self._sign(nb[1] - row)
                jp = self._jump(col, row, dc, dr, gc, gr, grid_map)
                if jp is None:
                    continue
                jc, jr = jp
                if (jc, jr) in closed_set:
                    continue
                # 计算到跳跃点的代价
                step = math.hypot(jc - col, jr - row)
                # 斜向 step 为√2 * 步数；直线为 1 * 步数（已由 hypot 处理）
                new_g = g_score[node] + step
                if new_g < g_score.get(jp, float("inf")):
                    g_score[jp] = new_g
                    parent[jp] = node
                    h = self._heuristic(jp, (gc, gr))
                    heapq.heappush(open_set, (new_g + self.weight_h*h, new_g, jc, jr))

        print(f"[JPS] 规划失败，未找到路径 (迭代 {self._iterations} 次)")
        return None

    # ------------------------------------------------------------------

    def _reconstruct_path(
        self,
        parent: Dict,
        end: Tuple[int, int],
        grid_map: GridMap,
    ) -> Path:
        """重建路径，并在跳跃点之间插入中间格点"""
        nodes = []
        cur = end
        while cur is not None:
            nodes.append(cur)
            cur = parent.get(cur)
        nodes.reverse()

        # 在相邻跳跃点之间线性插值格点
        expanded: List[Tuple[int, int]] = []
        for i in range(len(nodes) - 1):
            c0, r0 = nodes[i]
            c1, r1 = nodes[i + 1]
            dc = self._sign(c1 - c0)
            dr = self._sign(r1 - r0)
            cc, rr = c0, r0
            while (cc, rr) != (c1, r1):
                expanded.append((cc, rr))
                cc += dc
                rr += dr
        expanded.append(nodes[-1])

        waypoints = []
        for c, r in expanded:
            wx, wy = grid_map.grid_to_world(c, r)
            waypoints.append(Waypoint(x=wx, y=wy))
        path = Path(waypoints)
        path._compute_yaw()
        print(f"[JPS] 规划成功: {len(waypoints)} 路点，跳跃点 {len(nodes)} 个，迭代 {self._iterations} 次")
        return path
