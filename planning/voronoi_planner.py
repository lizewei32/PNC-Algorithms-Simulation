"""
planning/voronoi_planner.py
Voronoi 路径规划算法（基于广义 Voronoi 图）

原理：
  1. EDT 距离场：对栅格地图做欧氏距离变换，得到每个自由格到最近障碍物的距离。
  2. GVD 提取（最近障碍物索引比较法）：
       distance_transform_edt(return_indices=True) 返回每格的最近障碍物格坐标。
       若相邻两格的最近障碍物不同，则它们之间存在 Voronoi 边界。
       用正确的数组切片（非 np.roll，无边界回绕）比较每格与其 8 邻格，
       标记最近障碍物发生变化的格 → 得到真正稀疏的 Voronoi 骨架。
  3. A* 搜索：在 GVD 骨架格子上做 A*，边权 = 步长 / (1 + 净空权重 × 净空)，
     优先走净空大的方向，路径自然沿骨架中线。
  4. 拼接：start → GVD入口（BFS 找最近骨架格）→ GVD路径 → GVD出口 → goal
  5. 回退：若 GVD 骨架不连通，回退到全自由空间净空加权 A*。

与障碍物等间距保证：
  - 骨架格是两个不同 Voronoi 区域的边界，即离两侧障碍物等距。
  - A* 偏好净空大的路径，进一步向骨架中心靠拢。

参数：
  clearance_weight : 净空权重（越大路径越偏离障碍，默认 2.0）
  goal_tolerance   : 到达终点容差 (m)，默认 0.5
  gvd_tol_cells    : 已弃用（骨架用最近障碍比较法，无需容差）
  gvd_min_dist     : 纳入骨架的最小净空 (m)，默认 0.0

搜索快照格式（type="grid"，复用网格搜索可视化）：
  current          : (col, row) 当前扩展节点
  new_closed_batch : [(col, row), ...] 新加入 closed 的节点
  open             : [(col, row), ...] open set 节点
"""
import heapq
import math
from typing import Optional, Tuple, Dict, List

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter

from .base_planner import BasePlanner
from common.path import Path, Waypoint
from maps.grid_map import GridMap
from maps.map_base import MapBase


class VoronoiPlanner(BasePlanner):
    """
    基于广义 Voronoi 图（GVD）的路径规划器。

    在 Voronoi 骨架上搜索，路径自然远离所有障碍物，净空最大化。
    """

    _record_interval: int = 30

    def __init__(self, params: dict = None):
        super().__init__(params)
        self.clearance_weight = self.params.get("clearance_weight", 2.0)
        self.goal_tolerance   = self.params.get("goal_tolerance",   0.5)
        self.gvd_tol_cells    = self.params.get("gvd_tol_cells",    1.0)
        self.gvd_min_dist     = self.params.get("gvd_min_dist",     0.0)

    # ------------------------------------------------------------------
    # GVD 提取（距离场局部极大值 = Voronoi 骨架）
    # ------------------------------------------------------------------

    def _build_gvd(
        self, grid_map: GridMap
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        构建广义 Voronoi 图（GVD）。

        核心原理：
          distance_transform_edt(return_indices=True) 返回每格的"最近障碍物格坐标"。
          相邻两格若最近障碍物不同，则它们之间存在 Voronoi 边界。
          使用正确的数组切片（无边界回绕）比较各格与 8 邻格的最近障碍索引，
          只标记真正的 Voronoi 边界格 → 稀疏骨架。

          注意：与 np.roll 的区别——roll 会回绕边界，导致全图边缘产生大量误标。

        Returns:
            dist_map  : float32 (rows, cols) — 每格到最近障碍物距离 (m)
            gvd_mask  : bool    (rows, cols) — True 表示该格是 GVD 骨架格
        """
        free_mask  = (grid_map.grid == 0)
        res        = grid_map.resolution
        rows       = grid_map.rows
        cols       = grid_map.cols

        # EDT + 最近障碍物索引（像素坐标）
        dist_cells, near_obs = distance_transform_edt(
            free_mask, return_indices=True
        )
        dist_map = (dist_cells * res).astype(np.float32)
        near_r   = near_obs[0]   # (rows, cols)  最近障碍物的行索引
        near_c   = near_obs[1]   # (rows, cols)  最近障碍物的列索引

        # 用正确切片比较每格与 8 邻格的最近障碍物
        # 避免 np.roll 的边界回绕误差
        gvd_mask = np.zeros((rows, cols), dtype=bool)

        for dr, dc in [(-1,-1),(-1,0),(-1,1),
                        (0,-1),          (0,1),
                        (1,-1), (1,0),  (1,1)]:
            # self 格的切片范围
            rs = slice(max(0, -dr), rows - max(0, dr) or None)
            cs = slice(max(0, -dc), cols - max(0, dc) or None)
            # neighbor 格的切片范围（偏移 dr, dc）
            rn = slice(max(0,  dr), rows - max(0,-dr) or None)
            cn = slice(max(0,  dc), cols - max(0,-dc) or None)

            # 两格最近障碍物不同 → Voronoi 边界
            diff = (near_r[rs, cs] != near_r[rn, cn]) | \
                   (near_c[rs, cs] != near_c[rn, cn])
            gvd_mask[rs, cs] |= diff

        # 只保留自由格 + 不在障碍物上 + 满足最小净空
        gvd_mask &= free_mask & (dist_cells > 0)
        if self.gvd_min_dist > 0:
            gvd_mask &= (dist_map >= self.gvd_min_dist)

        return dist_map, gvd_mask

    # ------------------------------------------------------------------
    # 辅助：格子坐标 → 最近 GVD 节点（BFS 扩散）
    # ------------------------------------------------------------------

    def _nearest_gvd(
        self,
        col: int, row: int,
        gvd_mask: np.ndarray,
        grid_map: GridMap,
    ) -> Optional[Tuple[int, int]]:
        """从 (col, row) 出发 BFS，找最近的 GVD 格。"""
        if gvd_mask[row, col]:
            return (col, row)

        rows, cols = grid_map.rows, grid_map.cols
        visited = np.zeros((rows, cols), dtype=bool)
        visited[row, col] = True
        queue = [(col, row)]

        while queue:
            next_q = []
            for c, r in queue:
                for dc, dr in ((1,0),(-1,0),(0,1),(0,-1),
                               (1,1),(1,-1),(-1,1),(-1,-1)):
                    nc, nr = c + dc, r + dr
                    if not (0 <= nc < cols and 0 <= nr < rows):
                        continue
                    if visited[nr, nc]:
                        continue
                    if grid_map.grid[nr, nc] != 0:
                        continue
                    if gvd_mask[nr, nc]:
                        return (nc, nr)
                    visited[nr, nc] = True
                    next_q.append((nc, nr))
            queue = next_q
        return None

    # ------------------------------------------------------------------
    # A* 在 GVD 图上搜索
    # ------------------------------------------------------------------

    def _astar_on_gvd(
        self,
        start_grid: Tuple[int, int],
        goal_grid:  Tuple[int, int],
        gvd_mask:   np.ndarray,
        dist_map:   np.ndarray,
        grid_map:   GridMap,
    ) -> Optional[List[Tuple[int, int]]]:
        """
        在 GVD 格子图上运行 A*。
        边权重 = 几何距离 / (净空 + ε)，既鼓励近路也鼓励高净空。
        返回格子坐标路径列表（col, row）。
        """
        sc, sr = start_grid
        gc, gr = goal_grid
        rows, cols = grid_map.rows, grid_map.cols
        res = grid_map.resolution

        def h(c, r):
            return math.hypot(gc - c, gr - r) * res

        # (f, g, col, row, parent_key)
        open_heap = [(h(sc, sr), 0.0, sc, sr)]
        g_cost: Dict[Tuple[int, int], float] = {(sc, sr): 0.0}
        came_from: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {
            (sc, sr): None
        }
        closed: Dict[Tuple[int, int], bool] = {}

        self._iterations = 0
        pending_closed: List[Tuple[int, int]] = []

        while open_heap:
            f, g, c, r = heapq.heappop(open_heap)
            key = (c, r)

            if key in closed:
                continue
            if g > g_cost.get(key, math.inf):
                continue
            closed[key] = True
            pending_closed.append(key)
            self._iterations += 1

            if self._should_record(self._iterations):
                self._record_step({
                    "type":             "grid",
                    "new_closed_batch": list(pending_closed),
                    "current":          key,
                    "open": [(nc, nr) for _, _, nc, nr in open_heap],
                })
                pending_closed.clear()

            if key == (gc, gr):
                # 回溯路径
                path = []
                cur = key
                while cur is not None:
                    path.append(cur)
                    cur = came_from[cur]
                path.reverse()
                return path

            for dc, dr in ((1,0),(-1,0),(0,1),(0,-1),
                           (1,1),(1,-1),(-1,1),(-1,-1)):
                nc, nr = c + dc, r + dr
                if not (0 <= nc < cols and 0 <= nr < rows):
                    continue
                if (nc, nr) in closed:
                    continue
                if not gvd_mask[nr, nc]:
                    continue

                step = math.hypot(dc, dr) * res
                clearance = max(float(dist_map[nr, nc]), 1e-3)
                edge_cost = step / (1.0 + self.clearance_weight * clearance)
                ng = g + edge_cost
                nkey = (nc, nr)

                if ng < g_cost.get(nkey, math.inf):
                    g_cost[nkey] = ng
                    came_from[nkey] = key
                    heapq.heappush(open_heap, (ng + h(nc, nr), ng, nc, nr))

        return None

    # ------------------------------------------------------------------
    # 主规划接口
    # ------------------------------------------------------------------

    def _plan(
        self,
        start: Tuple[float, float],
        goal:  Tuple[float, float],
        grid_map: MapBase,
    ) -> Optional[Path]:
        if not isinstance(grid_map, GridMap):
            raise TypeError("VoronoiPlanner 需要 GridMap 类型的地图")

        sx, sy = start
        gx, gy = goal
        self._iterations = 0

        # ── 1. 构建 GVD ────────────────────────────────────────────────
        print("[Voronoi] 构建 GVD...")
        dist_map, gvd_mask = self._build_gvd(grid_map)
        n_gvd = int(np.sum(gvd_mask))
        print(f"[Voronoi] GVD 节点数: {n_gvd}")
        if n_gvd == 0:
            print("[Voronoi] GVD 为空，地图可能无障碍物")
            # 回退到直线路径
            return self._straight_path(start, goal)

        # ── 2. 起点/终点 → 最近 GVD 节点 ──────────────────────────────
        sc, sr = grid_map.world_to_grid(sx, sy)
        gc, gr = grid_map.world_to_grid(gx, gy)

        gvd_start = self._nearest_gvd(sc, sr, gvd_mask, grid_map)
        gvd_goal  = self._nearest_gvd(gc, gr, gvd_mask, grid_map)

        if gvd_start is None or gvd_goal is None:
            print("[Voronoi] 起点或终点附近无 GVD 节点，规划失败")
            return None

        # ── 3. GVD 上 A* 搜索 ──────────────────────────────────────────
        print(f"[Voronoi] GVD A* 搜索: {gvd_start} → {gvd_goal}")
        gvd_path = self._astar_on_gvd(
            gvd_start, gvd_goal, gvd_mask, dist_map, grid_map
        )

        if gvd_path is None:
            print(f"[Voronoi] GVD 上 A* 失败 (迭代 {self._iterations} 次)，回退到净空加权 A*")
            return self._clearance_astar_fallback(
                (sr, sc), (gr, gc), dist_map, grid_map
            )

        print(f"[Voronoi] 规划成功 (迭代 {self._iterations} 次, GVD节点 {len(gvd_path)})")

        # ── 4. 拼接完整路径：start → GVD入口 → ... → GVD出口 → goal ──
        waypoints: List[Waypoint] = []

        # 起点到 GVD 入口
        waypoints.append(Waypoint(x=float(sx), y=float(sy)))
        gvd_entry_w = grid_map.grid_to_world(*gvd_start)
        if math.hypot(gvd_entry_w[0] - sx, gvd_entry_w[1] - sy) > grid_map.resolution:
            waypoints.append(Waypoint(x=gvd_entry_w[0], y=gvd_entry_w[1]))

        # GVD 骨架段
        for c, r in gvd_path:
            wx, wy = grid_map.grid_to_world(c, r)
            waypoints.append(Waypoint(x=wx, y=wy))

        # GVD 出口到终点
        gvd_exit_w = grid_map.grid_to_world(*gvd_goal)
        if math.hypot(gvd_exit_w[0] - gx, gvd_exit_w[1] - gy) > grid_map.resolution:
            waypoints.append(Waypoint(x=float(gx), y=float(gy)))
        else:
            waypoints.append(Waypoint(x=float(gx), y=float(gy)))

        path = Path(waypoints)
        path._compute_yaw()
        return path

    def _straight_path(
        self, start: Tuple[float, float], goal: Tuple[float, float]
    ) -> Path:
        """无障碍回退：两点直线路径。"""
        return Path([
            Waypoint(x=float(start[0]), y=float(start[1])),
            Waypoint(x=float(goal[0]),  y=float(goal[1])),
        ])

    # ------------------------------------------------------------------
    # 回退规划：当 GVD 不连通时，在全自由空间上做净空加权 A*
    # ------------------------------------------------------------------

    def _clearance_astar_fallback(
        self,
        start_rc: Tuple[int, int],
        goal_rc:  Tuple[int, int],
        dist_map: np.ndarray,
        grid_map: GridMap,
    ) -> Optional[Path]:
        """GVD 骨架不连通时的回退：普通 A*，以净空为权重偏好宽敞路径。"""
        sr, sc = start_rc
        gr, gc = goal_rc
        rows, cols = grid_map.rows, grid_map.cols
        free_mask  = (grid_map.grid == 0)
        res        = grid_map.resolution

        INF = float("inf")
        open_heap: List[Tuple[float, int, int]] = []
        cost = np.full((rows, cols), INF, dtype=np.float32)
        prev: dict = {}

        def h(r, c):
            return math.hypot(r - gr, c - gc) * res

        cost[sr, sc] = 0.0
        heapq.heappush(open_heap, (h(sr, sc), sr, sc))

        while open_heap:
            f, r, c = heapq.heappop(open_heap)
            if r == gr and c == gc:
                break
            if f > cost[r, c] + h(r, c) + 1e-6:
                continue
            for dr, dc in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < rows and 0 <= nc < cols):
                    continue
                if not free_mask[nr, nc]:
                    continue
                step = math.hypot(dr, dc) * res
                clearance = float(dist_map[nr, nc])
                edge_cost  = step / (1.0 + self.clearance_weight * clearance)
                new_cost   = cost[r, c] + edge_cost
                if new_cost < cost[nr, nc]:
                    cost[nr, nc] = new_cost
                    prev[(nr, nc)] = (r, c)
                    heapq.heappush(open_heap, (new_cost + h(nr, nc), nr, nc))

        if cost[gr, gc] == INF:
            print("[Voronoi] 回退 A* 也失败，地图不可达")
            return None

        # 回溯路径
        path_cells = []
        cur = (gr, gc)
        while cur != (sr, sc):
            path_cells.append(cur)
            cur = prev[cur]
        path_cells.append((sr, sc))
        path_cells.reverse()

        waypoints = []
        for r, c in path_cells:
            wx, wy = grid_map.grid_to_world(c, r)
            waypoints.append(Waypoint(x=wx, y=wy))

        path = Path(waypoints)
        path._compute_yaw()
        return path
