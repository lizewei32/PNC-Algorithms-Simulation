"""
planning/em_planner.py
EM（期望最大化）路径规划算法

原理：
  基于 Apollo EM Planner 思想的两阶段路径规划算法：
    1. 初始化：使用 A* 搜索得到初始可行路径
    2. 路径重采样：将初始路径均匀重采样为等距点序列
    3. EM 迭代优化：
       - E 步（期望步）：对每个内部路径点，在局部邻域内均匀采样，
                        选择距离障碍物最远的自由点作为候选参考位置
       - M 步（最大化步）：以 E 步候选点为参考，通过梯度下降最小化
                         加权代价函数（参考偏差 + 平滑度 + 障碍物排斥）
    4. 收敛判断：路径更新量低于阈值或达到最大迭代次数时停止

代价函数（M 步）：
  J = w_ref    * Σ ||p_i - r_i||²
    + w_smooth * Σ ||p_{i-1} - 2·p_i + p_{i+1}||²
    + w_obs    * Σ max(0, safe_dist - d(p_i))²

搜索快照格式（type="em"）：
  iteration : int            当前 EM 迭代轮次
  path      : [[x,y], ...]   M 步后的当前路径点
  e_step    : [[x,y], ...]   E 步产生的候选参考点
"""
import math
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt

from .base_planner import BasePlanner
from .astar import AStarPlanner
from common.path import Path, Waypoint
from maps.grid_map import GridMap
from maps.map_base import MapBase


class EMPlanner(BasePlanner):
    """
    EM（期望最大化）路径规划器

    两阶段规划：
      1. A* 粗路径搜索，得到初始可行路径
      2. EM 迭代优化：E 步局部安全候选 + M 步梯度下降平滑

    参数说明：
      max_iter      : EM 最大迭代轮次，默认 50
      resample_step : 重采样间距 (m)，默认 0.3
      lr            : M 步梯度下降学习率，默认 0.3
      gd_steps      : 每轮 M 步的梯度迭代次数，默认 15
      conv_thr      : 收敛阈值 (m)，默认 0.005
      w_ref         : 参考点偏差权重，默认 2.0
      w_smooth      : 路径平滑权重（二阶有限差分），默认 4.0
      w_obs         : 障碍物惩罚权重，默认 8.0
      safe_dist     : 最小安全距离 (m)，默认 0.3
      e_search_r    : E 步局部搜索半径 (m)，默认 0.5
      e_samples     : E 步每个节点的采样数量，默认 16
    """

    _record_interval: int = 1   # EM 迭代次数少，每轮都记录一帧

    def __init__(self, params: dict = None):
        super().__init__(params)
        self.max_iter      = self.params.get("max_iter",      50)
        self.resample_step = self.params.get("resample_step", 0.3)
        self.lr            = self.params.get("lr",            0.08)
        self.gd_steps      = self.params.get("gd_steps",      25)
        self.conv_thr      = self.params.get("conv_thr",      0.001)
        self.w_ref         = self.params.get("w_ref",         3.0)
        self.w_smooth      = self.params.get("w_smooth",      2.0)
        self.w_obs         = self.params.get("w_obs",         15.0)
        self.safe_dist     = self.params.get("safe_dist",     0.35)
        self.e_search_r    = self.params.get("e_search_r",    0.5)
        self.e_samples     = self.params.get("e_samples",     16)
        self.max_grad_norm = self.params.get("max_grad_norm", 0.5)  # 梯度截断上限 (m/step)

        # 距离图缓存（每次规划前重建）
        self._dist_map:  Optional[np.ndarray] = None   # (rows, cols) float32，单位 m
        self._dist_res:  float = 0.0
        self._dist_ox:   float = 0.0
        self._dist_oy:   float = 0.0
        self._dist_rows: int   = 0
        self._dist_cols: int   = 0

    # ------------------------------------------------------------------
    # 障碍物距离图（scipy EDT，O(N) 快速构建）
    # ------------------------------------------------------------------

    def _build_dist_map(self, grid_map: GridMap) -> None:
        """
        使用 scipy 欧氏距离变换构建全图障碍物距离图。
        free_mask[r,c] = 1 表示自由格，distance_transform_edt 对每个 1
        计算到最近 0（障碍格）的距离（格数），再乘分辨率转为米。
        """
        free_mask = (grid_map.grid == 0).astype(np.uint8)
        dist_cells = distance_transform_edt(free_mask)
        self._dist_map  = (dist_cells * grid_map.resolution).astype(np.float32)
        self._dist_res  = grid_map.resolution
        self._dist_ox   = grid_map.origin[0]
        self._dist_oy   = grid_map.origin[1]
        self._dist_rows = grid_map.rows
        self._dist_cols = grid_map.cols

    def _dist_to_obs(self, x: float, y: float) -> float:
        """查询世界坐标 (x, y) 到最近障碍物的欧氏距离（米）"""
        if self._dist_map is None:
            return 1.0
        col = int((x - self._dist_ox) / self._dist_res)
        row = int((y - self._dist_oy) / self._dist_res)
        col = max(0, min(col, self._dist_cols - 1))
        row = max(0, min(row, self._dist_rows - 1))
        return float(self._dist_map[row, col])

    # ------------------------------------------------------------------
    # E 步：为每个内部节点寻找局部最优候选点
    # ------------------------------------------------------------------

    def _e_step(self, path_xy: np.ndarray, grid_map: GridMap) -> np.ndarray:
        """
        E 步：为每个内部路径点寻找局部最优候选参考点。

        关键设计原则：
        - 若当前点到障碍物距离 >= safe_dist，则该点已安全，保持原位（ref = p_i）。
          这避免了对安全点的不必要扰动，防止路径向障碍物反方向无限漂移。
        - 仅对不安全点（d < safe_dist）在 e_search_r 半径内搜索最远的自由位置。
        - 端点固定不变。
        """
        N  = len(path_xy)
        candidates = path_xy.copy()
        r  = self.e_search_r
        n  = self.e_samples
        sd = self.safe_dist

        for i in range(1, N - 1):
            x0, y0  = path_xy[i]
            d_curr  = self._dist_to_obs(x0, y0)

            # 已安全：参考点保持原位，不推离障碍物
            if d_curr >= sd:
                continue

            # 不安全：搜索邻域内最安全的自由点作为参考
            best_d  = d_curr
            best_pt = path_xy[i].copy()
            for k in range(n):
                angle = 2.0 * math.pi * k / n
                xc    = x0 + r * math.cos(angle)
                yc    = y0 + r * math.sin(angle)
                col, row = grid_map.world_to_grid(xc, yc)
                if grid_map._in_grid(col, row) and grid_map.is_free_grid(col, row):
                    d = self._dist_to_obs(xc, yc)
                    if d > best_d:
                        best_d  = d
                        best_pt = np.array([xc, yc])
            candidates[i] = best_pt

        return candidates

    # ------------------------------------------------------------------
    # M 步：梯度下降路径优化
    # ------------------------------------------------------------------

    def _m_step(
        self,
        path_xy: np.ndarray,   # (N, 2) 当前路径点（已知无碰撞）
        ref_xy:  np.ndarray,   # (N, 2) E 步候选参考点
        grid_map: GridMap,
    ) -> np.ndarray:
        """
        对 path_xy 内部点进行梯度下降优化，代价函数：
          J = w_ref    * Σ ||p_i - r_i||²
            + w_smooth * Σ ||p_{i-1} - 2·p_i + p_{i+1}||²
            + w_obs    * Σ max(0, safe_dist - d(p_i))²

        实现说明：
        1. 平滑度使用二阶 Laplacian（单项），梯度为 -4 w_smooth · L_i。
           四阶双谐波系数过大，在典型参数下容易发散。
        2. 障碍物梯度用中央差分 + 解析链式法则，eps = grid_res。
        3. 每步梯度按 max_grad_norm 截断，防止大步发散。
        4. 碰撞回退至 path_xy[i]（输入，已知无碰），而非 ref_xy[i]。
        """
        pts = path_xy.copy()
        N   = len(pts)
        eps = self._dist_res
        sd  = self.safe_dist
        clip = self.max_grad_norm

        for _ in range(self.gd_steps):
            grad = np.zeros_like(pts)

            for i in range(1, N - 1):
                xi, yi = pts[i]

                # 1. 参考点偏差梯度
                grad[i] += 2.0 * self.w_ref * (pts[i] - ref_xy[i])

                # 2. 二阶 Laplacian 平滑梯度
                L_i = pts[i - 1] - 2.0 * pts[i] + pts[i + 1]
                grad[i] -= 4.0 * self.w_smooth * L_i

                # 3. 障碍物排斥梯度（中央差分 + 链式法则）
                d0 = self._dist_to_obs(xi, yi)
                if d0 < sd:
                    dd_dx = (self._dist_to_obs(xi + eps, yi) -
                             self._dist_to_obs(xi - eps, yi)) / (2.0 * eps)
                    dd_dy = (self._dist_to_obs(xi, yi + eps) -
                             self._dist_to_obs(xi, yi - eps)) / (2.0 * eps)
                    coeff = -2.0 * (sd - d0)   # ∂(sd-d)²/∂d = -2(sd-d)
                    grad[i] += self.w_obs * coeff * np.array([dd_dx, dd_dy])

            # 梯度截断（防止单步过大导致发散）
            norms = np.linalg.norm(grad[1:-1], axis=1, keepdims=True)
            scale = np.where(norms > clip, clip / (norms + 1e-9), 1.0)
            grad[1:-1] *= scale

            # 梯度下降更新（端点固定）
            pts[1:-1] -= self.lr * grad[1:-1]

            # 碰撞修正：回退到输入路径点（已知无碰）
            for i in range(1, N - 1):
                c, r = grid_map.world_to_grid(pts[i, 0], pts[i, 1])
                if not grid_map._in_grid(c, r) or not grid_map.is_free_grid(c, r):
                    pts[i] = path_xy[i]

        return pts

    # ------------------------------------------------------------------
    # 路径重采样
    # ------------------------------------------------------------------

    @staticmethod
    def _resample(path_xy: np.ndarray, step: float) -> np.ndarray:
        """
        沿折线均匀重采样，采样间距约为 step (m)，保留精确的起终点。
        """
        diffs    = np.diff(path_xy, axis=0)
        segs     = np.linalg.norm(diffs, axis=1)
        cum      = np.concatenate([[0.0], np.cumsum(segs)])
        total    = cum[-1]

        if total < 1e-6:
            return path_xy

        n_pts  = max(2, int(round(total / step)) + 1)
        dists  = np.linspace(0.0, total, n_pts)
        xs     = np.interp(dists, cum, path_xy[:, 0])
        ys     = np.interp(dists, cum, path_xy[:, 1])
        return np.column_stack([xs, ys])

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
            raise TypeError("EMPlanner 需要 GridMap 类型的地图")

        # ---- 阶段 1：A* 初始路径 ----
        astar     = AStarPlanner({"heuristic": "euclidean",
                                  "allow_diagonal": True,
                                  "weight_h": 1.0})
        init_path = astar._plan(start, goal, grid_map)
        if init_path is None:
            print("[EM] A* 初始路径规划失败")
            return None

        init_xy = np.array([[wp.x, wp.y] for wp in init_path.waypoints])

        # ---- 阶段 2：构建障碍物距离图 ----
        self._build_dist_map(grid_map)

        # ---- 阶段 3：等距重采样 ----
        path_xy = self._resample(init_xy, self.resample_step)
        if len(path_xy) < 3:
            return init_path   # 路径过短，无需优化

        print(f"[EM] 重采样路径点: {len(path_xy)}，最大迭代: {self.max_iter}")

        # ---- 阶段 4：EM 迭代优化 ----
        self._iterations = 0
        prev_path = path_xy.copy()

        for em_iter in range(self.max_iter):
            self._iterations += 1

            # E 步
            e_cands = self._e_step(path_xy, grid_map)

            # M 步
            path_xy = self._m_step(path_xy, e_cands, grid_map)

            # 记录搜索快照
            if self._should_record(self._iterations):
                self._record_step({
                    "type":      "em",
                    "iteration": em_iter + 1,
                    "path":      path_xy.tolist(),
                    "e_step":    e_cands.tolist(),
                })

            # 收敛检测
            delta = float(np.max(np.linalg.norm(path_xy - prev_path, axis=1)))
            prev_path = path_xy.copy()
            if delta < self.conv_thr:
                print(f"[EM] 第 {em_iter + 1} 轮收敛 (Δ={delta:.5f} m)")
                break
        else:
            print(f"[EM] 达到最大迭代次数 {self.max_iter}")

        # ---- 阶段 5：构建 Path 对象 ----
        waypoints = [Waypoint(x=float(p[0]), y=float(p[1])) for p in path_xy]
        result    = Path(waypoints)
        result._compute_yaw()
        print(f"[EM] 规划成功: {len(waypoints)} 路点")
        return result
