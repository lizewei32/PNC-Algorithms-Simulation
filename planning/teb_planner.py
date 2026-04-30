"""
planning/teb_planner.py
TEB（Timed Elastic Band）路径规划算法

原理：
  TEB 是一种将路径视为"橡皮筋"的局部路径优化方法：
    1. 初始化：使用 A* 搜索得到初始可行路径
    2. 路径重采样：将初始路径均匀重采样为等距点序列
    3. TEB 迭代优化：直接梯度下降最小化综合代价函数
       - 障碍物排斥项：保持路径与障碍物的安全距离
       - 弹性约束项：维持相邻节点的等间距（橡皮筋弹力）
       - 平滑项：最小化路径曲率（二阶有限差分）
    4. 收敛判断：路径更新量低于阈值或达到最大迭代次数时停止

代价函数：
  J = w_obs     * Σ max(0, safe_dist - d(p_i))²            # 障碍物惩罚
    + w_elastic  * Σ (||p_{i+1} - p_i|| - d_ref)²          # 弹性约束
    + w_smooth   * Σ ||p_{i-1} - 2·p_i + p_{i+1}||²        # 曲率平滑

与 EM Planner 的差异：
  - TEB 使用弹性约束代替 E 步候选点，直接约束节点间距
  - 无 E/M 两阶段，直接对全部代价项做梯度下降
  - 弹性约束能有效防止节点堆积，保持路径均匀采样

搜索快照格式（type="teb"）：
  iteration : int            当前迭代轮次
  path      : [[x,y], ...]   当前路径点
  e_step    : [[x,y], ...]   （空列表，与 EM 快照格式兼容，便于 anim_builder 复用）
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


class TEBPlanner(BasePlanner):
    """
    TEB（Timed Elastic Band）路径规划器

    两阶段规划：
      1. A* 粗路径搜索，得到初始可行路径
      2. TEB 迭代优化：弹性约束 + 障碍物排斥 + 平滑梯度下降

    参数说明：
      max_iter      : 最大迭代轮次，默认 80
      resample_step : 重采样间距 (m)，默认 0.3
      lr            : 梯度下降学习率，默认 0.05
      conv_thr      : 收敛阈值 (m)，默认 0.002
      w_obs         : 障碍物惩罚权重，默认 12.0
      w_elastic     : 弹性约束权重（保持等间距），默认 5.0
      w_smooth      : 路径平滑权重（二阶 Laplacian），默认 3.0
      safe_dist     : 最小安全距离 (m)，默认 0.35
      max_grad_norm : 单步梯度截断上限 (m)，默认 0.5
    """

    _record_interval: int = 1   # 迭代次数少，每轮都记录一帧

    def __init__(self, params: dict = None):
        super().__init__(params)
        self.max_iter      = self.params.get("max_iter",      80)
        self.resample_step = self.params.get("resample_step", 0.3)
        self.lr            = self.params.get("lr",            0.05)
        self.conv_thr      = self.params.get("conv_thr",      0.002)
        self.w_obs         = self.params.get("w_obs",         12.0)
        self.w_elastic     = self.params.get("w_elastic",     5.0)
        self.w_smooth      = self.params.get("w_smooth",      3.0)
        self.safe_dist     = self.params.get("safe_dist",     0.35)
        self.max_grad_norm = self.params.get("max_grad_norm", 0.5)

        # 距离图缓存
        self._dist_map:  Optional[np.ndarray] = None
        self._dist_res:  float = 0.0
        self._dist_ox:   float = 0.0
        self._dist_oy:   float = 0.0
        self._dist_rows: int   = 0
        self._dist_cols: int   = 0

    # ------------------------------------------------------------------
    # 障碍物距离图（scipy EDT）
    # ------------------------------------------------------------------

    def _build_dist_map(self, grid_map: GridMap) -> None:
        free_mask = (grid_map.grid == 0).astype(np.uint8)
        dist_cells = distance_transform_edt(free_mask)
        self._dist_map  = (dist_cells * grid_map.resolution).astype(np.float32)
        self._dist_res  = grid_map.resolution
        self._dist_ox   = grid_map.origin[0]
        self._dist_oy   = grid_map.origin[1]
        self._dist_rows = grid_map.rows
        self._dist_cols = grid_map.cols

    def _dist_to_obs(self, x: float, y: float) -> float:
        if self._dist_map is None:
            return 1.0
        col = int((x - self._dist_ox) / self._dist_res)
        row = int((y - self._dist_oy) / self._dist_res)
        col = max(0, min(col, self._dist_cols - 1))
        row = max(0, min(row, self._dist_rows - 1))
        return float(self._dist_map[row, col])

    def _dist_grad_bilinear(self, x: float, y: float) -> tuple:
        """
        用双线性插值直接计算距离场梯度 (∂d/∂x, ∂d/∂y)。

        原理：
          设连续格坐标 (col_f, row_f)，左下角格 (c0, r0)，小数部分 (s, t)。
          双线性插值：f(s,t) = (1-s)(1-t)f00 + s(1-t)f10 + (1-s)t·f01 + s·t·f11
          对 s/t 求偏导后通过链式法则转换为世界坐标梯度：
            ∂f/∂x = (∂f/∂s) / resolution
            ∂f/∂y = (∂f/∂t) / resolution

        优于中央差分：
          - 只访问 4 个相邻格（而非中央差分的 4 次查表）
          - 误差为 O(h²) 插值误差，不引入 eps 选取问题
          - 在格边界处连续（中央差分在格边界有阶跃）
        """
        if self._dist_map is None:
            return 0.0, 0.0

        # 连续格坐标
        col_f = (x - self._dist_ox) / self._dist_res
        row_f = (y - self._dist_oy) / self._dist_res

        # 左下角格坐标
        c0 = int(math.floor(col_f))
        r0 = int(math.floor(row_f))
        c1, r1 = c0 + 1, r0 + 1

        # 边界裁剪
        c0c = max(0, min(c0, self._dist_cols - 1))
        c1c = max(0, min(c1, self._dist_cols - 1))
        r0c = max(0, min(r0, self._dist_rows - 1))
        r1c = max(0, min(r1, self._dist_rows - 1))

        # 四邻格距离值
        f00 = float(self._dist_map[r0c, c0c])   # 左下
        f10 = float(self._dist_map[r0c, c1c])   # 右下
        f01 = float(self._dist_map[r1c, c0c])   # 左上
        f11 = float(self._dist_map[r1c, c1c])   # 右上

        # 小数部分 (s, t) ∈ [0, 1]
        s = col_f - c0
        t = row_f - r0

        # ∂f/∂s, ∂f/∂t（双线性插值对 s、t 的解析偏导）
        df_ds = (1.0 - t) * (f10 - f00) + t * (f11 - f01)
        df_dt = (1.0 - s) * (f01 - f00) + s * (f11 - f10)

        # 链式法则：s = (x - ox) / res → ∂s/∂x = 1/res
        return df_ds / self._dist_res, df_dt / self._dist_res

    # ------------------------------------------------------------------
    # 路径重采样
    # ------------------------------------------------------------------

    @staticmethod
    def _resample(path_xy: np.ndarray, step: float) -> np.ndarray:
        diffs = np.diff(path_xy, axis=0)
        segs  = np.linalg.norm(diffs, axis=1)
        cum   = np.concatenate([[0.0], np.cumsum(segs)])
        total = cum[-1]
        if total < 1e-6:
            return path_xy
        n_pts = max(2, int(round(total / step)) + 1)
        dists = np.linspace(0.0, total, n_pts)
        xs    = np.interp(dists, cum, path_xy[:, 0])
        ys    = np.interp(dists, cum, path_xy[:, 1])
        return np.column_stack([xs, ys])

    # ------------------------------------------------------------------
    # TEB 梯度计算
    # ------------------------------------------------------------------

    def _compute_gradient(
        self,
        pts: np.ndarray,
        d_ref: float,
        grid_map: GridMap,
    ) -> np.ndarray:
        """
        计算各代价项对内部节点的梯度：
          1. 障碍物排斥：惩罚到障碍物距离 < safe_dist 的节点
          2. 弹性约束：约束相邻节点间距接近 d_ref
          3. 平滑项：最小化二阶 Laplacian（曲率）
        端点固定，梯度置零。
        """
        N   = len(pts)
        sd  = self.safe_dist
        grad = np.zeros_like(pts)

        for i in range(1, N - 1):
            xi, yi = pts[i]

            # 1. 障碍物排斥梯度（双线性插值，比中央差分更精确）
            d0 = self._dist_to_obs(xi, yi)
            if d0 < sd:
                dd_dx, dd_dy = self._dist_grad_bilinear(xi, yi)
                coeff = -2.0 * self.w_obs * (sd - d0)
                grad[i, 0] += coeff * dd_dx
                grad[i, 1] += coeff * dd_dy

            # 2. 弹性约束梯度
            #    前向边：约束 ||p_i - p_{i-1}|| -> d_ref
            #    后向边：约束 ||p_{i+1} - p_i|| -> d_ref
            for nb_idx in (i - 1, i + 1):
                if 0 <= nb_idx < N:
                    diff = pts[i] - pts[nb_idx]
                    dist = float(np.linalg.norm(diff))
                    if dist > 1e-9:
                        stretch = dist - d_ref
                        grad[i] += 2.0 * self.w_elastic * stretch * (diff / dist)

            # 3. 平滑梯度（二阶 Laplacian）
            L_i = pts[i - 1] - 2.0 * pts[i] + pts[i + 1]
            grad[i] -= 4.0 * self.w_smooth * L_i

        return grad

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
            raise TypeError("TEBPlanner 需要 GridMap 类型的地图")

        # ---- 阶段 1：A* 初始路径 ----
        astar     = AStarPlanner({"heuristic": "euclidean",
                                  "allow_diagonal": True,
                                  "weight_h": 1.0})
        init_path = astar._plan(start, goal, grid_map)
        if init_path is None:
            print("[TEB] A* 初始路径规划失败")
            return None

        init_xy = np.array([[wp.x, wp.y] for wp in init_path.waypoints])

        # ---- 阶段 2：构建障碍物距离图 ----
        self._build_dist_map(grid_map)

        # ---- 阶段 3：等距重采样 ----
        pts = self._resample(init_xy, self.resample_step)
        if len(pts) < 3:
            return init_path

        # 参考间距（等距重采样后各段间距约为 resample_step）
        diffs = np.diff(pts, axis=0)
        d_ref = float(np.mean(np.linalg.norm(diffs, axis=1)))

        print(f"[TEB] 重采样路径点: {len(pts)}，参考间距: {d_ref:.3f} m，最大迭代: {self.max_iter}")

        # ---- 阶段 4：TEB 迭代优化 ----
        self._iterations = 0
        prev_pts = pts.copy()
        clip = self.max_grad_norm

        for teb_iter in range(self.max_iter):
            self._iterations += 1

            # 计算梯度
            grad = self._compute_gradient(pts, d_ref, grid_map)

            # 梯度截断（防止单步过大导致发散）
            norms = np.linalg.norm(grad[1:-1], axis=1, keepdims=True)
            scale = np.where(norms > clip, clip / (norms + 1e-9), 1.0)
            grad[1:-1] *= scale

            # 梯度下降更新（端点固定）
            pts[1:-1] -= self.lr * grad[1:-1]

            # 碰撞修正：回退到上一轮路径点
            for i in range(1, len(pts) - 1):
                c, r = grid_map.world_to_grid(pts[i, 0], pts[i, 1])
                if not grid_map._in_grid(c, r) or not grid_map.is_free_grid(c, r):
                    pts[i] = 0.5 * (pts[i] + prev_pts[i])  # 简单回退策略

            # 记录搜索快照
            if self._should_record(self._iterations):
                self._record_step({
                    "type":      "teb",
                    "iteration": teb_iter + 1,
                    "path":      pts.tolist(),
                    "e_step":    [],   # TEB 无 E 步，保持与 EM 快照兼容
                })

            d_ref = float(np.mean(np.linalg.norm(np.diff(pts, axis=0), axis=1)))  # 更新参考间距，适应路径变化
            # 收敛检测
            delta = float(np.max(np.linalg.norm(pts - prev_pts, axis=1)))
            prev_pts = pts.copy()
            if delta < self.conv_thr:
                print(f"[TEB] 第 {teb_iter + 1} 轮收敛 (Δ={delta:.5f} m)")
                break
        else:
            print(f"[TEB] 达到最大迭代次数 {self.max_iter}")

        # ---- 阶段 5：构建 Path 对象 ----
        waypoints = [Waypoint(x=float(p[0]), y=float(p[1])) for p in pts]
        result    = Path(waypoints)
        result._compute_yaw()
        print(f"[TEB] 规划成功: {len(waypoints)} 路点")
        return result
