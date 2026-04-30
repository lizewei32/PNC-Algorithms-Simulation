"""
planning/teb_go_planner.py
TEB-GO（Timed Elastic Band - Graph Optimization）路径规划算法

与 teb_planner.py（一阶梯度下降）的核心区别：
  teb_planner.py : 每步只用梯度信息（一阶），收敛慢（数十轮）
  teb_go_planner : 构建稀疏信息矩阵，直接求解线性方程组（二阶），
                   收敛速度通常快一个数量级（5~15 轮）

g2o 框架对应关系：
  VertexPointXY   ← 内部路径节点 p_i（可优化变量，端点固定）
  EdgeElastic     ← 弹性约束边，连接相邻节点对 (i, i+1)
  EdgeSmooth      ← 平滑约束边，连接三连节点 (i-1, i, i+1)
  EdgeObstacle    ← 障碍物约束边，单节点 (i)
  SparseOptimizer ← 本实现用 numpy 线性代数替代（小规模路径密集矩阵即可）

优化方法：Levenberg-Marquardt（LM）
  - 每轮构建 H = Σ Jᵀ Ω J，b = Σ Jᵀ Ω e
  - 求解 (H + λI) Δx = -b
  - 若新代价 ≤ 旧代价 → 接受步骤，λ /= factor
  - 若新代价 > 旧代价 → 拒绝步骤，λ *= factor（回退到 GD 模式）

代价函数：
  J = w_obs     * Σ max(0, safe_dist - d(pᵢ))²       # 障碍物惩罚
    + w_elastic  * Σ (||pᵢ₊₁ - pᵢ|| - d_ref)²         # 弹性约束
    + w_smooth   * Σ ||p_{i-1} - 2pᵢ + p_{i+1}||²     # 曲率平滑

Jacobian 推导：
  弹性边 e = ||pᵢ - pⱼ|| - d_ref（标量）：
    ∂e/∂pᵢ =  (pᵢ - pⱼ) / ||pᵢ - pⱼ||
    ∂e/∂pⱼ = -(pᵢ - pⱼ) / ||pᵢ - pⱼ||

  平滑边 e = p_{i-1} - 2pᵢ + p_{i+1}（2D 向量）：
    ∂e/∂p_{i-1} = I₂,  ∂e/∂pᵢ = -2I₂,  ∂e/∂p_{i+1} = I₂

  障碍物边 e = safe_dist - d(pᵢ)（标量，仅 d < safe_dist 时激活）：
    ∂e/∂pᵢ = -∇d(pᵢ)  （双线性插值梯度）

搜索快照格式与 teb_planner 相同（type="teb"），无需修改可视化代码。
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


class TEBGOPlanner(BasePlanner):
    """
    TEB-GO：g2o 风格 Gauss-Newton/LM 图优化 TEB 规划器。

    参数说明：
      max_iter      : 最大 LM 迭代轮次，默认 40（收敛通常 5~15 轮）
      resample_step : 重采样间距 (m)，默认 0.3
      conv_thr      : 收敛阈值 (m)，默认 1e-4
      w_obs         : 障碍物惩罚权重，默认 12.0
      w_elastic     : 弹性约束权重，默认 5.0
      w_smooth      : 路径平滑权重，默认 3.0
      safe_dist     : 最小安全距离 (m)，默认 0.35
      lm_init       : LM 初始阻尼系数 λ，默认 1e-2
      lm_factor     : LM λ 调整倍率，默认 10.0
    """

    _record_interval: int = 1   # LM 收敛快，每轮都记录一帧

    def __init__(self, params: dict = None):
        super().__init__(params)
        self.max_iter      = self.params.get("max_iter",      40)
        self.resample_step = self.params.get("resample_step", 0.3)
        self.conv_thr      = self.params.get("conv_thr",      1e-4)
        self.w_obs         = self.params.get("w_obs",         12.0)
        self.w_elastic     = self.params.get("w_elastic",     5.0)
        self.w_smooth      = self.params.get("w_smooth",      3.0)
        self.safe_dist     = self.params.get("safe_dist",     0.35)
        self.lm_init       = self.params.get("lm_init",       1e-2)
        self.lm_factor     = self.params.get("lm_factor",     10.0)

        # 障碍物距离图缓存
        self._dist_map:  Optional[np.ndarray] = None
        self._dist_res:  float = 0.0
        self._dist_ox:   float = 0.0
        self._dist_oy:   float = 0.0
        self._dist_rows: int   = 0
        self._dist_cols: int   = 0

        # 弹性约束参考间距（在 _plan 中设置）
        self._d_ref: float = 0.0

    # ------------------------------------------------------------------
    # 障碍物距离图（scipy EDT + 双线性插值梯度）
    # ------------------------------------------------------------------

    def _build_dist_map(self, grid_map: GridMap) -> None:
        free_mask  = (grid_map.grid == 0).astype(np.uint8)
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

    def _dist_grad_bilinear(self, x: float, y: float) -> Tuple[float, float]:
        """
        双线性插值障碍物距离梯度 (∂d/∂x, ∂d/∂y)。

        设连续格坐标 (col_f, row_f)，左下角格 (c0, r0)，小数部分 (s, t)：
          f(s,t) = (1-s)(1-t)f₀₀ + s(1-t)f₁₀ + (1-s)t·f₀₁ + s·t·f₁₁
          ∂f/∂x = (∂f/∂s) / resolution
          ∂f/∂y = (∂f/∂t) / resolution
        """
        if self._dist_map is None:
            return 0.0, 0.0
        col_f = (x - self._dist_ox) / self._dist_res
        row_f = (y - self._dist_oy) / self._dist_res
        c0 = int(math.floor(col_f))
        r0 = int(math.floor(row_f))
        c1, r1 = c0 + 1, r0 + 1
        c0c = max(0, min(c0, self._dist_cols - 1))
        c1c = max(0, min(c1, self._dist_cols - 1))
        r0c = max(0, min(r0, self._dist_rows - 1))
        r1c = max(0, min(r1, self._dist_rows - 1))
        f00 = float(self._dist_map[r0c, c0c])
        f10 = float(self._dist_map[r0c, c1c])
        f01 = float(self._dist_map[r1c, c0c])
        f11 = float(self._dist_map[r1c, c1c])
        s = col_f - c0
        t = row_f - r0
        df_ds = (1.0 - t) * (f10 - f00) + t * (f11 - f01)
        df_dt = (1.0 - s) * (f01 - f00) + s * (f11 - f10)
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
    # 代价函数（用于 LM 步质量评估）
    # ------------------------------------------------------------------

    def _compute_cost(self, pts: np.ndarray) -> float:
        N, cost = len(pts), 0.0
        for i in range(N - 1):
            e = np.linalg.norm(pts[i] - pts[i + 1]) - self._d_ref
            cost += self.w_elastic * e * e
        for i in range(1, N - 1):
            L = pts[i - 1] - 2.0 * pts[i] + pts[i + 1]
            cost += self.w_smooth * float(np.dot(L, L))
        sd = self.safe_dist
        for i in range(1, N - 1):
            d = self._dist_to_obs(pts[i, 0], pts[i, 1])
            if d < sd:
                e = sd - d
                cost += self.w_obs * e * e
        return cost

    # ------------------------------------------------------------------
    # g2o 核心：构建线性方程组 H, b
    # ------------------------------------------------------------------

    def _build_linear_system(
        self, pts: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        构建 Gauss-Newton 方程组 (H, b)，对应 g2o 的一次线性化步骤：
          H = Σ Jᵢᵀ Ωᵢ Jᵢ    （近似 Hessian，正半定）
          b = Σ Jᵢᵀ Ωᵢ eᵢ    （梯度向量）

        优化变量 x ∈ ℝ^{2M}（M = N-2 个内部节点）：
          节点 i（i=1..N-2）→ x[2(i-1)], x[2(i-1)+1]
        端点 p₀, p_{N-1} 固定（不分配变量），但其值影响相邻边的误差。
        """
        N    = len(pts)
        M    = N - 2
        size = 2 * M
        H    = np.zeros((size, size))
        b    = np.zeros(size)

        def vi(k: int) -> int:
            """节点下标 k → 变量组下标（端点返回 -1，表示固定）"""
            return (k - 1) if 1 <= k <= N - 2 else -1

        # ── 弹性边 ────────────────────────────────────────────────────
        # 连接相邻节点对 (i, i+1)，标量误差 e = ||pᵢ - pⱼ|| - d_ref
        for i in range(N - 1):
            diff = pts[i] - pts[i + 1]
            dist = float(np.linalg.norm(diff))
            if dist < 1e-9:
                continue
            e  = dist - self._d_ref
            gi =  diff / dist   # ∂e/∂pᵢ  (2D)
            gj = -diff / dist   # ∂e/∂p_{i+1}
            oi, oj = vi(i), vi(i + 1)

            for v, g in ((oi, gi), (oj, gj)):
                if v < 0:
                    continue
                iv = 2 * v
                H[iv:iv+2, iv:iv+2] += self.w_elastic * np.outer(g, g)
                b[iv:iv+2]          += self.w_elastic * e * g

            if oi >= 0 and oj >= 0:
                ioi, ioj = 2 * oi, 2 * oj
                cross = self.w_elastic * np.outer(gi, gj)
                H[ioi:ioi+2, ioj:ioj+2] += cross
                H[ioj:ioj+2, ioi:ioi+2] += cross.T

        # ── 平滑边 ────────────────────────────────────────────────────
        # 三连节点 (i-1, i, i+1)，2D 误差 e = p_{i-1} - 2pᵢ + p_{i+1}
        # Jacobian 各块：∂e/∂p_{i-1} = I₂, ∂e/∂pᵢ = -2I₂, ∂e/∂p_{i+1} = I₂
        for i in range(1, N - 1):
            e_s    = pts[i - 1] - 2.0 * pts[i] + pts[i + 1]
            triples = [(i - 1, 1.0), (i, -2.0), (i + 1, 1.0)]
            vlist   = [(vi(k), c) for k, c in triples if vi(k) >= 0]

            # 对角块：Jₐᵀ Ω Jₐ = cₐ² · ω · I₂
            for v, c in vlist:
                iv = 2 * v
                H[iv:iv+2, iv:iv+2] += self.w_smooth * c * c * np.eye(2)
                b[iv:iv+2]          += self.w_smooth * c * e_s

            # 交叉块：Jₐᵀ Ω J_b = cₐ·c_b · ω · I₂（上三角，对称填充）
            for idx_a in range(len(vlist)):
                va, ca = vlist[idx_a]
                ia = 2 * va
                for vb, cb in vlist[idx_a + 1:]:
                    ib    = 2 * vb
                    cross = self.w_smooth * ca * cb * np.eye(2)
                    H[ia:ia+2, ib:ib+2] += cross
                    H[ib:ib+2, ia:ia+2] += cross.T

        # ── 障碍物边 ──────────────────────────────────────────────────
        # 单节点边，标量误差 e = safe_dist - d(pᵢ)，仅 d < safe_dist 时激活
        # Jacobian: ∂e/∂pᵢ = -∇d(pᵢ)  （e 对距离求导后取负）
        sd = self.safe_dist
        for i in range(1, N - 1):
            d0 = self._dist_to_obs(pts[i, 0], pts[i, 1])
            if d0 >= sd:
                continue
            e_o   = sd - d0
            ddx, ddy = self._dist_grad_bilinear(pts[i, 0], pts[i, 1])
            g_obs = np.array([-ddx, -ddy])   # ∂e/∂pᵢ = -∇d
            v = vi(i)
            if v < 0:
                continue
            iv = 2 * v
            H[iv:iv+2, iv:iv+2] += self.w_obs * np.outer(g_obs, g_obs)
            b[iv:iv+2]          += self.w_obs * e_o * g_obs

        return H, b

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
            raise TypeError("TEBGOPlanner 需要 GridMap 类型的地图")

        # ---- 阶段 1：A* 初始路径 ----
        astar     = AStarPlanner({"heuristic": "euclidean",
                                  "allow_diagonal": True,
                                  "weight_h": 1.0})
        init_path = astar._plan(start, goal, grid_map)
        if init_path is None:
            print("[TEB-GO] A* 初始路径规划失败")
            return None

        init_xy = np.array([[wp.x, wp.y] for wp in init_path.waypoints])

        # ---- 阶段 2：构建障碍物距离图 ----
        self._build_dist_map(grid_map)

        # ---- 阶段 3：等距重采样 ----
        pts = self._resample(init_xy, self.resample_step)
        if len(pts) < 3:
            return init_path

        N = len(pts)
        M = N - 2
        self._d_ref = float(np.mean(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        print(f"[TEB-GO] 路径节点: {N}，参考间距: {self._d_ref:.3f} m，最大迭代: {self.max_iter}")

        # ---- 阶段 4：Levenberg-Marquardt 图优化 ----
        lam       = self.lm_init
        prev_cost = self._compute_cost(pts)
        self._iterations = 0

        for go_iter in range(self.max_iter):
            self._iterations += 1

            # 1. 构建线性方程组（g2o linearize）
            H, b = self._build_linear_system(pts)

            # 2. LM 阻尼：H_lm = H + λI，确保正定可解
            H_lm = H + lam * np.eye(2 * M)

            # 3. 求解 Δx（g2o solve）
            try:
                dx = np.linalg.solve(H_lm, -b)
            except np.linalg.LinAlgError:
                print(f"[TEB-GO] 第 {go_iter+1} 轮线性方程组奇异，增大阻尼")
                lam = min(lam * self.lm_factor, 1e6)
                continue

            # 4. 应用更新，端点固定
            new_pts = pts.copy()
            for i in range(1, N - 1):
                iv = 2 * (i - 1)
                new_pts[i] += dx[iv:iv + 2]

            # 5. 碰撞修正：回退到当前帧（已知无碰）
            for i in range(1, N - 1):
                c, r = grid_map.world_to_grid(new_pts[i, 0], new_pts[i, 1])
                if not grid_map._in_grid(c, r) or not grid_map.is_free_grid(c, r):
                    new_pts[i] = pts[i]

            # 6. LM 步质量评估（g2o update）
            new_cost = self._compute_cost(new_pts)
            if new_cost <= prev_cost:
                # 接受步骤 → 减小阻尼（趋向 Gauss-Newton，收敛更快）
                delta     = float(np.max(np.linalg.norm(new_pts - pts, axis=1)))
                pts       = new_pts
                prev_cost = new_cost
                lam       = max(lam / self.lm_factor, 1e-8)

                if self._should_record(self._iterations):
                    self._record_step({
                        "type":      "teb",
                        "iteration": go_iter + 1,
                        "path":      pts.tolist(),
                        "e_step":    [],
                    })

                print(f"[TEB-GO] iter {go_iter+1:3d} | cost={prev_cost:.5f} "
                      f"| Δ={delta:.5f} m | λ={lam:.1e}")

                if delta < self.conv_thr:
                    print(f"[TEB-GO] 收敛于第 {go_iter+1} 轮")
                    break
            else:
                # 拒绝步骤 → 增大阻尼（退化为梯度下降，保证下降）
                lam = min(lam * self.lm_factor, 1e6)
                if lam >= 1e6:
                    print(f"[TEB-GO] 阻尼达上限，提前终止")
                    break
        else:
            print(f"[TEB-GO] 达到最大迭代次数 {self.max_iter}，最终 cost={prev_cost:.5f}")

        # ---- 阶段 5：构建 Path 对象 ----
        waypoints = [Waypoint(x=float(p[0]), y=float(p[1])) for p in pts]
        result    = Path(waypoints)
        result._compute_yaw()
        print(f"[TEB-GO] 规划成功: {len(waypoints)} 路点")
        return result
