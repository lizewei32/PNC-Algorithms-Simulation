"""
planning/dwa_planner.py
DWA（Dynamic Window Approach）路径规划算法

原理：
  DWA 是一种基于速度空间采样的局部路径规划方法：
    1. 动态窗口：根据当前速度 (v, ω) 和加速度限制，计算可达速度范围
    2. 轨迹采样：在动态窗口内均匀采样 (v, ω) 组合，模拟短时轨迹
    3. 轨迹评分：对每条候选轨迹按目标朝向、障碍物距离、速度三项打分
    4. 迭代导航：选最优轨迹，推进机器人位置，循环直至到达终点

  该实现作为全局路径规划器使用：从起点迭代执行 DWA 步骤，
  积累路径点直至抵达终点，输出完整 Path 对象。

代价函数（越大越好）：
  score = α * heading + β * clearance + γ * velocity
  heading   : 1 - |Δθ| / π，目标朝向对齐程度
  clearance : min(d_obs) / safe_radius，障碍物净空
  velocity  : v / v_max，速度奖励

参数：
  v_max         : 最大线速度 (m/s)，默认 1.0
  v_min         : 最小线速度 (m/s)，默认 0.0（不允许倒车）
  w_max         : 最大角速度 (rad/s)，默认 1.5
  a_max         : 最大线加速度 (m/s²)，默认 1.5
  alpha_max     : 最大角加速度 (rad/s²)，默认 2.0
  dt            : 模拟步长 (s)，默认 0.1
  predict_time  : 轨迹预测时间 (s)，默认 1.5
  v_reso        : 线速度采样分辨率 (m/s)，默认 0.1
  w_reso        : 角速度采样分辨率 (rad/s)，默认 0.1
  safe_radius   : 碰撞检测半径 (m)，默认 0.3
  goal_tolerance: 到达终点容差 (m)，默认 0.5
  max_iter      : 最大导航步数，默认 2000
  w_heading     : 目标朝向权重，默认 1.0
  w_clearance   : 净空权重，默认 1.5
  w_velocity    : 速度权重，默认 0.5

搜索快照格式（type="dwa"）：
  pos       : [x, y, yaw]         当前机器人位姿
  trajs     : [[[x,y],...], ...]   所有候选轨迹（截断，至多 max_traj_vis 条）
  best_traj : [[x,y], ...]         本步最优轨迹
  path_so_far: [[x,y], ...]        已走路径

计算量优化（相比朴素实现）：
  1. 轨迹模拟向量化：利用角速度等差性预计算 yaw 序列，用 cumsum
     一次生成所有 (n_v × n_w) 条轨迹，消除 Python while 循环。
  2. EDT 距离图：规划开始时构建一次全图欧氏距离场（O(N) 时间），
     净空评分退化为单次数组查表，替代原来的 7×7 邻域扫描（49 次查表/点）。
  3. 碰撞检测向量化：将所有轨迹点坐标转为网格索引后，
     用 grid[rows, cols] 批量查表，再用 np.any 短路检测。
  4. 评分向量化：heading / clearance / velocity 三项全部用 numpy
     广播一次计算，scores[~valid] = -inf 后直接 argmax 取最优。
"""
import math
from typing import Optional, Tuple, List

import numpy as np
from scipy.ndimage import distance_transform_edt

from .base_planner import BasePlanner
from common.path import Path, Waypoint
from maps.grid_map import GridMap
from maps.map_base import MapBase


class DWAPlanner(BasePlanner):
    """
    DWA（Dynamic Window Approach）路径规划器

    通过速度空间采样 + 轨迹评分迭代导航，适用于差分驱动机器人。
    """

    _record_interval: int = 1   # 每1步记录一帧，平衡帧数与性能

    def __init__(self, params: dict = None):
        super().__init__(params)
        self.v_max          = self.params.get("v_max",          1.0)
        self.v_min          = self.params.get("v_min",          0.0)
        self.w_max          = self.params.get("w_max",          1.5)
        self.a_max          = self.params.get("a_max",          1.5)
        self.alpha_max      = self.params.get("alpha_max",      6.0)
        self.dt             = self.params.get("dt",             0.1)
        self.predict_time   = self.params.get("predict_time",   1.5)
        self.v_reso         = self.params.get("v_reso",         0.1)
        self.w_reso         = self.params.get("w_reso",         0.1)
        self.safe_radius    = self.params.get("safe_radius",    0.3)
        self.goal_tolerance = self.params.get("goal_tolerance", 0.5)
        self.max_iter       = self.params.get("max_iter",       2000)
        self.w_heading      = self.params.get("w_heading",      1.0)
        self.w_clearance    = self.params.get("w_clearance",    1.5)
        self.w_velocity     = self.params.get("w_velocity",     0.5)
        self.w_angular      = self.params.get("w_angular",      1.0)   # 角速度惩罚
        self.w_progress     = self.params.get("w_progress",     1.5)   # 靠近目标奖励
        self.max_traj_vis   = self.params.get("max_traj_vis",   30)
        # 全局引导路径前视距离（m）
        self.lookahead_dist = self.params.get("lookahead_dist", 2.0)
        # 卡顿检测：连续 stuck_steps 步总位移 < stuck_dist 则触发恢复
        self.stuck_dist     = self.params.get("stuck_dist",     0.2)
        self.stuck_steps    = self.params.get("stuck_steps",    30)
        # 输出路径点最小间距：避免原地抖动写入大量密集点
        self.min_path_step  = self.params.get("min_path_step",  0.15)

        # EDT 距离图缓存（规划开始时构建一次）
        self._dist_map:  Optional[np.ndarray] = None
        self._dist_res:  float = 0.0
        self._dist_ox:   float = 0.0
        self._dist_oy:   float = 0.0
        self._dist_rows: int   = 0
        self._dist_cols: int   = 0

    # ------------------------------------------------------------------
    # 障碍物 EDT 距离图（优化 1：净空评分 O(1) 查表代替 7×7 邻域扫描）
    # ------------------------------------------------------------------

    def _build_dist_map(self, grid_map: GridMap) -> None:
        """规划开始时调用一次，O(N) 构建全图欧氏距离场。"""
        free_mask  = (grid_map.grid == 0).astype(np.uint8)
        dist_cells = distance_transform_edt(free_mask)
        self._dist_map  = (dist_cells * grid_map.resolution).astype(np.float32)
        self._dist_res  = grid_map.resolution
        self._dist_ox   = grid_map.origin[0]
        self._dist_oy   = grid_map.origin[1]
        self._dist_rows = grid_map.rows
        self._dist_cols = grid_map.cols

    # ------------------------------------------------------------------
    # 全局引导路径（A*）+ 前视点
    # ------------------------------------------------------------------

    def _compute_guide_path(
        self,
        start: Tuple[float, float],
        goal:  Tuple[float, float],
        grid_map: GridMap,
    ) -> List[Tuple[float, float]]:
        """用 A* 规划全局引导路径，失败时回退到直线段。"""
        from .astar import AStarPlanner
        try:
            astar = AStarPlanner()
            path  = astar.plan(start, goal, grid_map)
            if path is not None and path.waypoints:
                return [(wp.x, wp.y) for wp in path.waypoints]
        except Exception:
            pass
        return [tuple(start), tuple(goal)]

    def _line_of_sight(
        self, grid_map: GridMap,
        x1: float, y1: float, x2: float, y2: float,
    ) -> bool:
        """检测 (x1,y1)→(x2,y2) 直线段是否无障碍物（前视点用，粗略检测）。"""
        ox, oy = grid_map.origin
        res    = grid_map.resolution
        dist   = math.hypot(x2 - x1, y2 - y1)
        n      = max(2, int(dist / (res * 0.7)))
        for k in range(1, n):
            t  = k / n
            cx = x1 + t * (x2 - x1)
            cy = y1 + t * (y2 - y1)
            col = int((cx - ox) / res)
            row = int((cy - oy) / res)
            if not (0 <= col < grid_map.cols and 0 <= row < grid_map.rows):
                return False
            if grid_map.grid[row, col] != 0:
                return False
        return True

    def _segment_hits_obstacle(
        self, grid_map: GridMap,
        x0: float, y0: float, x1: float, y1: float,
    ) -> bool:
        """
        Supercover DDA：精确遍历线段经过的所有网格格，检测是否碰障碍物。
        与 _line_of_sight 的区别：
          - LOS 用固定间距采样，可能漏掉只擦过角落的障碍格
          - 本函数逐格步进，O(|Δcol| + |Δrow|)，不漏任何格
        用于路径点记录时的转角剪切检测。
        """
        ox, oy = grid_map.origin
        res    = grid_map.resolution

        c0 = int((x0 - ox) / res)
        r0 = int((y0 - oy) / res)
        c1 = int((x1 - ox) / res)
        r1 = int((y1 - oy) / res)

        dc = c1 - c0
        dr = r1 - r0
        step_c = 1 if dc >= 0 else -1
        step_r = 1 if dr >= 0 else -1

        dx = x1 - x0
        dy = y1 - y0

        # t 步进：到达下一个格边界所需的参数 t
        if abs(dx) > 1e-12:
            t_dc   = abs(res / dx)
            next_cx = (c0 + (1 if dc >= 0 else 0)) * res + ox
            t_c    = (next_cx - x0) / dx
        else:
            t_dc = float('inf')
            t_c  = float('inf')

        if abs(dy) > 1e-12:
            t_dr   = abs(res / dy)
            next_ry = (r0 + (1 if dr >= 0 else 0)) * res + oy
            t_r    = (next_ry - y0) / dy
        else:
            t_dr = float('inf')
            t_r  = float('inf')

        c, r = c0, r0
        n_rows = grid_map.rows
        n_cols = grid_map.cols
        # 最多遍历 |dc|+|dr|+2 格，保证有限循环（防止浮点漂移导致终点格永远不精确）
        max_steps = abs(dc) + abs(dr) + 2

        for _ in range(max_steps + 1):
            if 0 <= r < n_rows and 0 <= c < n_cols:
                if grid_map.grid[r, c] != 0:
                    return True
            # 到达终点格
            if c == c1 and r == r1:
                break
            if t_c < t_r:
                c   += step_c
                t_c += t_dc
            elif t_r < t_c:
                r   += step_r
                t_r += t_dr
            else:
                # 同时穿过竖直和水平边界（对角步）
                # 同时检查两个"侧格"，防止漏掉角落障碍
                if (0 <= r + step_r < n_rows and 0 <= c < n_cols
                        and grid_map.grid[r + step_r, c] != 0):
                    return True
                if (0 <= r < n_rows and 0 <= c + step_c < n_cols
                        and grid_map.grid[r, c + step_c] != 0):
                    return True
                c   += step_c
                r   += step_r
                t_c += t_dc
                t_r += t_dr

        return False

    def _lookahead_point(
        self,
        guide_path: List[Tuple[float, float]],
        x: float, y: float,
        path_idx: int,
        grid_map: Optional[GridMap] = None,
    ) -> Tuple[Tuple[float, float], int]:
        """
        返回引导路径上最远可见且不超过 lookahead_dist 的前视点。

        启用视线检测（grid_map 非 None 时）：
          在走廊算弧长的同时，所有未被按照直线過山的路点都候选；
          如果尝试的 lookahead_dist 点被挖，回退到最远处可见路点。
          这应对过走廊的迅道转山问题（lookahead 穿过墙）。
        """
        # 推进 path_idx：跳过已经过的路点
        while path_idx < len(guide_path) - 1:
            if math.hypot(guide_path[path_idx][0] - x,
                          guide_path[path_idx][1] - y) < self.lookahead_dist * 0.5:
                path_idx += 1
            else:
                break

        # 记录最后一个可见的路点（备用）
        last_visible    = guide_path[path_idx]
        last_visible_at = path_idx

        # 沿路径走 lookahead_dist
        dist = 0.0
        for i in range(path_idx, len(guide_path) - 1):
            seg = math.hypot(guide_path[i + 1][0] - guide_path[i][0],
                             guide_path[i + 1][1] - guide_path[i][1])
            if dist + seg >= self.lookahead_dist:
                t  = (self.lookahead_dist - dist) / max(seg, 1e-9)
                lx = guide_path[i][0] + t * (guide_path[i + 1][0] - guide_path[i][0])
                ly = guide_path[i][1] + t * (guide_path[i + 1][1] - guide_path[i][1])
                if grid_map is None or self._line_of_sight(grid_map, x, y, lx, ly):
                    return (lx, ly), path_idx
                # LOS 被阵：回退到最远可见路点
                return last_visible, path_idx
            # 记录可见路点
            if grid_map is None or self._line_of_sight(grid_map, x, y,
                                                        guide_path[i + 1][0],
                                                        guide_path[i + 1][1]):
                last_visible    = guide_path[i + 1]
                last_visible_at = i + 1
            dist += seg
        return guide_path[-1], len(guide_path) - 1

    # ------------------------------------------------------------------
    # 动态窗口计算
    # ------------------------------------------------------------------

    def _dynamic_window(self, v: float, w: float) -> Tuple[float, float, float, float]:
        """根据当前速度和加速度约束计算动态窗口 (v_lo, v_hi, w_lo, w_hi)"""
        v_lo = max(self.v_min,  v - self.a_max     * self.dt)
        v_hi = min(self.v_max,  v + self.a_max     * self.dt)
        w_lo = max(-self.w_max, w - self.alpha_max * self.dt)
        w_hi = min( self.w_max, w + self.alpha_max * self.dt)
        return v_lo, v_hi, w_lo, w_hi

    # ------------------------------------------------------------------
    # 向量化单步 DWA（优化 2/3/4）
    # ------------------------------------------------------------------

    def _dwa_step(
        self,
        x: float, y: float, yaw: float,
        v: float, w: float,
        goal: Tuple[float, float],
        grid_map: GridMap,
        weights: Optional[dict] = None,
    ) -> Tuple[float, float, List, List]:
        """
        全向量化 DWA 单步，消除所有 Python for 循环。

        优化 2 — 轨迹模拟向量化：
          对角速度等差序列，yaw[k] = yaw₀ + w·k·dt（解析式），
          用 numpy cumsum 一次生成所有 (n_v × n_w) 条轨迹的坐标。
          shape: (n_v, n_w, n_steps+1)

        优化 3 — 碰撞检测向量化：
          将轨迹坐标批量转为网格索引，grid[rows, cols] 一次查表，
          np.any(axis=2) 得到 (n_v, n_w) 碰撞掩码。

        优化 4 — 评分向量化：
          heading / clearance / velocity 三项全部 numpy 广播，
          invalid 轨迹赋 -inf，argmax 直接取最优。
          clearance 使用预计算 EDT 距离图，O(1) 查表代替 49 次邻域扫描。
        """
        v_lo, v_hi, w_lo, w_hi = self._dynamic_window(v, w)
        v_samples = np.arange(v_lo, v_hi + self.v_reso * 0.5, self.v_reso)
        w_samples = np.arange(w_lo, w_hi + self.w_reso * 0.5, self.w_reso)

        if len(v_samples) == 0 or len(w_samples) == 0:
            return 0.0, 0.0, [], []

        n_v, n_w = len(v_samples), len(w_samples)
        n_steps  = max(1, int(self.predict_time / self.dt))

        # ── 轨迹模拟（向量化）──────────────────────────────────────────
        # yaw[k] = yaw₀ + w · k · dt，k = 0..n_steps-1
        t_arr   = np.arange(n_steps) * self.dt            # (n_steps,)
        yaw_arr = yaw + w_samples[:, None] * t_arr        # (n_w, n_steps)

        # cumsum(cos/sin) * dt → 各步相对起点的累积位移
        # cum[k] = Σ_{j=0}^{k-1} cos(yaw_j) * dt = position at step k
        cum_cos = np.cumsum(np.cos(yaw_arr), axis=1) * self.dt  # (n_w, n_steps)
        cum_sin = np.cumsum(np.sin(yaw_arr), axis=1) * self.dt  # (n_w, n_steps)

        # 完整轨迹 (n_v, n_w, n_steps+1)
        traj_xs        = np.empty((n_v, n_w, n_steps + 1))
        traj_ys        = np.empty((n_v, n_w, n_steps + 1))
        traj_xs[:, :, 0] = x
        traj_ys[:, :, 0] = y
        # v_samples[:, None, None] × cum_cos[None, :, :] → (n_v, n_w, n_steps)
        traj_xs[:, :, 1:] = x + v_samples[:, None, None] * cum_cos[None, :, :]
        traj_ys[:, :, 1:] = y + v_samples[:, None, None] * cum_sin[None, :, :]

        # ── 碰撞检测（向量化）──────────────────────────────────────────
        ox, oy   = grid_map.origin
        res      = grid_map.resolution
        n_rows   = grid_map.rows
        n_cols   = grid_map.cols

        # 为防止 tunnel effect（dt=0.2s × v_max=1.0 m/s = 0.2m = 2格/步），
        # 额外检测每段轨迹的中点和四分之一点（t=0.25,0.5,0.75），
        # 将盲区从 2 格缩小到 0.5 格，可检测角落擦过障碍。
        mid_xs   = (traj_xs[:, :, :-1] + traj_xs[:, :, 1:]) * 0.5   # (n_v, n_w, n_steps)
        mid_ys   = (traj_ys[:, :, :-1] + traj_ys[:, :, 1:]) * 0.5
        q1_xs    = traj_xs[:, :, :-1] * 0.75 + traj_xs[:, :, 1:] * 0.25
        q1_ys    = traj_ys[:, :, :-1] * 0.75 + traj_ys[:, :, 1:] * 0.25
        q3_xs    = traj_xs[:, :, :-1] * 0.25 + traj_xs[:, :, 1:] * 0.75
        q3_ys    = traj_ys[:, :, :-1] * 0.25 + traj_ys[:, :, 1:] * 0.75
        check_xs = np.concatenate([traj_xs, mid_xs, q1_xs, q3_xs], axis=2)   # (n_v, n_w, 4*n_steps+1)
        check_ys = np.concatenate([traj_ys, mid_ys, q1_ys, q3_ys], axis=2)

        cols_f   = (check_xs - ox) / res
        rows_f   = (check_ys - oy) / res
        oob      = (cols_f < 0) | (cols_f >= n_cols) | (rows_f < 0) | (rows_f >= n_rows)
        cols_i   = np.clip(cols_f.astype(np.int32), 0, n_cols - 1)
        rows_i   = np.clip(rows_f.astype(np.int32), 0, n_rows - 1)

        occupied    = grid_map.grid[rows_i, cols_i] != 0      # (n_v, n_w, 2*n_steps+1)
        valid_mask  = ~np.any(oob | occupied, axis=2)          # (n_v, n_w)

        if not np.any(valid_mask):
            return 0.0, 0.0, [], []

        # ── 净空评分（EDT 查表，含四分之一点）────────────────────────────
        if self._dist_map is not None:
            dist_vals = self._dist_map[rows_i, cols_i].astype(np.float32)  # (n_v, n_w, 4*n_steps+1)
            dist_vals[oob] = 0.0
            min_dists = np.min(dist_vals, axis=2)               # (n_v, n_w)
        else:
            min_dists = np.full((n_v, n_w), self.safe_radius * 3.0, dtype=np.float32)
        # 自适应逃逸时允许降低净空阈值（仍不进入障碍格）
        _sr = (weights.get("safe_radius", self.safe_radius)
               if weights else self.safe_radius)
        clearance_scores = np.minimum(min_dists / max(_sr, 1e-6), 1.0)

        # ── 目标朝向评分（向量化）──────────────────────────────────────
        # 轨迹终点朝向对齐得分：将运动方向指向前视点的轨迹得分高
        gx, gy        = goal
        fx            = traj_xs[:, :, -1]                       # (n_v, n_w)
        fy            = traj_ys[:, :, -1]
        ang_to_goal   = np.arctan2(gy - fy, gx - fx)           # (n_v, n_w)
        final_yaw     = yaw + w_samples[None, :] * self.predict_time  # (1, n_w)
        diff          = ang_to_goal - final_yaw
        diff          = np.abs((diff + math.pi) % (2 * math.pi) - math.pi)
        heading_scores = 1.0 - diff / math.pi

        # ── 速度评分（向量化）──────────────────────────────────────────
        vel_scores = (v_samples / self.v_max if self.v_max > 0
                      else np.zeros(n_v))[:, None]             # (n_v, 1)

        # ── 角速度惩罚（强制抑制输出圆弧轨迹）──────────────────────
        # 角速度越大，轨迹圈子就越小，返回起点附近 → heading 评分虚高
        angular_penalty = (w_samples / self.w_max) ** 2        # (n_w,)
        angular_scores  = -angular_penalty[None, :]             # (1, n_w)

        # ── 进度得分：奖励终点更靠近目标的轨迹─────────────────────
        # 归一化：(d_start - d_end) / d_start，进展越大得分越高
        d_start        = math.hypot(gx - x, gy - y)
        d_end          = np.sqrt((fx - gx) ** 2 + (fy - gy) ** 2)  # (n_v, n_w)
        progress_scores = (d_start - d_end) / max(d_start, 1e-6)   # (n_v, n_w)

        # ── 综合评分 + 最优选取（支持自适应权重传入）────────────────────
        _wh = weights.get("heading",   self.w_heading)   if weights else self.w_heading
        _wc = weights.get("clearance", self.w_clearance) if weights else self.w_clearance
        _wv = weights.get("velocity",  self.w_velocity)  if weights else self.w_velocity
        _wa = weights.get("angular",   self.w_angular)   if weights else self.w_angular
        _wp = weights.get("progress",  self.w_progress)  if weights else self.w_progress
        scores = (_wh * heading_scores
                + _wc * clearance_scores
                + _wv * vel_scores
                + _wa * angular_scores
                + _wp * progress_scores)           # (n_v, n_w)
        scores[~valid_mask] = -np.inf

        flat_best = int(np.argmax(scores))
        vi_best, wi_best = np.unravel_index(flat_best, (n_v, n_w))

        if scores[vi_best, wi_best] == -np.inf:
            return 0.0, 0.0, [], []

        best_v    = float(v_samples[vi_best])
        best_w    = float(w_samples[wi_best])
        best_traj = list(zip(traj_xs[vi_best, wi_best].tolist(),
                             traj_ys[vi_best, wi_best].tolist()))

        # 可视化用：采样合法轨迹（至多 max_traj_vis 条）
        valid_idx = list(zip(*np.where(valid_mask)))
        step_vis  = max(1, len(valid_idx) // self.max_traj_vis)
        vis_trajs = [
            list(zip(traj_xs[iv, iw].tolist(), traj_ys[iv, iw].tolist()))
            for iv, iw in valid_idx[::step_vis]
        ]

        return best_v, best_w, best_traj, vis_trajs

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
            raise TypeError("DWAPlanner 需要 GridMap 类型的地图")

        x, y = float(start[0]), float(start[1])
        gx, gy = float(goal[0]), float(goal[1])

        yaw = math.atan2(gy - y, gx - x)
        v, w = 0.0, 0.0

        # ── 全局引导路径（A*）──────────────────────────────────────────
        print(f"[DWA] 起点 ({x:.2f}, {y:.2f}) → 终点 ({gx:.2f}, {gy:.2f})")
        guide_path = self._compute_guide_path(start, goal, grid_map)
        path_idx   = 0
        print(f"[DWA] 全局引导路径 {len(guide_path)} 点")

        # ── 构建 EDT 距离图（一次性）──────────────────────────────────
        self._build_dist_map(grid_map)

        path_pts: List[Tuple[float, float]] = [(x, y)]
        self._iterations = 0

        # 卡顿检测缓冲区
        stuck_buf: List[Tuple[float, float]] = []
        last_stuck_pos: Optional[Tuple[float, float]] = None
        consec_stuck   = 0                          # 连续在同一区域卡顿次数
        post_escape_steps = 0  # 强制跟随后的激进权重倒计时

        # 目标进度平台期检测（捕获高速原地打转：traveled 大但目标距离不减）
        initial_dist_to_goal = math.hypot(gx - x, gy - y)
        best_dist_ever       = initial_dist_to_goal
        last_progress_step   = 0                    # 上次目标距离有效改善的步数

        for step in range(self.max_iter):
            self._iterations += 1

            dist_to_goal = math.hypot(gx - x, gy - y)
            # 更新最优目标距离记录
            if dist_to_goal < best_dist_ever - 1.0:
                best_dist_ever     = dist_to_goal
                last_progress_step = step
            if dist_to_goal < self.goal_tolerance:
                print(f"[DWA] 第 {step} 步到达终点 (d={dist_to_goal:.3f} m)")
                break

            # ── 卡顿检测 + 原地旋转恢复 ───────────────────────────────
            stuck_buf.append((x, y))
            if len(stuck_buf) > self.stuck_steps:
                stuck_buf.pop(0)
                traveled = sum(
                    math.hypot(stuck_buf[i + 1][0] - stuck_buf[i][0],
                               stuck_buf[i + 1][1] - stuck_buf[i][1])
                    for i in range(len(stuck_buf) - 1)
                )
                if traveled < self.stuck_dist:
                    if (last_stuck_pos is not None
                            and math.hypot(x - last_stuck_pos[0],
                                           y - last_stuck_pos[1]) < 1.5):
                        consec_stuck += 1
                    else:
                        consec_stuck = 1
                    last_stuck_pos = (x, y)

                    if consec_stuck >= 3:
                        # 强制路径追踪：直接沿 A* 路点步进脱困
                        step_sz = grid_map.resolution * 2.0
                        for _ in range(20):
                            if path_idx >= len(guide_path) - 1:
                                break
                            nx, ny = guide_path[path_idx]
                            dx, dy = nx - x, ny - y
                            d = math.hypot(dx, dy)
                            if d < step_sz:
                                path_idx = min(path_idx + 1, len(guide_path) - 1)
                            else:
                                new_x = x + step_sz * dx / d
                                new_y = y + step_sz * dy / d
                                # 验证步骤不穿墙
                                if self._segment_hits_obstacle(
                                        grid_map, x, y, new_x, new_y):
                                    path_idx = min(path_idx + 1, len(guide_path) - 1)
                                    continue
                                x, y = new_x, new_y
                                yaw = math.atan2(dy, dx)
                                # 步进足够大时才写路径点
                                if (not path_pts or
                                        math.hypot(x - path_pts[-1][0],
                                                   y - path_pts[-1][1]) >= self.min_path_step):
                                    path_pts.append((x, y))
                        v, w = 0.1, 0.0
                        stuck_buf.clear()
                        consec_stuck = 0
                        post_escape_steps = 15  # 强制跟随后激进权重持续 15 步
                        continue

                    # 普通恢复：原地旋转（不写路径点）+ 跳过路径索引
                    for _ in range(int(math.pi / (self.w_max * self.dt)) + 1):
                        yaw += self.w_max * self.dt
                        yaw  = (yaw + math.pi) % (2 * math.pi) - math.pi
                        # 原地旋转，x/y 不变，不写路径点
                    v, w = 0.0, 0.0
                    stuck_buf.clear()
                    # 激进推进：跳到路径上距当前位置 > lookahead_dist 的第一个点
                    for new_idx in range(path_idx + 1, len(guide_path)):
                        if math.hypot(guide_path[new_idx][0] - x,
                                      guide_path[new_idx][1] - y) > self.lookahead_dist:
                            path_idx = new_idx
                            break
                    else:
                        path_idx = len(guide_path) - 1
                    continue

            # ── 目标进度平台期检测（高速打转但距目标不减小）──────────
            _plateau_steps = 200   # 连续 200 步（40 s）无 ≥1.0 m 改善
            # 进度比：已接近目标的程度（0 = 未移动，1 = 到达目标）
            _progress_ratio = 1.0 - (dist_to_goal / max(initial_dist_to_goal, 1e-6))
            if (step - last_progress_step >= _plateau_steps
                    and dist_to_goal > self.goal_tolerance * 3
                    and post_escape_steps == 0):
                # 当引导路径接近末端时，从当前位置重规划以绕过障碍盲区
                if path_idx >= len(guide_path) - 15:
                    new_guide = self._compute_guide_path((x, y), goal, grid_map)
                    if new_guide and len(new_guide) > 1:
                        guide_path = new_guide
                        path_idx   = 0
                elif _progress_ratio < 0.5:
                    # 尚未完成 50% 行程且目标进度停滞：全程重规划
                    new_guide = self._compute_guide_path((x, y), goal, grid_map)
                    if new_guide and len(new_guide) > 1:
                        guide_path = new_guide
                        path_idx   = 0
                # 激活激进权重，让 DWA 自主穿越窄道
                stuck_buf.clear()
                consec_stuck = 0
                post_escape_steps = 40  # 长时间激进权重，给 DWA 足够机会通过窄道
                last_progress_step = step   # 重置计时器避免立即重触发

            # ── 计算前视点（视线感知）────────────────────────────────
            local_goal, path_idx = self._lookahead_point(
                guide_path, x, y, path_idx, grid_map
            )

            # ── 自适应权重：强制跟随后防止机器人退回窄通道入口 ─────
            dwa_weights = None
            if post_escape_steps > 0:
                post_escape_steps -= 1
                # 激进权重：降低障碍回避阈値、提升目标导向和进度奖励
                dwa_weights = {
                    "safe_radius": self.safe_radius * 0.4,
                    "progress":    self.w_progress  * 2.5,
                    "heading":     self.w_heading   * 1.5,
                    "angular":     self.w_angular   * 0.2,
                    "velocity":    self.w_velocity,
                    "clearance":   self.w_clearance * 0.5,
                }

            # ── DWA 单步 ──────────────────────────────────────────────
            best_v, best_w, best_traj, all_trajs = self._dwa_step(
                x, y, yaw, v, w, local_goal, grid_map, weights=dwa_weights
            )

            if not best_traj:
                # 无可行轨迹：尝试原地旋转后继续，而非直接失败
                yaw += self.w_max * self.dt
                yaw  = (yaw + math.pi) % (2 * math.pi) - math.pi
                v, w = 0.0, 0.0
                continue

            # ── 推进一个 dt ───────────────────────────────────────────
            new_x = x + best_v * math.cos(yaw) * self.dt
            new_y = y + best_v * math.sin(yaw) * self.dt

            # 用 Supercover DDA 对实际步骤做最终精确碰撞验证
            # （DWA 轨迹抽样可能漏掉极小的角落擦过）
            if self._segment_hits_obstacle(grid_map, x, y, new_x, new_y):
                # 此步穿墙：原地微旋转，下步重新选轨迹
                yaw += self.w_max * self.dt * 0.3
                yaw  = (yaw + math.pi) % (2 * math.pi) - math.pi
                v, w = 0.0, 0.0
                continue

            prev_x, prev_y = x, y       # 保存移动前位置（用于插入转角中间点）
            x, y = new_x, new_y
            yaw += best_w * self.dt
            yaw  = (yaw + math.pi) % (2 * math.pi) - math.pi
            v, w = best_v, best_w

            # 只在位移超过阈值时写路径点，避免微振荡产生回环
            # 但转角处需先插入 prev_x/prev_y，防止"剪角"穿越障碍
            if not path_pts:
                path_pts.append((x, y))
            elif math.hypot(x - path_pts[-1][0],
                            y - path_pts[-1][1]) >= self.min_path_step:
                # 用 Supercover DDA 精确检查新线段是否剪切角落障碍物
                px0, py0 = path_pts[-1]
                seg_clear = not self._segment_hits_obstacle(
                    grid_map, px0, py0, x, y
                )
                if not seg_clear:
                    # 插入转角中间点（当前步起始位置）
                    if (math.hypot(prev_x - px0, prev_y - py0) >= self.min_path_step * 0.3
                            and (prev_x, prev_y) != path_pts[-1]):
                        path_pts.append((prev_x, prev_y))
                path_pts.append((x, y))

            # ── 记录搜索快照 ──────────────────────────────────────────
            if self._should_record(self._iterations):
                self._record_step({
                    "type":        "dwa",
                    "pos":         [x, y, yaw],
                    "trajs":       [list(t) for t in all_trajs],
                    "best_traj":   list(best_traj),
                    "path_so_far": list(path_pts),
                })
        else:
            print(f"[DWA] 达到最大迭代步数 {self.max_iter}, cur: ({x:.2f}, {y:.2f})，未到达终点")
            if math.hypot(gx - x, gy - y) > self.goal_tolerance * 3:
                return None

        # 追加终点
        path_pts.append((gx, gy))

        # ── 后处理：确保所有路径段无障碍穿越 ──────────────────────────
        # 对每段用 Supercover DDA 检测，若穿墙则在中点递归插入，直到所有段清晰
        path_pts = self._fix_path_crossings(path_pts, grid_map)

        waypoints = [Waypoint(x=float(p[0]), y=float(p[1])) for p in path_pts]
        result = Path(waypoints)
        result._compute_yaw()
        print(f"[DWA] 规划成功: {len(waypoints)} 路点")
        return result

    def _fix_path_crossings(
        self,
        pts: List[Tuple[float, float]],
        grid_map: GridMap,
        max_depth: int = 8,
    ) -> List[Tuple[float, float]]:
        """
        递归后处理：对穿越障碍的路径段，在最后一个无障碍中间点处分割。
        最多递归 max_depth 层，防止无限循环。
        """
        if len(pts) < 2:
            return pts
        result: List[Tuple[float, float]] = [pts[0]]
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            if not self._segment_hits_obstacle(grid_map, x0, y0, x1, y1):
                result.append((x1, y1))
                continue
            # 找到段内最后一个无障碍点（二分搜索）
            mid = self._find_last_free_mid(x0, y0, x1, y1, grid_map, max_depth)
            if mid is not None and mid != (x0, y0):
                result.append(mid)
            result.append((x1, y1))
        return result

    def _find_last_free_mid(
        self,
        x0: float, y0: float,
        x1: float, y1: float,
        grid_map: GridMap,
        depth: int,
    ) -> Optional[Tuple[float, float]]:
        """
        二分搜索：在 (x0,y0)→(x1,y1) 上找到距 x0,y0 最远的无障碍点，
        使得 (x0,y0)→该点 的 Supercover DDA 无障碍。
        """
        if depth <= 0:
            return None
        mx = (x0 + x1) * 0.5
        my = (y0 + y1) * 0.5
        if not self._segment_hits_obstacle(grid_map, x0, y0, mx, my):
            # 前半段无障碍，尝试用后半段的起点 (mx,my) 到 (x1,y1)
            better = self._find_last_free_mid(mx, my, x1, y1, grid_map, depth - 1)
            return better if better is not None else (mx, my)
        else:
            # 前半段本身也有障碍，递归缩小
            return self._find_last_free_mid(x0, y0, mx, my, grid_map, depth - 1)
