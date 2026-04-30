"""
planning/hybrid_astar.py
Hybrid A* 路径规划算法

考虑车辆运动学约束，生成平滑、可执行的路径。
适用于 Ackermann 类型机器人（类汽车）。
"""
import heapq
import math
from typing import Optional, Tuple, Dict, List

import numpy as np

from .base_planner import BasePlanner
from common.path import Path, Waypoint
from common.geometry import normalize_angle
from maps.map_base import MapBase
from maps.grid_map import GridMap


# ══════════════════════════════════════════════════════════════════════
# Reeds-Shepp 距离计算（用作 Hybrid A* 启发式）
# ══════════════════════════════════════════════════════════════════════
#
# 涵盖 3 种基本路径族（LSL, LSR, LRL）× 4 种对称变换
# （原始 / 时间翻转 / 反射 / 时间翻转+反射），共 12 种路径类型。
# 以此作为 admissible 下界启发函数。
#
# 参考：Reeds & Shepp (1990)；Laumond (1998) ch.3；
#       Atsushi Sakai – PythonRobotics（MIT License）

def _rs_mod2pi(x: float) -> float:
    """归一化到 [0, 2π)"""
    v = math.fmod(x, 2.0 * math.pi)
    return v + 2.0 * math.pi if v < 0.0 else v


def _rs_lsl(x: float, y: float, phi: float) -> float:
    """L+S+L+ 路径归一化长度（转弯半径=1）"""
    r = math.hypot(x - math.sin(phi), y - 1.0 + math.cos(phi))
    t = _rs_mod2pi(math.atan2(y - 1.0 + math.cos(phi), x - math.sin(phi)))
    v = _rs_mod2pi(phi - t)
    return t + r + v


def _rs_lsr(x: float, y: float, phi: float) -> float:
    """L+S+R+ 路径归一化长度（转弯半径=1）"""
    r_sq = (x + math.sin(phi)) ** 2 + (y - 1.0 - math.cos(phi)) ** 2
    if r_sq < 4.0:
        return float("inf")
    u = math.sqrt(r_sq - 4.0)
    theta = math.atan2(y - 1.0 - math.cos(phi), x + math.sin(phi))
    t = _rs_mod2pi(theta - math.atan2(2.0, u))
    v = _rs_mod2pi(t - phi)
    return t + u + v


def _rs_lrl(x: float, y: float, phi: float) -> float:
    """L+R-L+ 路径归一化长度（转弯半径=1）"""
    r = math.hypot(x - math.sin(phi), y - 1.0 + math.cos(phi))
    if r > 4.0:
        return float("inf")
    u = -2.0 * math.asin(r / 4.0)          # ∈ (-π, 0]
    theta = math.atan2(y - 1.0 + math.cos(phi), x - math.sin(phi))
    t = _rs_mod2pi(
        theta
        - math.atan2(math.cos(u / 2.0), math.sin(u / 2.0) + 1.0)
        + math.pi / 2.0
    )
    v = _rs_mod2pi(phi - t + u)
    if t < 0.0 or u > 0.0:
        return float("inf")
    return t + abs(u) + v


def _rs_distance(
    sx: float, sy: float, syaw: float,
    gx: float, gy: float, gyaw: float,
    min_radius: float,
) -> float:
    """
    计算两位姿间的最短 Reeds-Shepp 路径长度（世界坐标，单位 m）。

    对 (x, y, phi) 施加 4 种对称变换（原始 / 时间翻转 / 反射 /
    时间翻转+反射），覆盖 LSL, RSR, LSR, RSL, LRL, RLR 等 12 种路径类型。
    """
    dx = gx - sx
    dy = gy - sy
    c, s = math.cos(syaw), math.sin(syaw)
    # 将目标变换到起点局部坐标系，并归一化
    x   = (dx * c + dy * s) / min_radius
    y   = (-dx * s + dy * c) / min_radius
    phi = normalize_angle(gyaw - syaw)

    best = float("inf")
    # 4 种对称变换：原始 / 时间翻转 / 反射 / 时间翻转+反射
    for xi, yi, phii in (
        ( x,  y,  phi),   # 原始
        (-x,  y, -phi),   # 时间翻转
        ( x, -y, -phi),   # 反射
        (-x, -y,  phi),   # 时间翻转 + 反射
    ):
        for fn in (_rs_lsl, _rs_lsr, _rs_lrl):
            best = min(best, fn(xi, yi, phii))

    return best * min_radius


class _HybridNode:
    __slots__ = ("x", "y", "yaw", "direction", "steer", "cost", "hcost", "parent")

    def __init__(
        self,
        x: float, y: float, yaw: float,
        direction: int = 1,   # 1: 前进, -1: 后退
        steer: float = 0.0,
        cost: float = 0.0,
        hcost: float = 0.0,
        parent: Optional["_HybridNode"] = None,
    ):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.direction = direction
        self.steer = steer
        self.cost = cost
        self.hcost = hcost
        self.parent = parent

    def __lt__(self, other: "_HybridNode") -> bool:
        return (self.cost + self.hcost) < (other.cost + other.hcost)


class HybridAStarPlanner(BasePlanner):
    """
    Hybrid A* 算法

    离散化 (x, y, yaw) 状态，使用车辆运动学模型扩展节点，
    结合 A* 启发函数引导搜索方向。

    搜索快照格式（type="hybrid"）：
      current : (x, y, yaw) 当前扩展节点的世界坐标和朝向
      open    : [(x, y), ...] open heap 中节点的世界坐标
      closed  : [(x, y), ...] closed set 中节点的世界坐标
    """

    _record_interval: int = 5

    def __init__(self, params: dict = None):
        super().__init__(params)
        self.step_size = self.params.get("step_size", 0.8)
        self.n_steer = self.params.get("n_steer", 7)
        self.h_cost_weight = self.params.get("h_cost_weight", 1.0)
        self.gear_cost = self.params.get("gear_cost", 5.0)
        self.steer_cost = self.params.get("steer_cost", 0.1)
        self.steer_change_cost = self.params.get("steer_change_cost", 0.5)
        self.max_steer = self.params.get("max_steer", 0.6)   # rad
        self.wheelbase = self.params.get("wheelbase", 0.3)   # m
        # 状态空间离散精度
        self.xy_resolution = self.params.get("xy_resolution", 0.5)
        self.yaw_resolution = self.params.get("yaw_resolution", math.radians(5))
        # Reeds-Shepp 启发式：最小转弯半径
        self._min_radius = self.wheelbase / math.tan(self.max_steer)
        # 障碍物感知启发函数距离场（每次 plan 时从终点预计算一次）
        self._holonomic_dist: Optional[np.ndarray] = None
        self._holo_grid_map: Optional[GridMap] = None

    # ------------------------------------------------------------------
    # 障碍物感知启发函数（holonomic-with-obstacles heuristic）
    # ------------------------------------------------------------------

    def _precompute_holonomic(self, gx: float, gy: float, grid_map: GridMap) -> None:
        """
        从终点出发在 2D 栅格图上做 Dijkstra，得到每个栅格到终点
        的最短绕障路径长度（单位 m）。

        这是 Hybrid A* 最有效的 admissible 启发函数：
        它考虑了障碍物形状，比纯 Euclidean 紧得多，
        可将搜索节点数减少 5-10×。
        """
        n_rows = grid_map.rows
        n_cols = grid_map.cols
        gc, gr  = grid_map.world_to_grid(gx, gy)
        res     = grid_map.resolution

        dist = np.full((n_rows, n_cols), np.inf, dtype=np.float32)
        if not grid_map._in_grid(gc, gr):
            self._holonomic_dist = dist
            self._holo_grid_map  = grid_map
            return

        dist[gr, gc] = 0.0
        heap = [(0.0, gc, gr)]

        while heap:
            d, c, r = heapq.heappop(heap)
            if d > dist[r, c]:
                continue
            for dc, dr, step_cost in grid_map._DIRECTIONS_8:
                nc, nr = c + dc, r + dr
                if grid_map._in_grid(nc, nr) and grid_map.is_free_grid(nc, nr):
                    nd = d + step_cost * res
                    if nd < dist[nr, nc]:
                        dist[nr, nc] = nd
                        heapq.heappush(heap, (nd, nc, nr))

        self._holonomic_dist = dist
        self._holo_grid_map  = grid_map

    # ------------------------------------------------------------------

    def _state_key(self, x: float, y: float, yaw: float) -> Tuple[int, int, int]:
        return (
            round(x / self.xy_resolution),
            round(y / self.xy_resolution),
            round(yaw / self.yaw_resolution),
        )

    def _heuristic(
        self,
        x: float, y: float, yaw: float,
        gx: float, gy: float,
    ) -> float:
        """
        障碍物感知启发函数（holonomic-with-obstacles heuristic）。

        从预计算的 Dijkstra 距离场中查表，得到当前栅格到终点的
        最短绕障路径长度。这是比 Euclidean 紧得多的 admissible 下界：
        考虑了障碍物形状，大幅减少需要展开的节点数。
        回退：若距离场不可用或栅格越界，使用 Euclidean 距离。
        """
        if self._holonomic_dist is not None and self._holo_grid_map is not None:
            c, r = self._holo_grid_map.world_to_grid(x, y)
            if self._holo_grid_map._in_grid(c, r):
                h = float(self._holonomic_dist[r, c])
                if h < np.inf:
                    return self.h_cost_weight * h
        return self.h_cost_weight * math.hypot(gx - x, gy - y)

    def _kinematic_step_checked(
        self, node: "_HybridNode", steer: float, direction: int,
        grid_map: GridMap, n_check: int = 8
    ) -> "Optional[_HybridNode]":
        """
        沿运动学弧段做多步积分，同步检测碰撞并返回终点节点。

        与旧版 _kinematic_step + _arc_collision_free 分离方案的区别：
        - 旧版两套积分的终点不同：_kinematic_step 用单步欧拉，
          _arc_collision_free 用多步积分 —— 导致通过碰撞检测的弧段
          对应的 nnode.x/y 仍可能落在障碍物内（大转角时尤为明显）。
        - 新版：一套 n_check 步积分同时承担碰撞检测和终点计算，
          终点坐标即最后一个被检测且确认无碰的弧段末端，完全一致。
        """
        x, y, yaw = node.x, node.y, node.yaw
        sub = self.step_size / n_check
        for _ in range(n_check):
            x   += direction * sub * math.cos(yaw)
            y   += direction * sub * math.sin(yaw)
            yaw  = normalize_angle(
                yaw + direction * sub * math.tan(steer) / self.wheelbase
            )
            # 使用栅格检测：与可视化及其他规划器一致，
            # 包含 rasterize_obstacles 时施加的安全裕量膨胀区。
            # MapBase.is_collision 仅检测原始几何体，不含安全裕量，
            # 会导致节点落入膨胀区后在可视化中出现"穿越障碍物"。
            c, r = grid_map.world_to_grid(x, y)
            if not grid_map._in_grid(c, r) or not grid_map.is_free_grid(c, r):
                return None

        # 代价计算
        step_cost = self.step_size
        if direction != node.direction:
            step_cost += self.gear_cost
        step_cost += self.steer_cost * abs(steer)
        step_cost += self.steer_change_cost * abs(steer - node.steer)

        return _HybridNode(
            x=x, y=y, yaw=yaw,
            direction=direction, steer=steer,
            cost=node.cost + step_cost,
            parent=node,
        )

    def _plan(
        self,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        grid_map: MapBase,
    ) -> Optional[Path]:
        sx, sy = start
        gx, gy = goal
        syaw = 0.0

        start_node = _HybridNode(sx, sy, syaw)

        # 预计算障碍物感知启发函数距离场（从终点做一次 Dijkstra）
        self._precompute_holonomic(gx, gy, grid_map)

        start_node.hcost = self._heuristic(sx, sy, syaw, gx, gy)

        open_heap: List[_HybridNode] = [start_node]
        closed_set: Dict[Tuple[int, int, int], _HybridNode] = {}
        open_dict: Dict[Tuple[int, int, int], float] = {
            self._state_key(sx, sy, syaw): 0.0
        }

        steers = np.linspace(-self.max_steer, self.max_steer, self.n_steer)
        directions = [1, -1]

        goal_tolerance = self.params.get("goal_tolerance", 1.0)
        self._iterations = 0
        pending_closed: list = []

        while open_heap:
            self._iterations += 1
            cur = heapq.heappop(open_heap)
            key = self._state_key(cur.x, cur.y, cur.yaw)

            # 双重过滤：① 已在 closed；② 堆中有更优版本（lazy deletion 残留）
            if key in closed_set:
                continue
            if cur.cost > open_dict.get(key, float("inf")):
                continue
            closed_set[key] = cur
            pending_closed.append((cur.x, cur.y))

            # 记录搜索过程快照（增量批量）
            if self._should_record(self._iterations):
                self._record_step({
                    "type":             "hybrid",
                    "new_closed_batch": list(pending_closed),
                    "current":          (cur.x, cur.y, cur.yaw),
                    "open":             [(n.x, n.y) for n in open_heap],
                })
                pending_closed.clear()

            # 到达目标判断（仅检查位置，不限制终点朝向）
            if math.hypot(cur.x - gx, cur.y - gy) <= goal_tolerance:
                print(f"[HybridA*] 规划成功 (迭代 {self._iterations} 次)")
                return self._extract_path(cur)

            for d in directions:
                for steer in steers:
                    nnode = self._kinematic_step_checked(cur, steer, d, grid_map)
                    if nnode is None:
                        continue
                    nkey = self._state_key(nnode.x, nnode.y, nnode.yaw)
                    if nkey in closed_set:
                        continue
                    if nnode.cost < open_dict.get(nkey, float("inf")):
                        open_dict[nkey] = nnode.cost
                        nnode.hcost = self._heuristic(nnode.x, nnode.y, nnode.yaw, gx, gy)
                        heapq.heappush(open_heap, nnode)

        print(f"[HybridA*] 规划失败 (迭代 {self._iterations} 次)")
        return None

    def _extract_path(self, end_node: _HybridNode) -> Path:
        waypoints = []
        node = end_node
        while node is not None:
            waypoints.append(Waypoint(x=node.x, y=node.y, yaw=node.yaw))
            node = node.parent
        waypoints.reverse()
        return Path(waypoints)
