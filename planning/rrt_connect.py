"""
planning/rrt_connect.py
RRT-Connect 双向快速扩展随机树路径规划算法

RRT-Connect 由 Kuffner & LaValle (2000) 提出，在标准 RRT 基础上：
  1. 同时从起点和终点各维护一棵树（Ta、Tb）
  2. 每轮先将一棵树向随机点扩展，再让另一棵树向新节点"贴路连接"（Connect）
  3. 两棵树相遇即成功，收敛速度远快于单向 RRT

Connect 策略：
  反复执行 Steer，直到到达目标点或遇到障碍（Trapped）

搜索快照格式（type="tree_bidir"）：
  new_nodes_a : [(x, y), ...]  Ta 本批次新增节点
  new_edges_a : [(px, py, cx, cy), ...]  Ta 本批次新增边
  new_nodes_b : [(x, y), ...]  Tb 本批次新增节点
  new_edges_b : [(px, py, cx, cy), ...]  Tb 本批次新增边
"""
import math
import random
from typing import Optional, Tuple, List

from .base_planner import BasePlanner
from common.path import Path, Waypoint
from maps.map_base import MapBase


# ──────────────────────────────────────────────────────────────────────
# 节点定义
# ──────────────────────────────────────────────────────────────────────

class _Node:
    __slots__ = ("x", "y", "parent", "cost")

    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y
        self.parent: Optional["_Node"] = None
        self.cost: float = 0.0


# ──────────────────────────────────────────────────────────────────────
# RRT-Connect Planner
# ──────────────────────────────────────────────────────────────────────

class RRTConnectPlanner(BasePlanner):
    """
    RRT-Connect 双向 RRT 算法

    参数
    ----
    max_iter        : 最大迭代次数（默认 5000）
    step_size       : 单步扩展距离（默认 0.5）
    goal_tolerance  : 到达终点的容忍距离（默认 0.3）
    n_check         : 碰撞检测插值点数（默认 5）
    """

    _record_interval: int = 10

    def __init__(self, params: Optional[dict] = None):
        super().__init__(params)
        self.max_iter       = self.params.get("max_iter", 5000)
        self.step_size      = self.params.get("step_size", 0.5)
        self.goal_tolerance = self.params.get("goal_tolerance", 0.3)
        self.n_check        = self.params.get("n_check", 5)

    # ------------------------------------------------------------------
    # 基础工具
    # ------------------------------------------------------------------

    @staticmethod
    def _nearest(nodes: List[_Node], x: float, y: float) -> _Node:
        return min(nodes, key=lambda n: math.hypot(n.x - x, n.y - y))

    def _steer(self, from_node: _Node, tx: float, ty: float) -> _Node:
        """从 from_node 向 (tx, ty) 移动最多 step_size，返回新节点（未设 parent）"""
        dx, dy = tx - from_node.x, ty - from_node.y
        dist = math.hypot(dx, dy)
        if dist < 1e-9:
            new_node = _Node(from_node.x, from_node.y)
        else:
            ratio = min(self.step_size / dist, 1.0)
            new_node = _Node(
                from_node.x + dx * ratio,
                from_node.y + dy * ratio,
            )
        new_node.parent = from_node
        new_node.cost = from_node.cost + math.hypot(
            new_node.x - from_node.x, new_node.y - from_node.y
        )
        return new_node

    def _collision_free(
        self, a: _Node, b: _Node, grid_map: MapBase
    ) -> bool:
        for i in range(self.n_check + 1):
            t = i / self.n_check
            x = a.x + t * (b.x - a.x)
            y = a.y + t * (b.y - a.y)
            if grid_map.is_collision(x, y):
                return False
        return True

    def _random_sample(self, grid_map: MapBase) -> Tuple[float, float]:
        rx = random.uniform(grid_map.origin[0], grid_map.origin[0] + grid_map.width)
        ry = random.uniform(grid_map.origin[1], grid_map.origin[1] + grid_map.height)
        return (rx, ry)

    # ------------------------------------------------------------------
    # Extend / Connect
    # ------------------------------------------------------------------

    # 返回状态常量
    _REACHED  = "reached"
    _ADVANCED = "advanced"
    _TRAPPED  = "trapped"

    def _extend(
        self,
        tree: List[_Node],
        tx: float, ty: float,
        grid_map: MapBase,
    ) -> Tuple[str, Optional[_Node]]:
        """
        向 (tx, ty) 扩展一步。
        返回 (状态, 新节点)：
          REACHED  — 已到达目标邻域
          ADVANCED — 新增了一个节点但未到达
          TRAPPED  — 无法扩展
        """
        nearest  = self._nearest(tree, tx, ty)
        new_node = self._steer(nearest, tx, ty)
        if self._collision_free(nearest, new_node, grid_map):
            tree.append(new_node)
            dist = math.hypot(new_node.x - tx, new_node.y - ty)
            if dist <= self.step_size * 0.01 or dist < 1e-3:
                return self._REACHED, new_node
            return self._ADVANCED, new_node
        return self._TRAPPED, None

    def _connect(
        self,
        tree: List[_Node],
        tx: float, ty: float,
        grid_map: MapBase,
    ) -> Tuple[str, Optional[_Node]]:
        """
        反复 Extend 直到 REACHED 或 TRAPPED。
        返回 (最终状态, 最后新增节点)。
        """
        status, node = self._extend(tree, tx, ty, grid_map)
        while status == self._ADVANCED:
            status, node = self._extend(tree, tx, ty, grid_map)
        return status, node

    # ------------------------------------------------------------------
    # 主搜索
    # ------------------------------------------------------------------

    def _plan(
        self,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        grid_map: MapBase,
    ) -> Optional[Path]:
        ta: List[_Node] = [_Node(*start)]   # 起点树
        tb: List[_Node] = [_Node(*goal)]    # 终点树

        # 用 id() 记住哪棵树是起点树/终点树，交换 ta/tb 后仍能正确归属
        start_tree = ta
        goal_tree  = tb
        pending_nodes: dict = {id(start_tree): [], id(goal_tree): []}
        pending_edges: dict = {id(start_tree): [], id(goal_tree): []}

        self._iterations = 0

        def _collect(tree: List[_Node], new_nodes: List[_Node]) -> None:
            """将 new_nodes 中的节点和其父边收集到对应的 pending 队列"""
            tid = id(tree)
            for n in new_nodes:
                pending_nodes[tid].append((n.x, n.y))
                if n.parent:
                    pending_edges[tid].append((
                        n.parent.x, n.parent.y, n.x, n.y,
                    ))

        def _flush() -> None:
            sid, gid = id(start_tree), id(goal_tree)
            self._record_step({
                "type":        "tree_bidir",
                "new_nodes_a": list(pending_nodes[sid]),
                "new_edges_a": list(pending_edges[sid]),
                "new_nodes_b": list(pending_nodes[gid]),
                "new_edges_b": list(pending_edges[gid]),
            })
            for lst in pending_nodes.values():
                lst.clear()
            for lst in pending_edges.values():
                lst.clear()

        for _ in range(self.max_iter):
            self._iterations += 1

            # 1. 随机采样
            rx, ry = self._random_sample(grid_map)

            # 2. Ta 向随机点扩展一步
            status_a, node_a = self._extend(ta, rx, ry, grid_map)
            if node_a:
                _collect(ta, [node_a])

            # 3. Tb 向 Ta 新节点贴路连接
            if status_a != self._TRAPPED and node_a is not None:
                len_before = len(tb)
                status_b, node_b = self._connect(tb, node_a.x, node_a.y, grid_map)
                _collect(tb, tb[len_before:])

                # 两树相遇
                if status_b == self._REACHED and node_b is not None:
                    _flush()  # 无论采样间隔，成功时总记录一帧
                    print(f"[RRT-Connect] 规划成功 (迭代 {self._iterations} 次)")
                    return self._merge_path(node_a, node_b)

            # 4. 交换两棵树（保持两树轮流扩展，平衡生长）
            ta, tb = tb, ta

            # 记录快照
            if self._should_record(self._iterations):
                _flush()

        print(f"[RRT-Connect] 规划失败，超过最大迭代次数 {self.max_iter}")
        return None

    # ------------------------------------------------------------------
    # 路径合并与提取
    # ------------------------------------------------------------------

    def _extract_to_root(self, node: _Node) -> List[_Node]:
        """从节点回溯到根，返回从根到节点的列表"""
        path = []
        cur = node
        while cur is not None:
            path.append(cur)
            cur = cur.parent
        path.reverse()
        return path

    def _merge_path(self, node_a: _Node, node_b: _Node) -> Path:
        """
        node_a 属于 Ta（起点侧），node_b 属于 Tb（终点侧）。
        两段路径在相遇点拼接：
          root_a → ... → node_a → node_b → ... → root_b
        由于 Tb 是从终点生长的，root_b 就是终点，需要反转。
        """
        path_a = self._extract_to_root(node_a)   # start → node_a
        path_b = self._extract_to_root(node_b)   # goal  → node_b（反向）
        path_b.reverse()                          # node_b → goal

        combined = path_a + path_b
        waypoints = [Waypoint(x=n.x, y=n.y) for n in combined]
        path = Path(waypoints)
        path._compute_yaw()
        print(f"[RRT-Connect] 路径长度: {len(waypoints)} 路点")
        return path
