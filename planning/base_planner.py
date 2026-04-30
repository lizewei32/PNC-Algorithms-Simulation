# -*- coding: latin-1 -*-
"""
planning/base_planner.py
规划器抽象基类
"""
from abc import ABC, abstractmethod
from typing import Optional, Tuple, List, Dict, Any
import time

from common.path import Path
from maps.map_base import MapBase


class BasePlanner(ABC):
    """
    规划器抽象基类

    子类须实�? _plan() 方法，返回路径或 None（�?�划失败�?

    搜索过程�?视化接口
    -------------------
    �?用方式：调用 plan() 前�?�置 self.record_search = True
    结果存储：self._search_steps —�? List[dict]，每�? dict 为一帧快�?

    不同算法的快照格式（由各算法子类�?充）�?
      网格搜索（A* / Dijkstra）：
        {
          "type": "grid",          # 标识类型
          "current": (col, row),   # 当前扩展节点（栅格坐标）
          "open":    [(c, r), ...], # open set �?的节�?
          "closed":  [(c, r), ...], # closed set �?的节�?
        }

      采样搜索（RRT / RRT*）：
        {
          "type": "tree",
          "new_node": (x, y),       # �?次新加入节点的世界坐�?
          "nodes":    [(x, y), ...],   # 当前树中所有节点（世界坐标�?
        }

      Hybrid A*�?
        {
          "type": "hybrid",
          "current": (x, y, yaw),   # 当前扩展节点（世界坐�? + 朝向�?
          "open":    [(x, y), ...], # open set �?节点的世界坐�?
          "closed":  [(x, y), ...], # closed set �?节点的世界坐�?
        }

    采样策略：每 _record_interval 次迭代记录一帧，无帧数上限。
    每帧内的点数上限由 sim_engine.py 中的 MAX_CLOSED / MAX_OPEN 控制，已确保 Plotly JSON 在 200 MB 以内。
    """

    # ── 可视化配置（子类可覆盖）──────────────────────────────────────
    _record_interval: int = 1      # 每隔多少次迭代记录一帧（子类可覆盖）

    def __init__(self, params: Optional[dict] = None):
        self.params = params or {}
        self._plan_time: float = 0.0        # 上�?��?�划耗时 (s)
        self._iterations: int = 0           # 上�?��?�划�?代�?�数
        self.record_search: bool = False    # �?否�?�录搜索过程（�?�部设置�?
        self._search_steps: List[Dict[str, Any]] = []  # 搜索�?照列�?

    # ------------------------------------------------------------------
    # �?共接�?
    # ------------------------------------------------------------------

    def plan(
        self,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        grid_map: MapBase,
    ) -> Optional[Path]:
        """
        执�?�路径�?�划

        Args:
            start    : 起点世界坐标 (x, y)
            goal     : 终点世界坐标 (x, y)
            grid_map : 地图对象

        Returns:
            Path 对象（成功）�? None（失败）
        """
        self._search_steps = []
        t0 = time.perf_counter()
        path = self._plan(start, goal, grid_map)
        self._plan_time = time.perf_counter() - t0
        return path

    @abstractmethod
    def _plan(
        self,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        grid_map: MapBase,
    ) -> Optional[Path]:
        """子类实现具体规划逻辑"""
        ...

    # ------------------------------------------------------------------
    # 搜索过程记录工具（供子类调用�?
    # ------------------------------------------------------------------

    def _should_record(self, iteration: int) -> bool:
        """判断当前迭代是否需要记录一帧"""
        if not self.record_search:
            return False
        return (iteration % self._record_interval) == 0

    def _record_step(self, frame: Dict[str, Any]) -> None:
        """追加一帧搜索快�?"""
        if self.record_search:
            self._search_steps.append(frame)

    def get_search_steps(self) -> List[Dict[str, Any]]:
        """返回搜索过程�?照列�?（只读�?�图�?"""
        return self._search_steps

    # ------------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------------

    @property
    def plan_time(self) -> float:
        return self._plan_time

    @property
    def name(self) -> str:
        return self.__class__.__name__

    def __repr__(self) -> str:
        return f"{self.name}(params={self.params})"
