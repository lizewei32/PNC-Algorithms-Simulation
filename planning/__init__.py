"""
planning/__init__.py
"""
from .base_planner import BasePlanner
from .astar import AStarPlanner
from .dijkstra import DijkstraPlanner
from .rrt import RRTPlanner
from .rrt_star import RRTStarPlanner
from .hybrid_astar import HybridAStarPlanner
from .bidirectional_astar import BidirectionalAStarPlanner
from .jps import JPSPlanner
from .theta_star import ThetaStarPlanner
from .rrt_connect import RRTConnectPlanner
from .em_planner import EMPlanner
from .teb_planner import TEBPlanner
from .dwa_planner import DWAPlanner
from .teb_go_planner import TEBGOPlanner
from .voronoi_planner import VoronoiPlanner

__all__ = [
    "BasePlanner",
    "AStarPlanner",
    "DijkstraPlanner",
    "RRTPlanner",
    "RRTStarPlanner",
    "HybridAStarPlanner",
    "BidirectionalAStarPlanner",
    "JPSPlanner",
    "ThetaStarPlanner",
    "RRTConnectPlanner",
    "EMPlanner",
    "TEBPlanner",
    "DWAPlanner",
    "TEBGOPlanner",
    "VoronoiPlanner",
]

# 规划器名称 -> 类 映射
PLANNER_REGISTRY = {
    "astar":               AStarPlanner,
    "dijkstra":            DijkstraPlanner,
    "rrt":                 RRTPlanner,
    "rrt_star":            RRTStarPlanner,
    "hybrid_astar":        HybridAStarPlanner,
    "bidirectional_astar": BidirectionalAStarPlanner,
    "jps":                 JPSPlanner,
    "theta_star":          ThetaStarPlanner,
    "rrt_connect":         RRTConnectPlanner,
    "em_planner":          EMPlanner,
    "teb":                 TEBPlanner,
    "dwa":                 DWAPlanner,
    "teb_go":              TEBGOPlanner,
    "voronoi":             VoronoiPlanner,
}


def get_planner(name: str) -> type:
    """根据名称获取规划器类"""
    if name not in PLANNER_REGISTRY:
        raise ValueError(f"未知规划器: {name!r}. 可选: {list(PLANNER_REGISTRY.keys())}")
    return PLANNER_REGISTRY[name]
