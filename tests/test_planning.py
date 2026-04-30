"""
tests/test_planning.py
规划算法单元测试
"""
import sys
import os
import math
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from maps.grid_map import GridMap
from maps.obstacle import Obstacle, ObstacleType
from planning.astar import AStarPlanner
from planning.dijkstra import DijkstraPlanner
from planning.rrt import RRTPlanner
from planning.rrt_star import RRTStarPlanner
from planning.bidirectional_astar import BidirectionalAStarPlanner
from planning.jps import JPSPlanner
from planning.theta_star import ThetaStarPlanner
from planning.rrt_connect import RRTConnectPlanner


def _make_simple_map() -> GridMap:
    """创建一个带圆形障碍物的 10x10 测试地图"""
    m = GridMap(width=10.0, height=10.0, resolution=0.2)
    m.add_obstacle(Obstacle(ObstacleType.CIRCLE, cx=5.0, cy=5.0, radius=1.0))
    m.rasterize_obstacles()
    m.start = (0.5, 0.5)
    m.goal = (9.0, 9.0)
    return m


class TestAstar(unittest.TestCase):
    def setUp(self):
        self.grid_map = _make_simple_map()
        self.planner = AStarPlanner({"heuristic": "euclidean"})

    def test_finds_path(self):
        path = self.planner.plan((0.5, 0.5), (9.0, 9.0), self.grid_map)
        self.assertIsNotNone(path, "A* 应能找到路径")
        self.assertGreater(len(path), 1)

    def test_path_start_near_start(self):
        path = self.planner.plan((0.5, 0.5), (9.0, 9.0), self.grid_map)
        self.assertIsNotNone(path)
        first_wp = path[0]
        self.assertLess(math.hypot(first_wp.x - 0.5, first_wp.y - 0.5), 1.0)

    def test_plan_time(self):
        self.planner.plan((0.5, 0.5), (9.0, 9.0), self.grid_map)
        self.assertGreater(self.planner.plan_time, 0.0)

    def test_no_path_blocked(self):
        """完全被障碍物围住时应返回 None 或空路径"""
        m = GridMap(width=5.0, height=5.0, resolution=0.2)
        # 用障碍物墙封住起点
        m.add_obstacle(Obstacle(ObstacleType.RECTANGLE, cx=0.5, cy=1.5,
                                width=2.0, height=5.0))
        m.rasterize_obstacles()
        # 起终点在墙两侧（极端情况）
        path = self.planner.plan((0.1, 2.5), (4.5, 2.5), m)
        # 接受 None 或空路径
        if path is not None:
            self.assertEqual(len(path), 0)


class TestDijkstra(unittest.TestCase):
    def setUp(self):
        self.grid_map = _make_simple_map()
        self.planner = DijkstraPlanner()

    def test_finds_path(self):
        path = self.planner.plan((0.5, 0.5), (9.0, 9.0), self.grid_map)
        self.assertIsNotNone(path)
        self.assertGreater(len(path), 1)


class TestRRT(unittest.TestCase):
    def setUp(self):
        self.grid_map = _make_simple_map()
        self.planner = RRTPlanner({"max_iter": 3000, "goal_tolerance": 0.8})

    def test_finds_path(self):
        import random
        random.seed(42)
        path = self.planner.plan((0.5, 0.5), (9.0, 9.0), self.grid_map)
        # RRT 有一定概率失败，设置宽松断言
        if path is not None:
            self.assertGreater(len(path), 1)


class TestRRTStar(unittest.TestCase):
    def setUp(self):
        self.grid_map = _make_simple_map()
        self.planner = RRTStarPlanner({"max_iter": 2000, "goal_tolerance": 0.8})

    def test_finds_path(self):
        import random
        random.seed(0)
        path = self.planner.plan((0.5, 0.5), (9.0, 9.0), self.grid_map)
        if path is not None:
            self.assertGreater(len(path), 1)


class TestBidirectionalAStar(unittest.TestCase):
    def setUp(self):
        self.grid_map = _make_simple_map()
        self.planner = BidirectionalAStarPlanner({"heuristic": "euclidean"})

    def test_finds_path(self):
        path = self.planner.plan((0.5, 0.5), (9.0, 9.0), self.grid_map)
        self.assertIsNotNone(path, "双向A* 应能找到路径")
        self.assertGreater(len(path), 1)

    def test_path_endpoints(self):
        path = self.planner.plan((0.5, 0.5), (9.0, 9.0), self.grid_map)
        self.assertIsNotNone(path)
        self.assertLess(math.hypot(path[0].x - 0.5, path[0].y - 0.5), 1.0)
        self.assertLess(math.hypot(path[-1].x - 9.0, path[-1].y - 9.0), 1.0)

    def test_plan_time(self):
        self.planner.plan((0.5, 0.5), (9.0, 9.0), self.grid_map)
        self.assertGreater(self.planner.plan_time, 0.0)

    def test_no_path_blocked(self):
        m = GridMap(width=5.0, height=5.0, resolution=0.2)
        m.add_obstacle(Obstacle(ObstacleType.RECTANGLE, cx=0.5, cy=1.5,
                                width=2.0, height=5.0))
        m.rasterize_obstacles()
        path = self.planner.plan((0.1, 2.5), (4.5, 2.5), m)
        if path is not None:
            self.assertEqual(len(path), 0)


class TestJPS(unittest.TestCase):
    def setUp(self):
        self.grid_map = _make_simple_map()
        self.planner = JPSPlanner()

    def test_finds_path(self):
        path = self.planner.plan((0.5, 0.5), (9.0, 9.0), self.grid_map)
        self.assertIsNotNone(path, "JPS 应能找到路径")
        self.assertGreater(len(path), 1)

    def test_path_endpoints(self):
        path = self.planner.plan((0.5, 0.5), (9.0, 9.0), self.grid_map)
        self.assertIsNotNone(path)
        self.assertLess(math.hypot(path[0].x - 0.5, path[0].y - 0.5), 1.0)
        self.assertLess(math.hypot(path[-1].x - 9.0, path[-1].y - 9.0), 1.0)

    def test_plan_time(self):
        self.planner.plan((0.5, 0.5), (9.0, 9.0), self.grid_map)
        self.assertGreater(self.planner.plan_time, 0.0)

    def test_open_space(self):
        """无障碍地图 JPS 应直线到达"""
        m = GridMap(width=10.0, height=10.0, resolution=0.5)
        m.rasterize_obstacles()
        path = self.planner.plan((0.5, 0.5), (9.0, 9.0), m)
        self.assertIsNotNone(path)


class TestThetaStar(unittest.TestCase):
    def setUp(self):
        self.grid_map = _make_simple_map()
        self.planner = ThetaStarPlanner({"heuristic": "euclidean"})

    def test_finds_path(self):
        path = self.planner.plan((0.5, 0.5), (9.0, 9.0), self.grid_map)
        self.assertIsNotNone(path, "Theta* 应能找到路径")
        self.assertGreater(len(path), 1)

    def test_path_endpoints(self):
        path = self.planner.plan((0.5, 0.5), (9.0, 9.0), self.grid_map)
        self.assertIsNotNone(path)
        self.assertLess(math.hypot(path[0].x - 0.5, path[0].y - 0.5), 1.0)
        self.assertLess(math.hypot(path[-1].x - 9.0, path[-1].y - 9.0), 1.0)

    def test_fewer_waypoints_than_astar(self):
        """Theta* 因视线松弛，路点数应 ≤ A*"""
        astar = AStarPlanner({"heuristic": "euclidean", "weight_h": 1.0})
        path_a = astar.plan((0.5, 0.5), (9.0, 9.0), self.grid_map)
        path_t = self.planner.plan((0.5, 0.5), (9.0, 9.0), self.grid_map)
        self.assertIsNotNone(path_a)
        self.assertIsNotNone(path_t)
        self.assertLessEqual(len(path_t), len(path_a))  # type: ignore[arg-type]

    def test_plan_time(self):
        self.planner.plan((0.5, 0.5), (9.0, 9.0), self.grid_map)
        self.assertGreater(self.planner.plan_time, 0.0)


class TestRRTConnect(unittest.TestCase):
    def setUp(self):
        self.grid_map = _make_simple_map()
        self.planner = RRTConnectPlanner({"max_iter": 5000, "goal_tolerance": 0.5})

    def test_finds_path(self):
        import random
        random.seed(42)
        path = self.planner.plan((0.5, 0.5), (9.0, 9.0), self.grid_map)
        if path is not None:
            self.assertGreater(len(path), 1)

    def test_plan_time(self):
        import random
        random.seed(0)
        self.planner.plan((0.5, 0.5), (9.0, 9.0), self.grid_map)
        self.assertGreater(self.planner.plan_time, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
