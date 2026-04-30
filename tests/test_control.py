"""
tests/test_control.py
控制算法单元测试
"""
import sys
import os
import math
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.robot_state import RobotState
from common.path import Path, Waypoint
from control.pid_controller import PIDController
from control.pure_pursuit import PurePursuitController
from control.stanley import StanleyController


def _make_straight_path(length: float = 10.0, n: int = 20) -> Path:
    """创建一条沿 x 轴的直线路径"""
    xs = [i * length / (n - 1) for i in range(n)]
    ys = [0.0] * n
    return Path.from_xy(xs, ys)


class TestPIDController(unittest.TestCase):
    def setUp(self):
        self.ctrl = PIDController()
        self.path = _make_straight_path()

    def test_returns_command(self):
        state = RobotState(x=0.0, y=0.0, yaw=0.0, v=0.0)
        cmd = self.ctrl.compute(state, self.path)
        self.assertIsNotNone(cmd)

    def test_drives_forward(self):
        """机器人在路径起点应得到正线速度指令"""
        state = RobotState(x=0.0, y=0.0, yaw=0.0, v=0.0)
        cmd = self.ctrl.compute(state, self.path)
        self.assertGreater(cmd.linear_vel, 0.0)

    def test_lateral_offset_correction(self):
        """机器人偏左，应得到正角速度（向右修正）"""
        state = RobotState(x=3.0, y=1.0, yaw=0.0, v=1.0)
        cmd = self.ctrl.compute(state, self.path)
        # 目标在下方（y<0 方向），角速度应为负
        self.assertLess(cmd.angular_vel, 0.0)

    def test_reset(self):
        state = RobotState(x=1.0, y=0.0, yaw=0.0, v=1.0)
        self.ctrl.compute(state, self.path)
        self.ctrl.reset()
        self.assertEqual(self.ctrl._current_target_idx, 0)

    def test_empty_path(self):
        state = RobotState()
        cmd = self.ctrl.compute(state, Path())
        self.assertEqual(cmd.linear_vel, 0.0)
        self.assertEqual(cmd.angular_vel, 0.0)


class TestPurePursuit(unittest.TestCase):
    def setUp(self):
        self.ctrl = PurePursuitController({"target_speed": 1.5, "lookahead_min": 0.5})
        self.path = _make_straight_path()

    def test_returns_target_speed(self):
        state = RobotState(x=0.0, y=0.0, yaw=0.0, v=1.5)
        cmd = self.ctrl.compute(state, self.path)
        self.assertAlmostEqual(cmd.linear_vel, 1.5, places=3)

    def test_lateral_correction(self):
        """偏离路径应产生修正角速度"""
        state = RobotState(x=2.0, y=0.5, yaw=0.0, v=1.5)
        cmd = self.ctrl.compute(state, self.path)
        # 偏上方，应向下修正 (angular_vel < 0)
        self.assertLess(cmd.angular_vel, 0.0)

    def test_empty_path(self):
        state = RobotState()
        cmd = self.ctrl.compute(state, Path())
        self.assertEqual(cmd.linear_vel, 0.0)


class TestStanley(unittest.TestCase):
    def setUp(self):
        self.ctrl = StanleyController({"target_speed": 1.5, "k_gain": 1.0})
        self.path = _make_straight_path()

    def test_zero_error_zero_correction(self):
        """机器人在路径上，转向角应接近 0"""
        state = RobotState(x=3.0, y=0.0, yaw=0.0, v=1.5)
        cmd = self.ctrl.compute(state, self.path)
        self.assertAlmostEqual(cmd.steer_angle, 0.0, delta=0.1)

    def test_lateral_error_produces_steer(self):
        """横向偏差应产生非零转向角"""
        state = RobotState(x=3.0, y=0.8, yaw=0.0, v=1.5)
        cmd = self.ctrl.compute(state, self.path)
        self.assertNotEqual(cmd.steer_angle, 0.0)

    def test_steer_within_bounds(self):
        """转向角不超出最大限制"""
        state = RobotState(x=3.0, y=5.0, yaw=0.0, v=1.5)
        cmd = self.ctrl.compute(state, self.path)
        self.assertLessEqual(abs(cmd.steer_angle), 0.6 + 1e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
