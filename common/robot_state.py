"""
common/robot_state.py
机器人状态数据结构定义
"""
from dataclasses import dataclass, field
from enum import Enum
import numpy as np


class RobotType(Enum):
    """机器人运动学类型"""
    DIFFERENTIAL = "differential"   # 差分驱动
    ACKERMANN = "ackermann"         # 阿克曼（类汽车）
    OMNI = "omni"                   # 全向轮


@dataclass
class RobotState:
    """
    机器人运动状态

    坐标系：全局坐标系 (右手系)
      x    : 前向位置 (m)
      y    : 左向位置 (m)
      yaw  : 偏航角，与 x 轴正方向夹角 (rad)，范围 [-π, π]
      v    : 线速度 (m/s)
      omega: 角速度 (rad/s)
      steer: 前轮转向角 (rad)（仅 Ackermann 使用）
    """
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    v: float = 0.0
    omega: float = 0.0
    steer: float = 0.0

    def as_array(self) -> np.ndarray:
        """返回状态向量 [x, y, yaw, v]"""
        return np.array([self.x, self.y, self.yaw, self.v])

    def pose(self) -> tuple:
        """返回位姿 (x, y, yaw)"""
        return (self.x, self.y, self.yaw)

    def position(self) -> np.ndarray:
        """返回位置向量"""
        return np.array([self.x, self.y])

    def __repr__(self) -> str:
        return (
            f"RobotState(x={self.x:.3f}, y={self.y:.3f}, "
            f"yaw={np.degrees(self.yaw):.1f}°, v={self.v:.3f} m/s)"
        )


@dataclass
class RobotParams:
    """机器人物理参数"""
    robot_type: RobotType = RobotType.DIFFERENTIAL
    length: float = 0.5
    width: float = 0.4
    wheelbase: float = 0.3
    wheel_radius: float = 0.08
    max_speed: float = 2.0
    min_speed: float = -0.5
    max_accel: float = 1.0
    max_angular_speed: float = 1.5
    max_steer_angle: float = 0.6
    dt: float = 0.05

    @classmethod
    def from_dict(cls, d: dict) -> "RobotParams":
        robot_d = d.get("robot", {})
        return cls(
            robot_type=RobotType(robot_d.get("type", "differential")),
            length=robot_d.get("length", 0.5),
            width=robot_d.get("width", 0.4),
            wheelbase=robot_d.get("wheelbase", 0.3),
            wheel_radius=robot_d.get("wheel_radius", 0.08),
            max_speed=robot_d.get("max_speed", 2.0),
            min_speed=robot_d.get("min_speed", -0.5),
            max_accel=robot_d.get("max_accel", 1.0),
            max_angular_speed=robot_d.get("max_angular_speed", 1.5),
            max_steer_angle=robot_d.get("max_steer_angle", 0.6),
            dt=robot_d.get("dt", 0.05),
        )
