"""
common/transforms.py
坐标变换工具（全局坐标系 <-> 机器人局部坐标系）
"""
import math
import numpy as np
from typing import Tuple


def rotate_point(
    x: float, y: float, angle: float
) -> Tuple[float, float]:
    """将点 (x, y) 绕原点旋转 angle 弧度"""
    c, s = math.cos(angle), math.sin(angle)
    return (c * x - s * y, s * x + c * y)


def global_to_local(
    gx: float, gy: float,
    robot_x: float, robot_y: float, robot_yaw: float,
) -> Tuple[float, float]:
    """
    将全局坐标系中的点转换到机器人局部坐标系
    机器人位姿: (robot_x, robot_y, robot_yaw)
    """
    dx = gx - robot_x
    dy = gy - robot_y
    c, s = math.cos(-robot_yaw), math.sin(-robot_yaw)
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    return (lx, ly)


def local_to_global(
    lx: float, ly: float,
    robot_x: float, robot_y: float, robot_yaw: float,
) -> Tuple[float, float]:
    """
    将机器人局部坐标系中的点转换到全局坐标系
    """
    c, s = math.cos(robot_yaw), math.sin(robot_yaw)
    gx = c * lx - s * ly + robot_x
    gy = s * lx + c * ly + robot_y
    return (gx, gy)


def transform_path_to_local(
    path_xs: np.ndarray, path_ys: np.ndarray,
    robot_x: float, robot_y: float, robot_yaw: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """批量将路径点转换到机器人局部坐标系"""
    dx = path_xs - robot_x
    dy = path_ys - robot_y
    c, s = math.cos(-robot_yaw), math.sin(-robot_yaw)
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    return lx, ly
