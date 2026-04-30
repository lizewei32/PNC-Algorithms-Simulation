"""
common/geometry.py
二维几何工具函数
"""
import math
import numpy as np
from typing import Tuple


def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """两点欧氏距离"""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def normalize_angle(angle: float) -> float:
    """将角度归一化到 [-π, π]"""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def angle_between(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """从 p1 指向 p2 的方向角（弧度）"""
    return math.atan2(p2[1] - p1[1], p2[0] - p1[0])


def point_to_line_distance(
    point: Tuple[float, float],
    line_start: Tuple[float, float],
    line_end: Tuple[float, float],
) -> float:
    """
    点到直线（无限延伸）的有符号距离
    正值 = 点在线段前进方向的左侧
    """
    dx = line_end[0] - line_start[0]
    dy = line_end[1] - line_start[1]
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return euclidean_distance(point, line_start)
    # 叉积 / 线段长度
    cross = (dx * (point[1] - line_start[1]) - dy * (point[0] - line_start[0]))
    return cross / length


def closest_point_on_segment(
    point: Tuple[float, float],
    seg_start: Tuple[float, float],
    seg_end: Tuple[float, float],
) -> Tuple[float, float]:
    """返回线段上距离给定点最近的点"""
    ax, ay = seg_start
    bx, by = seg_end
    px, py = point
    dx, dy = bx - ax, by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq < 1e-12:
        return seg_start
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len_sq))
    return (ax + t * dx, ay + t * dy)


def circle_line_intersection(
    cx: float, cy: float, r: float,
    p1: Tuple[float, float], p2: Tuple[float, float],
) -> list:
    """
    求圆与线段的交点列表
    返回 [(x1, y1), ...] 可能为 0、1 或 2 个交点
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    fx = p1[0] - cx
    fy = p1[1] - cy

    a = dx * dx + dy * dy
    b = 2 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - r * r

    discriminant = b * b - 4 * a * c
    if discriminant < 0:
        return []

    discriminant = math.sqrt(discriminant)
    t1 = (-b - discriminant) / (2 * a)
    t2 = (-b + discriminant) / (2 * a)

    results = []
    for t in (t1, t2):
        if 0.0 <= t <= 1.0:
            results.append((p1[0] + t * dx, p1[1] + t * dy))
    return results


def wrap_to_pi(angle: float) -> float:
    """等同于 normalize_angle，别名"""
    return normalize_angle(angle)


def pose_to_matrix(x: float, y: float, yaw: float) -> np.ndarray:
    """位姿转 3x3 齐次变换矩阵"""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([
        [c, -s, x],
        [s,  c, y],
        [0,  0, 1],
    ])
