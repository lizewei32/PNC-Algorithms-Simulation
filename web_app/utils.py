"""
web_app/utils.py
前端公共工具函数：地图绘图、颜色常量等
"""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import math
import json
import plotly.graph_objects as go
from typing import Optional

from maps.grid_map import GridMap
from maps.obstacle import Obstacle, ObstacleType

# ── 配色（白底黑字简约）─────────────────────────────────────────────
COLOR_BG        = "#F5F5F5"   # 地图背景：极浅灰
COLOR_OBSTACLE  = "#2C2B2B"   # 障碍物：深灰黑
COLOR_START     = "#111111"   # 起点：近黑
COLOR_GOAL      = "#F20A0A"   # 终点：中灰
COLOR_PATH      = "#E53935"   # 规划路径：红色虚线
COLOR_ACTUAL    = "#F30B0B"   # 实际轨迹：近黑实线
COLOR_ROBOT     = "#555555"   # 机器人：中灰

DATASETS_DIR = os.path.join(ROOT, "maps", "datasets")

# ── 规划器 & 控制器列表（全局统一管理）────────────────────────────────
ALL_PLANNERS    = [
    "astar",
    "dijkstra",
    "bidirectional_astar",
    "theta_star",
    "jps",
    "rrt",
    "rrt_star",
    "rrt_connect",
    "hybrid_astar",
    "em_planner",
    "teb",
    "dwa",
    "teb_go",
    "voronoi",
]
ALL_CONTROLLERS = ["pure_pursuit", "stanley", "pid", "mpc"]


# ── 地图绘图 ──────────────────────────────────────────────────────────

def _circle_points(cx, cy, r, n=64):
    angles = [2 * math.pi * i / n for i in range(n + 1)]
    xs = [cx + r * math.cos(a) for a in angles]
    ys = [cy + r * math.sin(a) for a in angles]
    return xs, ys


def _rect_points(cx, cy, w, h, angle=0.0):
    corners = [
        (-w / 2, -h / 2), (w / 2, -h / 2),
        (w / 2,  h / 2), (-w / 2,  h / 2),
    ]
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    xs, ys = [], []
    for dx, dy in corners:
        xs.append(cx + dx * cos_a - dy * sin_a)
        ys.append(cy + dx * sin_a + dy * cos_a)
    xs.append(xs[0])
    ys.append(ys[0])
    return xs, ys


def build_map_figure(
    grid_map: GridMap,
    planned_path=None,       # list of (x, y)
    actual_path=None,        # list of (x, y)
    robot_pos=None,          # (x, y, yaw)
    robot_trail=None,        # list of (x, y)
    height_px: int = 560,
    zoomable: bool = True,   # False = 禁止缩放拖拽（编辑器模式）
    poly_preview=None,       # list of (x,y) — 多边形绘制中的临时预览顶点
) -> go.Figure:
    """
    构建地图 Plotly 图形，包含障碍物、起终点、路径、机器人位置
    """
    fig = go.Figure()

    ox, oy = grid_map.origin
    w, h = grid_map.width, grid_map.height

    # 背景（layer="below" 确保在所有 trace 之下）
    fig.add_shape(type="rect", x0=ox, y0=oy, x1=ox + w, y1=oy + h,
                  fillcolor=COLOR_BG, line=dict(color="#333333", width=1.5),
                  layer="below")

    # 障碍物
    for obs in grid_map.obstacles:
        if obs.obs_type == ObstacleType.CIRCLE:
            xs, ys = _circle_points(obs.cx, obs.cy, obs.radius)
            fig.add_trace(go.Scatter(
                x=xs, y=ys, fill="toself",
                fillcolor=COLOR_OBSTACLE, line=dict(color=COLOR_OBSTACLE),
                mode="lines", showlegend=False, hoverinfo="skip",
            ))
        elif obs.obs_type == ObstacleType.RECTANGLE:
            xs, ys = _rect_points(obs.cx, obs.cy, obs.width, obs.height, obs.angle)
            fig.add_trace(go.Scatter(
                x=xs, y=ys, fill="toself",
                fillcolor=COLOR_OBSTACLE, line=dict(color=COLOR_OBSTACLE),
                mode="lines", showlegend=False, hoverinfo="skip",
            ))
        elif obs.obs_type == ObstacleType.POLYGON and len(obs.vertices) >= 3:
            vxs = [v[0] for v in obs.vertices] + [obs.vertices[0][0]]
            vys = [v[1] for v in obs.vertices] + [obs.vertices[0][1]]
            fig.add_trace(go.Scatter(
                x=vxs, y=vys, fill="toself",
                fillcolor=COLOR_OBSTACLE, line=dict(color=COLOR_OBSTACLE),
                mode="lines", showlegend=False, hoverinfo="skip",
            ))

    # 规划路径
    if planned_path and len(planned_path) > 1:
        px = [p[0] for p in planned_path]
        py = [p[1] for p in planned_path]
        path_len = sum(
            math.hypot(px[i+1] - px[i], py[i+1] - py[i])
            for i in range(len(px) - 1)
        )
        fig.add_trace(go.Scatter(
            x=px, y=py, mode="lines",
            line=dict(color=COLOR_PATH, width=2, dash="dot"),
            name=f"Planned Path  {path_len:.2f} m",
        ))

    # 实际轨迹
    if actual_path and len(actual_path) > 1:
        ax_ = [p[0] for p in actual_path]
        ay_ = [p[1] for p in actual_path]
        fig.add_trace(go.Scatter(
            x=ax_, y=ay_, mode="lines",
            line=dict(color=COLOR_ACTUAL, width=2),
            name="Actual Path",
        ))

    # 起点
    if grid_map.start:
        fig.add_trace(go.Scatter(
            x=[grid_map.start[0]], y=[grid_map.start[1]],
            mode="markers+text",
            marker=dict(symbol="circle", size=14, color=COLOR_START,
                        line=dict(color="#FFFFFF", width=2)),
            text=["S"], textposition="top right",
            textfont=dict(color="#111111", size=12),
            name="Start", showlegend=True,
        ))

    # 终点
    if grid_map.goal:
        fig.add_trace(go.Scatter(
            x=[grid_map.goal[0]], y=[grid_map.goal[1]],
            mode="markers+text",
            marker=dict(symbol="star", size=18, color=COLOR_GOAL,
                        line=dict(color="#FFFFFF", width=1)),
            text=["G"], textposition="top right",
            textfont=dict(color="#111111", size=12),
            name="Goal", showlegend=True,
        ))

    # 机器人当前位置（带朝向箭头）
    if robot_pos:
        rx, ry, ryaw = robot_pos
        arrow_len = 0.8
        fig.add_trace(go.Scatter(
            x=[rx], y=[ry], mode="markers",
            marker=dict(symbol="circle", size=12, color=COLOR_ROBOT,
                        line=dict(color="white", width=2)),
            name="Robot", showlegend=True,
        ))
        fig.add_annotation(
            x=rx + arrow_len * math.cos(ryaw),
            y=ry + arrow_len * math.sin(ryaw),
            ax=rx, ay=ry,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=3, arrowsize=1.5,
            arrowwidth=2, arrowcolor=COLOR_ROBOT,
        )

    # 多边形绘制预览（临时顶点连线 + 顶点标记）
    if poly_preview and len(poly_preview) >= 1:
        pvx = [p[0] for p in poly_preview]
        pvy = [p[1] for p in poly_preview]
        # 连线
        fig.add_trace(go.Scatter(
            x=pvx, y=pvy,
            mode="lines+markers",
            line=dict(color="#707070", width=2, dash="dash"),
            marker=dict(size=8, color="#999999", symbol="circle"),
            showlegend=False, hoverinfo="skip", name="poly_preview",
        ))

    dragmode = "pan" if zoomable else False

    # 计算宽高比，固定 height_px，按比例设定 width
    aspect = w / h if h > 0 else 1.0
    # 轴内边距
    pad = max(w, h) * 0.04
    x_range = [ox - pad, ox + w + pad]
    y_range = [oy - pad, oy + h + pad]
    # 让图形像素尺寸匹配地图比例，最宽不超过 900px
    fig_h = height_px
    fig_w = min(900, int(fig_h * aspect))

    fig.update_layout(
        xaxis=dict(
            range=x_range,
            showgrid=True, gridcolor="#E0E0E0", zeroline=False,
            tickfont=dict(color="#888888", size=11),
            fixedrange=not zoomable,
            constrain="domain",
        ),
        yaxis=dict(
            range=y_range,
            showgrid=True, gridcolor="#E0E0E0", zeroline=False,
            tickfont=dict(color="#888888", size=11),
            fixedrange=not zoomable,
            scaleanchor="x",
            scaleratio=1,
            constrain="domain",
        ),
        margin=dict(l=40, r=20, t=30, b=40),
        height=fig_h,
        width=fig_w,
        legend=dict(orientation="h", yanchor="bottom", y=1.01,
                    xanchor="right", x=1,
                    font=dict(color="#555555", size=12),
                    bgcolor="rgba(255,255,255,0.9)",
                    bordercolor="#E0E0E0", borderwidth=1),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#F9F9F9",
        dragmode=dragmode,
        autosize=False,
    )
    return fig


# ── 地图文件工具 ────────────────────────────────────────────────────

def list_map_files() -> list[str]:
    """返回 maps/datasets 下所有地图名（不含扩展名）"""
    if not os.path.isdir(DATASETS_DIR):
        return []
    return sorted(
        f[:-5] for f in os.listdir(DATASETS_DIR) if f.endswith(".json")
    )


def load_map(name: str) -> GridMap:
    path = os.path.join(DATASETS_DIR, f"{name}.json")
    return GridMap.load_from_file(path)


def save_map(grid_map: GridMap, name: str) -> str:
    os.makedirs(DATASETS_DIR, exist_ok=True)
    filepath = os.path.join(DATASETS_DIR, f"{name}.json")
    grid_map.save(filepath)
    return filepath
