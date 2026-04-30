"""
web_app/anim_builder.py
动画构建模块 —— 与 Streamlit/UI 完全解耦，纯数据 → Plotly Figure。

公开接口：
  build_walk_animation(result, gm)   → go.Figure  机器人行走动画
  build_search_animation(result, gm) → go.Figure  规划搜索过程动画
  build_both_animations(result, gm)  → (walk_fig, search_fig)  并行构建两者
"""
import math
from concurrent.futures import ThreadPoolExecutor, as_completed

import plotly.graph_objects as go

from maps.obstacle import ObstacleType
from web_app.utils import (
    COLOR_PATH, COLOR_ACTUAL, COLOR_ROBOT, COLOR_OBSTACLE,
    _circle_points, _rect_points,
)

# ────────────────────────────────────────────────────────────────────
# 颜色常量（白底黑字简约）
# ────────────────────────────────────────────────────────────────────
_C_CLOSED   = "#AAAAAA"   # 浅灰  — grid closed set
_C_OPEN     = "#555555"   # 中灰  — grid open set
_C_CURRENT  = "#111111"   # 近黑  — grid current node
_C_JPS_SCAN = "#E0E8FF"   # 极浅蓝 — JPS 跳跃扫描格
_C_JPS_JP   = "#7B9BD6"   # 中蓝   — JPS 跳跃点（closed）
_C_JPS_OPEN = "#3B6AB0"   # 深蓝   — JPS open set
_C_JPS_CUR  = "#1A3A70"   # 暗蓝   — JPS current jump point
_C_NODE     = "#888888"   # 灰    — tree nodes
_C_NEW_NODE = "#333333"   # 深灰  — new node
_C_FINAL    = "#111111"   # 近黑  — final path
_C_BG       = "#F9F9F9"   # 图表纸张背景
# Hybrid A* 专用颜色（与栅格搜索明显区分）
_C_HYBRID_CLOSED  = "#7EB8D4"   # 冷蓝  — hybrid closed set（已探索）
_C_HYBRID_OPEN    = "#F5A623"   # 琥珀橙 — hybrid open set（待扩展前沿）
_C_HYBRID_CURRENT = "#D0021B"   # 鲜红  — hybrid current node（当前扩展节点）


# ════════════════════════════════════════════════════════════════════
# 公开接口
# ════════════════════════════════════════════════════════════════════

def build_both_animations(result: dict, gm):
    """
    并行构建行走动画 + 搜索过程动画，返回 (walk_fig, search_fig)。
    search_fig 在没有 search_steps 时为 None。
    优先获取搜索动画结果，使其能更早播放。
    """
    walk_fig   = None
    search_fig = None

    has_search = bool(result.get("search_steps"))

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_search = pool.submit(build_search_animation, result, gm) if has_search else None
        fut_walk   = pool.submit(build_walk_animation,   result, gm)

        # 先获取搜索动画结果，使其能更早返回供播放
        if fut_search is not None:
            search_fig = fut_search.result()
        walk_fig = fut_walk.result()

    return walk_fig, search_fig


def build_walk_animation(result: dict, gm) -> go.Figure:
    """
    构建带 Play/Pause + 进度条的机器人行走动画。
    静态层：障碍物 + 规划路径 + 起终点
    动态层：已走轨迹 + 机器人圆点 + 朝向箭头
    """
    ox, oy    = gm.origin
    w, h      = gm.width, gm.height
    pad       = max(w, h) * 0.04
    x_range   = [ox - pad, ox + w + pad]
    y_range   = [oy - pad, oy + h + pad]
    arrow_len = max(w, h) * 0.04

    planned   = result.get("planned_path", [])
    actual_xs = result["actual_xs"]
    actual_ys = result["actual_ys"]
    frames_raw = _resample_frames(result, actual_xs, actual_ys)

    static_traces = _make_static_traces(gm, planned)
    n_static      = len(static_traces)

    trail_trace = go.Scatter(
        x=[], y=[], mode="lines",
        line=dict(color=COLOR_ACTUAL, width=2.5),
        name="Actual Path", showlegend=True,
    )
    robot_trace = go.Scatter(
        x=[], y=[], mode="markers",
        marker=dict(symbol="circle", size=13, color=COLOR_ROBOT,
                    line=dict(color="white", width=2)),
        name="Robot", showlegend=True,
    )
    arrow_trace = go.Scatter(
        x=[], y=[], mode="lines",
        line=dict(color=COLOR_ROBOT, width=3),
        showlegend=False,
    )

    anim_frames = _build_walk_frames(
        frames_raw, actual_xs, actual_ys, arrow_len, n_static
    )

    fig = go.Figure(
        data=static_traces + [trail_trace, robot_trace, arrow_trace],
        frames=anim_frames,
    )
    fig.add_shape(
        type="rect", x0=ox, y0=oy, x1=ox + w, y1=oy + h,
        fillcolor="#F5F5F5", line=dict(color="#333333", width=1.5),
        layer="below",
    )

    n_frames  = len(anim_frames)
    frame_dur = max(16, int(result.get("travel_time", 10) * 100 / max(n_frames, 1)))

    fig.update_layout(
        xaxis=dict(range=x_range, fixedrange=True,
                   showgrid=True, gridcolor="#E0E0E0", zeroline=False,
                   tickfont=dict(color="#888888"), constrain="domain"),
        yaxis=dict(range=y_range, fixedrange=True,
                   showgrid=True, gridcolor="#E0E0E0", zeroline=False,
                   tickfont=dict(color="#888888"),
                   scaleanchor="x", scaleratio=1, constrain="domain"),
        height=800, width=800, autosize=False,
        margin=dict(l=40, r=20, t=40, b=40),
        plot_bgcolor="#FFFFFF", paper_bgcolor="#F9F9F9",
        font=dict(color="#555555"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1,
                    font=dict(color="#555555", size=12),
                    bgcolor="rgba(255,255,255,0.9)",
                    bordercolor="#E0E0E0", borderwidth=1),
        updatemenus=[_play_button(frame_dur, label="▶ Play", n_frames=n_frames)],
        sliders=[_slider(n_frames, frame_dur)],
    )
    return fig


def build_search_animation(result: dict, gm) -> go.Figure | None:
    """
    构建规划算法搜索过程动画。
    支持三种算法类型（grid / tree / hybrid），末尾附 N_REVEAL 帧逐步绘制最终路径。
    """
    search_steps = result.get("search_steps", [])
    if not search_steps:
        return None

    step_type = search_steps[0].get("type", "grid")
    planned   = result.get("planned_path", [])

    # 静态层只放障碍物（起终点放最顶层避免被散点遮盖）
    static_traces  = _make_static_traces(gm, [])
    overlay_traces = _make_overlay_traces(gm)

    x_range, y_range = _square_range(gm)
    n_static         = len(static_traces)

    dyn_traces      = _make_dyn_traces(step_type)
    final_path_trace = go.Scatter(
        x=[], y=[], mode="lines",
        line=dict(color=_C_FINAL, width=3),
        name="Final Path", showlegend=True,
    )

    # 构建清空帧（frame "0"）：点击播放时首先渲染此帧清空动态层，
    # 实现"重播前先消失"的效果，同时播放结束后最终路径保持显示。
    clear_frame = _make_clear_frame(step_type, n_static)

    # 搜索帧 + reveal 帧（从索引 1 开始编号）
    search_frames = _build_search_frames(search_steps, step_type, n_static)

    final_xs = [p[0] for p in planned] if planned else []
    final_ys = [p[1] for p in planned] if planned else []
    reveal_frames = _build_reveal_frames(
        search_steps[-1], step_type, final_xs, final_ys, n_static, n_reveal=10
    )

    # 清空帧在最前，其余帧紧随，统一重新编号
    anim_frames = [clear_frame] + search_frames + reveal_frames
    for i, frame in enumerate(anim_frames):
        frame.name = str(i)

    n_total   = len(anim_frames)
    # slider 从 1 开始（跳过清空帧），用户拖动时看到的是真实搜索/路径帧
    n_slider  = n_total - 1

    # 初始显示状态：动态层全空（页面加载时处于空白状态）
    if step_type == "jps":
        init_dyn = [
            go.Scatter(x=[], y=[], mode="markers", name="Scanned"),
            go.Scatter(x=[], y=[], mode="markers", name="Jump Points"),
            go.Scatter(x=[], y=[], mode="markers", name="Open"),
            go.Scatter(x=[], y=[], mode="markers", name="Current"),
            go.Scatter(x=[], y=[], mode="lines",   name="Final Path"),
        ]
    elif step_type == "grid":
        init_dyn = [
            go.Scatter(x=[], y=[], mode="markers", name="Closed"),
            go.Scatter(x=[], y=[], mode="markers", name="Open"),
            go.Scatter(x=[], y=[], mode="markers", name="Current"),
            go.Scatter(x=[], y=[], mode="lines",   name="Final Path"),
        ]
    elif step_type == "hybrid":
        init_dyn = [
            go.Scatter(x=[], y=[], mode="markers", name="Closed"),
            go.Scatter(x=[], y=[], mode="markers", name="Open"),
            go.Scatter(x=[], y=[], mode="markers", name="Current"),
            go.Scatter(x=[], y=[], mode="lines",   name="Final Path"),
        ]
    elif step_type == "tree_bidir":
        init_dyn = [
            go.Scatter(x=[], y=[], mode="lines",   name="Edges A"),
            go.Scatter(x=[], y=[], mode="markers", name="Nodes A"),
            go.Scatter(x=[], y=[], mode="lines",   name="Edges B"),
            go.Scatter(x=[], y=[], mode="markers", name="Nodes B"),
            go.Scatter(x=[], y=[], mode="lines",   name="Final Path"),
        ]
    elif step_type in ("em", "teb"):
        init_dyn = [
            go.Scatter(x=[], y=[], mode="markers",       name="E-step Ref"),
            go.Scatter(x=[], y=[], mode="lines+markers", name="Current Path"),
            go.Scatter(x=[], y=[], mode="lines",         name="Final Path"),
        ]
    elif step_type == "dwa":
        init_dyn = [
            go.Scatter(x=[], y=[], mode="lines",   name="Candidates"),
            go.Scatter(x=[], y=[], mode="lines",   name="Best Traj"),
            go.Scatter(x=[], y=[], mode="markers", name="Robot"),
            go.Scatter(x=[], y=[], mode="lines",   name="Path So Far"),
            go.Scatter(x=[], y=[], mode="lines",   name="Final Path"),
        ]
    else:  # tree
        init_dyn = [
            go.Scatter(x=[], y=[], mode="lines",   name="Edges"),
            go.Scatter(x=[], y=[], mode="markers", name="Nodes"),
            go.Scatter(x=[], y=[], mode="markers", name="New Node"),
            go.Scatter(x=[], y=[], mode="lines",   name="Final Path"),
        ]

    fig = go.Figure(
        data=static_traces + init_dyn + overlay_traces,
        frames=anim_frames,
    )

    # 地图边界
    ox, oy = gm.origin
    w, h   = gm.width, gm.height
    fig.add_shape(
        type="rect", x0=ox, y0=oy, x1=ox + w, y1=oy + h,
        fillcolor="#F5F5F5",
        line=dict(color="#333333", width=1.5),
        layer="below",
    )

    frame_dur  = max(16, 300 // max(n_slider, 1))
    planner    = result.get("planner_name", "").upper()

    fig.update_layout(
        xaxis=dict(range=x_range, fixedrange=True,
                   showgrid=False, zeroline=False,
                   tickfont=dict(color="#888888"),
                   scaleanchor="y", scaleratio=1, constrain="domain"),
        yaxis=dict(range=y_range, fixedrange=True,
                   showgrid=False, zeroline=False,
                   tickfont=dict(color="#888888"), constrain="domain"),
        width=800, height=800, autosize=False,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor=_C_BG, plot_bgcolor="#FFFFFF",
        font=dict(color="#555555"),
        title=dict(
            text=f"🔍 {planner} search process ({n_slider} frames)",
            font=dict(size=14, color="#555555"), x=0.5,
        ),
        legend=dict(bgcolor="rgba(255,255,255,0.9)", font=dict(color="#555555", size=12),
                    bordercolor="#E0E0E0", borderwidth=1),
        updatemenus=[_play_button(frame_dur, label="▶ Play", redraw=True, n_frames=n_total)],
        sliders=[_slider(n_slider, frame_dur, redraw=True,
                         font_color="#888888", prefix="Frame: ",
                         frame_offset=1)],
    )
    return fig


# ════════════════════════════════════════════════════════════════════
# 内部辅助：trace 构建
# ════════════════════════════════════════════════════════════════════

def _make_static_traces(gm, planned_path: list) -> list:
    """障碍物 + 规划路径（可选）+ 起点 + 终点"""
    traces = []

    for obs in gm.obstacles:
        if obs.obs_type == ObstacleType.CIRCLE:
            xs, ys = _circle_points(obs.cx, obs.cy, obs.radius)
        elif obs.obs_type == ObstacleType.RECTANGLE:
            xs, ys = _rect_points(obs.cx, obs.cy, obs.width, obs.height, obs.angle)
        elif obs.obs_type == ObstacleType.POLYGON and len(obs.vertices) >= 3:
            xs = [v[0] for v in obs.vertices] + [obs.vertices[0][0]]
            ys = [v[1] for v in obs.vertices] + [obs.vertices[0][1]]
        else:
            continue
        traces.append(go.Scatter(
            x=xs, y=ys, fill="toself",
            fillcolor=COLOR_OBSTACLE, line=dict(color=COLOR_OBSTACLE),
            mode="lines", showlegend=False, hoverinfo="skip",
        ))

    if planned_path and len(planned_path) > 1:
        traces.append(go.Scatter(
            x=[p[0] for p in planned_path],
            y=[p[1] for p in planned_path],
            mode="lines",
            line=dict(color=COLOR_PATH, width=1.5, dash="dot"),
            name="Planned Path",
        ))

    if gm.start:
        traces.append(go.Scatter(
            x=[gm.start[0]], y=[gm.start[1]],
            mode="markers+text",
            marker=dict(symbol="circle", size=14, color="#111111",
                        line=dict(color="#FFFFFF", width=2)),
            text=["S"], textposition="top right",
            textfont=dict(color="#111111", size=12),
            name="Start",
        ))

    if gm.goal:
        traces.append(go.Scatter(
            x=[gm.goal[0]], y=[gm.goal[1]],
            mode="markers+text",
            marker=dict(symbol="star", size=18, color="#555555",
                        line=dict(color="#FFFFFF", width=1.5)),
            text=["G"], textposition="top right",
            textfont=dict(color="#111111", size=12),
            name="Goal",
        ))

    return traces


def _make_overlay_traces(gm) -> list:
    """始终渲染在最顶层的起点/终点（搜索动画专用，避免被散点遮盖）"""
    traces = []
    if gm.start:
        traces.append(go.Scatter(
            x=[gm.start[0]], y=[gm.start[1]],
            mode="markers+text",
            marker=dict(symbol="circle", size=14, color="#111111",
                        line=dict(color="#FFFFFF", width=2)),
            text=["S"], textposition="top right",
            textfont=dict(color="#111111", size=12),
            name="Start", showlegend=False,
        ))
    if gm.goal:
        traces.append(go.Scatter(
            x=[gm.goal[0]], y=[gm.goal[1]],
            mode="markers+text",
            marker=dict(symbol="star", size=18, color="#555555",
                        line=dict(color="#FFFFFF", width=1.5)),
            text=["G"], textposition="top right",
            textfont=dict(color="#111111", size=12),
            name="Goal", showlegend=False,
        ))
    return traces


def _make_dyn_traces(step_type: str) -> list:
    """根据算法类型返回动态 trace 初始列表"""
    if step_type == "jps":
        return [
            go.Scatter(x=[], y=[], mode="markers",
                       marker=dict(size=2, color=_C_JPS_SCAN, symbol="square"),
                       name="Scanned", showlegend=True),
            go.Scatter(x=[], y=[], mode="markers",
                       marker=dict(size=3, color=_C_JPS_JP, symbol="square"),
                       name="Jump Points", showlegend=True),
            go.Scatter(x=[], y=[], mode="markers",
                       marker=dict(size=3, color=_C_JPS_OPEN, symbol="square"),
                       name="Open", showlegend=True),
            go.Scatter(x=[], y=[], mode="markers",
                       marker=dict(size=5, color=_C_JPS_CUR, symbol="square"),
                       name="Current", showlegend=True),
        ]
    elif step_type == "grid":
        return [
            go.Scatter(x=[], y=[], mode="markers",
                       marker=dict(size=2, color=_C_CLOSED, symbol="square"),
                       name="Closed", showlegend=True),
            go.Scatter(x=[], y=[], mode="markers",
                       marker=dict(size=2, color=_C_OPEN, symbol="square"),
                       name="Open", showlegend=True),
            go.Scatter(x=[], y=[], mode="markers",
                       marker=dict(size=2, color=_C_CURRENT, symbol="square"),
                       name="Current", showlegend=True),
        ]
    elif step_type == "tree_bidir":
        return [
            go.Scatter(x=[], y=[], mode="lines",
                       line=dict(color="#CCCCCC", width=1),
                       name="Edges A", showlegend=False),
            go.Scatter(x=[], y=[], mode="markers",
                       marker=dict(size=2, color="#AAAAAA"),
                       name="Nodes A", showlegend=True),
            go.Scatter(x=[], y=[], mode="lines",
                       line=dict(color="#888888", width=1),
                       name="Edges B", showlegend=False),
            go.Scatter(x=[], y=[], mode="markers",
                       marker=dict(size=2, color="#555555"),
                       name="Nodes B", showlegend=True),
        ]
    elif step_type == "tree":
        return [
            go.Scatter(x=[], y=[], mode="lines",
                       line=dict(color="#BBBBBB", width=1),
                       name="Edges", showlegend=False),
            go.Scatter(x=[], y=[], mode="markers",
                       marker=dict(size=2, color=_C_NODE),
                       name="Nodes", showlegend=True),
            go.Scatter(x=[], y=[], mode="markers",
                       marker=dict(size=8, color=_C_NEW_NODE,
                                   line=dict(color="white", width=1)),
                       name="New Node", showlegend=True),
        ]
    elif step_type in ("em", "teb"):
        return [
            go.Scatter(x=[], y=[], mode="markers",
                       marker=dict(size=5, color="#AAAAAA", symbol="circle"),
                       name="E-step Ref", showlegend=True),
            go.Scatter(x=[], y=[], mode="lines+markers",
                       line=dict(color="#333333", width=2),
                       marker=dict(size=3, color="#555555"),
                       name="Current Path", showlegend=True),
            go.Scatter(x=[], y=[], mode="lines",
                       line=dict(color=_C_FINAL, width=3),
                       name="Final Path", showlegend=True),
        ]
    elif step_type == "dwa":
        return [
            go.Scatter(x=[], y=[], mode="lines",
                       line=dict(color="#CCCCCC", width=1),
                       name="Candidates", showlegend=True),
            go.Scatter(x=[], y=[], mode="lines",
                       line=dict(color="#F5A623", width=2),
                       name="Best Traj", showlegend=True),
            go.Scatter(x=[], y=[], mode="markers",
                       marker=dict(size=10, color="#D0021B", symbol="circle",
                                   line=dict(color="white", width=2)),
                       name="Robot", showlegend=True),
            go.Scatter(x=[], y=[], mode="lines",
                       line=dict(color="#888888", width=2),
                       name="Path So Far", showlegend=True),
            go.Scatter(x=[], y=[], mode="lines",
                       line=dict(color=_C_FINAL, width=3),
                       name="Final Path", showlegend=True),
        ]
    else:  # hybrid
        return [
            go.Scatter(x=[], y=[], mode="markers",
                       marker=dict(size=4, color=_C_HYBRID_CLOSED, symbol="circle"),
                       name="Closed", showlegend=True),
            go.Scatter(x=[], y=[], mode="markers",
                       marker=dict(size=4, color=_C_HYBRID_OPEN, symbol="circle"),
                       name="Open", showlegend=True),
            go.Scatter(x=[], y=[], mode="markers",
                       marker=dict(size=9, color=_C_HYBRID_CURRENT, symbol="circle",
                                   line=dict(color="white", width=1)),
                       name="Current", showlegend=True),
        ]


# ════════════════════════════════════════════════════════════════════
# 内部辅助：帧构建
# ════════════════════════════════════════════════════════════════════

def _resample_frames(result: dict, actual_xs, actual_ys) -> list:
    """从仿真结果中获取动画帧序列，不足时从轨迹重采样"""
    frames_raw = result.get("frames", [])
    if len(frames_raw) >= 2:
        return frames_raw
    step = max(1, len(actual_xs) // 80)
    frames_raw = []
    for i in range(0, len(actual_xs), step):
        yaw = 0.0
        if i > 0:
            yaw = math.atan2(actual_ys[i] - actual_ys[i - 1],
                             actual_xs[i] - actual_xs[i - 1])
        frames_raw.append((actual_xs[i], actual_ys[i], yaw))
    return frames_raw


def _build_walk_frames(frames_raw, actual_xs, actual_ys,
                       arrow_len: float, n_static: int) -> list:
    """构建行走动画的每帧数据"""
    anim_frames = []
    n_total = len(frames_raw)
    n_actual = len(actual_xs)
    for fi, (rx, ry, ryaw) in enumerate(frames_raw):
        trail_end = max(1, int((fi + 1) / n_total * n_actual))
        ax_tip = rx + arrow_len * math.cos(ryaw)
        ay_tip = ry + arrow_len * math.sin(ryaw)
        anim_frames.append(go.Frame(
            data=[
                go.Scatter(x=actual_xs[:trail_end], y=actual_ys[:trail_end]),
                go.Scatter(x=[rx], y=[ry]),
                go.Scatter(x=[rx, ax_tip], y=[ry, ay_tip]),
            ],
            traces=[n_static, n_static + 1, n_static + 2],
            name=str(fi),
        ))
    return anim_frames


def _make_search_frame_data(step: dict, step_type: str) -> list:
    """将单步搜索快照转为帧 data 列表（搜索阶段，Final Path 为空）"""
    if step_type == "jps":
        cur_x, cur_y = step.get("cur_x"), step.get("cur_y")
        return [
            go.Scatter(x=step.get("sx", []), y=step.get("sy", []),
                       mode="markers", name="Scanned",
                       marker=dict(size=2, color=_C_JPS_SCAN, symbol="square")),
            go.Scatter(x=step.get("cx", []), y=step.get("cy", []),
                       mode="markers", name="Jump Points",
                       marker=dict(size=3, color=_C_JPS_JP, symbol="square")),
            go.Scatter(x=step.get("ox", []), y=step.get("oy", []),
                       mode="markers", name="Open",
                       marker=dict(size=3, color=_C_JPS_OPEN, symbol="square")),
            go.Scatter(x=[cur_x] if cur_x is not None else [],
                       y=[cur_y] if cur_y is not None else [],
                       mode="markers", name="Current",
                       marker=dict(size=5, color=_C_JPS_CUR, symbol="square")),
            go.Scatter(x=[], y=[], mode="lines", name="Final Path"),
        ]
    elif step_type == "grid":
        cx, cy   = step.get("cx", []), step.get("cy", [])
        ox, oy   = step.get("ox", []), step.get("oy", [])
        cur_x, cur_y = step.get("cur_x"), step.get("cur_y")
        return [
            go.Scatter(x=cx, y=cy, mode="markers", name="Closed",
                       marker=dict(size=4, color=_C_CLOSED, symbol="square")),
            go.Scatter(x=ox, y=oy, mode="markers", name="Open",
                       marker=dict(size=4, color=_C_OPEN, symbol="square")),
            go.Scatter(x=[cur_x] if cur_x is not None else [],
                       y=[cur_y] if cur_y is not None else [],
                       mode="markers", name="Current",
                       marker=dict(size=4, color=_C_CURRENT, symbol="square")),
            go.Scatter(x=[], y=[], mode="lines", name="Final Path"),
        ]
    elif step_type == "hybrid":
        cx, cy   = step.get("cx", []), step.get("cy", [])
        ox, oy   = step.get("ox", []), step.get("oy", [])
        cur_x, cur_y = step.get("cur_x"), step.get("cur_y")
        return [
            go.Scatter(x=cx, y=cy, mode="markers", name="Closed",
                       marker=dict(size=4, color=_C_HYBRID_CLOSED, symbol="circle")),
            go.Scatter(x=ox, y=oy, mode="markers", name="Open",
                       marker=dict(size=4, color=_C_HYBRID_OPEN, symbol="circle")),
            go.Scatter(x=[cur_x] if cur_x is not None else [],
                       y=[cur_y] if cur_y is not None else [],
                       mode="markers", name="Current",
                       marker=dict(size=6, color=_C_HYBRID_CURRENT, symbol="circle",
                                   line=dict(color="white", width=1))),
            go.Scatter(x=[], y=[], mode="lines", name="Final Path"),
        ]
    elif step_type == "tree_bidir":
        return [
            go.Scatter(x=step.get("ex_a", []), y=step.get("ey_a", []),
                       mode="lines", name="Edges A",
                       line=dict(color="#CCCCCC", width=1)),
            go.Scatter(x=step.get("nx_a", []), y=step.get("ny_a", []),
                       mode="markers", name="Nodes A",
                       marker=dict(size=3, color="#AAAAAA", symbol="circle")),
            go.Scatter(x=step.get("ex_b", []), y=step.get("ey_b", []),
                       mode="lines", name="Edges B",
                       line=dict(color="#888888", width=1)),
            go.Scatter(x=step.get("nx_b", []), y=step.get("ny_b", []),
                       mode="markers", name="Nodes B",
                       marker=dict(size=3, color="#555555", symbol="circle")),
            go.Scatter(x=[], y=[], mode="lines", name="Final Path"),
        ]
    elif step_type in ("em", "teb"):
        return [
            go.Scatter(x=step.get("ref_xs", []), y=step.get("ref_ys", []),
                       mode="markers", name="E-step Ref",
                       marker=dict(size=5, color="#AAAAAA", symbol="circle")),
            go.Scatter(x=step.get("path_xs", []), y=step.get("path_ys", []),
                       mode="lines+markers", name="Current Path",
                       line=dict(color="#333333", width=2),
                       marker=dict(size=3, color="#555555")),
            go.Scatter(x=[], y=[], mode="lines", name="Final Path"),
        ]
    elif step_type == "dwa":
        pos_x = step.get("pos_x")
        pos_y = step.get("pos_y")
        return [
            go.Scatter(x=step.get("traj_xs", []), y=step.get("traj_ys", []),
                       mode="lines", name="Candidates",
                       line=dict(color="#CCCCCC", width=1)),
            go.Scatter(x=step.get("best_xs", []), y=step.get("best_ys", []),
                       mode="lines", name="Best Traj",
                       line=dict(color="#F5A623", width=2)),
            go.Scatter(x=[pos_x] if pos_x is not None else [],
                       y=[pos_y] if pos_y is not None else [],
                       mode="markers", name="Robot",
                       marker=dict(size=10, color="#D0021B", symbol="circle",
                                   line=dict(color="white", width=2))),
            go.Scatter(x=step.get("path_xs", []), y=step.get("path_ys", []),
                       mode="lines", name="Path So Far",
                       line=dict(color="#888888", width=2)),
            go.Scatter(x=[], y=[], mode="lines", name="Final Path"),
        ]
    else:  # tree
        nx, ny   = step.get("nx", []), step.get("ny", [])
        ex, ey   = step.get("ex", []), step.get("ey", [])
        new_x, new_y = step.get("new_x"), step.get("new_y")
        return [
            go.Scatter(x=ex, y=ey, mode="lines", name="Edges",
                       line=dict(color="#BBBBBB", width=1)),
            go.Scatter(x=nx, y=ny, mode="markers", name="Nodes",
                       marker=dict(size=3, color=_C_NODE, symbol="circle")),
            go.Scatter(x=[new_x] if new_x is not None else [],
                       y=[new_y] if new_y is not None else [],
                       mode="markers", name="New Node",
                       marker=dict(size=6, color=_C_NEW_NODE, symbol="circle")),
            go.Scatter(x=[], y=[], mode="lines", name="Final Path"),
        ]


def _build_search_frames(search_steps: list, step_type: str,
                         n_static: int) -> list:
    """构建所有搜索过程帧"""
    frames = []
    for fi, step in enumerate(search_steps):
        frame_data  = _make_search_frame_data(step, step_type)
        dyn_indices = list(range(n_static, n_static + len(frame_data)))
        frames.append(go.Frame(data=frame_data, name=str(fi), traces=dyn_indices))
    return frames


def _make_clear_frame(step_type: str, n_static: int) -> go.Frame:
    """构建清空帧：所有动态 trace 数据置空。
    作为帧列表的第 0 帧，点击播放时首先渲染它，实现'重播先清空'效果。
    """
    if step_type == "jps":
        data = [
            go.Scatter(x=[], y=[], mode="markers", name="Scanned"),
            go.Scatter(x=[], y=[], mode="markers", name="Jump Points"),
            go.Scatter(x=[], y=[], mode="markers", name="Open"),
            go.Scatter(x=[], y=[], mode="markers", name="Current"),
            go.Scatter(x=[], y=[], mode="lines",   name="Final Path"),
        ]
    elif step_type in ("grid", "hybrid"):
        data = [
            go.Scatter(x=[], y=[], mode="markers", name="Closed"),
            go.Scatter(x=[], y=[], mode="markers", name="Open"),
            go.Scatter(x=[], y=[], mode="markers", name="Current"),
            go.Scatter(x=[], y=[], mode="lines",   name="Final Path"),
        ]  # 清空帧不需要颜色，grid/hybrid 共用即可
    elif step_type == "tree_bidir":
        data = [
            go.Scatter(x=[], y=[], mode="lines",   name="Edges A"),
            go.Scatter(x=[], y=[], mode="markers", name="Nodes A"),
            go.Scatter(x=[], y=[], mode="lines",   name="Edges B"),
            go.Scatter(x=[], y=[], mode="markers", name="Nodes B"),
            go.Scatter(x=[], y=[], mode="lines",   name="Final Path"),
        ]
    elif step_type in ("em", "teb"):
        data = [
            go.Scatter(x=[], y=[], mode="markers",       name="E-step Ref"),
            go.Scatter(x=[], y=[], mode="lines+markers", name="Current Path"),
            go.Scatter(x=[], y=[], mode="lines",         name="Final Path"),
        ]
    elif step_type == "dwa":
        data = [
            go.Scatter(x=[], y=[], mode="lines",   name="Candidates"),
            go.Scatter(x=[], y=[], mode="lines",   name="Best Traj"),
            go.Scatter(x=[], y=[], mode="markers", name="Robot"),
            go.Scatter(x=[], y=[], mode="lines",   name="Path So Far"),
            go.Scatter(x=[], y=[], mode="lines",   name="Final Path"),
        ]
    else:  # tree
        data = [
            go.Scatter(x=[], y=[], mode="lines",   name="Edges"),
            go.Scatter(x=[], y=[], mode="markers", name="Nodes"),
            go.Scatter(x=[], y=[], mode="markers", name="New Node"),
            go.Scatter(x=[], y=[], mode="lines",   name="Final Path"),
        ]
    return go.Frame(
        data=data,
        name="clear",
        traces=list(range(n_static, n_static + len(data))),
    )


def _build_reveal_frames(last_step: dict, step_type: str,
                         final_xs: list, final_ys: list,
                         n_static: int, n_reveal: int = 10) -> list:
    """搜索结束后逐步揭示最终路径的帧序列。播放结束后保持最终状态。"""
    frames = []
    n_pts  = len(final_xs)

    for seg_i in range(n_reveal):
        end_idx = max(2, int(n_pts * (seg_i + 1) / n_reveal)) if n_pts > 0 else 0
        seg_xs  = final_xs[:end_idx]
        seg_ys  = final_ys[:end_idx]

        if step_type == "jps":
            seg_data = [
                go.Scatter(x=last_step.get("sx", []), y=last_step.get("sy", []),
                           mode="markers", name="Scanned",
                           marker=dict(size=2, color=_C_JPS_SCAN, symbol="square")),
                go.Scatter(x=last_step.get("cx", []), y=last_step.get("cy", []),
                           mode="markers", name="Jump Points",
                           marker=dict(size=3, color=_C_JPS_JP, symbol="square")),
                go.Scatter(x=last_step.get("ox", []), y=last_step.get("oy", []),
                           mode="markers", name="Open",
                           marker=dict(size=3, color=_C_JPS_OPEN, symbol="square")),
                go.Scatter(
                    x=[last_step.get("cur_x")] if last_step.get("cur_x") is not None else [],
                    y=[last_step.get("cur_y")] if last_step.get("cur_y") is not None else [],
                    mode="markers", name="Current",
                    marker=dict(size=5, color=_C_JPS_CUR, symbol="square")),
                go.Scatter(x=seg_xs, y=seg_ys, mode="lines",
                           line=dict(color=_C_FINAL, width=5), name="Final Path"),
            ]
        elif step_type == "grid":
            seg_data = [
                go.Scatter(x=last_step.get("cx", []), y=last_step.get("cy", []),
                           mode="markers", name="Closed",
                           marker=dict(size=4, color=_C_CLOSED, symbol="square")),
                go.Scatter(x=last_step.get("ox", []), y=last_step.get("oy", []),
                           mode="markers", name="Open",
                           marker=dict(size=4, color=_C_OPEN, symbol="square")),
                go.Scatter(
                    x=[last_step.get("cur_x")] if last_step.get("cur_x") is not None else [],
                    y=[last_step.get("cur_y")] if last_step.get("cur_y") is not None else [],
                    mode="markers", name="Current",
                    marker=dict(size=4, color=_C_CURRENT, symbol="square")),
                go.Scatter(x=seg_xs, y=seg_ys, mode="lines",
                           line=dict(color=_C_FINAL, width=5), name="Final Path"),
            ]
        elif step_type == "hybrid":
            seg_data = [
                go.Scatter(x=last_step.get("cx", []), y=last_step.get("cy", []),
                           mode="markers", name="Closed",
                           marker=dict(size=4, color=_C_HYBRID_CLOSED, symbol="circle")),
                go.Scatter(x=last_step.get("ox", []), y=last_step.get("oy", []),
                           mode="markers", name="Open",
                           marker=dict(size=4, color=_C_HYBRID_OPEN, symbol="circle")),
                go.Scatter(
                    x=[last_step.get("cur_x")] if last_step.get("cur_x") is not None else [],
                    y=[last_step.get("cur_y")] if last_step.get("cur_y") is not None else [],
                    mode="markers", name="Current",
                    marker=dict(size=6, color=_C_HYBRID_CURRENT, symbol="circle",
                                line=dict(color="white", width=1))),
                go.Scatter(x=seg_xs, y=seg_ys, mode="lines",
                           line=dict(color=_C_FINAL, width=5), name="Final Path"),
            ]
        elif step_type == "tree_bidir":
            seg_data = [
                go.Scatter(x=last_step.get("ex_a", []), y=last_step.get("ey_a", []),
                           mode="lines", name="Edges A",
                           line=dict(color="#CCCCCC", width=1)),
                go.Scatter(x=last_step.get("nx_a", []), y=last_step.get("ny_a", []),
                           mode="markers", name="Nodes A",
                           marker=dict(size=3, color="#AAAAAA")),
                go.Scatter(x=last_step.get("ex_b", []), y=last_step.get("ey_b", []),
                           mode="lines", name="Edges B",
                           line=dict(color="#888888", width=1)),
                go.Scatter(x=last_step.get("nx_b", []), y=last_step.get("ny_b", []),
                           mode="markers", name="Nodes B",
                           marker=dict(size=3, color="#555555")),
                go.Scatter(x=seg_xs, y=seg_ys, mode="lines",
                           line=dict(color=_C_FINAL, width=5), name="Final Path"),
            ]
        elif step_type in ("em", "teb"):
            seg_data = [
                go.Scatter(x=last_step.get("ref_xs", []), y=last_step.get("ref_ys", []),
                           mode="markers", name="E-step Ref",
                           marker=dict(size=5, color="#AAAAAA", symbol="circle")),
                go.Scatter(x=last_step.get("path_xs", []), y=last_step.get("path_ys", []),
                           mode="lines+markers", name="Current Path",
                           line=dict(color="#333333", width=2),
                           marker=dict(size=3, color="#555555")),
                go.Scatter(x=seg_xs, y=seg_ys, mode="lines",
                           line=dict(color=_C_FINAL, width=5), name="Final Path"),
            ]
        elif step_type == "dwa":
            px = last_step.get("pos_x")
            py = last_step.get("pos_y")
            seg_data = [
                go.Scatter(x=last_step.get("traj_xs", []), y=last_step.get("traj_ys", []),
                           mode="lines", name="Candidates",
                           line=dict(color="#CCCCCC", width=1)),
                go.Scatter(x=last_step.get("best_xs", []), y=last_step.get("best_ys", []),
                           mode="lines", name="Best Traj",
                           line=dict(color="#F5A623", width=2)),
                go.Scatter(x=[px] if px is not None else [],
                           y=[py] if py is not None else [],
                           mode="markers", name="Robot",
                           marker=dict(size=10, color="#D0021B", symbol="circle",
                                       line=dict(color="white", width=2))),
                go.Scatter(x=last_step.get("path_xs", []), y=last_step.get("path_ys", []),
                           mode="lines", name="Path So Far",
                           line=dict(color="#888888", width=2)),
                go.Scatter(x=seg_xs, y=seg_ys, mode="lines",
                           line=dict(color=_C_FINAL, width=5), name="Final Path"),
            ]
        else:  # tree
            seg_data = [
                go.Scatter(x=last_step.get("ex", []), y=last_step.get("ey", []),
                           mode="lines", name="Edges",
                           line=dict(color="#BBBBBB", width=1)),
                go.Scatter(x=last_step.get("nx", []), y=last_step.get("ny", []),
                           mode="markers", name="Nodes"),
                go.Scatter(
                    x=[last_step.get("new_x")] if last_step.get("new_x") is not None else [],
                    y=[last_step.get("new_y")] if last_step.get("new_y") is not None else [],
                    mode="markers", name="New Node"),
                go.Scatter(x=seg_xs, y=seg_ys, mode="lines",
                           line=dict(color=_C_FINAL, width=5), name="Final Path"),
            ]

        frames.append(go.Frame(
            data=seg_data,
            name=f"reveal_{seg_i}",   # 临时名，调用方会统一重新编号
            traces=list(range(n_static, n_static + len(seg_data))),
        ))

    return frames


# ════════════════════════════════════════════════════════════════════
# 内部辅助：布局组件
# ════════════════════════════════════════════════════════════════════

def _square_range(gm):
    """返回等比例正方形显示范围"""
    ox, oy = gm.origin
    w, h   = gm.width, gm.height
    pad    = max(w, h) * 0.08
    size   = max(w, h) + 2 * pad
    cx, cy = ox + w / 2, oy + h / 2
    return ([cx - size / 2, cx + size / 2],
            [cy - size / 2, cy + size / 2])


def _play_button(frame_dur: int, label: str = "▶ Play",
                 redraw: bool = True, n_frames: int = 0) -> dict:
    # 显式列出所有帧名（含 frame "0" 清空帧），确保每次点播放都从清空帧开始。
    frame_args = [str(i) for i in range(n_frames)] if n_frames > 0 else None
    return dict(
        type="buttons", showactive=False,
        y=1.08, yanchor="top", x=0.0, xanchor="left",
        buttons=[dict(
            label=label,
            method="animate",
            args=[frame_args, {
                "frame": {"duration": frame_dur, "redraw": redraw},
                "fromcurrent": False,
                "mode": "immediate",
                "transition": {"duration": 0, "easing": "linear"},
            }],
        )],
    )


def _slider(n_frames: int, frame_dur: int, redraw: bool = True,
            font_color: str = "black", prefix: str = "Frame: ",
            frame_offset: int = 0) -> dict:
    """构建进度条。frame_offset 用于跳过前 N 个隐藏帧（如清空帧），
    slider 的第 i 步对应全局帧编号 i + frame_offset。"""
    return dict(
        active=0,
        pad={"t": 50},
        currentvalue={"prefix": prefix, "visible": True,
                      "xanchor": "center", "font": {"color": font_color}},
        font=dict(color=font_color),
        steps=[
            dict(method="animate",
                 args=[[str(i + frame_offset)],
                       {"frame": {"duration": frame_dur, "redraw": redraw},
                        "mode": "immediate",
                        "transition": {"duration": 0}}],
                 label=str(i))
            for i in range(n_frames)
        ],
    )
