"""
web_app/pages/map_editor_page.py
地图编辑器页面
功能：
  - 加载/新建/保存地图
  - 修改地图尺寸（宽、高）
  - 障碍物直接在地图上绘制：圆形（两次点击：圆心+半径）、多边形（多次点击顶点）
  - 起终点：直接在地图上点击放置，或手动输入坐标
  - 当前绘制模式（圆形/多边形/起点/终点）通过左侧面板切换
"""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import json
import math
import streamlit as st

from maps.grid_map import GridMap
from maps.obstacle import Obstacle, ObstacleType
from web_app.utils import (
    build_map_figure, list_map_files, load_map, save_map, DATASETS_DIR,
)

# ── 绘制模式常量 ─────────────────────────────────────────────────────
MODE_NONE    = "none"      # 无交互
MODE_POLY    = "polygon"   # 点击地图添加多边形顶点
MODE_CIRCLE  = "circle"    # 点击地图绘制圆形障碍物（第1次=圆心，第2次=半径点）
MODE_START   = "start"     # 点击地图设置起点
MODE_GOAL    = "goal"      # 点击地图设置终点


# ── session_state 初始化 ─────────────────────────────────────────────
def _init_state():
    if "editor_map" not in st.session_state:
        st.session_state.editor_map = GridMap(
            width=20.0, height=20.0, resolution=0.1, name="new_map"
        )
    if "editor_msg"         not in st.session_state:
        st.session_state.editor_msg = ""
    if "poly_vertices"      not in st.session_state:
        st.session_state.poly_vertices = []
    if "circle_center"      not in st.session_state:
        st.session_state.circle_center = None   # (cx, cy) 等待第二次点击确定半径
    if "draw_mode"          not in st.session_state:
        st.session_state.draw_mode = MODE_NONE
    if "show_new_map_form"  not in st.session_state:
        st.session_state.show_new_map_form = False
    if "show_resize_form"   not in st.session_state:
        st.session_state.show_resize_form = False


# ═══════════════════════════════════════════════════════════════════════
# 主渲染入口
# ═══════════════════════════════════════════════════════════════════════
def render():
    _init_state()
    st.title("Map Editor")

    # ── Top toolbar ──────────────────────────────────────────────────
    col_sel, col_load, col_new, col_resize, col_save, col_msg = st.columns([2, 1, 1, 1, 1, 3])

    maps = list_map_files()
    with col_sel:
        chosen = st.selectbox(
            "Select Map", ["-- Select --"] + maps,
            key="editor_load_sel", label_visibility="collapsed",
        )
    with col_load:
        if st.button("Load", use_container_width=True):
            if chosen != "-- Select --":
                st.session_state.editor_map = load_map(chosen)
                st.session_state.poly_vertices = []
                st.session_state.draw_mode = MODE_NONE
                st.session_state.editor_msg = f"Loaded: {chosen}"
                st.rerun()
    with col_new:
        if st.button("New", use_container_width=True):
            st.session_state.show_new_map_form = not st.session_state.show_new_map_form
            st.session_state.show_resize_form = False
    with col_resize:
        if st.button("Resize", use_container_width=True):
            st.session_state.show_resize_form = not st.session_state.show_resize_form
            st.session_state.show_new_map_form = False
    with col_save:
        if st.button("Save", use_container_width=True, type="primary"):
            gm = st.session_state.editor_map
            try:
                fp = save_map(gm, gm.name)
                st.session_state.editor_msg = f"Saved: maps/datasets/{gm.name}.json"
            except Exception as e:
                st.session_state.editor_msg = f"Save failed: {e}"
            st.rerun()
    with col_msg:
        if st.session_state.editor_msg:
            msg = st.session_state.editor_msg
            is_err = msg.lower().startswith("save failed") or msg.lower().startswith("error")
            icon   = "✕" if is_err else "✓"
            color  = "#888888" if is_err else "#555555"
            st.markdown(
                f"<div style='"
                f"background:#F0F0F0;border:1px solid #DDDDDD;border-radius:6px;"
                f"padding:8px 14px;font-size:13px;color:{color};"
                f"font-family:Inter,sans-serif;display:flex;align-items:center;gap:8px'>"
                f"<span style='font-weight:500'>{icon}</span>{msg}"
                f"</div>",
                unsafe_allow_html=True,
            )

    # ── New map form ────────────────────────────────────────────────
    if st.session_state.show_new_map_form:
        with st.container(border=True):
            st.markdown("**New Map**")
            c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1, 1])
            nm_name = c1.text_input("Filename (without .json)", value="new_map", key="nm_name", placeholder="Enter map filename...")
            nm_w    = c2.number_input("Width(m)",  value=20.0, min_value=5.0,  max_value=500.0, step=5.0,  key="nm_w")
            nm_h    = c3.number_input("Height(m)",  value=20.0, min_value=5.0,  max_value=500.0, step=5.0,  key="nm_h")
            nm_res  = c4.number_input("Resolution", value=0.1,  min_value=0.05, max_value=1.0,   step=0.05, key="nm_res")
            c5.write(""); c5.write("")
            if c5.button("Create", use_container_width=True):
                nm_name_clean = (nm_name.strip() or "new_map")
                st.session_state.editor_map = GridMap(
                    width=nm_w, height=nm_h, resolution=nm_res,
                    name=nm_name_clean,
                )
                st.session_state.show_new_map_form = False
                st.session_state.poly_vertices = []
                st.session_state.draw_mode = MODE_NONE
                st.session_state.editor_msg = f"Created: {nm_name_clean}"
                st.rerun()

    # ── Resize map form ────────────────────────────────────────────
    if st.session_state.show_resize_form:
        gm = st.session_state.editor_map
        with st.container(border=True):
            st.markdown("**Resize Map** (Existing obstacles preserved, out-of-bounds ones will be cropped)")
            c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
            new_w   = c1.number_input("New Width(m)",   value=float(gm.width),      min_value=5.0,  max_value=500.0, step=5.0,  key="resize_w")
            new_h   = c2.number_input("New Height(m)",   value=float(gm.height),     min_value=5.0,  max_value=500.0, step=5.0,  key="resize_h")
            new_res = c3.number_input("Resolution(m)",   value=float(gm.resolution), min_value=0.05, max_value=1.0,   step=0.05, key="resize_res")
            c4.write(""); c4.write("")
            if c4.button("Apply", use_container_width=True):
                _resize_map(gm, new_w, new_h, new_res)
                st.session_state.show_resize_form = False
                st.session_state.editor_msg = f"Map resized to {new_w}×{new_h} m"
                st.rerun()

    st.markdown("---")

    gm: GridMap = st.session_state.editor_map
    left, right = st.columns([1, 2], gap="large")

    with left:
        _panel_map_info(gm)
        _panel_draw_mode(gm)
        _panel_obstacle_list(gm)

    with right:
        _render_map(gm)


# ═══════════════════════════════════════════════════════════════════════
# 修改地图尺寸（保留已有障碍物，超出部分裁剪）
# ═══════════════════════════════════════════════════════════════════════
def _resize_map(gm: GridMap, new_w: float, new_h: float, new_res: float):
    gm.width      = new_w
    gm.height     = new_h
    gm.resolution = new_res
    kept = []
    for obs in gm.obstacles:
        if obs.obs_type == ObstacleType.CIRCLE:
            if 0 <= obs.cx <= new_w and 0 <= obs.cy <= new_h:
                kept.append(obs)
        elif obs.obs_type == ObstacleType.RECTANGLE:
            if 0 <= obs.cx <= new_w and 0 <= obs.cy <= new_h:
                kept.append(obs)
        elif obs.obs_type == ObstacleType.POLYGON:
            if all(0 <= v[0] <= new_w and 0 <= v[1] <= new_h for v in obs.vertices):
                kept.append(obs)
    gm.obstacles = kept
    if gm.start and (gm.start[0] > new_w or gm.start[1] > new_h):
        gm.start = None
    if gm.goal and (gm.goal[0] > new_w or gm.goal[1] > new_h):
        gm.goal = None


# ═══════════════════════════════════════════════════════════════════════
# 左侧面板子组件
# ═══════════════════════════════════════════════════════════════════════
def _panel_map_info(gm: GridMap):
    with st.expander("Map Info", expanded=True):
        st.caption(
            f"Map Name: **{gm.name}**  |  "
            f"Size: **{gm.width} × {gm.height}** m  |  "
            f"Resolution: **{gm.resolution}** m  |  "
            f"Obstacles: **{len(gm.obstacles)}**"
        )


def _panel_draw_mode(gm: GridMap):
    """Draw mode control panel: click on map to place start/goal/circle/polygon obstacles"""
    with st.expander("Interactive Map Drawing", expanded=True):
        mode = st.session_state.draw_mode

        # ── Obstacle drawing buttons ───────────────────────────────────────────
        st.markdown("**Draw Obstacles**")
        c1, c2 = st.columns(2)
        btn_circle = c1.button(
            "Circle (Drawing)" if mode == MODE_CIRCLE else "Draw Circle",
            use_container_width=True, key="mode_circle_btn",
            type="primary" if mode == MODE_CIRCLE else "secondary",
        )
        btn_poly = c2.button(
            "Polygon (Drawing)" if mode == MODE_POLY else "Draw Polygon",
            use_container_width=True, key="mode_poly_btn",
            type="primary" if mode == MODE_POLY else "secondary",
        )

        if btn_circle:
            new_mode = MODE_NONE if mode == MODE_CIRCLE else MODE_CIRCLE
            st.session_state.draw_mode = new_mode
            st.session_state.circle_center = None
            st.rerun()
        if btn_poly:
            new_mode = MODE_NONE if mode == MODE_POLY else MODE_POLY
            st.session_state.draw_mode = new_mode
            if new_mode == MODE_NONE:
                st.session_state.poly_vertices = []
            st.rerun()

        # Circle drawing prompt and status
        if mode == MODE_CIRCLE:
            if st.session_state.circle_center is None:
                st.info("Step 1: Click map to set circle center")
            else:
                cx0, cy0 = st.session_state.circle_center
                st.info(f"Step 2: Click map to set radius (Center: {cx0:.2f}, {cy0:.2f})")
                if st.button("Reset Center", use_container_width=True):
                    st.session_state.circle_center = None
                    st.rerun()

        # Polygon drawing prompt and vertex management
        if mode == MODE_POLY:
            verts = st.session_state.poly_vertices
            n = len(verts)
            st.info("Click on map to add polygon vertices sequentially (≥3 needed to submit)")
            st.markdown(f"**Vertices Added: {n}**" + ("　Ready to submit" if n >= 3 else "　(Need ≥3)"))
            for i, (vx, vy) in enumerate(verts):
                vc1, vc2 = st.columns([4, 1])
                vc1.caption(f"P{i+1}: ({vx:.2f}, {vy:.2f})")
                if vc2.button("✕", key=f"del_poly_pt_{i}"):
                    st.session_state.poly_vertices.pop(i)
                    st.rerun()

            col_sub, col_clr = st.columns(2)
            if col_sub.button("Submit Polygon", use_container_width=True, disabled=n < 3):
                cx_avg = sum(v[0] for v in verts) / n
                cy_avg = sum(v[1] for v in verts) / n
                gm.add_obstacle(Obstacle(
                    ObstacleType.POLYGON,
                    cx=cx_avg, cy=cy_avg,
                    vertices=[tuple(v) for v in verts],
                ))
                st.session_state.poly_vertices = []
                st.session_state.draw_mode = MODE_NONE
                st.session_state.editor_msg = f"Added polygon obstacle ({n} vertices)"
                st.rerun()
            if col_clr.button("Clear Vertices", use_container_width=True):
                st.session_state.poly_vertices = []
                st.rerun()

        st.markdown("---")

        # ── Start/Goal placement buttons ───────────────────────────────────────────
        st.markdown("**Place Start/Goal**")
        c3, c4 = st.columns(2)
        btn_start = c3.button(
            "Start (Placing)" if mode == MODE_START else "Place Start",
            use_container_width=True, key="mode_start_btn",
            type="primary" if mode == MODE_START else "secondary",
        )
        btn_goal = c4.button(
            "Goal (Placing)" if mode == MODE_GOAL else "Place Goal",
            use_container_width=True, key="mode_goal_btn",
            type="primary" if mode == MODE_GOAL else "secondary",
        )

        if btn_start:
            st.session_state.draw_mode = MODE_NONE if mode == MODE_START else MODE_START
            st.rerun()
        if btn_goal:
            st.session_state.draw_mode = MODE_NONE if mode == MODE_GOAL else MODE_GOAL
            st.rerun()

        if mode == MODE_START:
            st.info("Click anywhere on the right map to place start point")
        elif mode == MODE_GOAL:
            st.info("Click anywhere on the right map to place goal point")

        s_str = f"({gm.start[0]:.2f}, {gm.start[1]:.2f})" if gm.start else "Not set"
        g_str = f"({gm.goal[0]:.2f}, {gm.goal[1]:.2f})"   if gm.goal  else "Not set"
        st.caption(f"Start: **{s_str}**　　Goal: **{g_str}**")

        with st.expander("Manual Fine-tune Start/Goal Coordinates", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Start**")
                sx = st.number_input("S x", value=float(gm.start[0]) if gm.start else 1.0,
                                     min_value=0.0, max_value=float(gm.width), step=0.5, key="s_x")
                sy = st.number_input("S y", value=float(gm.start[1]) if gm.start else 1.0,
                                     min_value=0.0, max_value=float(gm.height), step=0.5, key="s_y")
                if st.button("Set Start", key="btn_set_start", use_container_width=True):
                    gm.start = (sx, sy)
                    st.session_state.editor_msg = f"Start: ({sx:.2f}, {sy:.2f})"
                    st.rerun()
            with c2:
                st.markdown("**Goal**")
                gx = st.number_input("G x", value=float(gm.goal[0]) if gm.goal else float(gm.width) - 2.0,
                                     min_value=0.0, max_value=float(gm.width), step=0.5, key="g_x")
                gy = st.number_input("G y", value=float(gm.goal[1]) if gm.goal else float(gm.height) - 2.0,
                                     min_value=0.0, max_value=float(gm.height), step=0.5, key="g_y")
                if st.button("Set Goal", key="btn_set_goal", use_container_width=True):
                    gm.goal = (gx, gy)
                    st.session_state.editor_msg = f"Goal: ({gx:.2f}, {gy:.2f})"
                    st.rerun()


def _panel_obstacle_list(gm: GridMap):
    with st.expander(f"Obstacle List ({len(gm.obstacles)})", expanded=len(gm.obstacles) > 0):
        if not gm.obstacles:
            st.caption("No obstacles")
            return
        for i, obs in enumerate(gm.obstacles):
            row = st.columns([4, 1])
            if obs.obs_type == ObstacleType.CIRCLE:
                label = f"**#{i+1}** Circle  ({obs.cx:.1f},{obs.cy:.1f}) r={obs.radius:.1f}"
            elif obs.obs_type == ObstacleType.RECTANGLE:
                label = (f"**#{i+1}** Rectangle  ({obs.cx:.1f},{obs.cy:.1f}) "
                         f"{obs.width:.1f}×{obs.height:.1f} ∠{math.degrees(obs.angle):.0f}°")
            else:
                label = f"**#{i+1}** Polygon  {len(obs.vertices)} vertices"
            row[0].markdown(label)
            if row[1].button("Del", key=f"del_obs_{i}"):
                gm.remove_obstacle(i)
                st.session_state.editor_msg = f"Deleted obstacle #{i+1}"
                st.rerun()
        st.markdown("")
        if st.button("Clear All Obstacles", use_container_width=True):
            gm.clear_obstacles()
            st.session_state.editor_msg = "All obstacles cleared"
            st.rerun()




# ═══════════════════════════════════════════════════════════════════════
# 右侧地图渲染 + 点击交互
# ═══════════════════════════════════════════════════════════════════════
def _render_map(gm: GridMap):
    import plotly.graph_objects as go

    mode = st.session_state.draw_mode
    poly_preview = st.session_state.poly_vertices if st.session_state.poly_vertices else None
    interactive = (mode != MODE_NONE)

    fig = build_map_figure(
        gm,
        height_px=620,
        zoomable=True,          # 始终可缩放/拖拽，便于精确点击
        poly_preview=poly_preview,
    )

    # ── 圆心预览：已设置圆心时，在地图上标记圆心位置 ───────────────
    if mode == MODE_CIRCLE and st.session_state.circle_center is not None:
        ccx, ccy = st.session_state.circle_center
        fig.add_trace(go.Scatter(
            x=[ccx], y=[ccy],
            mode="markers+text",
            marker=dict(symbol="circle-open", size=4, color="#1e90ff",
                        line=dict(color="#1e90ff", width=3)),
            text=["圆心"], textposition="top right",
            textfont=dict(color="#1e90ff", size=11),
            showlegend=False, hovertemplate=f"圆心: ({ccx:.2f}, {ccy:.2f})<extra></extra>",
            name="__circle_center__",
        ))

    # ── 交互模式下：叠加透明点击层 ──────────────────────────────────
    # 在地图上铺一层高密度透明散点，捕获用户点击的坐标
    if interactive:
        step = max(0.5, gm.width / 60)   # 网格间距，随地图大小自适应
        import math as _math
        nx = int(gm.width  / step) + 1
        ny = int(gm.height / step) + 1
        xs = [round(i * step, 2) for i in range(nx) for _ in range(ny)]
        ys = [round(j * step, 2) for _ in range(nx) for j in range(ny)]
        fig.add_trace(go.Scatter(
            x=xs, y=ys,
            mode="markers",
            marker=dict(size=18, color="rgba(0,0,0,0)", opacity=0),
            hovertemplate="x=%{x:.2f}  y=%{y:.2f}<extra></extra>",
            showlegend=False,
            name="__click_layer__",
        ))

    mode_labels = {
        MODE_START:  "Click map to place start point (click anywhere on map)",
        MODE_GOAL:   "Click map to place goal point (click anywhere on map)",
        MODE_POLY:   f"Click map to add polygon vertices (Added {len(st.session_state.poly_vertices)}, ≥3 needed to submit)",
        MODE_CIRCLE: "Click map to draw circle (1st click=center, 2nd click=radius point)",
        MODE_NONE:   "",
    }
    if mode_labels[mode]:
        st.info(mode_labels[mode])

    config = {
        "displayModeBar": True,
        "modeBarButtonsToRemove": ["select2d", "lasso2d"],
        "scrollZoom": True,
        "doubleClick": "reset",
    }

    # ── 用 on_select 捕获点击坐标（Streamlit 1.35+）────────────────
    # key 需包含足够的状态信息，确保每次状态变化后图表强制重建，
    # 以便 Streamlit 能正确捕获新的点击坐标。
    _cc = st.session_state.circle_center
    _nv = len(st.session_state.poly_vertices)
    _cc_str = f"{_cc[0]:.2f}_{_cc[1]:.2f}" if _cc else "none"
    _chart_key = f"map_chart_{mode}_cc{_cc_str}_nv{_nv}"
    if interactive:
        event = st.plotly_chart(
            fig,
            use_container_width=True,
            config=config,
            key=_chart_key,
            on_select="rerun",
            selection_mode="points",
        )
        # 解析选中的点坐标
        if event and hasattr(event, "selection"):
            sel = event.selection
            pts = getattr(sel, "points", None) or []
            if pts:
                pt = pts[0]
                # 坐标字段名随 Streamlit 版本不同
                px = pt.get("x") if isinstance(pt, dict) else getattr(pt, "x", None)
                py = pt.get("y") if isinstance(pt, dict) else getattr(pt, "y", None)
                if px is not None and py is not None:
                    cx = max(0.0, min(round(float(px), 2), float(gm.width)))
                    cy = max(0.0, min(round(float(py), 2), float(gm.height)))
                    _handle_click(gm, cx, cy)
    else:
        st.plotly_chart(fig, use_container_width=True, config=config,
                        key="map_chart_view")

    # ── 底部状态栏 ───────────────────────────────────────────────────
    s_str = f"Start S: ({gm.start[0]:.2f}, {gm.start[1]:.2f})" if gm.start else "Start S: Not set"
    g_str = f"Goal G: ({gm.goal[0]:.2f}, {gm.goal[1]:.2f})"   if gm.goal  else "Goal G: Not set"
    poly_hint = (
        f"  |  Polygon drawing: {len(st.session_state.poly_vertices)} vertices"
        if st.session_state.poly_vertices else ""
    )
    circle_hint = (
        f"  |  Circle drawing: Center set ({st.session_state.circle_center[0]:.2f}, {st.session_state.circle_center[1]:.2f})"
        if st.session_state.circle_center else ""
    )
    st.caption(f"{s_str}   |   {g_str}   |   Obstacles: {len(gm.obstacles)}{poly_hint}{circle_hint}")


def _handle_click(gm: GridMap, x: float, y: float):
    """Handle map click events based on current draw mode"""
    mode = st.session_state.draw_mode
    if mode == MODE_START:
        gm.start = (x, y)
        st.session_state.editor_msg = f"Start point set: ({x:.2f}, {y:.2f})"
        st.session_state.draw_mode = MODE_NONE
        st.rerun()
    elif mode == MODE_GOAL:
        gm.goal = (x, y)
        st.session_state.editor_msg = f"Goal point set: ({x:.2f}, {y:.2f})"
        st.session_state.draw_mode = MODE_NONE
        st.rerun()
    elif mode == MODE_POLY:
        st.session_state.poly_vertices.append((x, y))
        st.session_state.editor_msg = f"Added vertex P{len(st.session_state.poly_vertices)}: ({x:.2f}, {y:.2f})"
        st.rerun()
    elif mode == MODE_CIRCLE:
        if st.session_state.circle_center is None:
            # First click: set center
            st.session_state.circle_center = (x, y)
            st.session_state.editor_msg = f"Circle center set: ({x:.2f}, {y:.2f}), click once more to set radius"
            st.rerun()
        else:
            # Second click: calculate radius, add circle obstacle
            cx0, cy0 = st.session_state.circle_center
            r = math.hypot(x - cx0, y - cy0)
            r = max(0.1, round(r, 2))
            gm.add_obstacle(Obstacle(ObstacleType.CIRCLE, cx=cx0, cy=cy0, radius=r))
            st.session_state.circle_center = None
            st.session_state.draw_mode = MODE_NONE
            st.session_state.editor_msg = f"Added circle obstacle: center({cx0:.2f},{cy0:.2f}), radius={r:.2f}"
            st.rerun()

