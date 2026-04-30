"""
web_app/pages/simulation_page.py
仿真验证页面 —— 纯 UI 层，动画构建委托给 web_app.anim_builder。
"""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from web_app.utils import build_map_figure, list_map_files, load_map, ALL_PLANNERS, ALL_CONTROLLERS
from web_app.sim_engine import run_simulation_headless
from web_app.anim_builder import build_both_animations

PLANNERS    = ALL_PLANNERS
CONTROLLERS = ALL_CONTROLLERS

# ══════════════════════════════════════════════════════════════════════
# session state
# ══════════════════════════════════════════════════════════════════════
_STATE_DEFAULTS = {
    "sim_result":      None,
    "sim_map":         None,
    "sim_anim":        None,   # 行走动画 Figure
    "sim_search_anim": None,   # 搜索过程动画 Figure
}

def _init_state():
    for k, v in _STATE_DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v

def _clear_result():
    for k in _STATE_DEFAULTS:
        st.session_state[k] = None


# ══════════════════════════════════════════════════════════════════════
# 主渲染入口
# ══════════════════════════════════════════════════════════════════════
def render():
    _init_state()
    st.title("Simulation Validation")

    map_names = list_map_files()
    if not map_names:
        st.error("No maps found. Please create and save a map in the Map Editor first.")
        return

    map_name, planner_name, controller_name, max_steps, goal_tolerance, run_btn = \
        _render_config_bar(map_names)

    if run_btn:
        _run_simulation(map_name, planner_name, controller_name,
                        max_steps, goal_tolerance)
        return   # st.rerun() 在 _run_simulation 内部调用

    _render_result_area(map_name)


# ══════════════════════════════════════════════════════════════════════
# 配置栏
# ══════════════════════════════════════════════════════════════════════
def _render_config_bar(map_names: list):
    """Render top configuration bar, return all config values + run button state"""
    with st.container(border=True):
        c1, c2, c3, c4, c5, c6 = st.columns([2, 2, 2, 1, 1, 1])
        map_name        = c1.selectbox("Map",    map_names,   key="sim_map_sel")
        planner_name    = c2.selectbox("Planner", PLANNERS,    key="sim_planner")
        controller_name = c3.selectbox("Controller", CONTROLLERS, key="sim_ctrl")
        max_steps       = c4.number_input("Max Steps", value=2000, min_value=200,
                                          max_value=10000, step=200, key="sim_maxsteps")
        goal_tolerance  = c5.number_input("Tolerance(m)",  value=0.5,  min_value=0.1,
                                          max_value=2.0, step=0.1, key="sim_tol")
        c6.write(""); c6.write("")
        run_btn = c6.button("Run", type="primary",
                            use_container_width=True, key="sim_run")
    return map_name, planner_name, controller_name, max_steps, goal_tolerance, run_btn


# ══════════════════════════════════════════════════════════════════════
# 仿真运行
# ══════════════════════════════════════════════════════════════════════
def _run_simulation(map_name, planner_name, controller_name,
                    max_steps, goal_tolerance):
    """Execute simulation → build animations in parallel → write to session_state → rerun"""
    try:
        gm = load_map(map_name)
    except Exception as e:
        st.error(f"Map loading failed: {e}")
        return

    # Simulation progress bar
    progress_bar = st.progress(0, text="Simulation running...")
    def _progress(step, total):
        progress_bar.progress(min(step / total, 0.99), text=f"Steps: {step}/{total}")

    with st.spinner("Planning & simulating, please wait..."):
        result = run_simulation_headless(
            planner_name    = planner_name,
            controller_name = controller_name,
            grid_map        = gm,
            max_steps       = int(max_steps),
            goal_tolerance  = float(goal_tolerance),
            progress_cb     = _progress,
        )
    progress_bar.empty()

    if result.get("error_msg"):
        st.error(f"Simulation failed: {result['error_msg']}")
        return

    result.update(map_name=map_name, planner_name=planner_name,
                  controller_name=controller_name)
    st.session_state.sim_result = result
    st.session_state.sim_map    = gm

    # Build walk animation + search animation in parallel
    n_search = len(result.get("search_steps", []))
    spinner_msg = (
        f"Building animations (search + walk {n_search} frames), please wait..."
        if n_search > 0 else "Building walk animation..."
    )
    with st.spinner(spinner_msg):
        walk_fig, search_fig = build_both_animations(result, gm)

    st.session_state.sim_anim        = walk_fig
    st.session_state.sim_search_anim = search_fig
    st.rerun()


# ══════════════════════════════════════════════════════════════════════
# 结果展示区
# ══════════════════════════════════════════════════════════════════════
def _render_result_area(map_name: str):
    """Decide whether to show map preview or simulation results based on session_state"""
    result = st.session_state.sim_result
    gm     = st.session_state.sim_map

    # No result → preview selected map
    if result is None:
        _render_map_preview(map_name)
        return

    # Switched map → clear old results, preview new map
    if map_name != result.get("map_name"):
        _clear_result()
        _render_map_preview(map_name)
        return

    _render_result(result, gm)


def _render_map_preview(map_name: str):
    """Load and display static map preview"""
    try:
        preview_gm = load_map(map_name)
        fig = build_map_figure(preview_gm, height_px=520, zoomable=False)
        st.plotly_chart(fig, use_container_width=True,
                        config={"displayModeBar": False, "scrollZoom": False})
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════════
# 仿真结果渲染
# ══════════════════════════════════════════════════════════════════════
def _render_result(result: dict, gm):
    _render_summary_header(result)
    st.markdown("---")
    tab_search, tab_anim, tab_chart = st.tabs(
        ["Search Process", "Walk Animation", "Performance Charts"]
    )
    with tab_search:
        _render_tab_search(result, gm)
    with tab_anim:
        _render_tab_walk(result)
    with tab_chart:
        _render_tab_chart(result)


def _render_summary_header(result: dict):
    status = "Reached goal successfully" if result["success"] else f"Failed to reach in {result['steps']} steps"
    tag    = "[SUCCESS]" if result["success"] else "[FAILED]"
    st.markdown(
        f"### {tag} {result['planner_name'].upper()} + "
        f"{result['controller_name'].upper()}  ·  {result['map_name']}  ·  {status}"
    )


def _render_path_stats(result: dict):
    ps = result["path_stats"]
    st.markdown("#### Path Statistics Details")
    cols = st.columns(5)
    cols[0].metric("Path Length",     f"{ps['path_length']:.2f} m")
    cols[1].metric("Waypoints",       str(ps['n_waypoints']))
    cols[2].metric("Plan Time",     f"{ps['plan_time_ms']:.1f} ms")
    cols[3].metric("Max Yaw Change", f"{ps['max_yaw_change']:.1f}°")
    cols[4].metric("Total Yaw Change", f"{ps['total_yaw_change']:.1f}°")
    if ps.get("min_obs_dist", -1) >= 0:
        st.metric("Min Obstacle Distance", f"{ps['min_obs_dist']:.2f} m")


def _render_path_stats_compact(result: dict):
    """紧凑版路径统计信息（用于右侧边栏）"""
    ps = result["path_stats"]

    st.markdown("##### 📊 Path Statistics")
    st.metric("Path Length", f"{ps['path_length']:.2f} m")
    st.metric("Waypoints", str(ps['n_waypoints']))
    st.metric("Plan Time", f"{ps['plan_time_ms']:.1f} ms")

    iterations = result.get("iterations")
    if iterations is not None and iterations > 0:
        st.metric("Iterations", f"{iterations:,}")

    n_search = len(result.get("search_steps", []))
    if n_search > 0:
        st.metric("Search Snapshots", f"{n_search:,}")

    st.metric("Max Yaw Change", f"{ps['max_yaw_change']:.1f}°")
    st.metric("Total Yaw Change", f"{ps['total_yaw_change']:.1f}°")

    if ps.get("min_obs_dist", -1) >= 0:
        st.metric("Min Obstacle Dist", f"{ps['min_obs_dist']:.2f} m")


def _render_motion_metrics_compact(result: dict):
    """紧凑版运动指标（用于右侧边栏）"""
    
    st.markdown("##### 🚀 Motion Metrics")
    st.metric("Travel Time", f"{result['travel_time']:.1f} s")
    st.metric("Peak Velocity", f"{result['peak_v']:.2f} m/s")
    st.metric("Peak Angular Vel", f"{result['peak_omega']:.2f} rad/s")
    st.metric("Actual Distance", f"{result['actual_length']:.2f} m")


# ══════════════════════════════════════════════════════════════════════
# Tab 内容
# ══════════════════════════════════════════════════════════════════════
def _render_tab_search(result: dict, gm):
    search_steps = result.get("search_steps", [])
    if not search_steps:
        st.info("No search process data recorded in this simulation")
        return

    search_fig = st.session_state.get("sim_search_anim")
    if search_fig is None:
        # Rebuild if cache lost (e.g., page refresh)
        from web_app.anim_builder import build_search_animation
        with st.spinner(f"Building search animation ({len(search_steps)} frames)..."):
            search_fig = build_search_animation(result, gm)
            st.session_state.sim_search_anim = search_fig

    if search_fig:
        # 使用列布局：左侧动画，右侧统计信息
        col_anim, col_stats = st.columns([3, 1])
        
        with col_anim:
            st.caption(
                f"Total **{len(search_steps)}** search snapshots  ·  "
                f"Algorithm iterations **{result.get('iterations', '?')}**  ·  "
                f"Click ▶ to play search process"
            )
            st.plotly_chart(search_fig, use_container_width=False,
                            config={"displayModeBar": True,
                                    "scrollZoom": False, "doubleClick": False})
        
        with col_stats:
            # 显示路径统计详情（右侧边栏，小字体）
            _render_path_stats_compact(result)


def _render_tab_walk(result: dict):
    """渲染机器人行走动画标签页，包含运动相关指标"""
    anim_fig = st.session_state.get("sim_anim")
    
    # 使用列布局：左侧动画，右侧统计信息
    col_anim, col_stats = st.columns([3, 1])
    
    with col_anim:
        st.markdown("**Robot Walk Animation**")
        if anim_fig is not None:
            st.plotly_chart(
                anim_fig, use_container_width=True,
                config={
                    "displayModeBar": True,
                    "modeBarButtonsToRemove": [
                        "zoom2d", "pan2d", "select2d", "lasso2d",
                        "zoomIn2d", "zoomOut2d", "autoScale2d", "resetScale2d",
                    ],
                    "scrollZoom": False, "doubleClick": False,
                },
            )
        else:
            st.info("No animation data")
    
    with col_stats:
        # 显示运动指标（右侧边栏，小字体）
        _render_motion_metrics_compact(result)


def _render_tab_chart(result: dict):
    t = result["time_log"]
    v = result["speed_log"]
    w = result["omega_log"]
    a = result["accel_log"]
    if not t:
        st.info("No data available")
        return

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        subplot_titles=("Linear Velocity v (m/s)", "Angular Velocity ω (rad/s)", "Acceleration a (m/s²)"),
        vertical_spacing=0.10,
    )
    fig.add_trace(go.Scatter(x=t, y=v, mode="lines",
                             line=dict(color="#16a085", width=1.5), name="v"),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=w, mode="lines",
                             line=dict(color="#e74c3c", width=1.5), name="ω"),
                  row=2, col=1)
    fig.add_trace(go.Scatter(x=t, y=a, mode="lines",
                             line=dict(color="#8e44ad", width=1.2), name="a"),
                  row=3, col=1)
    for row in [1, 2, 3]:
        fig.add_hline(y=0, line=dict(color="#bdc3c7", width=0.8, dash="dot"),
                      row=row, col=1)
    fig.update_layout(
        height=500, showlegend=False,
        margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor="white", paper_bgcolor="white",
    )
    fig.update_xaxes(title_text="Time (s)", row=3, col=1,
                     showgrid=True, gridcolor="#eee")
    for row in [1, 2, 3]:
        fig.update_yaxes(showgrid=True, gridcolor="#eee", row=row, col=1)
    st.plotly_chart(fig, use_container_width=True)


