"""
web_app/compare_page.py
规划控制算法对比页面 —— 并排展示两种规划算法的动画与数据指标。
"""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from concurrent.futures import ThreadPoolExecutor, as_completed

from web_app.utils import list_map_files, load_map, ALL_PLANNERS, ALL_CONTROLLERS, build_map_figure
from web_app.sim_engine import run_simulation_headless
from web_app.anim_builder import build_walk_animation, build_search_animation

PLANNERS    = ALL_PLANNERS
CONTROLLERS = ALL_CONTROLLERS

# ── 配色（白底黑字简约）─────────────────────────────────────────────
_COLOR_A = "#111111"   # 算法A：近黑实线
_COLOR_B = "#888888"   # 算法B：中灰虚线
_ICON_A  = "▪"
_ICON_B  = "▫"

# ── Plotly chart 配置 ─────────────────────────────────────────────────
_WALK_CFG = {
    "displayModeBar": True,
    "modeBarButtonsToRemove": [
        "zoom2d", "pan2d", "select2d", "lasso2d",
        "zoomIn2d", "zoomOut2d", "autoScale2d", "resetScale2d",
    ],
    "scrollZoom": False,
    "doubleClick": False,
}
_SEARCH_CFG = {"displayModeBar": True, "scrollZoom": False, "doubleClick": False}

# ── Session State ─────────────────────────────────────────────────────
_STATE_DEFAULTS = {
    "cmp_result_a":      None,
    "cmp_result_b":      None,
    "cmp_anim_a":        None,
    "cmp_anim_b":        None,
    "cmp_search_anim_a": None,
    "cmp_search_anim_b": None,
    "cmp_gm":            None,
    "cmp_map_name":      None,
}

def _init_state():
    for k, v in _STATE_DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v

def _clear_results():
    for k in _STATE_DEFAULTS:
        st.session_state[k] = None


# ══════════════════════════════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════════════════════════════
def _algo_label(r: dict) -> str:
    """返回 'PLANNER + CONTROLLER' 标签"""
    return f"{r['planner_name'].upper()} + {r['controller_name'].upper()}"

def _col_header(icon: str, r: dict) -> None:
    """渲染列标题：图标 + 算法标签"""
    st.markdown(f"#### {icon} {_algo_label(r)}")

def _show_chart(fig, cfg: dict) -> None:
    st.plotly_chart(fig, use_container_width=True, config=cfg)


# ══════════════════════════════════════════════════════════════════════
# 主渲染入口
# ══════════════════════════════════════════════════════════════════════
def render():
    _init_state()
    st.title("Algorithm Comparison")
    st.caption("Side-by-side comparison of two planning algorithms on the same map")

    map_names = list_map_files()
    if not map_names:
        st.error("No maps found. Please create and save a map in the Map Editor first.")
        return

    cfg = _render_config_bar(map_names)
    if cfg["run_btn"]:
        _run_comparison(cfg)
        return
    _render_results(cfg["map_name"])


# ══════════════════════════════════════════════════════════════════════
# 配置栏
# ══════════════════════════════════════════════════════════════════════
def _render_config_bar(map_names: list) -> dict:
    with st.container(border=True):
        r1c1, r1c2, r1c3, r1c4 = st.columns([3, 1, 1, 1], vertical_alignment="bottom")
        map_name       = r1c1.selectbox("Map",           map_names, key="cmp_map_sel")
        max_steps      = r1c2.number_input("Max Steps",   value=2000, min_value=200,
                                           max_value=10000, step=200, key="cmp_maxsteps")
        goal_tolerance = r1c3.number_input("Tolerance (m)", value=0.5, min_value=0.1,
                                           max_value=2.0,  step=0.1,  key="cmp_tol")
        run_btn        = r1c4.button("▶ Compare", type="primary",
                                     use_container_width=True, key="cmp_run")

        st.markdown("---")
        lcol, mid, rcol = st.columns([5, 1, 5])
        with lcol:
            st.markdown(f"##### {_ICON_A} Algorithm A")
            ca1, ca2 = st.columns(2)
            planner_a    = ca1.selectbox("Planner A",    PLANNERS,    index=0, key="cmp_pa")
            controller_a = ca2.selectbox("Controller A", CONTROLLERS, index=0, key="cmp_ca")
        with mid:
            st.markdown("<div style='text-align:center;font-size:22px;margin-top:3rem'>VS</div>",
                        unsafe_allow_html=True)
        with rcol:
            st.markdown(f"##### {_ICON_B} Algorithm B")
            cb1, cb2 = st.columns(2)
            planner_b    = cb1.selectbox("Planner B",    PLANNERS,    index=1, key="cmp_pb")
            controller_b = cb2.selectbox("Controller B", CONTROLLERS, index=0, key="cmp_cb")

    return dict(map_name=map_name, run_btn=run_btn,
                planner_a=planner_a, controller_a=controller_a,
                planner_b=planner_b, controller_b=controller_b,
                max_steps=max_steps, goal_tolerance=goal_tolerance)


# ══════════════════════════════════════════════════════════════════════
# 仿真 + 动画构建
# ══════════════════════════════════════════════════════════════════════
def _run_comparison(cfg: dict):
    map_name       = cfg["map_name"]
    planner_a      = cfg["planner_a"];  controller_a = cfg["controller_a"]
    planner_b      = cfg["planner_b"];  controller_b = cfg["controller_b"]
    max_steps      = int(cfg["max_steps"])
    goal_tolerance = float(cfg["goal_tolerance"])

    try:
        gm = load_map(map_name)
    except Exception as e:
        st.error(f"Map loading failed: {e}")
        return

    progress = st.progress(0, text="⏳ Launching simulations in parallel...")
    status   = st.empty()

    def _run_sim(planner, controller, tag):
        r = run_simulation_headless(
            planner_name=planner, controller_name=controller,
            grid_map=gm, max_steps=max_steps, goal_tolerance=goal_tolerance,
        )
        r.update(map_name=map_name, planner_name=planner, controller_name=controller)
        return tag, r

    # Phase 1: 并行仿真
    result_a = result_b = None
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = {pool.submit(_run_sim, planner_a, controller_a, "A"): "A",
                pool.submit(_run_sim, planner_b, controller_b, "B"): "B"}
        done = 0
        for fut in as_completed(futs):
            tag, r = fut.result()
            done  += 1
            if tag == "A":
                result_a = r
            else:
                result_b = r
            ok    = "✅" if r.get("success") else "❌"
            other = "B" if tag == "A" else "A"
            status.markdown(
                f"**Simulation {tag} done** {ok} `{_algo_label(r)}`  "
                f"— plan {r.get('plan_time_ms', 0):.0f} ms · steps {r.get('steps', '?')}  "
                + (f"⏳ waiting for {other}..." if done < 2 else "")
            )
            progress.progress(25 * done, text=f"✅ Simulation {tag} done ({done}/2)")

    progress.progress(50, text="✅ Both simulations complete — building search animations...")
    status.empty()
    assert result_a is not None and result_b is not None

    # Phase 2: search 动画（优先）
    search_anim_a, search_anim_b = _build_search_anims(result_a, result_b, gm, progress)

    # Phase 3: walk 动画（后台）
    anim_a, anim_b = _build_walk_anims(result_a, result_b, gm, progress)

    progress.progress(100, text="✅ All done!")
    progress.empty()

    st.session_state.update(
        cmp_result_a=result_a,      cmp_result_b=result_b,
        cmp_anim_a=anim_a,          cmp_anim_b=anim_b,
        cmp_search_anim_a=search_anim_a, cmp_search_anim_b=search_anim_b,
        cmp_gm=gm,                  cmp_map_name=map_name,
    )
    st.rerun()


def _build_search_anims(result_a, result_b, gm, progress):
    """并行构建 A/B 的 search 动画，逐个更新进度条。"""
    has_a = bool(result_a.get("search_steps"))
    has_b = bool(result_b.get("search_steps"))
    if not (has_a or has_b):
        progress.progress(75, text="⚡ No search data — building walk animations...")
        return None, None

    n_a = len(result_a.get("search_steps", []))
    n_b = len(result_b.get("search_steps", []))
    progress.progress(55, text=f"🔍 Building search animations (A:{n_a} frames, B:{n_b} frames)...")

    sa = sb = None
    with ThreadPoolExecutor(max_workers=2) as pool:
        fa = pool.submit(build_search_animation, result_a, gm) if has_a else None
        fb = pool.submit(build_search_animation, result_b, gm) if has_b else None
        if fa:
            sa = fa.result()
            progress.progress(65, text="✅ Search animation A ready — waiting for B...")
        if fb:
            sb = fb.result()
            progress.progress(75, text="✅ Search animations ready — building walk animations...")
    return sa, sb


def _build_walk_anims(result_a, result_b, gm, progress):
    """并行构建 A/B 的 walk 动画，逐个更新进度条。"""
    progress.progress(78, text="🚶 Building walk animations in parallel (A + B)...")
    wa = wb = None
    with ThreadPoolExecutor(max_workers=2) as pool:
        fw_a = pool.submit(build_walk_animation, result_a, gm)
        fw_b = pool.submit(build_walk_animation, result_b, gm)
        tag_map = {fw_a: "A", fw_b: "B"}
        for fut in as_completed(tag_map):
            if tag_map[fut] == "A":
                wa = fut.result()
                progress.progress(88, text="✅ Walk animation A ready — waiting for B...")
            else:
                wb = fut.result()
                progress.progress(96, text="✅ Walk animation B ready — finalizing...")
    return wa, wb


# ══════════════════════════════════════════════════════════════════════
# 结果展示区
# ══════════════════════════════════════════════════════════════════════
def _render_results(map_name: str):
    ra = st.session_state.cmp_result_a
    rb = st.session_state.cmp_result_b

    if ra is None or rb is None:
        _render_placeholder(map_name)
        return
    if map_name != st.session_state.cmp_map_name:
        _clear_results()
        _render_placeholder(map_name)
        return

    _render_status_badges(ra, rb)
    st.markdown("---")

    tab_search, tab_anim, tab_chart, tab_table = st.tabs(
        ["🔍 Search Process", "🎬 Walk Animation", "📈 Performance Charts", "📊 Data Table"]
    )
    with tab_search: _render_tab_search(ra, rb)
    with tab_anim:   _render_tab_animations(ra, rb)
    with tab_chart:  _render_tab_charts(ra, rb)
    with tab_table:  _render_tab_table(ra, rb)


def _render_placeholder(map_name: str):
    try:
        fig = build_map_figure(load_map(map_name), height_px=480, zoomable=False)
        _show_chart(fig, {"displayModeBar": False, "scrollZoom": False})
    except Exception:
        st.info("Select algorithms above and click **▶ Compare** to start.")


# ══════════════════════════════════════════════════════════════════════
# 状态徽章
# ══════════════════════════════════════════════════════════════════════
def _render_status_badges(ra: dict, rb: dict):
    col_a, _, col_b = st.columns([5, 1, 5])
    for col, r, color in ((col_a, ra, _COLOR_A), (col_b, rb, _COLOR_B)):
        ok  = "✅ Goal Reached" if r["success"] else "❌ Failed"
        pl  = r.get("path_stats", {}).get("path_length", 0)
        border = "#CCCCCC" if r["success"] else "#E0E0E0"
        txt = "#FFFFFF" if color == "#111111" else "#111111"
        with col:
            st.markdown(
                f"<div style='background:{color};border:1px solid {border};border-radius:8px;"
                f"padding:10px 16px;color:{txt};font-family:Inter,sans-serif;font-weight:400'>"
                f"<b>{_algo_label(r)}</b> &nbsp;·&nbsp; {ok} &nbsp;·&nbsp; "
                f"Steps: {r['steps']} &nbsp;·&nbsp; Path: {pl:.2f} m"
                f"</div>",
                unsafe_allow_html=True,
            )


# ══════════════════════════════════════════════════════════════════════
# Tab: Walk Animation
# ══════════════════════════════════════════════════════════════════════
def _render_tab_animations(ra: dict, rb: dict):
    col_a, col_b = st.columns(2)
    for col, r, icon, anim_key in (
        (col_a, ra, _ICON_A, "cmp_anim_a"),
        (col_b, rb, _ICON_B, "cmp_anim_b"),
    ):
        with col:
            _col_header(icon, r)
            _render_walk_metrics(r)
            anim = st.session_state.get(anim_key)
            if anim:
                _show_chart(anim, _WALK_CFG)
            else:
                st.warning("Animation not available")


def _render_walk_metrics(r: dict):
    """Walk tab 指标：Plan Time / Path Length / Travel Time / Peak Speed"""
    ps = r.get("path_stats", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Plan Time",   f"{ps.get('plan_time_ms', 0):.1f} ms")
    c2.metric("Path Length", f"{ps.get('path_length',  0):.2f} m")
    c3.metric("Travel Time", f"{r.get('travel_time',   0):.1f} s")
    c4.metric("Peak Speed",  f"{r.get('peak_v',        0):.2f} m/s")


# ══════════════════════════════════════════════════════════════════════
# Tab: Search Process
# ══════════════════════════════════════════════════════════════════════
def _render_tab_search(ra: dict, rb: dict):
    if not ra.get("search_steps") and not rb.get("search_steps"):
        st.info("Neither algorithm recorded a search process. "
                "Search visualization is available for A*, Dijkstra, and Hybrid A*.")
        return

    gm = st.session_state.get("cmp_gm")
    _maybe_rebuild_search("cmp_search_anim_a", ra, gm)
    _maybe_rebuild_search("cmp_search_anim_b", rb, gm)

    col_a, col_b = st.columns(2)
    for col, r, icon, key in (
        (col_a, ra, _ICON_A, "cmp_search_anim_a"),
        (col_b, rb, _ICON_B, "cmp_search_anim_b"),
    ):
        with col:
            _render_search_col(r, icon, st.session_state.get(key))


def _maybe_rebuild_search(state_key: str, r: dict, gm):
    """若 search 动画缓存丢失则重建并写回 session_state。"""
    if not r.get("search_steps") or st.session_state.get(state_key) or gm is None:
        return
    n = len(r["search_steps"])
    with st.spinner(f"Rebuilding search animation ({n} frames)..."):
        st.session_state[state_key] = build_search_animation(r, gm)


def _render_search_col(r: dict, icon: str, anim):
    """渲染单列 search 动画 + 指标。"""
    _col_header(icon, r)
    _render_search_metrics(r)
    if not r.get("search_steps"):
        st.info("No search process data for this algorithm.")
    elif anim:
        n, iters = len(r["search_steps"]), r.get("iterations")
        st.caption(
            f"**{n}** snapshots"
            + (f"  ·  **{iters:,}** iterations" if iters else "")
            + "  ·  Click ▶ to play"
        )
        _show_chart(anim, _SEARCH_CFG)
    else:
        st.warning("Search animation not available")


def _render_search_metrics(r: dict):
    """Search tab 指标：Plan Time / Waypoints / Iterations / Snapshots"""
    ps, iters = r.get("path_stats", {}), r.get("iterations")
    n_search  = len(r.get("search_steps", []))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Plan Time",  f"{ps.get('plan_time_ms', 0):.1f} ms")
    c2.metric("Waypoints",  str(ps.get("n_waypoints", "-")))
    c3.metric("Iterations", f"{iters:,}" if iters else "-")
    c4.metric("Snapshots",  f"{n_search:,}" if n_search else "-")


# ══════════════════════════════════════════════════════════════════════
# Tab: Performance Charts
# ══════════════════════════════════════════════════════════════════════
def _render_path_length_chart(ra: dict, rb: dict):
    """柱状图：规划路径长度 + 实际行驶距离 A vs B 对比"""
    la, lb = _algo_label(ra), _algo_label(rb)
    ps_a, ps_b = ra.get("path_stats", {}), rb.get("path_stats", {})

    metrics   = ["Planned Path (m)", "Actual Distance (m)", "Plan Time (ms)", "Waypoints"]
    vals_a    = [
        ps_a.get("path_length",  0),
        ra.get("actual_length",  0),
        ps_a.get("plan_time_ms", 0),
        ps_a.get("n_waypoints",  0),
    ]
    vals_b    = [
        ps_b.get("path_length",  0),
        rb.get("actual_length",  0),
        ps_b.get("plan_time_ms", 0),
        ps_b.get("n_waypoints",  0),
    ]

    fig = make_subplots(
        rows=1, cols=4,
        subplot_titles=metrics,
        horizontal_spacing=0.08,
    )
    for col_idx, (va, vb) in enumerate(zip(vals_a, vals_b), start=1):
        fig.add_trace(go.Bar(
            x=[la], y=[va], name=la,
            marker_color=_COLOR_A,
            text=[f"{va:.2f}"], textposition="outside",
            showlegend=(col_idx == 1), legendgroup="A",
        ), row=1, col=col_idx)
        fig.add_trace(go.Bar(
            x=[lb], y=[vb], name=lb,
            marker_color=_COLOR_B,
            text=[f"{vb:.2f}"], textposition="outside",
            showlegend=(col_idx == 1), legendgroup="B",
        ), row=1, col=col_idx)
        # 高亮较优一侧（路径长 / 时间 / 路点：越小越好）
        better = va if va < vb else vb
        fig.add_hline(
            y=better,
            line=dict(color="#E53935", width=1.0, dash="dot"),
            row=1, col=col_idx,
        )

    fig.update_layout(
        height=320,
        barmode="group",
        margin=dict(l=10, r=10, t=50, b=10),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#F9F9F9",
        font=dict(color="#555555"),
        legend=dict(orientation="h", yanchor="bottom", y=1.08,
                    xanchor="right", x=1,
                    bgcolor="rgba(255,255,255,0.9)", bordercolor="#E0E0E0", borderwidth=1),
    )
    fig.update_yaxes(showgrid=True, gridcolor="#E0E0E0", tickfont=dict(color="#707070"))
    _show_chart(fig, {})


def _render_tab_charts(ra: dict, rb: dict):
    # ── 路径长度对比（柱状图）──────────────────────────────────────────
    st.markdown("#### Path Length Comparison")
    _render_path_length_chart(ra, rb)
    st.markdown("---")

    st.markdown("#### Velocity & Acceleration Comparison")
    ta, va, wa, aa = (ra.get(k, []) for k in ("time_log", "speed_log", "omega_log", "accel_log"))
    tb, vb, wb, ab = (rb.get(k, []) for k in ("time_log", "speed_log", "omega_log", "accel_log"))
    if not ta and not tb:
        st.info("No time-series data available.")
        return

    la, lb = _algo_label(ra), _algo_label(rb)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=False, vertical_spacing=0.12,
                        subplot_titles=("Linear Velocity v (m/s)",
                                        "Angular Velocity ω (rad/s)",
                                        "Acceleration a (m/s²)"))

    def _add_pair(row, xs_a, ys_a, xs_b, ys_b, name):
        kw = dict(mode="lines", showlegend=(row == 1))
        if xs_a:
            fig.add_trace(go.Scatter(x=xs_a, y=ys_a, name=f"{la} — {name}",
                                     line=dict(color=_COLOR_A, width=1.8),
                                     legendgroup="A", **kw), row=row, col=1)
        if xs_b:
            fig.add_trace(go.Scatter(x=xs_b, y=ys_b, name=f"{lb} — {name}",
                                     line=dict(color=_COLOR_B, width=1.8, dash="dash"),
                                     legendgroup="B", **kw), row=row, col=1)

    _add_pair(1, ta, va, tb, vb, "v")
    _add_pair(2, ta, wa, tb, wb, "ω")
    _add_pair(3, ta, aa, tb, ab, "a")

    for row in [1, 2, 3]:
        fig.add_hline(y=0, line=dict(color="#333333", width=0.8, dash="dot"), row=row, col=1)
        fig.update_xaxes(title_text="Time (s)", showgrid=True, gridcolor="#E0E0E0",
                         tickfont=dict(color="#707070"), row=row, col=1)
        fig.update_yaxes(showgrid=True, gridcolor="#E0E0E0",
                         tickfont=dict(color="#707070"), row=row, col=1)

    fig.update_layout(height=540, margin=dict(l=10, r=10, t=40, b=10),
                      plot_bgcolor="#FFFFFF", paper_bgcolor="#F9F9F9",
                      font=dict(color="#555555"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                                  bgcolor="rgba(26,26,26,0.9)", bordercolor="#333333", borderwidth=1))
    _show_chart(fig, {})


# ══════════════════════════════════════════════════════════════════════
# Tab: Data Table
# ══════════════════════════════════════════════════════════════════════
# 指标配置：(展示名, 取值函数, lower_is_better)  None = 不参与胜负
_METRIC_DEFS = [
    ("Status",               lambda r, ps: "✅ Success" if r["success"] else "❌ Failed", None),
    ("Steps",                lambda r, ps: str(r.get("steps", "-")),                      True),
    ("Plan Time (ms)",       lambda r, ps: f"{ps.get('plan_time_ms', 0):.1f}",            True),
    ("Path Length (m)",      lambda r, ps: f"{ps.get('path_length',  0):.2f}",            True),
    ("Waypoints",            lambda r, ps: str(ps.get("n_waypoints", "-")),               False),
    ("Travel Time (s)",      lambda r, ps: f"{r.get('travel_time',   0):.1f}",            True),
    ("Peak Speed (m/s)",     lambda r, ps: f"{r.get('peak_v',        0):.2f}",            False),
    ("Peak ω (rad/s)",       lambda r, ps: f"{r.get('peak_omega',    0):.2f}",            True),
    ("Actual Distance (m)",  lambda r, ps: f"{r.get('actual_length', 0):.2f}",            None),
    ("Max Yaw Change (°)",   lambda r, ps: f"{ps.get('max_yaw_change',   0):.1f}",        True),
    ("Total Yaw Change (°)", lambda r, ps: f"{ps.get('total_yaw_change', 0):.1f}",        True),
    ("Min Obs Dist (m)",     lambda r, ps: f"{ps['min_obs_dist']:.2f}"
                                           if ps.get("min_obs_dist", -1) >= 0 else "N/A", False),
    ("Iterations",           lambda r, ps: str(r.get("iterations") or "-"),               True),
]

_WIN_STYLE    = "background-color:#F0F0F0; color:#111111; font-weight:500; border-left:2px solid #111111"
_LOWER_BETTER = {n for n, _, lib in _METRIC_DEFS if lib is True}
_HIGHER_BETTER= {n for n, _, lib in _METRIC_DEFS if lib is False}


def _extract_row(r: dict) -> dict:
    ps = r.get("path_stats", {})
    return {name: fn(r, ps) for name, fn, _ in _METRIC_DEFS}


def _render_tab_table(ra: dict, rb: dict):
    st.markdown("#### Algorithm Performance Comparison Table")
    la, lb    = _algo_label(ra), _algo_label(rb)
    row_a, row_b = _extract_row(ra), _extract_row(rb)

    df = pd.DataFrame([
        {"Metric": name, la: row_a[name], lb: row_b[name]}
        for name, _, _ in _METRIC_DEFS
    ])

    def _highlight(row):
        m = row["Metric"]
        try:
            va = float(str(row[la]).replace("✅","").replace("❌","").strip())
            vb = float(str(row[lb]).replace("✅","").replace("❌","").strip())
        except Exception:
            return ["", "", ""]
        styles = ["", "", ""]
        if   (m in _LOWER_BETTER  and va < vb) or (m in _HIGHER_BETTER and va > vb):
            styles[1] = _WIN_STYLE
        elif (m in _LOWER_BETTER  and vb < va) or (m in _HIGHER_BETTER and vb > va):
            styles[2] = _WIN_STYLE
        return styles

    st.dataframe(df.style.apply(_highlight, axis=1), use_container_width=True, hide_index=True)
    st.markdown("---")
    _render_win_summary(ra, rb, la, lb)


def _render_win_summary(ra: dict, rb: dict, la: str, lb: str):
    """统计各关键指标的胜负，显示汇总 + 可展开明细。"""
    ps_a, ps_b = ra.get("path_stats", {}), rb.get("path_stats", {})
    comparisons = [
        ("Plan Time",   ps_a.get("plan_time_ms", 0),   ps_b.get("plan_time_ms", 0),   True),
        ("Path Length", ps_a.get("path_length",  0),   ps_b.get("path_length",  0),   True),
        ("Travel Time", ra.get("travel_time", 0),      rb.get("travel_time", 0),      True),
        ("Peak Speed",  ra.get("peak_v", 0),           rb.get("peak_v", 0),           False),
        ("Max Yaw Δ",   ps_a.get("max_yaw_change", 0), ps_b.get("max_yaw_change", 0), True),
        ("Steps",       ra.get("steps", 0),            rb.get("steps", 0),            True),
    ]

    wins_a = wins_b = ties = 0
    detail_rows = []
    for name, va, vb, lower in comparisons:
        if abs(va - vb) < 1e-9:
            winner = "🤝 Tie";           ties   += 1
        elif (lower and va < vb) or (not lower and va > vb):
            winner = f"{_ICON_A} {la}";  wins_a += 1
        else:
            winner = f"{_ICON_B} {lb}";  wins_b += 1
        detail_rows.append({"Metric": name, "Winner": winner,
                             la: f"{va:.2f}", lb: f"{vb:.2f}"})

    st.markdown("##### 🏆 Win Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric(f"{_ICON_A} {la}", f"{wins_a} wins")
    c2.metric(f"{_ICON_B} {lb}", f"{wins_b} wins")
    c3.metric("🤝 Ties", ties)
    with st.expander("Detailed Win Breakdown"):
        st.dataframe(pd.DataFrame(detail_rows), use_container_width=True, hide_index=True)
