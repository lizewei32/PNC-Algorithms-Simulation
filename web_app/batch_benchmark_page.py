"""
web_app/batch_benchmark_page.py
Planner Batch Benchmark Page

Features:
  - Multi-select planners (with select-all)
  - Multi-select maps (with select-all)
  - Retry logic: run once; if failed, retry up to N times
  - Charts comparing path length, plan time, iterations, success rate
    [1] Success rate bar chart (per planner)
    [2] Plan time box plot
    [3] Iterations box plot
    [4] Success rate heatmap (planner x map)
    [5] Path length grouped bar chart
    [6] Plan time grouped bar chart (log axis)
    [7] Iterations grouped bar chart
    [8] Path length radar chart
    [9] Bubble overview (time x success rate, size = path length)
"""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import time
import itertools
import threading
from typing import Optional

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np

from web_app.utils import list_map_files, load_map, ALL_PLANNERS, ALL_CONTROLLERS
from web_app.sim_engine import run_simulation_headless

# ─── 常量 ───────────────────────────────────────────────────────────

PLANNER_COLORS = {
    "astar":        "#111111",   # 近黑
    "dijkstra":     "#444444",   # 深灰
    "rrt":          "#777777",   # 中灰
    "rrt_star":     "#AAAAAA",   # 浅灰
    "hybrid_astar": "#CCCCCC",   # 极浅灰
}

PLANNER_LABELS = {
    "astar":        "A*",
    "dijkstra":     "Dijkstra",
    "rrt":          "RRT",
    "rrt_star":     "RRT*",
    "hybrid_astar": "Hybrid A*",
}

# 压测只关注规划层，固定使用最简单的控制器
_DEFAULT_CONTROLLER = "pure_pursuit"


# ─── session state 初始化 ────────────────────────────────────────────
def _init_state():
    defaults = {
        "bench_results":      None,
        "bench_sel_planners": ALL_PLANNERS[:2],
        "bench_sel_maps":     [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ─── 主渲染入口 ──────────────────────────────────────────────────────
def render():
    _init_state()
    st.title("Planner Batch Benchmark")
    st.caption(
        "Select multiple planners and maps, run the benchmark, "
        "then compare path length, plan time, iterations and success rate."
    )

    _render_config_panel()

    results = st.session_state.bench_results
    if results is None:
        st.info("Configure the options above and click 'Run Benchmark'.")
        return

    df = pd.DataFrame(results)
    _render_summary_metrics(df)
    st.markdown("---")
    _render_charts(df)
    st.markdown("---")
    _render_detail_table(df)


# --- Config panel -----------------------------------------------------------
def _render_config_panel():
    with st.container(border=True):
        st.markdown("#### Benchmark Configuration")

        map_names = list_map_files()
        if not map_names:
            st.warning("No map files found. Please create a map in the Map Editor first.")
            return

        col1, col2 = st.columns([1, 2])

        # -- Planners ---------------------------------------------------------
        with col1:
            st.markdown("**Planners**")
            all_p = st.checkbox("Select all planners", key="bench_all_planners")
            if all_p:
                sel_planners = ALL_PLANNERS
                st.multiselect("Selected", ALL_PLANNERS, default=ALL_PLANNERS,
                               disabled=True, label_visibility="collapsed",
                               key="_p_disp")
            else:
                prev = [p for p in st.session_state.bench_sel_planners
                        if p in ALL_PLANNERS]
                sel_planners = st.multiselect(
                    "Choose planners", ALL_PLANNERS,
                    default=prev or ALL_PLANNERS[:2],
                    format_func=lambda x: PLANNER_LABELS.get(x, x) or x,
                    key="bench_planners_ms",
                )
            st.session_state.bench_sel_planners = sel_planners

        # -- Maps -------------------------------------------------------------
        with col2:
            st.markdown("**Maps**")
            all_m = st.checkbox("Select all maps", key="bench_all_maps")
            if all_m:
                sel_maps = map_names
                st.multiselect("Selected", map_names, default=map_names,
                               disabled=True, label_visibility="collapsed",
                               key="_m_disp")
            else:
                prev_maps = [m for m in st.session_state.bench_sel_maps
                             if m in map_names]
                sel_maps = st.multiselect(
                    "Choose maps", map_names,
                    default=prev_maps or map_names[:3],
                    key="bench_maps_ms",
                )
            st.session_state.bench_sel_maps = sel_maps

        # -- Advanced params --------------------------------------------------
        with st.expander("Advanced Parameters", expanded=False):
            ac1, ac2, ac3 = st.columns(3)
            timeout_s = ac1.slider(
                "Plan timeout (s)", 1, 10, 5, 1, key="bench_timeout_s",
                help="If the planner exceeds this time limit it is marked as failed."
            )
            goal_tol = ac2.slider(
                "Goal tolerance (m)", 0.1, 2.0, 0.5, 0.1, key="bench_goal_tol"
            )
            max_retries = ac3.number_input(
                "Max retries on failure", 0, 5, 2, key="bench_retries",
                help="If the first run fails, retry up to this many times. "
                     "Stops immediately on the first success."
            )

        # -- Run / Clear buttons ----------------------------------------------
        n_combos = len(sel_planners) * len(sel_maps)
        ok = bool(sel_planners and sel_maps)
        c_run, c_clear = st.columns([4, 1])
        with c_run:
            if st.button(
                (f"Run Benchmark  ({n_combos} combinations)" if ok
                 else "Run Benchmark  (select planners and maps first)"),
                type="primary", use_container_width=True,
                disabled=not ok, key="bench_run_btn",
            ):
                _run_benchmark(
                    sel_planners, sel_maps,
                    int(max_retries), float(timeout_s), float(goal_tol),
                )
        with c_clear:
            if st.session_state.bench_results is not None:
                if st.button("Clear", use_container_width=True, key="bench_clear"):
                    st.session_state.bench_results = None
                    st.rerun()


# --- Benchmark execution ----------------------------------------------------
def _run_benchmark(planners, maps, max_retries, timeout_s, goal_tol):
    combos  = list(itertools.product(planners, maps))
    total   = len(combos)
    results = []
    done    = 0

    progress    = st.progress(0.0, text="Initializing...")
    status_slot = st.empty()

    def _run_with_timeout(planner, gm, goal_tol, result_box):
        """Run headless sim in a thread; append result dict to result_box."""
        try:
            r = run_simulation_headless(
                planner_name    = planner,
                controller_name = _DEFAULT_CONTROLLER,
                grid_map        = gm,
                max_steps       = 99999,
                goal_tolerance  = goal_tol,
            )
            result_box.append(r)
        except Exception as exc:
            result_box.append({
                "success": False, "error_msg": str(exc),
                "plan_time_ms": 0, "path_length": 0, "iterations": 0,
            })

    for planner, map_name in combos:
        done += 1
        lbl = PLANNER_LABELS.get(planner, planner)
        status_slot.markdown(f"**[{done}/{total}]** Running `{lbl}` on `{map_name}`")
        progress.progress(done / total)

        try:
            gm = load_map(map_name)
        except Exception as e:
            results.append(_row(planner, map_name, False, 0, 0, 0, str(e)))
            continue

        # -- Retry logic: run once; retry on failure ----------------------
        res = None
        attempts = 0
        while attempts <= max_retries:
            result_box: list = []
            t = threading.Thread(
                target=_run_with_timeout,
                args=(planner, gm, goal_tol, result_box),
                daemon=True,
            )
            t0 = time.perf_counter()
            t.start()
            t.join(timeout=timeout_s)
            elapsed_ms = (time.perf_counter() - t0) * 1000

            if t.is_alive() or not result_box:
                # Timed out — treat as failure
                res = {
                    "success": False,
                    "error_msg": f"Timeout (>{timeout_s:.1f}s)",
                    "plan_time_ms": elapsed_ms,
                    "path_length": 0,
                    "iterations": 0,
                }
            else:
                res = result_box[0]

            attempts += 1
            if res.get("success", False):
                break   # success — no need to retry
            if attempts > max_retries:
                break   # exhausted retries

            status_slot.markdown(
                f"**[{done}/{total}]** Retrying `{lbl}` on `{map_name}` "
                f"(attempt {attempts}/{max_retries})"
            )

        ok          = res.get("success", False) if res else False
        plan_time   = res.get("plan_time_ms", 0) if res else 0
        path_len    = res.get("path_length",  0) if (res and ok) else 0
        iterations  = res.get("iterations",   0) if res else 0
        error_msg   = res.get("error_msg",   "") if res else "load failed"

        results.append(_row(planner, map_name, ok,
                            plan_time, path_len, iterations, error_msg))

    progress.empty()
    status_slot.empty()
    st.session_state.bench_results = results
    st.rerun()


def _row(planner, map_name, success,
         plan_time_ms, path_length, iterations, error=""):
    return {
        "planner":       planner,
        "planner_label": PLANNER_LABELS.get(planner, planner),
        "map":           map_name,
        "success":       success,
        "success_rate":  100.0 if success else 0.0,
        "plan_time_ms":  plan_time_ms,
        "path_length":   path_length,
        "iterations":    iterations,
        "error":         error,
    }


# --- Summary metric cards ---------------------------------------------------
def _render_summary_metrics(df: pd.DataFrame):
    total  = len(df)
    passed = int(df["success"].sum())
    rate   = passed / total * 100 if total else 0
    avg_t  = df[df["success"]]["plan_time_ms"].mean() if passed else 0
    n_p    = df["planner"].nunique()
    n_m    = df["map"].nunique()

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Planners",        n_p)
    c2.metric("Maps",            n_m)
    c3.metric("Passed",          passed)
    c4.metric("Failed",          total - passed)
    c5.metric("Success Rate",    f"{rate:.1f}%")
    c6.metric("Avg Plan Time",   f"{avg_t:.1f} ms" if avg_t else "-")


# --- Charts -----------------------------------------------------------------
def _render_charts(df: pd.DataFrame):
    # Row 1: success rate bar + plan time box
    col_a, col_b = st.columns(2)
    with col_a:
        _chart_success_rate_bar(df)
    with col_b:
        _chart_plan_time_box(df)

    # Row 2: iterations box (full width)
    _chart_iterations_box(df)

    # Row 3: success rate heatmap (full width)
    _chart_success_heatmap(df)

    # Row 4: path length + plan time grouped bars
    col_c, col_d = st.columns(2)
    with col_c:
        _chart_path_length_grouped(df)
    with col_d:
        _chart_plan_time_grouped(df)

    # Row 5: iterations grouped bar (full width)
    _chart_iterations_grouped(df)

    # Row 6: radar chart (full width)
    _chart_radar_path_length(df)

    # Row 7: bubble overview (full width)
    _chart_bubble_overview(df)


# [1] Success rate bar -------------------------------------------------------
def _chart_success_rate_bar(df: pd.DataFrame):
    st.markdown("**[1] Overall Success Rate per Planner**")
    agg = (df.groupby("planner")["success_rate"].mean()
             .reset_index()
             .sort_values("success_rate", ascending=False))
    if agg.empty:
        st.info("No data"); return

    fig = go.Figure(go.Bar(
        x=[PLANNER_LABELS.get(p, p) for p in agg["planner"]],
        y=agg["success_rate"],
        marker_color=[PLANNER_COLORS.get(p, "#888888") for p in agg["planner"]],
        text=[f"{v:.1f}%" for v in agg["success_rate"]],
        textposition="outside",
        width=0.55,
    ))
    fig.update_layout(
        height=300,
        yaxis=dict(range=[0, 115], title="Success Rate (%)",
                   showgrid=True, gridcolor="#E0E0E0"),
        xaxis_title="Planner",
        margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor="#FFFFFF", paper_bgcolor="#F9F9F9",
        font=dict(color="#555555"),
    )
    st.plotly_chart(fig, use_container_width=True)


# [2] Plan time box ----------------------------------------------------------
def _chart_plan_time_box(df: pd.DataFrame):
    st.markdown("**[2] Plan Time Distribution (successful runs)**")
    sdf = df[df["success"] & (df["plan_time_ms"] > 0)].copy()
    if sdf.empty:
        st.info("No successful data"); return

    fig = go.Figure()
    for p in sdf["planner"].unique():
        sub = sdf[sdf["planner"] == p]
        fig.add_trace(go.Box(
            y=sub["plan_time_ms"],
            name=PLANNER_LABELS.get(p, p),
            marker_color=PLANNER_COLORS.get(p, "#888888"),
            boxmean="sd",
        ))
    fig.update_layout(
        height=300,
        yaxis=dict(title="Plan Time (ms)", showgrid=True, gridcolor="#E0E0E0"),
        margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor="#FFFFFF", paper_bgcolor="#F9F9F9",
        font=dict(color="#555555"),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


# [3] Iterations box ---------------------------------------------------------
def _chart_iterations_box(df: pd.DataFrame):
    st.markdown("**[3] Planner Iterations Distribution (successful runs)**")
    sdf = df[df["success"] & (df["iterations"] > 0)].copy()
    if sdf.empty:
        st.info("No iteration data available (all runs failed or planner does not report iterations).")
        return

    fig = go.Figure()
    for p in sdf["planner"].unique():
        sub = sdf[sdf["planner"] == p]
        fig.add_trace(go.Box(
            y=sub["iterations"],
            name=PLANNER_LABELS.get(p, p),
            marker_color=PLANNER_COLORS.get(p, "#888888"),
            boxmean="sd",
        ))
    fig.update_layout(
        height=300,
        yaxis=dict(title="Iterations", showgrid=True, gridcolor="#E0E0E0"),
        margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor="#FFFFFF", paper_bgcolor="#F9F9F9",
        font=dict(color="#555555"),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


# [4] Success rate heatmap ---------------------------------------------------
def _chart_success_heatmap(df: pd.DataFrame):
    st.markdown("**[4] Success Rate Heatmap  (Planner x Map)**")
    pivot = (df.pivot_table(index="planner", columns="map",
                            values="success_rate", aggfunc="mean")
               .fillna(0))
    if pivot.empty:
        st.info("No data"); return

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=list(pivot.columns),
        y=[PLANNER_LABELS.get(p, p) for p in pivot.index],
        colorscale=[[0.0, "#F0F0F0"], [0.5, "#888888"], [1.0, "#111111"]],
        zmin=0, zmax=100,
        text=[[f"{v:.0f}%" for v in row] for row in pivot.values],
        texttemplate="%{text}",
        colorbar=dict(title="Success %", thickness=12),
    ))
    fig.update_layout(
        height=max(200, 60 * len(pivot.index) + 80),
        margin=dict(l=10, r=80, t=30, b=120),
        xaxis=dict(tickangle=-35, title="Map"),
        yaxis=dict(title="Planner"),
    )
    st.plotly_chart(fig, use_container_width=True)


# [5] Path length grouped bar ------------------------------------------------
def _chart_path_length_grouped(df: pd.DataFrame):
    st.markdown("**[5] Path Length  (Planner x Map)**")
    sdf = df[df["success"] & (df["path_length"] > 0)].copy()
    if sdf.empty:
        st.info("No successful data"); return

    maps     = sdf["map"].unique().tolist()
    planners = sdf["planner"].unique().tolist()

    fig = go.Figure()
    for p in planners:
        idx = sdf[sdf["planner"] == p].set_index("map")
        fig.add_trace(go.Bar(
            name=PLANNER_LABELS.get(p, p),
            x=maps,
            y=[idx.loc[m, "path_length"] if m in idx.index else None for m in maps],
            marker_color=PLANNER_COLORS.get(p, "#888888"),
        ))
    fig.update_layout(
        height=320, barmode="group",
        yaxis=dict(title="Path Length (m)", showgrid=True, gridcolor="#E0E0E0"),
        xaxis=dict(tickangle=-30, title="Map"),
        margin=dict(l=10, r=10, t=30, b=80),
        plot_bgcolor="#FFFFFF", paper_bgcolor="#F9F9F9",
        font=dict(color="#555555"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
    )
    st.plotly_chart(fig, use_container_width=True)


# [6] Plan time grouped bar (log) --------------------------------------------
def _chart_plan_time_grouped(df: pd.DataFrame):
    st.markdown("**[6] Plan Time  (Planner x Map, log scale)**")
    sdf = df[df["success"] & (df["plan_time_ms"] > 0)].copy()
    if sdf.empty:
        st.info("No successful data"); return

    maps     = sdf["map"].unique().tolist()
    planners = sdf["planner"].unique().tolist()

    fig = go.Figure()
    for p in planners:
        idx = sdf[sdf["planner"] == p].set_index("map")
        fig.add_trace(go.Bar(
            name=PLANNER_LABELS.get(p, p),
            x=maps,
            y=[idx.loc[m, "plan_time_ms"] if m in idx.index else None for m in maps],
            marker_color=PLANNER_COLORS.get(p, "#888888"),
        ))
    fig.update_layout(
        height=320, barmode="group",
        yaxis=dict(title="Plan Time (ms)", type="log",
                   showgrid=True, gridcolor="#E0E0E0"),
        xaxis=dict(tickangle=-30, title="Map"),
        margin=dict(l=10, r=10, t=30, b=80),
        plot_bgcolor="#FFFFFF", paper_bgcolor="#F9F9F9",
        font=dict(color="#555555"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
    )
    st.plotly_chart(fig, use_container_width=True)


# [7] Iterations grouped bar -------------------------------------------------
def _chart_iterations_grouped(df: pd.DataFrame):
    st.markdown("**[7] Planner Iterations  (Planner x Map)**")
    sdf = df[df["success"] & (df["iterations"] > 0)].copy()
    if sdf.empty:
        st.info("No iteration data"); return

    maps     = sdf["map"].unique().tolist()
    planners = sdf["planner"].unique().tolist()

    fig = go.Figure()
    for p in planners:
        idx = sdf[sdf["planner"] == p].set_index("map")
        fig.add_trace(go.Bar(
            name=PLANNER_LABELS.get(p, p),
            x=maps,
            y=[idx.loc[m, "iterations"] if m in idx.index else None for m in maps],
            marker_color=PLANNER_COLORS.get(p, "#888888"),
        ))
    fig.update_layout(
        height=320, barmode="group",
        yaxis=dict(title="Iterations", showgrid=True, gridcolor="#E0E0E0"),
        xaxis=dict(tickangle=-30, title="Map"),
        margin=dict(l=10, r=10, t=30, b=80),
        plot_bgcolor="#FFFFFF", paper_bgcolor="#F9F9F9",
        font=dict(color="#555555"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
    )
    st.plotly_chart(fig, use_container_width=True)


# [8] Radar chart ------------------------------------------------------------
def _chart_radar_path_length(df: pd.DataFrame):
    st.markdown("**[8] Path Length Radar  (Planner coverage across maps)**")
    sdf = df[df["success"] & (df["path_length"] > 0)].copy()
    if sdf.empty:
        st.info("No successful data"); return

    maps = sorted(sdf["map"].unique().tolist())
    if len(maps) < 3:
        st.info("Radar chart requires at least 3 successful maps."); return

    categories = maps + [maps[0]]
    fig = go.Figure()
    for p in sdf["planner"].unique():
        idx  = sdf[sdf["planner"] == p].set_index("map")
        vals = [idx.loc[m, "path_length"] if m in idx.index else 0 for m in maps]
        vals.append(vals[0])
        fig.add_trace(go.Scatterpolar(
            r=vals, theta=categories, fill="toself",
            name=PLANNER_LABELS.get(p, p),
            line=dict(color=PLANNER_COLORS.get(p, "#888888")),
            opacity=0.6,
        ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, showgrid=True,
                                   gridcolor="#cccccc"),
                   angularaxis=dict(gridcolor="#cccccc")),
        paper_bgcolor="#f5f5f5",
        font=dict(color="#555555"),
        height=420,
        margin=dict(l=40, r=40, t=40, b=60),
        legend=dict(orientation="h", yanchor="bottom", y=-0.15,
                    x=0.5, xanchor="center"),
    )
    st.plotly_chart(fig, use_container_width=True)


# [9] Bubble overview --------------------------------------------------------
def _chart_bubble_overview(df: pd.DataFrame):
    st.markdown(
        "**[9] Performance Bubble Chart**  "
        "<small style='color:#888'>"
        "X = avg plan time (ms, log), Y = success rate (%), "
        "bubble size = avg path length</small>",
        unsafe_allow_html=True,
    )
    agg = df.groupby("planner").agg(
        avg_time    =("plan_time_ms", "mean"),
        success_rate=("success_rate", "mean"),
        avg_length  =("path_length",
                      lambda x: float(x[x > 0].mean()) if (x > 0).any() else 0),
    ).reset_index()
    if agg.empty:
        st.info("No data"); return

    max_len = agg["avg_length"].max()
    agg["bsize"] = agg["avg_length"].apply(
        lambda v: 20 + (v / max_len * 40) if max_len > 0 else 30
    )

    fig = go.Figure()
    for _, row in agg.iterrows():
        p = row["planner"]
        fig.add_trace(go.Scatter(
            x=[row["avg_time"]], y=[row["success_rate"]],
            mode="markers+text",
            text=[PLANNER_LABELS.get(p, p)],
            textposition="top center",
            marker=dict(
                size=row["bsize"],
                color=PLANNER_COLORS.get(p, "#888888"),
                opacity=0.85,
                line=dict(width=1.5, color="#ffffff"),
            ),
            name=PLANNER_LABELS.get(p, p),
            hovertemplate=(
                f"<b>{PLANNER_LABELS.get(p, p)}</b><br>"
                f"Avg plan time: {row['avg_time']:.1f} ms<br>"
                f"Success rate: {row['success_rate']:.1f}%<br>"
                f"Avg path length: {row['avg_length']:.2f} m"
                "<extra></extra>"
            ),
        ))

    fig.add_hline(y=50, line_dash="dot", line_color="#aaaaaa",
                  annotation_text="50% success rate",
                  annotation_position="bottom right")
    fig.update_layout(
        height=420,
        xaxis=dict(title="Avg Plan Time (ms, log scale)",
                   type="log", showgrid=True, gridcolor="#E0E0E0"),
        yaxis=dict(title="Success Rate (%)",
                   range=[-5, 115], showgrid=True, gridcolor="#E0E0E0"),
        plot_bgcolor="#FFFFFF", paper_bgcolor="#F9F9F9",
        font=dict(color="#555555"),
        margin=dict(l=10, r=10, t=30, b=10),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


# --- Detail table & download ------------------------------------------------
def _render_detail_table(df: pd.DataFrame):
    with st.expander("Detail Table & Download", expanded=False):
        disp = df[["planner_label", "map", "success", "success_rate",
                   "plan_time_ms", "path_length", "iterations", "error"]].copy()
        disp.columns = ["Planner", "Map", "Pass", "Success Rate (%)",
                        "Plan Time (ms)", "Path Length (m)", "Iterations", "Error"]
        disp["Pass"] = disp["Pass"].map({True: "Pass", False: "Fail"})
        for c in ["Success Rate (%)", "Plan Time (ms)", "Path Length (m)"]:
            disp[c] = disp[c].apply(
                lambda x: f"{x:.2f}" if isinstance(x, (float, int)) else x
            )
        disp["Iterations"] = disp["Iterations"].apply(
            lambda x: str(int(x)) if isinstance(x, (float, int)) and x > 0 else "-"
        )
        st.dataframe(disp, use_container_width=True, hide_index=True)

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download CSV Report", data=csv,
            file_name="bench_results.csv", mime="text/csv",
        )
