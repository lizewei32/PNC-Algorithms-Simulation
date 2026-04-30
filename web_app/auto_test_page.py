"""
web_app/pages/auto_test_page.py
Automated testing page.
Features:
  1. Run pytest unit tests and display results
  2. Matrix combination tests (planners x controllers x maps) with summary
"""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import subprocess
import time
import itertools
import json

import streamlit as st
import plotly.graph_objects as go
import pandas as pd

from web_app.utils import list_map_files, load_map, ALL_PLANNERS, ALL_CONTROLLERS
from web_app.sim_engine import run_simulation_headless

PLANNERS    = ALL_PLANNERS
CONTROLLERS = ALL_CONTROLLERS


def _init_state():
    if "pytest_output"   not in st.session_state:
        st.session_state.pytest_output   = None
    if "matrix_results"  not in st.session_state:
        st.session_state.matrix_results  = None
    if "matrix_running"  not in st.session_state:
        st.session_state.matrix_running  = False


def render():
    _init_state()
    st.title("Automated Testing")

    tab_unit, tab_matrix = st.tabs(["Unit Tests (pytest)", "Matrix Combination Tests"])

    with tab_unit:
        _render_unit_tests()

    with tab_matrix:
        _render_matrix_tests()


# ─────────────────────────────────────────────────────────────────────
# Tab 1: pytest unit tests
# ─────────────────────────────────────────────────────────────────────

def _render_unit_tests():
    st.subheader("Unit Tests (pytest)")
    st.caption("Run all pytest test cases under the `tests/` directory")

    col_run, col_sel = st.columns([2, 3])
    with col_sel:
        test_scope = st.radio(
            "Test Scope",
            ["All Tests", "Planning Only", "Control Only"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with col_run:
        run_btn = st.button("Run Unit Tests", type="primary", use_container_width=True)

    if run_btn:
        _run_pytest(test_scope)

    result = st.session_state.pytest_output
    if result is None:
        st.info("Click 'Run Unit Tests' to start.")
        return

    _render_pytest_result(result)


def _run_pytest(scope: str):
    scope_map = {
        "All Tests":     "tests/",
        "Planning Only": "tests/test_planning.py",
        "Control Only":  "tests/test_control.py",
    }
    test_path = scope_map.get(scope, "tests/")

    python_exe = sys.executable
    cmd = [python_exe, "-m", "pytest", test_path,
           "-v", "--tb=short", "--no-header",
           "--json-report", "--json-report-file=/tmp/pnc_pytest_report.json"]

    with st.spinner("Running pytest..."):
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd, cwd=ROOT, capture_output=True, text=True, timeout=120
            )
            elapsed = time.perf_counter() - t0
        except subprocess.TimeoutExpired:
            st.error("Test timed out (>120s)")
            return
        except Exception as e:
            st.error(f"Run failed: {e}")
            return

    json_report = None
    try:
        with open("/tmp/pnc_pytest_report.json") as f:
            json_report = json.load(f)
    except Exception:
        pass

    st.session_state.pytest_output = {
        "returncode":  proc.returncode,
        "stdout":      proc.stdout,
        "stderr":      proc.stderr,
        "elapsed":     elapsed,
        "json_report": json_report,
        "scope":       scope,
    }
    st.rerun()


def _render_pytest_result(result: dict):
    rc      = result["returncode"]
    elapsed = result["elapsed"]
    report  = result.get("json_report")

    if rc == 0:
        st.success(f"All tests passed! ({elapsed:.1f}s)")
    else:
        st.error(f"Some tests failed! ({elapsed:.1f}s)")

    if report:
        summary = report.get("summary", {})
        total   = summary.get("total",  0)
        passed  = summary.get("passed", 0)
        failed  = summary.get("failed", 0)
        error   = summary.get("error",  0)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total",   total)
        c2.metric("Passed",  passed)
        c3.metric("Failed",  failed)
        c4.metric("Errors",  error)

        tests = report.get("tests", [])
        if tests:
            rows = []
            for t in tests:
                outcome = t.get("outcome", "unknown")
                status  = "PASS" if outcome == "passed" else ("FAIL" if outcome == "failed" else "ERROR")
                dur     = t.get("call", {}).get("duration", 0)
                rows.append({
                    "Status":    status,
                    "Test Case": t.get("nodeid", ""),
                    "Time (s)":  f"{dur:.3f}",
                })
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)

    with st.expander("Raw pytest output"):
        stdout = result["stdout"] or ""
        stderr = result["stderr"] or ""
        st.code(stdout + ("\n\nSTDERR:\n" + stderr if stderr.strip() else ""), language="text")


# ─────────────────────────────────────────────────────────────────────
# Tab 2: Matrix combination tests
# ─────────────────────────────────────────────────────────────────────

def _render_matrix_tests():
    st.subheader("Matrix Combination Tests")
    st.caption("Batch test planners x controllers x maps and compare success rate and performance")

    map_names = list_map_files()
    if not map_names:
        st.warning("No maps found. Please create a map first.")
        return

    col1, col2, col3 = st.columns(3)
    with col1:
        sel_planners = st.multiselect("Planners", PLANNERS,
                                       default=["astar", "dijkstra"], key="mt_planners")
    with col2:
        sel_ctrl = st.multiselect("Controllers", CONTROLLERS,
                                   default=["pure_pursuit", "stanley"], key="mt_ctrls")
    with col3:
        sel_maps = st.multiselect("Maps", map_names,
                                   default=map_names[:1], key="mt_maps")

    col_p1, col_p2, _ = st.columns(3)
    max_steps      = col_p1.slider("Max Steps",        500, 3000, 1500, 100, key="mt_steps")
    goal_tolerance = col_p2.slider("Goal Tolerance (m)", 0.1, 2.0,  0.5,  0.1, key="mt_tol")

    n_combos = len(sel_planners) * len(sel_ctrl) * len(sel_maps)
    st.caption(f"**{n_combos}** combinations total")

    if not (sel_planners and sel_ctrl and sel_maps):
        st.warning("Please select at least one item from each category.")
        return

    run_btn = st.button(
        f"Run {n_combos} Combinations", type="primary",
        use_container_width=True, key="mt_run"
    )

    if run_btn:
        _run_matrix(sel_planners, sel_ctrl, sel_maps, max_steps, goal_tolerance)

    results = st.session_state.matrix_results
    if results is None:
        st.info("Configure the options above and click Run.")
        return

    _render_matrix_result(results)


def _run_matrix(planners, controllers, maps, max_steps, goal_tolerance):
    combos   = list(itertools.product(planners, controllers, maps))
    total    = len(combos)
    results  = []

    progress = st.progress(0, text="Preparing...")
    status   = st.empty()

    for i, (planner, ctrl, map_name) in enumerate(combos):
        status.markdown(
            f"**{i+1}/{total}**  `{planner}` + `{ctrl}` @ `{map_name}`"
        )
        try:
            gm = load_map(map_name)
        except Exception as e:
            results.append({
                "planner": planner, "controller": ctrl, "map": map_name,
                "success": False, "error": str(e),
                "plan_time_ms": 0, "path_length": 0,
                "actual_length": 0, "travel_time": 0,
                "peak_v": 0, "peak_omega": 0, "steps": 0,
            })
            progress.progress((i + 1) / total)
            continue

        t0 = time.perf_counter()
        res = run_simulation_headless(
            planner_name    = planner,
            controller_name = ctrl,
            grid_map        = gm,
            max_steps       = max_steps,
            goal_tolerance  = goal_tolerance,
        )
        wall = time.perf_counter() - t0

        results.append({
            "planner":       planner,
            "controller":    ctrl,
            "map":           map_name,
            "success":       res.get("success", False),
            "error":         res.get("error_msg", ""),
            "plan_time_ms":  res.get("plan_time_ms", 0),
            "path_length":   res.get("path_stats", {}).get("path_length", 0),
            "actual_length": res.get("actual_length", 0),
            "travel_time":   res.get("travel_time", 0),
            "peak_v":        res.get("peak_v", 0),
            "peak_omega":    res.get("peak_omega", 0),
            "steps":         res.get("steps", 0),
            "wall_time_s":   wall,
        })
        progress.progress((i + 1) / total)

    progress.empty()
    status.empty()
    st.session_state.matrix_results = results
    st.rerun()


def _render_matrix_result(results: list):
    df = pd.DataFrame(results)

    total   = len(df)
    passed  = int(df["success"].sum())
    failed  = total - passed
    rate    = passed / total * 100 if total else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total",        total)
    c2.metric("Passed",       passed)
    c3.metric("Failed",       failed)
    c4.metric("Success Rate", f"{rate:.1f}%")

    st.markdown("---")

    display_df = df[[
        "planner", "controller", "map", "success",
        "plan_time_ms", "path_length", "actual_length",
        "travel_time", "peak_v", "peak_omega", "error"
    ]].copy()
    display_df["success"] = display_df["success"].map({True: "PASS", False: "FAIL"})
    display_df.columns = [
        "Planner", "Controller", "Map", "Result",
        "Plan Time (ms)", "Path Length (m)", "Actual Dist (m)",
        "Travel Time (s)", "Peak v (m/s)", "Peak omega (rad/s)", "Error"
    ]
    for col in ["Plan Time (ms)", "Path Length (m)", "Actual Dist (m)",
                "Travel Time (s)", "Peak v (m/s)", "Peak omega (rad/s)"]:
        display_df[col] = display_df[col].apply(
            lambda x: f"{x:.2f}" if isinstance(x, float) else x
        )

    st.dataframe(display_df, use_container_width=True, hide_index=True)

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download CSV Report", data=csv,
                        file_name="matrix_test_results.csv", mime="text/csv")

    st.markdown("---")

    col_a, col_b = st.columns(2)

    with col_a:
        _plot_success_heatmap(df)

    with col_b:
        _plot_plan_time_bar(df)

    _plot_metrics_scatter(df)


def _plot_success_heatmap(df: pd.DataFrame):
    """Success rate heatmap: planner x controller (averaged over maps)"""
    st.markdown("**Success Rate Heatmap (Planner x Controller)**")
    pivot = df.groupby(["planner", "controller"])["success"].mean().unstack(fill_value=0)
    if pivot.empty:
        st.info("No data")
        return

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values * 100,
        x=pivot.columns.tolist(),
        y=pivot.index.tolist(),
        colorscale="RdYlGn",
        zmin=0, zmax=100,
        text=[[f"{v:.0f}%" for v in row] for row in pivot.values * 100],
        texttemplate="%{text}",
        colorbar=dict(title="Success %"),
    ))
    fig.update_layout(
        height=280,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Controller",
        yaxis_title="Planner",
    )
    st.plotly_chart(fig, use_container_width=True)


def _plot_plan_time_bar(df: pd.DataFrame):
    """Average plan time bar chart (successful runs only)"""
    st.markdown("**Average Plan Time (ms) per Planner**")
    success_df = df[df["success"] == True]
    if success_df.empty:
        st.info("No successful runs")
        return

    avg = success_df.groupby("planner")["plan_time_ms"].mean().reset_index()
    avg.columns = ["planner", "avg_ms"]

    fig = go.Figure(go.Bar(
        x=avg["planner"], y=avg["avg_ms"],
        marker_color="#2980b9",
        text=avg["avg_ms"].apply(lambda x: f"{x:.1f}ms"),
        textposition="outside",
    ))
    fig.update_layout(
        height=280,
        margin=dict(l=10, r=10, t=10, b=30),
        yaxis_title="Avg Plan Time (ms)",
        plot_bgcolor="white", paper_bgcolor="white",
        yaxis=dict(showgrid=True, gridcolor="#eee"),
    )
    st.plotly_chart(fig, use_container_width=True)


def _plot_metrics_scatter(df: pd.DataFrame):
    """Path length vs travel time scatter plot (successful runs)"""
    st.markdown("**Path Length vs Travel Time (successful runs)**")
    success_df = df[df["success"] == True].copy()
    if success_df.empty:
        st.info("No successful runs")
        return

    success_df["combo"] = success_df["planner"] + " + " + success_df["controller"]

    fig = go.Figure()
    for combo in success_df["combo"].unique():
        sub = success_df[success_df["combo"] == combo]
        fig.add_trace(go.Scatter(
            x=sub["path_length"], y=sub["travel_time"],
            mode="markers+text",
            text=sub["map"],
            textposition="top center",
            marker=dict(size=10),
            name=combo,
        ))

    fig.update_layout(
        height=320,
        xaxis_title="Path Length (m)",
        yaxis_title="Travel Time (s)",
        margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="white", paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.01),
        xaxis=dict(showgrid=True, gridcolor="#eee"),
        yaxis=dict(showgrid=True, gridcolor="#eee"),
    )
    st.plotly_chart(fig, use_container_width=True)

