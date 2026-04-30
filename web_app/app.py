"""
web_app/app.py
PNC Algorithm Simulation — Streamlit 前端主入口

运行方式:
    .venv/bin/streamlit run web_app/app.py
"""
import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import streamlit as st

st.set_page_config(
    page_title="PNC Algorithm Sim",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── 全局样式（Tesla 极简哑光深色）──────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500&display=swap');

/* ── 全局字体与页面底色 ─────────────────────────────────────────── */
html, body, [data-testid="stAppViewContainer"],
[data-testid="stMain"], .main, .block-container {
    background-color: #FFFFFF !important;
    font-family: Inter, -apple-system, BlinkMacSystemFont, Roboto,
                 'PingFang SC', 'Microsoft YaHei', sans-serif !important;
    color: #111111 !important;
}

/* ── 内容区背景 ─────────────────────────────────────────────────── */
[data-testid="stMain"] > div { background-color: #FFFFFF !important; }
section[data-testid="stSidebar"] + div { background-color: #FFFFFF !important; }

/* ── 侧边栏 ─────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: #F5F5F5 !important;
    border-right: 1px solid #E0E0E0 !important;
}
[data-testid="stSidebar"] * { color: #111111 !important; }
[data-testid="stSidebar"] hr { border-color: #E0E0E0 !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #555555 !important;
    font-size: 14px;
    font-weight: 400;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    color: #111111 !important;
    font-weight: 500;
}

/* ── 标题/文字 ──────────────────────────────────────────────────── */
h1, h2, h3, h4 { color: #111111 !important; font-weight: 300 !important; letter-spacing: -0.2px; }
p, li, span, div { color: #111111; }
[data-testid="stCaption"], small { color: #555555 !important; }
[data-testid="stMarkdownContainer"] p { color: #555555; font-size: 14px; }

/* ── 卡片 / 容器 ─────────────────────────────────────────────────── */
[data-testid="stContainer"] {
    background: #F9F9F9 !important;
    border: 1px solid #E0E0E0 !important;
    border-radius: 8px !important;
    padding: 20px !important;
}
[data-testid="element-container"] { color: #111111; }

/* ── 指标卡片 ───────────────────────────────────────────────────── */
.metric-card {
    background: #F9F9F9;
    border: 1px solid #E0E0E0;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 4px 0;
}
[data-testid="stMetric"] {
    background: #F9F9F9;
    border: 1px solid #E0E0E0;
    border-radius: 8px;
    padding: 12px 16px;
}
[data-testid="stMetricLabel"] { color: #555555 !important; font-size: 12px !important; }
[data-testid="stMetricValue"] { color: #111111 !important; font-weight: 400 !important; }

/* ── 状态徽章 ───────────────────────────────────────────────────── */
.success-badge {
    background: #F0F0F0; color: #111111;
    border: 1px solid #CCCCCC;
    border-radius: 4px; padding: 2px 10px; font-size: 12px; font-weight: 500;
}
.fail-badge {
    background: #F9F9F9; color: #888888;
    border: 1px solid #E0E0E0;
    border-radius: 4px; padding: 2px 10px; font-size: 12px; font-weight: 500;
}

/* ── Primary 按钮 ────────────────────────────────────────────────── */
button[data-testid="baseButton-primary"],
button[kind="primary"] {
    background-color: #FFFFFF !important;
    border: 1px solid #CCCCCC !important;
    color: #111111 !important;
    border-radius: 6px !important;
    font-weight: 500 !important;
    transition: all 0.2s ease !important;
}
button[data-testid="baseButton-primary"]:hover,
button[kind="primary"]:hover {
    background-color: #F0F0F0 !important;
    border-color: #AAAAAA !important;
}
button[data-testid="baseButton-primary"]:active,
button[kind="primary"]:active {
    background-color: #E0E0E0 !important;
}
button[data-testid="baseButton-primary"]:disabled,
button[kind="primary"]:disabled {
    background-color: #F5F5F5 !important;
    border-color: #E0E0E0 !important;
    color: #AAAAAA !important;
}

/* ── Secondary / 普通按钮 ───────────────────────────────────────── */
button[data-testid="baseButton-secondary"],
button[kind="secondary"] {
    background-color: #FFFFFF !important;
    border: 1px solid #CCCCCC !important;
    color: #111111 !important;
    border-radius: 6px !important;
    font-weight: 500 !important;
    transition: all 0.2s ease !important;
}
button[data-testid="baseButton-secondary"]:hover,
button[kind="secondary"]:hover {
    background-color: #F0F0F0 !important;
    border-color: #AAAAAA !important;
}

/* ── 输入框 ─────────────────────────────────────────────────────── */
input, textarea,
[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea {
    background-color: #FFFFFF !important;
    border: 1px solid #CCCCCC !important;
    color: #111111 !important;
    border-radius: 6px !important;
}
[data-baseweb="input"]:focus-within,
[data-baseweb="textarea"]:focus-within {
    border-color: #888888 !important;
    box-shadow: none !important;
}
input::placeholder, textarea::placeholder { color: #AAAAAA !important; }

/* ── Selectbox / Dropdown ───────────────────────────────────────── */
[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border: 1px solid #CCCCCC !important;
    color: #111111 !important;
    border-radius: 6px !important;
}
[data-baseweb="select"] > div:focus-within {
    border-color: #888888 !important;
    box-shadow: none !important;
}
[data-baseweb="popover"] [data-baseweb="menu"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E0E0E0 !important;
}
[data-baseweb="option"] { background-color: #FFFFFF !important; color: #111111 !important; }
[data-baseweb="option"]:hover { background-color: #F5F5F5 !important; }

/* ── Multiselect 标签 ───────────────────────────────────────────── */
[data-testid="stMultiSelect"] span[data-baseweb="tag"] {
    background-color: #FFFFFF !important;
    border: 1px solid #CCCCCC !important;
    color: #111111 !important;
    border-radius: 4px !important;
}
[data-testid="stMultiSelect"] span[data-baseweb="tag"] svg { fill: #111111 !important; }
[data-testid="stMultiSelect"] li[aria-selected="true"] {
    background-color: #F0F0F0 !important; color: #111111 !important;
}
[data-testid="stMultiSelect"] [data-baseweb="select"] > div:focus-within {
    border-color: #888888 !important; box-shadow: none !important;
}

/* ── NumberInput ────────────────────────────────────────────────── */
[data-testid="stNumberInput"] input {
    background-color: #FFFFFF !important;
    border-color: #CCCCCC !important;
    color: #111111 !important;
}

/* ── Tabs ───────────────────────────────────────────────────────── */
[data-testid="stTabs"] [role="tablist"] {
    background: #FFFFFF !important;
    border-bottom: 1px solid #E0E0E0 !important;
    gap: 4px;
}
[data-testid="stTabs"] button[role="tab"] {
    color: #888888 !important;
    background: transparent !important;
    border: none !important;
    font-weight: 400 !important;
    transition: color 0.2s ease !important;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: #111111 !important;
    font-weight: 500 !important;
    border-bottom: 2px solid #111111 !important;
}

/* ── Radio ──────────────────────────────────────────────────────── */
[data-testid="stRadio"] label { color: #555555 !important; font-size: 14px; }
[data-testid="stRadio"] [data-testid="stMarkdownContainer"] p { color: #111111 !important; }

/* ── Expander ───────────────────────────────────────────────────── */
[data-testid="stExpander"] {
    background: #F9F9F9 !important;
    border: 1px solid #E0E0E0 !important;
    border-radius: 6px !important;
}
[data-testid="stExpander"] summary { color: #111111 !important; }

/* ── Info / Warning / Error alerts ─────────────────────────────── */
[data-testid="stAlert"] {
    background: #F9F9F9 !important;
    border: 1px solid #E0E0E0 !important;
    border-radius: 6px !important;
    color: #555555 !important;
}

/* ── Progress bar ───────────────────────────────────────────────── */
[data-testid="stProgress"] > div > div {
    background-color: #E0E0E0 !important;
}
[data-testid="stProgress"] > div > div > div {
    background-color: #333333 !important;
}

/* ── Divider ────────────────────────────────────────────────────── */
hr { border-color: #E0E0E0 !important; }

/* ── Scrollbar ──────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #F5F5F5; }
::-webkit-scrollbar-thumb { background: #CCCCCC; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #AAAAAA; }
</style>
""", unsafe_allow_html=True)

from web_app import map_editor_page, simulation_page, auto_test_page, batch_benchmark_page, compare_page

# ── 侧边栏导航 ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Robot Simulation Platform")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["MapEditor", "Simulation", "Compare", "AutoTest", "Benchmark"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown(
        "<small>Planning: A* · Dijkstra · Bidirectional A* · Theta* · JPS · RRT · RRT* · RRT-Connect · Hybrid A*<br>"
        "Control: Pure_pursuit · Stanley · PID · MPC</small>",
        unsafe_allow_html=True,
    )

# ── 页面切换检测：切换时清除上一页面的临时状态，然后 rerun ─────────
_prev_page = st.session_state.get("_current_page", page)
if _prev_page != page:
    if _prev_page.startswith("Map Editor"):
        for _k in ("draw_mode", "poly_vertices", "circle_center",
                   "show_new_map_form", "show_resize_form", "editor_msg"):
            st.session_state.pop(_k, None)
    st.session_state["_current_page"] = page
    st.rerun()

# ── Page Routing ─────────────────────────────────────────────────────────
if page.startswith("MapEditor"):
    map_editor_page.render()
elif page.startswith("AutoTest"):
    auto_test_page.render()
elif page.startswith("Benchmark"):
    batch_benchmark_page.render()
elif page.startswith("Compare"):
    compare_page.render()
else:
    simulation_page.render()
