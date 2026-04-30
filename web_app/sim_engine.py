"""
web_app/sim_engine.py
无界面仿真引擎，供 Streamlit 页面调用，返回完整轨迹数据
"""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import math
import time
import numpy as np
from typing import Optional

import yaml

from common.robot_state import RobotState, RobotParams
from common.path import Path
from maps.grid_map import GridMap
from planning import get_planner
from control import get_controller, ControlCommand


def _load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _expand_search_steps(raw_steps: list, grid_map) -> list:
    """
    把增量快照展开为每帧完整的累积坐标（flat x/y 列表）。
    快照格式统一为：
      grid/hybrid : {"type", "cx", "cy",   # closed 累积坐标（单调增长）
                     "ox", "oy",            # open 当前坐标（等步长抽取）
                     "cur_x", "cur_y"}      # 当前节点
      tree        : {"type", "nx", "ny",    # 累积节点坐标
                     "new_x", "new_y"}      # 本帧新节点
    """
    if not raw_steps:
        return []

    step_type = raw_steps[0].get("type", "grid")
    result = []

    if step_type in ("grid", "hybrid"):
        vis_cx: list = []   # 单调增长的可视化 closed 集
        vis_cy: list = []

        for s in raw_steps:
            batch = s.get("new_closed_batch", [])
            for nc in batch:
                if step_type == "grid":
                    wx, wy = grid_map.grid_to_world(nc[0], nc[1])
                else:
                    wx, wy = float(nc[0]), float(nc[1])
                vis_cx.append(wx)
                vis_cy.append(wy)

            # open set
            open_pts = s.get("open", [])
            if step_type == "grid":
                ox = [grid_map.grid_to_world(c, r)[0] for c, r in open_pts]
                oy = [grid_map.grid_to_world(c, r)[1] for c, r in open_pts]
            else:
                ox = [p[0] for p in open_pts]
                oy = [p[1] for p in open_pts]

            # 当前节点
            cur = s.get("current")
            if cur is not None:
                if step_type == "grid":
                    cur_x, cur_y = grid_map.grid_to_world(cur[0], cur[1])
                else:
                    cur_x, cur_y = cur[0], cur[1]
            else:
                cur_x, cur_y = None, None

            result.append({
                "type":  step_type,
                "cx": list(vis_cx), "cy": list(vis_cy),  # 单调增长，共享结构需拷贝
                "ox": ox,           "oy": oy,
                "cur_x": cur_x,     "cur_y": cur_y,
            })

    elif step_type == "jps":
        # JPS：jump points（closed） + 跳跃过程扫描格（scan），均单调增长
        vis_cx: list = []   # jump points (closed)
        vis_cy: list = []
        vis_sx: list = []   # scanned cells during jumps
        vis_sy: list = []

        for s in raw_steps:
            for nc in s.get("new_closed_batch", []):
                wx, wy = grid_map.grid_to_world(nc[0], nc[1])
                vis_cx.append(wx)
                vis_cy.append(wy)

            for nc in s.get("new_scan_batch", []):
                wx, wy = grid_map.grid_to_world(nc[0], nc[1])
                vis_sx.append(wx)
                vis_sy.append(wy)

            open_pts = s.get("open", [])
            ox = [grid_map.grid_to_world(c, r)[0] for c, r in open_pts]
            oy = [grid_map.grid_to_world(c, r)[1] for c, r in open_pts]

            cur = s.get("current")
            if cur is not None:
                cur_x, cur_y = grid_map.grid_to_world(cur[0], cur[1])
            else:
                cur_x, cur_y = None, None

            result.append({
                "type":  "jps",
                "cx":    list(vis_cx), "cy":    list(vis_cy),
                "sx":    list(vis_sx), "sy":    list(vis_sy),
                "ox":    ox,           "oy":    oy,
                "cur_x": cur_x,        "cur_y": cur_y,
            })

    elif step_type == "tree_bidir":  # RRT-Connect (two trees)
        acc_nx_a: list = []; acc_ny_a: list = []
        acc_ex_a: list = []; acc_ey_a: list = []
        acc_nx_b: list = []; acc_ny_b: list = []
        acc_ex_b: list = []; acc_ey_b: list = []

        for s in raw_steps:
            for nn in s.get("new_nodes_a", []):
                acc_nx_a.append(nn[0]); acc_ny_a.append(nn[1])
            for e in s.get("new_edges_a", []):
                acc_ex_a.extend([e[0], e[2], None])
                acc_ey_a.extend([e[1], e[3], None])
            for nn in s.get("new_nodes_b", []):
                acc_nx_b.append(nn[0]); acc_ny_b.append(nn[1])
            for e in s.get("new_edges_b", []):
                acc_ex_b.extend([e[0], e[2], None])
                acc_ey_b.extend([e[1], e[3], None])
            result.append({
                "type":  "tree_bidir",
                "nx_a": list(acc_nx_a), "ny_a": list(acc_ny_a),
                "ex_a": list(acc_ex_a), "ey_a": list(acc_ey_a),
                "nx_b": list(acc_nx_b), "ny_b": list(acc_ny_b),
                "ex_b": list(acc_ex_b), "ey_b": list(acc_ey_b),
            })

    elif step_type in ("em", "teb"):
        # EM / TEB 快照已为世界坐标，直接展开为展平的 x/y 列表
        for s in raw_steps:
            path_pts = s.get("path", [])
            e_pts    = s.get("e_step", [])
            result.append({
                "type":      step_type,
                "iteration": s.get("iteration", 0),
                "path_xs":   [p[0] for p in path_pts],
                "path_ys":   [p[1] for p in path_pts],
                "ref_xs":    [p[0] for p in e_pts],
                "ref_ys":    [p[1] for p in e_pts],
            })

    elif step_type == "dwa":
        # DWA 快照：当前位姿、候选轨迹、最优轨迹、已走路径
        for s in raw_steps:
            pos = s.get("pos", [0.0, 0.0, 0.0])
            best = s.get("best_traj", [])
            path_sf = s.get("path_so_far", [])

            # 候选轨迹展平为带 None 分隔的 x/y 序列（Plotly lines 格式）
            traj_xs: list = []
            traj_ys: list = []
            for traj in s.get("trajs", []):
                for (tx, ty) in traj:
                    traj_xs.append(tx)
                    traj_ys.append(ty)
                traj_xs.append(None)
                traj_ys.append(None)

            result.append({
                "type":       "dwa",
                "pos_x":      pos[0],
                "pos_y":      pos[1],
                "traj_xs":    traj_xs,
                "traj_ys":    traj_ys,
                "best_xs":    [p[0] for p in best],
                "best_ys":    [p[1] for p in best],
                "path_xs":    [p[0] for p in path_sf],
                "path_ys":    [p[1] for p in path_sf],
            })

    else:  # tree (RRT / RRT*)
        acc_nx: list = []
        acc_ny: list = []
        acc_ex: list = []   # edge x coords with None separators
        acc_ey: list = []   # edge y coords with None separators

        for s in raw_steps:
            batch = s.get("new_nodes_batch", [])
            edge_batch = s.get("new_edges_batch", [])
            for nn in batch:
                acc_nx.append(nn[0])
                acc_ny.append(nn[1])
            for e in edge_batch:
                px, py, cx, cy = e
                acc_ex.extend([px, cx, None])
                acc_ey.extend([py, cy, None])

            # 本帧高亮节点取 batch 最后一个
            last = batch[-1] if batch else None
            result.append({
                "type":  "tree",
                "nx": list(acc_nx), "ny": list(acc_ny),
                "ex": list(acc_ex), "ey": list(acc_ey),
                "new_x": last[0] if last else None,
                "new_y": last[1] if last else None,
            })

    return result


def _simulate_step(state: RobotState, cmd: ControlCommand, params: RobotParams) -> RobotState:
    dt = params.dt
    v     = float(np.clip(cmd.linear_vel,   params.min_speed,           params.max_speed))
    omega = float(np.clip(cmd.angular_vel,  -params.max_angular_speed,  params.max_angular_speed))
    steer = float(np.clip(cmd.steer_angle,  -params.max_steer_angle,    params.max_steer_angle))
    new_x   = state.x + v * math.cos(state.yaw) * dt
    new_y   = state.y + v * math.sin(state.yaw) * dt
    new_yaw = (state.yaw + omega * dt + math.pi) % (2 * math.pi) - math.pi
    return RobotState(x=new_x, y=new_y, yaw=new_yaw, v=v, omega=omega, steer=steer)


def run_simulation_headless(
    planner_name: str,
    controller_name: str,
    grid_map: GridMap,
    max_steps: int = 2000,
    goal_tolerance: float = 0.5,
    progress_cb=None,   # callable(step, max_steps) for progress bar
) -> dict:
    """
    执行一次无界面仿真，返回完整结果字典：
      success, steps, plan_time_ms, path_length, actual_length,
      planned_path, actual_xs, actual_ys,
      time_log, speed_log, omega_log, accel_log,
      error_msg (若失败)
    """
    config_dir = os.path.join(ROOT, "config")

    try:
        robot_params  = RobotParams.from_dict(_load_yaml(os.path.join(config_dir, "robot_params.yaml")))
        planner_params = _load_yaml(os.path.join(config_dir, "planner_params.yaml"))
        ctrl_params    = _load_yaml(os.path.join(config_dir, "controller_params.yaml"))
    except Exception as e:
        return {"success": False, "error_msg": f"配置加载失败: {e}"}

    if grid_map.start is None or grid_map.goal is None:
        return {"success": False, "error_msg": "地图未设置起点或终点"}

    start = grid_map.start
    goal  = grid_map.goal

    safety_margin = planner_params.get("common", {}).get("safety_margin", 0.15)
    grid_map.rasterize_obstacles(safety_margin=safety_margin)

    # ── 规划 ────────────────────────────────────────────────────────
    try:
        PlannerClass = get_planner(planner_name)
        planner = PlannerClass(planner_params.get(planner_name, {}))
        planner.record_search = True   # 启用搜索过程记录
        t0 = time.perf_counter()
        path = planner.plan(start, goal, grid_map)
        plan_time_ms = (time.perf_counter() - t0) * 1000
        raw_steps = planner.get_search_steps()   # 增量搜索快照
        planner_iterations = planner._iterations  # 实际迭代次数

        # ── 把增量快照展开为累积坐标（flat x/y 列表），大幅减少序列化体积 ──
        search_steps = _expand_search_steps(raw_steps, grid_map)
    except Exception as e:
        return {"success": False, "error_msg": f"规划器异常: {e}"}

    if path is None or path.is_empty():
        return {"success": False, "error_msg": "规划失败，无法找到路径",
                "plan_time_ms": plan_time_ms}

    path = path.interpolate(step=0.15)
    planned_path = [(wp.x, wp.y) for wp in path]
    path_length = path.total_length

    # 路径统计
    from main import compute_path_stats
    path_stats = compute_path_stats(path, grid_map)
    path_stats["plan_time_ms"] = plan_time_ms
    path_stats["n_waypoints"]  = len(path)

    # ── 控制 ────────────────────────────────────────────────────────
    try:
        CtrlClass = get_controller(controller_name)
        ctrl_cfg = ctrl_params.get(controller_name, {})
        ctrl_cfg["goal_tolerance"] = goal_tolerance
        controller = CtrlClass(ctrl_cfg)
    except Exception as e:
        return {"success": False, "error_msg": f"控制器异常: {e}"}

    state = RobotState(x=start[0], y=start[1], yaw=0.0, v=0.0)

    # ── 仿真主循环 ────────────────────────────────────────────────
    actual_xs    = [state.x]
    actual_ys    = [state.y]
    time_log     = [0.0]
    speed_log    = [0.0]
    omega_log    = [0.0]
    accel_log    = [0.0]
    frames       = []           # 每帧机器人姿态 (x, y, yaw)
    prev_v       = 0.0
    success      = False
    step         = 0

    for step in range(max_steps):
        dist_to_goal = math.hypot(state.x - goal[0], state.y - goal[1])
        if dist_to_goal <= goal_tolerance:
            success = True
            break

        cmd   = controller.compute(state, path, dt=robot_params.dt)
        state = _simulate_step(state, cmd, robot_params)

        t = (step + 1) * robot_params.dt
        accel = (state.v - prev_v) / robot_params.dt
        prev_v = state.v

        actual_xs.append(state.x)
        actual_ys.append(state.y)
        time_log.append(t)
        speed_log.append(state.v)
        omega_log.append(state.omega)
        accel_log.append(accel)
        # 每 10 步记录一帧，减少数据量
        if step % 10 == 0:
            frames.append((state.x, state.y, state.yaw))

        if progress_cb and step % 50 == 0:
            progress_cb(step, max_steps)

    actual_length = sum(
        math.hypot(actual_xs[i+1] - actual_xs[i], actual_ys[i+1] - actual_ys[i])
        for i in range(len(actual_xs) - 1)
    )

    peak_v     = max(speed_log)
    peak_omega = max(abs(v) for v in omega_log)
    peak_accel = max(abs(a) for a in accel_log)
    travel_time = time_log[-1] if time_log else 0.0

    return {
        "success":       success,
        "steps":         step,
        "plan_time_ms":  plan_time_ms,
        "path_length":   path_length,
        "actual_length": actual_length,
        "planned_path":  planned_path,
        "actual_xs":     actual_xs,
        "actual_ys":     actual_ys,
        "time_log":      time_log,
        "speed_log":     speed_log,
        "omega_log":     omega_log,
        "accel_log":     accel_log,
        "frames":        frames,
        "path_stats":    path_stats,
        "peak_v":        peak_v,
        "peak_omega":    peak_omega,
        "peak_accel":    peak_accel,
        "travel_time":   travel_time,
        "search_steps":  search_steps,   # 规划搜索过程快照
        "iterations":    planner_iterations,  # 规划器实际迭代次数
        "grid_map":      grid_map,        # 供前端坐标转换用
        "error_msg":     "",
    }
