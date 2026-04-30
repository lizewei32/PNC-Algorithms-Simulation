"""
main.py
PNC Algorithm Simulation — 仿真主入口

用法示例:
    python main.py
    python main.py --planner rrt_star --controller stanley --map maze
    python main.py --planner astar --controller mpc --map corridor --no-viz
    python map_editor/editor.py     # 打开地图编辑器
"""
import argparse
import math
import os
import sys
import time

import yaml
import numpy as np


# ------------------------------------------------------------------
# 路径配置（使 common/maps/planning/control 可被导入）
# ------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from common.robot_state import RobotState, RobotParams
from common.path import Path
from maps.grid_map import GridMap
from planning import get_planner
from control import get_controller, ControlCommand


# ------------------------------------------------------------------
# 机器人运动学仿真
# ------------------------------------------------------------------

def simulate_step(
    state: RobotState,
    cmd: ControlCommand,
    robot_params: RobotParams,
) -> RobotState:
    """
    单步运动学积分（欧拉法）

    差分驱动模型:
        x_new   = x + v * cos(yaw) * dt
        y_new   = y + v * sin(yaw) * dt
        yaw_new = yaw + omega * dt
    """
    dt = robot_params.dt

    # 速度约束
    v = float(np.clip(cmd.linear_vel, robot_params.min_speed, robot_params.max_speed))
    omega = float(np.clip(cmd.angular_vel, -robot_params.max_angular_speed, robot_params.max_angular_speed))
    steer = float(np.clip(cmd.steer_angle, -robot_params.max_steer_angle, robot_params.max_steer_angle))

    new_x   = state.x + v * math.cos(state.yaw) * dt
    new_y   = state.y + v * math.sin(state.yaw) * dt
    new_yaw = state.yaw + omega * dt
    # 归一化 yaw
    new_yaw = (new_yaw + math.pi) % (2 * math.pi) - math.pi

    return RobotState(
        x=new_x, y=new_y, yaw=new_yaw,
        v=v, omega=omega, steer=steer,
    )


# ------------------------------------------------------------------
# 配置加载工具
# ------------------------------------------------------------------

def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------------
# 路径统计指标计算
# ------------------------------------------------------------------

def compute_path_stats(path: Path, grid_map: GridMap) -> dict:
    """
    计算规划路径的统计指标:
      - path_length      : 路径总长度 (m)
      - max_yaw_change   : 相邻路点最大角度变化 (deg)
      - total_yaw_change : 累计角度变化总量 (deg)
      - min_obs_dist     : 路径上距障碍物最近距离 (m)
    """
    import math
    from common.geometry import normalize_angle

    path_length = path.total_length

    # 角度变化统计
    yaws = path.yaws
    max_yaw_change = 0.0
    total_yaw_change = 0.0
    for i in range(1, len(yaws)):
        delta = abs(normalize_angle(yaws[i] - yaws[i - 1]))
        max_yaw_change = max(max_yaw_change, delta)
        total_yaw_change += delta

    # 路径上最近障碍物距离（每隔 5 个路点采样一次，兼顾精度与速度）
    min_obs_dist = float("inf")
    sample_step = max(1, len(path) // 200)
    for i in range(0, len(path), sample_step):
        wp = path[i]
        for obs in grid_map.obstacles:
            import math as _m
            d = _m.hypot(wp.x - obs.cx, wp.y - obs.cy) - getattr(obs, "radius", 0.0)
            # 矩形/多边形用中心近似
            min_obs_dist = min(min_obs_dist, max(0.0, d))
    if min_obs_dist == float("inf"):
        min_obs_dist = -1.0  # 无障碍物

    return {
        "path_length":      path_length,
        "max_yaw_change":   math.degrees(max_yaw_change),
        "total_yaw_change": math.degrees(total_yaw_change),
        "min_obs_dist":     min_obs_dist,
    }


def compute_robot_min_obs_dist(state: RobotState, grid_map: GridMap) -> float:
    """计算机器人当前位置到所有障碍物的最近距离 (m)"""
    import math
    min_d = float("inf")
    for obs in grid_map.obstacles:
        d = math.hypot(state.x - obs.cx, state.y - obs.cy) - getattr(obs, "radius", 0.0)
        min_d = min(min_d, max(0.0, d))
    return min_d if min_d < float("inf") else -1.0


def load_map(map_name: str) -> GridMap:
    dataset_dir = os.path.join(ROOT, "maps", "datasets")
    filepath = os.path.join(dataset_dir, f"{map_name}.json")
    if not os.path.exists(filepath):
        available = [f[:-5] for f in os.listdir(dataset_dir) if f.endswith(".json")]
        raise FileNotFoundError(
            f"地图文件未找到: {filepath}\n"
            f"可用地图: {available}"
        )
    print(f"[Main] 加载地图: {filepath}")
    grid_map = GridMap.load_from_file(filepath)
    return grid_map


# ------------------------------------------------------------------
# 主仿真循环
# ------------------------------------------------------------------

def run_simulation(
    planner_name: str = "astar",
    controller_name: str = "pure_pursuit",
    map_name: str = "simple_room",
    visualize: bool = True,
    max_steps: int = 2000,
    goal_tolerance: float = 0.5,
) -> dict:
    """
    执行一次完整的规划+控制仿真

    Returns:
        结果字典 {'success', 'steps', 'path_length', 'plan_time'}
    """
    config_dir = os.path.join(ROOT, "config")

    # 加载参数
    robot_params = RobotParams.from_dict(
        load_yaml(os.path.join(config_dir, "robot_params.yaml"))
    )
    planner_params = load_yaml(os.path.join(config_dir, "planner_params.yaml"))
    ctrl_params = load_yaml(os.path.join(config_dir, "controller_params.yaml"))

    # 加载地图
    grid_map = load_map(map_name)
    safety_margin = planner_params.get("common", {}).get("safety_margin", 0.15)
    grid_map.rasterize_obstacles(safety_margin=safety_margin)

    if grid_map.start is None or grid_map.goal is None:
        raise ValueError("地图中未设置起点或终点")

    start = grid_map.start
    goal = grid_map.goal

    # ------------------------------------------------------------------
    # 规划
    # ------------------------------------------------------------------
    PlannerClass = get_planner(planner_name)
    planner = PlannerClass(planner_params.get(planner_name, {}))
    print(f"[Main] 使用规划器: {planner_name}")

    path = planner.plan(start, goal, grid_map)
    if path is None or path.is_empty():
        print("[Main] ❌ 规划失败，无法找到路径")
        return {"success": False, "steps": 0, "path_length": 0.0, "plan_time": planner.plan_time}

    # 对路径进行插值平滑（步长 0.15 m）
    path = path.interpolate(step=0.15)
    print(f"[Main] ✓ 规划成功: {len(path)} 路点, "
          f"路径长度={path.total_length:.2f} m, "
          f"规划耗时={planner.plan_time*1000:.1f} ms")

    # 计算规划路径统计指标
    planner_stats = compute_path_stats(path, grid_map)
    planner_stats["plan_time_ms"] = planner.plan_time * 1000
    planner_stats["n_waypoints"]  = len(path)
    print(f"[Main] 路径统计: "
          f"最大角度变化={planner_stats['max_yaw_change']:.1f}°, "
          f"累计角度变化={planner_stats['total_yaw_change']:.1f}°, "
          f"距障碍物最近={planner_stats['min_obs_dist']:.2f} m")

    # ------------------------------------------------------------------
    # 控制器
    # ------------------------------------------------------------------
    CtrlClass = get_controller(controller_name)
    ctrl_cfg = ctrl_params.get(controller_name, {})
    ctrl_cfg["goal_tolerance"] = goal_tolerance
    controller = CtrlClass(ctrl_cfg)
    print(f"[Main] 使用控制器: {controller_name}")

    # ------------------------------------------------------------------
    # 初始化机器人状态
    # ------------------------------------------------------------------
    state = RobotState(x=start[0], y=start[1], yaw=0.0, v=0.0)

    # ------------------------------------------------------------------
    # 可视化初始化
    # ------------------------------------------------------------------
    viz = None
    if visualize:
        try:
            from visualization.visualizer import SimVisualizer
            viz = SimVisualizer(grid_map, title=f"PNC Sim | {planner_name} + {controller_name}")
            viz.set_planned_path(path)
        except Exception as e:
            print(f"[Main] ⚠ 可视化初始化失败: {e}，以非可视化模式运行")
            viz = None

    # ------------------------------------------------------------------
    # 仿真主循环
    # ------------------------------------------------------------------
    actual_path_xs = [state.x]
    actual_path_ys = [state.y]
    step = 0
    success = False

    print("[Main] 开始仿真循环...")
    for step in range(max_steps):
        # 检查是否到达终点
        dist_to_goal = math.hypot(state.x - goal[0], state.y - goal[1])
        if dist_to_goal <= goal_tolerance:
            success = True
            print(f"[Main] ✓ 到达目标点！步数={step}, 距离={dist_to_goal:.3f} m")
            break

        # 计算控制指令
        cmd = controller.compute(state, path, dt=robot_params.dt)

        # 仿真一步
        state = simulate_step(state, cmd, robot_params)
        actual_path_xs.append(state.x)
        actual_path_ys.append(state.y)

        # 实时计算机器人到障碍物最近距离
        robot_min_obs_dist = compute_robot_min_obs_dist(state, grid_map)

        # 更新可视化
        if viz is not None:
            viz.update(
                state,
                cmd_v=cmd.linear_vel,
                cmd_steer=cmd.steer_angle,
                planner_name=planner_name,
                controller_name=controller_name,
                planner_stats=planner_stats,
                robot_min_obs_dist=robot_min_obs_dist,
            )

    if not success:
        print(f"[Main] ❌ 未在 {max_steps} 步内到达目标点")

    # 计算实际路径长度
    actual_length = sum(
        math.hypot(actual_path_xs[i+1] - actual_path_xs[i],
                   actual_path_ys[i+1] - actual_path_ys[i])
        for i in range(len(actual_path_xs) - 1)
    )

    print(f"\n{'='*50}")
    print(f"  仿真结果")
    print(f"{'='*50}")
    print(f"  规划器     : {planner_name}")
    print(f"  控制器     : {controller_name}")
    print(f"  地图       : {map_name}")
    print(f"  成功       : {'✓' if success else '✗'}")
    print(f"  仿真步数   : {step}")
    print(f"  实际路径长度: {actual_length:.2f} m")
    print(f"  规划耗时   : {planner.plan_time*1000:.1f} ms")
    print(f"{'='*50}\n")

    if viz is not None:
        viz.show()

    return {
        "success": success,
        "steps": step,
        "path_length": actual_length,
        "plan_time": planner.plan_time,
    }


# ------------------------------------------------------------------
# 命令行入口
# ------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="机器人规划与控制仿真平台",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--planner", "-p",
        default="astar",
        choices=["astar", "dijkstra", "rrt", "rrt_star", "hybrid_astar"],
        help="规划算法 (默认: astar)",
    )
    parser.add_argument(
        "--controller", "-c",
        default="pure_pursuit",
        choices=["pid", "pure_pursuit", "stanley", "mpc"],
        help="控制算法 (默认: pure_pursuit)",
    )
    parser.add_argument(
        "--map", "-m",
        default="simple_room",
        help="地图名称，对应 maps/datasets/<name>.json (默认: simple_room)",
    )
    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="禁用实时可视化",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=2000,
        help="最大仿真步数 (默认: 2000)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_simulation(
        planner_name=args.planner,
        controller_name=args.controller,
        map_name=args.map,
        visualize=not args.no_viz,
        max_steps=args.max_steps,
    )
