"""
map_editor/editor.py
交互式地图编辑器（基于 Matplotlib + Tkinter 对话框）

操作说明:
  鼠标左键拖拽  : 放置障碍物（拖拽决定大小）
  鼠标右键点击  : 删除最近的障碍物
  's' 键       : 进入"设置起点"模式，再次左键点击地图确认
  'g' 键       : 进入"设置终点"模式，再次左键点击地图确认
  'S' 键       : 清除起点
  'G' 键       : 清除终点
  'r' 键       : 切换障碍物类型（圆形/矩形）
  'c' 键       : 清空所有障碍物
  'Ctrl+S'     : 保存地图（弹出另存为对话框）
  'Ctrl+O'     : 加载地图（弹出打开文件对话框）
  'Ctrl+N'     : 新建空白地图（弹出参数对话框）
  'q' 键       : 退出
"""
import math
import os
import json
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.widgets import Button

# 确保在脚本模式下可以独立运行
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from maps.grid_map import GridMap
from maps.obstacle import Obstacle, ObstacleType
from visualization.plot_utils import _draw_obstacle


class MapEditor:
    """
    交互式地图编辑器
    支持：地图加载、地图保存（另存为）、起始点/终点设置与清除
    """

    OBS_TYPES = [ObstacleType.CIRCLE, ObstacleType.RECTANGLE]

    def __init__(
        self,
        width: float = 20.0,
        height: float = 20.0,
        resolution: float = 0.1,
        name: str = "custom_map",
        save_dir: Optional[str] = None,
    ):
        self.grid_map = GridMap(width, height, resolution=resolution, name=name)
        self.save_dir = save_dir or os.path.join(
            os.path.dirname(__file__), "..", "maps", "datasets"
        )
        self._obs_type_idx = 0
        self._set_mode: Optional[str] = None  # 's' or 'g'
        self._press_pos: Optional[tuple] = None
        self._drag_preview = None
        self._status_msg: str = ""

        self._setup_figure()

    # ------------------------------------------------------------------
    # 界面初始化
    # ------------------------------------------------------------------

    def _setup_figure(self) -> None:
        # 留出底部空间放状态栏和按钮
        self.fig = plt.figure(figsize=(11, 11))
        # 主地图区域留出顶部标题和底部工具栏
        self.ax = self.fig.add_axes((0.05, 0.15, 0.90, 0.78))

        ox, oy = self.grid_map.origin
        self.ax.set_xlim(ox, ox + self.grid_map.width)
        self.ax.set_ylim(oy, oy + self.grid_map.height)
        self.ax.set_aspect("equal")
        self.ax.grid(True, linestyle="--", alpha=0.4)
        self.ax.set_xlabel("x (m)")
        self.ax.set_ylabel("y (m)")

        # 背景
        bg = patches.Rectangle(
            self.grid_map.origin, self.grid_map.width, self.grid_map.height,
            linewidth=2, edgecolor="#2c3e50", facecolor="#ecf0f1", zorder=1,
        )
        self.ax.add_patch(bg)

        # 底部工具按钮
        self._setup_buttons()

        # 状态栏文字
        self._status_text = self.fig.text(
            0.05, 0.01, "", fontsize=8, color="#2c3e50",
            verticalalignment="bottom",
        )

        # 绑定事件
        self.fig.canvas.mpl_connect("button_press_event", self._on_press)
        self.fig.canvas.mpl_connect("button_release_event", self._on_release)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

        self._redraw()

    def _setup_buttons(self) -> None:
        """在图底部创建功能按钮"""
        btn_defs = [
            # (label, left, callback)
            ("Load Map\n(Ctrl+O)",  0.05, self._btn_load),
            ("Save Map\n(Ctrl+S)",  0.22, self._btn_save),
            ("Set Start\n(s)",      0.39, self._btn_set_start),
            ("Set Goal\n(g)",       0.56, self._btn_set_goal),
            ("Clear All\n(c)",      0.73, self._btn_clear),
        ]
        self._buttons = []
        for label, left, cb in btn_defs:
            ax_btn = self.fig.add_axes((left, 0.04, 0.14, 0.06))
            btn = Button(ax_btn, label, color="#dfe6e9", hovercolor="#b2bec3")
            btn.label.set_fontsize(8)
            btn.on_clicked(cb)
            self._buttons.append(btn)  # 防止被 GC

    def _update_title(self) -> None:
        obs_name = self.OBS_TYPES[self._obs_type_idx].value
        mode_hint = ""
        if self._set_mode == "s":
            mode_hint = "  ▶ 点击地图设置起点"
        elif self._set_mode == "g":
            mode_hint = "  ▶ 点击地图设置终点"
        self.ax.set_title(
            f"地图编辑器 | {self.grid_map.name} | 障碍物: {obs_name}{mode_hint}\n"
            "左键拖拽=放置  右键=删除  r=切换类型  S=清除起点  G=清除终点  q=退出",
            fontsize=9,
        )

    def _update_status(self) -> None:
        """更新底部状态栏文字"""
        start = self.grid_map.start
        goal  = self.grid_map.goal
        s_str = f"起点: ({start[0]:.2f}, {start[1]:.2f})" if start else "起点: 未设置"
        g_str = f"终点: ({goal[0]:.2f}, {goal[1]:.2f})"   if goal  else "终点: 未设置"
        n_obs = len(self.grid_map.obstacles)
        extra = f"  |  {self._status_msg}" if self._status_msg else ""
        self._status_text.set_text(
            f"{s_str}    {g_str}    障碍物数: {n_obs}{extra}"
        )

    def _redraw(self) -> None:
        """重绘所有障碍物和起终点"""
        for artist in list(self.ax.patches):
            if artist.get_zorder() >= 3:
                artist.remove()
        for artist in list(self.ax.lines):
            artist.remove()

        for obs in self.grid_map.obstacles:
            _draw_obstacle(self.ax, obs)

        if self.grid_map.start:
            self.ax.plot(*self.grid_map.start, "go", markersize=14,
                         markeredgecolor="#27ae60", markeredgewidth=1.5,
                         label="Start", zorder=6)
            self.ax.annotate(
                f" S ({self.grid_map.start[0]:.1f}, {self.grid_map.start[1]:.1f})",
                xy=self.grid_map.start, fontsize=8, color="#27ae60",
                zorder=7, va="bottom",
            )
        if self.grid_map.goal:
            self.ax.plot(*self.grid_map.goal, "r*", markersize=18,
                         markeredgecolor="#c0392b", markeredgewidth=1.0,
                         label="Goal", zorder=6)
            self.ax.annotate(
                f" G ({self.grid_map.goal[0]:.1f}, {self.grid_map.goal[1]:.1f})",
                xy=self.grid_map.goal, fontsize=8, color="#c0392b",
                zorder=7, va="bottom",
            )

        self._update_title()
        self._update_status()
        self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------
    # 按钮回调
    # ------------------------------------------------------------------

    def _btn_load(self, _event=None) -> None:
        self._load()

    def _btn_save(self, _event=None) -> None:
        self._save()

    def _btn_set_start(self, _event=None) -> None:
        self._set_mode = "s"
        self._update_title()
        self.fig.canvas.draw_idle()

    def _btn_set_goal(self, _event=None) -> None:
        self._set_mode = "g"
        self._update_title()
        self.fig.canvas.draw_idle()

    def _btn_clear(self, _event=None) -> None:
        self.grid_map.clear_obstacles()
        self._status_msg = "已清空所有障碍物"
        self._redraw()

    # ------------------------------------------------------------------
    # 鼠标事件
    # ------------------------------------------------------------------

    def _on_press(self, event) -> None:
        if event.inaxes != self.ax or event.xdata is None:
            return
        x, y = event.xdata, event.ydata

        if self._set_mode == "s":
            self.grid_map.start = (x, y)
            self._set_mode = None
            self._status_msg = f"起点已设置: ({x:.2f}, {y:.2f})"
            self._redraw()
            return
        if self._set_mode == "g":
            self.grid_map.goal = (x, y)
            self._set_mode = None
            self._status_msg = f"终点已设置: ({x:.2f}, {y:.2f})"
            self._redraw()
            return

        if event.button == 1:
            self._press_pos = (x, y)
        elif event.button == 3:
            self._delete_nearest(x, y)

    def _on_release(self, event) -> None:
        if event.button != 1 or self._press_pos is None:
            return
        if event.inaxes != self.ax or event.xdata is None:
            self._press_pos = None
            return

        if self._drag_preview is not None:
            self._drag_preview.remove()
            self._drag_preview = None

        x0, y0 = self._press_pos
        x1, y1 = event.xdata, event.ydata
        self._press_pos = None

        obs_type = self.OBS_TYPES[self._obs_type_idx]
        if obs_type == ObstacleType.CIRCLE:
            radius = max(0.1, math.hypot(x1 - x0, y1 - y0))
            obs = Obstacle(obs_type=ObstacleType.CIRCLE, cx=x0, cy=y0, radius=radius)
        else:
            w = max(0.1, abs(x1 - x0))
            h = max(0.1, abs(y1 - y0))
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            obs = Obstacle(obs_type=ObstacleType.RECTANGLE, cx=cx, cy=cy, width=w, height=h)

        self.grid_map.add_obstacle(obs)
        self._status_msg = ""
        self._redraw()

    def _on_motion(self, event) -> None:
        if self._press_pos is None or event.inaxes != self.ax or event.xdata is None:
            return
        x0, y0 = self._press_pos
        x1, y1 = event.xdata, event.ydata

        if self._drag_preview is not None:
            self._drag_preview.remove()
            self._drag_preview = None

        obs_type = self.OBS_TYPES[self._obs_type_idx]
        if obs_type == ObstacleType.CIRCLE:
            r = max(0.05, math.hypot(x1 - x0, y1 - y0))
            self._drag_preview = patches.Circle(
                (x0, y0), r, color="#e74c3c", alpha=0.4, zorder=3,
            )
        else:
            w, h = max(0.05, abs(x1 - x0)), max(0.05, abs(y1 - y0))
            self._drag_preview = patches.Rectangle(
                (min(x0, x1), min(y0, y1)), w, h,
                color="#e74c3c", alpha=0.4, zorder=3,
            )
        self.ax.add_patch(self._drag_preview)
        self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------
    # 键盘事件
    # ------------------------------------------------------------------

    def _on_key(self, event) -> None:
        key = event.key
        if key == "s":
            self._set_mode = "s"
            self._update_title()
            self.fig.canvas.draw_idle()
        elif key == "g":
            self._set_mode = "g"
            self._update_title()
            self.fig.canvas.draw_idle()
        elif key == "S":
            self.grid_map.start = None
            self._status_msg = "起点已清除"
            self._redraw()
        elif key == "G":
            self.grid_map.goal = None
            self._status_msg = "终点已清除"
            self._redraw()
        elif key == "r":
            self._obs_type_idx = (self._obs_type_idx + 1) % len(self.OBS_TYPES)
            self._update_title()
            self.fig.canvas.draw_idle()
        elif key == "c":
            self.grid_map.clear_obstacles()
            self._status_msg = "已清空所有障碍物"
            self._redraw()
        elif key == "ctrl+s":
            self._save()
        elif key == "ctrl+o":
            self._load()
        elif key == "ctrl+n":
            self._new_map()
        elif key == "escape":
            # 取消当前模式
            self._set_mode = None
            self._update_title()
            self.fig.canvas.draw_idle()
        elif key == "q":
            plt.close(self.fig)

    # ------------------------------------------------------------------
    # 障碍物操作
    # ------------------------------------------------------------------

    def _delete_nearest(self, x: float, y: float) -> None:
        if not self.grid_map.obstacles:
            return
        dists = [math.hypot(obs.cx - x, obs.cy - y) for obs in self.grid_map.obstacles]
        idx = dists.index(min(dists))
        self.grid_map.remove_obstacle(idx)
        self._status_msg = "障碍物已删除"
        self._redraw()

    # ------------------------------------------------------------------
    # 地图保存 / 加载 / 新建
    # ------------------------------------------------------------------

    def _save(self) -> None:
        """弹出另存为对话框，保存当前地图"""
        import tkinter as tk
        from tkinter import filedialog, simpledialog, messagebox

        root = tk.Tk()
        root.withdraw()

        # 先让用户确认或修改地图名
        new_name = simpledialog.askstring(
            "保存地图",
            "请输入地图名称:",
            initialvalue=self.grid_map.name,
            parent=root,
        )
        if new_name is None:  # 用户取消
            root.destroy()
            return
        new_name = new_name.strip() or self.grid_map.name
        self.grid_map.name = new_name

        default_path = os.path.join(
            os.path.abspath(self.save_dir), f"{new_name}.json"
        )
        filepath = filedialog.asksaveasfilename(
            title="保存地图",
            initialdir=os.path.abspath(self.save_dir),
            initialfile=f"{new_name}.json",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            parent=root,
        )
        root.destroy()

        if not filepath:
            return

        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        self.grid_map.save(filepath)
        self._status_msg = f"已保存: {os.path.basename(filepath)}"
        self._update_status()
        self.fig.canvas.draw_idle()
        print(f"[Editor] 地图已保存: {filepath}")

    def _load(self) -> None:
        """弹出文件对话框，加载地图 JSON 文件"""
        import tkinter as tk
        from tkinter import filedialog, messagebox

        root = tk.Tk()
        root.withdraw()
        filepath = filedialog.askopenfilename(
            title="加载地图文件",
            initialdir=os.path.abspath(self.save_dir),
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            parent=root,
        )
        root.destroy()

        if not filepath:
            return

        try:
            self.grid_map = GridMap.load_from_file(filepath)
            # 更新坐标轴范围以适配新地图尺寸
            ox, oy = self.grid_map.origin
            self.ax.set_xlim(ox, ox + self.grid_map.width)
            self.ax.set_ylim(oy, oy + self.grid_map.height)
            # 调整背景矩形
            for artist in list(self.ax.patches):
                if artist.get_zorder() == 1:
                    artist.remove()
            bg = patches.Rectangle(
                self.grid_map.origin, self.grid_map.width, self.grid_map.height,
                linewidth=2, edgecolor="#2c3e50", facecolor="#ecf0f1", zorder=1,
            )
            self.ax.add_patch(bg)
            self._status_msg = f"已加载: {os.path.basename(filepath)}"
            self._redraw()
            print(f"[Editor] 地图已加载: {filepath}")
        except Exception as e:
            import tkinter.messagebox as mb
            mb.showerror("加载失败", str(e))
            print(f"[Editor] 加载失败: {e}")

    def _new_map(self) -> None:
        """弹出对话框新建空白地图"""
        import tkinter as tk
        from tkinter import simpledialog

        root = tk.Tk()
        root.withdraw()

        name = simpledialog.askstring("新建地图", "地图名称:", initialvalue="new_map", parent=root)
        if name is None:
            root.destroy()
            return
        try:
            w = float(simpledialog.askstring("新建地图", "地图宽度 (m):", initialvalue="20.0", parent=root) or "20")
            h = float(simpledialog.askstring("新建地图", "地图高度 (m):", initialvalue="20.0", parent=root) or "20")
            res = float(simpledialog.askstring("新建地图", "分辨率 (m/cell):", initialvalue="0.1", parent=root) or "0.1")
        except (ValueError, TypeError):
            root.destroy()
            return
        root.destroy()

        self.grid_map = GridMap(width=w, height=h, resolution=res, name=name.strip() or "new_map")
        ox, oy = self.grid_map.origin
        self.ax.set_xlim(ox, ox + self.grid_map.width)
        self.ax.set_ylim(oy, oy + self.grid_map.height)
        for artist in list(self.ax.patches):
            if artist.get_zorder() == 1:
                artist.remove()
        bg = patches.Rectangle(
            self.grid_map.origin, self.grid_map.width, self.grid_map.height,
            linewidth=2, edgecolor="#2c3e50", facecolor="#ecf0f1", zorder=1,
        )
        self.ax.add_patch(bg)
        self._status_msg = f"新地图: {self.grid_map.name}"
        self._redraw()

    def run(self) -> GridMap:
        plt.show()
        return self.grid_map


# ------------------------------------------------------------------
# 独立运行入口
# ------------------------------------------------------------------

if __name__ == "__main__":
    editor = MapEditor(width=20.0, height=20.0, resolution=0.1, name="my_map")
    result_map = editor.run()
    print(f"编辑完成: {result_map}")
