#!/usr/bin/env python3
"""
generate_maps.py
批量生成多类型不同难度的障碍物地图
"""
import json
import random
import math
from pathlib import Path


class MapGenerator:
    """地图生成器"""
    
    def __init__(self, width=20.0, height=20.0, resolution=0.1):
        self.width = width
        self.height = height
        self.resolution = resolution
        self.origin = [0.0, 0.0]
        self.start = [1.0, 1.0]
        self.goal = [width - 2.0, height - 2.0]
    
    def create_base_map(self, name):
        """创建基础地图结构"""
        return {
            "name": name,
            "width": self.width,
            "height": self.height,
            "origin": self.origin,
            "resolution": self.resolution,
            "start": self.start,
            "goal": self.goal,
            "obstacles": []
        }
    
    # ===================================================================
    # 1. 散点障碍物地图（Scattered Obstacles）
    # ===================================================================
    
    def generate_scattered_easy(self):
        """生成简单散点障碍物地图（少量、稀疏）"""
        map_data = self.create_base_map("scattered_easy")
        obstacles = []
        
        # 5-8个随机散落的圆形和矩形障碍物
        num_obstacles = random.randint(5, 8)
        for i in range(num_obstacles):
            if random.random() < 0.6:  # 60% 圆形
                obstacles.append({
                    "type": "circle",
                    "cx": random.uniform(3, self.width - 3),
                    "cy": random.uniform(3, self.height - 3),
                    "radius": random.uniform(0.5, 1.2)
                })
            else:  # 40% 矩形
                obstacles.append({
                    "type": "rectangle",
                    "cx": random.uniform(3, self.width - 3),
                    "cy": random.uniform(3, self.height - 3),
                    "width": random.uniform(1.5, 2.5),
                    "height": random.uniform(1.5, 2.5),
                    "angle": random.uniform(0, math.pi)
                })
        
        map_data["obstacles"] = obstacles
        return map_data
    
    def generate_scattered_medium(self):
        """生成中等散点障碍物地图（中等数量、中等密度）"""
        map_data = self.create_base_map("scattered_medium")
        obstacles = []
        
        # 12-18个障碍物，包括圆形、矩形和多边形
        num_obstacles = random.randint(12, 18)
        for i in range(num_obstacles):
            obs_type = random.choice(['circle', 'circle', 'rectangle', 'rectangle', 'polygon'])
            
            if obs_type == 'circle':
                obstacles.append({
                    "type": "circle",
                    "cx": random.uniform(2, self.width - 2),
                    "cy": random.uniform(2, self.height - 2),
                    "radius": random.uniform(0.4, 1.5)
                })
            elif obs_type == 'rectangle':
                obstacles.append({
                    "type": "rectangle",
                    "cx": random.uniform(2, self.width - 2),
                    "cy": random.uniform(2, self.height - 2),
                    "width": random.uniform(1.0, 3.0),
                    "height": random.uniform(1.0, 3.0),
                    "angle": random.uniform(0, math.pi)
                })
            else:  # polygon
                cx = random.uniform(3, self.width - 3)
                cy = random.uniform(3, self.height - 3)
                n_sides = random.randint(3, 6)
                radius = random.uniform(0.8, 1.5)
                vertices = []
                for j in range(n_sides):
                    angle = 2 * math.pi * j / n_sides
                    vertices.append([
                        cx + radius * math.cos(angle),
                        cy + radius * math.sin(angle)
                    ])
                obstacles.append({
                    "type": "polygon",
                    "vertices": vertices
                })
        
        map_data["obstacles"] = obstacles
        return map_data
    
    def generate_scattered_hard(self):
        """生成困难散点障碍物地图（大量、密集）"""
        map_data = self.create_base_map("scattered_hard")
        obstacles = []
        
        # 25-35个障碍物，密集分布
        num_obstacles = random.randint(25, 35)
        for i in range(num_obstacles):
            obs_type = random.choice(['circle', 'rectangle', 'polygon'])
            
            if obs_type == 'circle':
                obstacles.append({
                    "type": "circle",
                    "cx": random.uniform(1.5, self.width - 1.5),
                    "cy": random.uniform(1.5, self.height - 1.5),
                    "radius": random.uniform(0.3, 1.0)
                })
            elif obs_type == 'rectangle':
                obstacles.append({
                    "type": "rectangle",
                    "cx": random.uniform(1.5, self.width - 1.5),
                    "cy": random.uniform(1.5, self.height - 1.5),
                    "width": random.uniform(0.8, 2.0),
                    "height": random.uniform(0.8, 2.0),
                    "angle": random.uniform(0, 2 * math.pi)
                })
            else:
                cx = random.uniform(2, self.width - 2)
                cy = random.uniform(2, self.height - 2)
                n_sides = random.randint(3, 5)
                radius = random.uniform(0.5, 1.2)
                vertices = []
                for j in range(n_sides):
                    angle = 2 * math.pi * j / n_sides + random.uniform(-0.2, 0.2)
                    vertices.append([
                        cx + radius * math.cos(angle),
                        cy + radius * math.sin(angle)
                    ])
                obstacles.append({
                    "type": "polygon",
                    "vertices": vertices
                })
        
        map_data["obstacles"] = obstacles
        return map_data
    
    # ===================================================================
    # 2. 全包围障碍物地图（Fully Enclosed）
    # ===================================================================
    
    def generate_enclosed_easy(self):
        """生成简单全包围地图（单个中心障碍物，四周有开口）"""
        map_data = self.create_base_map("enclosed_easy")
        obstacles = []
        
        # 中心大型圆形障碍物
        obstacles.append({
            "type": "circle",
            "cx": self.width / 2,
            "cy": self.height / 2,
            "radius": 4.0
        })
        
        # 四周墙壁（留有通道）
        wall_thickness = 0.5
        gap_size = 4.0
        
        # 上墙（左右两段，中间留空）
        obstacles.append({
            "type": "rectangle",
            "cx": (self.width / 2 - gap_size) / 2,
            "cy": self.height - wall_thickness / 2,
            "width": self.width / 2 - gap_size,
            "height": wall_thickness,
            "angle": 0.0
        })
        obstacles.append({
            "type": "rectangle",
            "cx": self.width / 2 + gap_size + (self.width / 2 - gap_size) / 2,
            "cy": self.height - wall_thickness / 2,
            "width": self.width / 2 - gap_size,
            "height": wall_thickness,
            "angle": 0.0
        })
        
        # 下墙（左右两段，中间留空）
        obstacles.append({
            "type": "rectangle",
            "cx": (self.width / 2 - gap_size) / 2,
            "cy": wall_thickness / 2,
            "width": self.width / 2 - gap_size,
            "height": wall_thickness,
            "angle": 0.0
        })
        obstacles.append({
            "type": "rectangle",
            "cx": self.width / 2 + gap_size + (self.width / 2 - gap_size) / 2,
            "cy": wall_thickness / 2,
            "width": self.width / 2 - gap_size,
            "height": wall_thickness,
            "angle": 0.0
        })
        
        map_data["obstacles"] = obstacles
        return map_data
    
    def generate_enclosed_medium(self):
        """生成中等全包围地图（多个房间，窄通道连接）"""
        map_data = self.create_base_map("enclosed_medium")
        obstacles = []
        
        wall_thickness = 0.5
        
        # 创建十字型分隔，形成4个房间
        # 垂直墙（上下两段，中间留通道）
        passage_width = 2.5
        obstacles.append({
            "type": "rectangle",
            "cx": self.width / 2,
            "cy": self.height / 4,
            "width": wall_thickness,
            "height": self.height / 2 - passage_width,
            "angle": 0.0
        })
        obstacles.append({
            "type": "rectangle",
            "cx": self.width / 2,
            "cy": 3 * self.height / 4,
            "width": wall_thickness,
            "height": self.height / 2 - passage_width,
            "angle": 0.0
        })
        
        # 水平墙（左右两段，中间留通道）
        obstacles.append({
            "type": "rectangle",
            "cx": self.width / 4,
            "cy": self.height / 2,
            "width": self.width / 2 - passage_width,
            "height": wall_thickness,
            "angle": 0.0
        })
        obstacles.append({
            "type": "rectangle",
            "cx": 3 * self.width / 4,
            "cy": self.height / 2,
            "width": self.width / 2 - passage_width,
            "height": wall_thickness,
            "angle": 0.0
        })
        
        # 每个房间内添加1-2个障碍物
        room_centers = [
            (self.width / 4, self.height / 4),
            (3 * self.width / 4, self.height / 4),
            (self.width / 4, 3 * self.height / 4),
            (3 * self.width / 4, 3 * self.height / 4)
        ]
        
        for cx, cy in room_centers:
            if random.random() < 0.7:
                obstacles.append({
                    "type": "circle",
                    "cx": cx + random.uniform(-1.5, 1.5),
                    "cy": cy + random.uniform(-1.5, 1.5),
                    "radius": random.uniform(0.5, 1.2)
                })
        
        map_data["obstacles"] = obstacles
        return map_data
    
    def generate_enclosed_hard(self):
        """生成困难全包围地图（复杂房间结构，多层嵌套）"""
        map_data = self.create_base_map("enclosed_hard")
        obstacles = []
        
        wall_thickness = 0.4
        
        # 外围墙（留小出入口）
        door_size = 2.0
        # 上墙
        obstacles.append({
            "type": "rectangle",
            "cx": self.width / 2,
            "cy": self.height - wall_thickness / 2,
            "width": self.width - door_size,
            "height": wall_thickness,
            "angle": 0.0
        })
        # 下墙
        obstacles.append({
            "type": "rectangle",
            "cx": self.width / 2,
            "cy": wall_thickness / 2,
            "width": self.width - door_size,
            "height": wall_thickness,
            "angle": 0.0
        })
        # 左墙
        obstacles.append({
            "type": "rectangle",
            "cx": wall_thickness / 2,
            "cy": self.height / 2,
            "width": wall_thickness,
            "height": self.height - door_size,
            "angle": 0.0
        })
        # 右墙
        obstacles.append({
            "type": "rectangle",
            "cx": self.width - wall_thickness / 2,
            "cy": self.height / 2,
            "width": wall_thickness,
            "height": self.height - door_size,
            "angle": 0.0
        })
        
        # 内部创建多层隔断
        # 第一层：中心区域
        center_size = 6.0
        center_door = 1.5
        obstacles.extend([
            # 上
            {"type": "rectangle", "cx": self.width / 2, "cy": self.height / 2 + center_size / 2,
             "width": center_size - center_door, "height": wall_thickness, "angle": 0.0},
            # 下
            {"type": "rectangle", "cx": self.width / 2, "cy": self.height / 2 - center_size / 2,
             "width": center_size - center_door, "height": wall_thickness, "angle": 0.0},
            # 左
            {"type": "rectangle", "cx": self.width / 2 - center_size / 2, "cy": self.height / 2,
             "width": wall_thickness, "height": center_size - center_door, "angle": 0.0},
            # 右
            {"type": "rectangle", "cx": self.width / 2 + center_size / 2, "cy": self.height / 2,
             "width": wall_thickness, "height": center_size - center_door, "angle": 0.0},
        ])
        
        # 随机添加内部障碍物
        for _ in range(8):
            obstacles.append({
                "type": random.choice(["circle", "rectangle"]),
                "cx": random.uniform(3, self.width - 3),
                "cy": random.uniform(3, self.height - 3),
                "radius": random.uniform(0.4, 0.8),
                "width": random.uniform(0.8, 1.5),
                "height": random.uniform(0.8, 1.5),
                "angle": random.uniform(0, math.pi)
            })
        
        map_data["obstacles"] = obstacles
        return map_data
    
    # ===================================================================
    # 3. 半包围障碍物地图（Partially Enclosed）
    # ===================================================================
    
    def generate_half_enclosed_easy(self):
        """生成简单半包围地图（C型障碍）"""
        map_data = self.create_base_map("half_enclosed_easy")
        obstacles = []
        
        wall_thickness = 0.8
        
        # C型结构：左、上、下三面墙
        # 左墙
        obstacles.append({
            "type": "rectangle",
            "cx": 5.0,
            "cy": self.height / 2,
            "width": wall_thickness,
            "height": 12.0,
            "angle": 0.0
        })
        # 上墙
        obstacles.append({
            "type": "rectangle",
            "cx": 10.0,
            "cy": self.height / 2 + 6.0,
            "width": 10.0,
            "height": wall_thickness,
            "angle": 0.0
        })
        # 下墙
        obstacles.append({
            "type": "rectangle",
            "cx": 10.0,
            "cy": self.height / 2 - 6.0,
            "width": 10.0,
            "height": wall_thickness,
            "angle": 0.0
        })
        
        # 内部添加几个小障碍物
        obstacles.extend([
            {"type": "circle", "cx": 8.0, "cy": 10.0, "radius": 1.0},
            {"type": "circle", "cx": 12.0, "cy": 14.0, "radius": 0.8},
            {"type": "rectangle", "cx": 15.0, "cy": 10.0, "width": 2.0, "height": 1.5, "angle": 0.3}
        ])
        
        map_data["obstacles"] = obstacles
        return map_data
    
    def generate_half_enclosed_medium(self):
        """生成中等半包围地图（U型通道）"""
        map_data = self.create_base_map("half_enclosed_medium")
        obstacles = []
        
        wall_thickness = 0.6
        
        # U型结构
        # 左竖墙
        obstacles.append({
            "type": "rectangle",
            "cx": 4.0,
            "cy": self.height / 2,
            "width": wall_thickness,
            "height": 14.0,
            "angle": 0.0
        })
        # 底横墙
        obstacles.append({
            "type": "rectangle",
            "cx": 10.0,
            "cy": 3.0,
            "width": 12.0,
            "height": wall_thickness,
            "angle": 0.0
        })
        # 右竖墙
        obstacles.append({
            "type": "rectangle",
            "cx": 16.0,
            "cy": self.height / 2,
            "width": wall_thickness,
            "height": 14.0,
            "angle": 0.0
        })
        
        # U型内部添加障碍物
        internal_obstacles = [
            {"type": "circle", "cx": 7.0, "cy": 6.0, "radius": 1.0},
            {"type": "circle", "cx": 13.0, "cy": 6.0, "radius": 1.0},
            {"type": "rectangle", "cx": 10.0, "cy": 8.0, "width": 2.5, "height": 1.5, "angle": 0.0},
            {"type": "circle", "cx": 7.0, "cy": 12.0, "radius": 0.8},
            {"type": "circle", "cx": 13.0, "cy": 12.0, "radius": 0.8}
        ]
        obstacles.extend(internal_obstacles)
        
        map_data["obstacles"] = obstacles
        return map_data
    
    def generate_half_enclosed_hard(self):
        """生成困难半包围地图（多个嵌套半包围结构）"""
        map_data = self.create_base_map("half_enclosed_hard")
        obstacles = []
        
        wall_thickness = 0.5
        
        # 外层L型
        obstacles.extend([
            {"type": "rectangle", "cx": 3.0, "cy": 10.0, "width": wall_thickness, "height": 20.0, "angle": 0.0},
            {"type": "rectangle", "cx": 10.0, "cy": 17.0, "width": 14.0, "height": wall_thickness, "angle": 0.0}
        ])
        
        # 内层反L型
        obstacles.extend([
            {"type": "rectangle", "cx": 17.0, "cy": 10.0, "width": wall_thickness, "height": 14.0, "angle": 0.0},
            {"type": "rectangle", "cx": 10.0, "cy": 3.0, "width": 14.0, "height": wall_thickness, "angle": 0.0}
        ])
        
        # 中间层Z型连接
        obstacles.extend([
            {"type": "rectangle", "cx": 8.0, "cy": 10.0, "width": wall_thickness, "height": 8.0, "angle": 0.0},
            {"type": "rectangle", "cx": 12.0, "cy": 10.0, "width": wall_thickness, "height": 8.0, "angle": 0.0}
        ])
        
        # 填充随机障碍物
        for _ in range(12):
            obstacles.append({
                "type": random.choice(["circle", "rectangle"]),
                "cx": random.uniform(5, 15),
                "cy": random.uniform(5, 15),
                "radius": random.uniform(0.3, 0.7),
                "width": random.uniform(0.8, 1.5),
                "height": random.uniform(0.8, 1.5),
                "angle": random.uniform(0, math.pi)
            })
        
        map_data["obstacles"] = obstacles
        return map_data
    
    # ===================================================================
    # 4. 迷宫型障碍物地图（Maze）
    # ===================================================================
    
    def generate_maze_easy(self):
        """生成简单迷宫（少量墙壁）"""
        map_data = self.create_base_map("maze_easy")
        obstacles = []
        
        wall_thickness = 0.5
        
        # 简单十字迷宫
        walls = [
            # 垂直墙
            {"cx": 6.0, "cy": 5.0, "width": wall_thickness, "height": 10.0},
            {"cx": 14.0, "cy": 15.0, "width": wall_thickness, "height": 10.0},
            # 水平墙
            {"cx": 10.0, "cy": 10.0, "width": 10.0, "height": wall_thickness},
        ]
        
        for w in walls:
            obstacles.append({
                "type": "rectangle",
                "cx": w["cx"],
                "cy": w["cy"],
                "width": w["width"],
                "height": w["height"],
                "angle": 0.0
            })
        
        map_data["obstacles"] = obstacles
        return map_data
    
    def generate_maze_medium(self):
        """生成中等迷宫（网格状）"""
        map_data = self.create_base_map("maze_medium")
        obstacles = []
        
        wall_thickness = 0.4
        grid_size = 4.0
        
        # 创建网格迷宫
        for i in range(5):
            x = 4.0 + i * grid_size
            # 垂直墙（随机留出口）
            if random.random() < 0.7:
                gap_y = random.choice([6.0, 10.0, 14.0])
                # 下半段
                obstacles.append({
                    "type": "rectangle",
                    "cx": x,
                    "cy": (4.0 + gap_y - 2.0) / 2,
                    "width": wall_thickness,
                    "height": gap_y - 4.0,
                    "angle": 0.0
                })
                # 上半段
                obstacles.append({
                    "type": "rectangle",
                    "cx": x,
                    "cy": gap_y + 2.0 + (16.0 - gap_y - 2.0) / 2,
                    "width": wall_thickness,
                    "height": 16.0 - gap_y - 2.0,
                    "angle": 0.0
                })
        
        for j in range(4):
            y = 6.0 + j * grid_size
            # 水平墙（随机留出口）
            if random.random() < 0.7:
                gap_x = random.choice([6.0, 10.0, 14.0])
                # 左半段
                obstacles.append({
                    "type": "rectangle",
                    "cx": (4.0 + gap_x - 2.0) / 2,
                    "cy": y,
                    "width": gap_x - 4.0,
                    "height": wall_thickness,
                    "angle": 0.0
                })
                # 右半段
                obstacles.append({
                    "type": "rectangle",
                    "cx": gap_x + 2.0 + (16.0 - gap_x - 2.0) / 2,
                    "cy": y,
                    "width": 16.0 - gap_x - 2.0,
                    "height": wall_thickness,
                    "angle": 0.0
                })
        
        map_data["obstacles"] = obstacles
        return map_data
    
    def generate_maze_hard(self):
        """生成困难迷宫（复杂分支）"""
        map_data = self.create_base_map("maze_hard")
        obstacles = []
        
        wall_thickness = 0.4
        
        # 复杂迷宫结构（密集网格 + 随机墙）
        # 主要垂直墙
        v_walls = [
            {"cx": 3.0, "cy": 10.0, "height": 16.0},
            {"cx": 6.0, "cy": 8.0, "height": 12.0},
            {"cx": 9.0, "cy": 12.0, "height": 16.0},
            {"cx": 12.0, "cy": 7.0, "height": 10.0},
            {"cx": 15.0, "cy": 13.0, "height": 14.0},
            {"cx": 17.0, "cy": 9.0, "height": 12.0}
        ]
        
        for vw in v_walls:
            # 随机留1-2个缺口
            gaps = random.sample([0.25, 0.5, 0.75], k=random.randint(1, 2))
            y_base = vw["cy"] - vw["height"] / 2
            segments = []
            last = 0.0
            for gap_ratio in sorted(gaps):
                gap_pos = gap_ratio
                if gap_pos - last > 0.15:
                    segments.append((last, gap_pos - 0.1))
                last = gap_pos + 0.1
            if 1.0 - last > 0.15:
                segments.append((last, 1.0))
            
            for seg_start, seg_end in segments:
                seg_height = (seg_end - seg_start) * vw["height"]
                seg_cy = y_base + (seg_start + seg_end) / 2 * vw["height"]
                obstacles.append({
                    "type": "rectangle",
                    "cx": vw["cx"],
                    "cy": seg_cy,
                    "width": wall_thickness,
                    "height": seg_height,
                    "angle": 0.0
                })
        
        # 主要水平墙
        h_walls = [
            {"cy": 4.0, "cx": 10.0, "width": 16.0},
            {"cy": 7.0, "cx": 8.0, "width": 10.0},
            {"cy": 10.0, "cx": 12.0, "width": 12.0},
            {"cy": 13.0, "cx": 7.0, "width": 8.0},
            {"cy": 16.0, "cx": 14.0, "width": 10.0}
        ]
        
        for hw in h_walls:
            # 随机留1-2个缺口
            gaps = random.sample([0.3, 0.5, 0.7], k=random.randint(1, 2))
            x_base = hw["cx"] - hw["width"] / 2
            segments = []
            last = 0.0
            for gap_ratio in sorted(gaps):
                gap_pos = gap_ratio
                if gap_pos - last > 0.15:
                    segments.append((last, gap_pos - 0.1))
                last = gap_pos + 0.1
            if 1.0 - last > 0.15:
                segments.append((last, 1.0))
            
            for seg_start, seg_end in segments:
                seg_width = (seg_end - seg_start) * hw["width"]
                seg_cx = x_base + (seg_start + seg_end) / 2 * hw["width"]
                obstacles.append({
                    "type": "rectangle",
                    "cx": seg_cx,
                    "cy": hw["cy"],
                    "width": seg_width,
                    "height": wall_thickness,
                    "angle": 0.0
                })
        
        map_data["obstacles"] = obstacles
        return map_data
    
    # ===================================================================
    # 5. 长走廊型地图（Corridor）
    # ===================================================================
    
    def generate_corridor_easy(self):
        """生成简单长走廊（单一宽走廊）"""
        map_data = self.create_base_map("corridor_easy")
        obstacles = []
        
        wall_thickness = 0.5
        corridor_width = 4.0
        
        # 水平长走廊
        # 上墙
        obstacles.append({
            "type": "rectangle",
            "cx": self.width / 2,
            "cy": self.height / 2 + corridor_width / 2,
            "width": 16.0,
            "height": wall_thickness,
            "angle": 0.0
        })
        # 下墙
        obstacles.append({
            "type": "rectangle",
            "cx": self.width / 2,
            "cy": self.height / 2 - corridor_width / 2,
            "width": 16.0,
            "height": wall_thickness,
            "angle": 0.0
        })
        
        # 走廊内添加少量障碍物
        obstacles.extend([
            {"type": "circle", "cx": 7.0, "cy": 10.0, "radius": 0.6},
            {"type": "circle", "cx": 13.0, "cy": 10.0, "radius": 0.6},
            {"type": "rectangle", "cx": 10.0, "cy": 10.0, "width": 1.0, "height": 1.0, "angle": 0.3}
        ])
        
        map_data["obstacles"] = obstacles
        return map_data
    
    def generate_corridor_medium(self):
        """生成中等长走廊（L型或Z型走廊）"""
        map_data = self.create_base_map("corridor_medium")
        obstacles = []
        
        wall_thickness = 0.5
        corridor_width = 3.0
        
        # Z型走廊
        # 左下水平段
        obstacles.extend([
            {"type": "rectangle", "cx": 5.0, "cy": 5.5, "width": 8.0, "height": wall_thickness, "angle": 0.0},
            {"type": "rectangle", "cx": 5.0, "cy": 2.5, "width": 8.0, "height": wall_thickness, "angle": 0.0}
        ])
        
        # 中间垂直段
        obstacles.extend([
            {"type": "rectangle", "cx": 8.5, "cy": 10.0, "width": wall_thickness, "height": 10.0, "angle": 0.0},
            {"type": "rectangle", "cx": 11.5, "cy": 10.0, "width": wall_thickness, "height": 10.0, "angle": 0.0}
        ])
        
        # 右上水平段
        obstacles.extend([
            {"type": "rectangle", "cx": 15.0, "cy": 14.5, "width": 8.0, "height": wall_thickness, "angle": 0.0},
            {"type": "rectangle", "cx": 15.0, "cy": 17.5, "width": 8.0, "height": wall_thickness, "angle": 0.0}
        ])
        
        # 走廊内障碍物
        obstacles.extend([
            {"type": "circle", "cx": 4.0, "cy": 4.0, "radius": 0.5},
            {"type": "circle", "cx": 10.0, "cy": 8.0, "radius": 0.6},
            {"type": "circle", "cx": 10.0, "cy": 12.0, "radius": 0.6},
            {"type": "circle", "cx": 16.0, "cy": 16.0, "radius": 0.5}
        ])
        
        map_data["obstacles"] = obstacles
        return map_data
    
    def generate_corridor_hard(self):
        """生成困难长走廊（多段窄走廊网络）"""
        map_data = self.create_base_map("corridor_hard")
        obstacles = []
        
        wall_thickness = 0.4
        corridor_width = 2.5
        
        # 创建复杂走廊网络
        # 主要水平走廊
        h_corridors = [
            {"cy": 4.0, "cx_start": 2.0, "cx_end": 10.0},
            {"cy": 8.0, "cx_start": 6.0, "cx_end": 18.0},
            {"cy": 12.0, "cx_start": 2.0, "cx_end": 14.0},
            {"cy": 16.0, "cx_start": 8.0, "cx_end": 18.0}
        ]
        
        for hc in h_corridors:
            width = hc["cx_end"] - hc["cx_start"]
            cx = (hc["cx_start"] + hc["cx_end"]) / 2
            obstacles.extend([
                {"type": "rectangle", "cx": cx, "cy": hc["cy"] + corridor_width/2, 
                 "width": width, "height": wall_thickness, "angle": 0.0},
                {"type": "rectangle", "cx": cx, "cy": hc["cy"] - corridor_width/2, 
                 "width": width, "height": wall_thickness, "angle": 0.0}
            ])
        
        # 主要垂直走廊（连接水平走廊）
        v_corridors = [
            {"cx": 6.0, "cy_start": 4.0, "cy_end": 12.0},
            {"cx": 10.0, "cy_start": 4.0, "cy_end": 8.0},
            {"cx": 14.0, "cy_start": 8.0, "cy_end": 16.0}
        ]
        
        for vc in v_corridors:
            height = vc["cy_end"] - vc["cy_start"]
            cy = (vc["cy_start"] + vc["cy_end"]) / 2
            obstacles.extend([
                {"type": "rectangle", "cx": vc["cx"] + corridor_width/2, "cy": cy,
                 "width": wall_thickness, "height": height, "angle": 0.0},
                {"type": "rectangle", "cx": vc["cx"] - corridor_width/2, "cy": cy,
                 "width": wall_thickness, "height": height, "angle": 0.0}
            ])
        
        # 走廊内密集障碍物
        for _ in range(15):
            obstacles.append({
                "type": "circle",
                "cx": random.uniform(3, 17),
                "cy": random.uniform(3, 17),
                "radius": random.uniform(0.2, 0.4)
            })
        
        map_data["obstacles"] = obstacles
        return map_data
    
    # ===================================================================
    # 6. 异形多边形障碍物地图（Irregular Polygon）
    # ===================================================================
    
    def generate_polygon_easy(self):
        """生成简单异形多边形地图（少量规则多边形）"""
        map_data = self.create_base_map("polygon_easy")
        obstacles = []
        
        # 三角形
        obstacles.append({
            "type": "polygon",
            "vertices": [
                [5.0, 4.0],
                [7.0, 4.0],
                [6.0, 7.0]
            ]
        })
        
        # 五边形
        cx, cy, radius = 10.0, 6.0, 2.0
        vertices = []
        for i in range(5):
            angle = 2 * math.pi * i / 5 - math.pi / 2
            vertices.append([
                cx + radius * math.cos(angle),
                cy + radius * math.sin(angle)
            ])
        obstacles.append({"type": "polygon", "vertices": vertices})
        
        # 六边形
        cx, cy, radius = 15.0, 10.0, 1.8
        vertices = []
        for i in range(6):
            angle = 2 * math.pi * i / 6
            vertices.append([
                cx + radius * math.cos(angle),
                cy + radius * math.sin(angle)
            ])
        obstacles.append({"type": "polygon", "vertices": vertices})
        
        # 星形（八角星）
        cx, cy = 7.0, 14.0
        vertices = []
        for i in range(8):
            angle = 2 * math.pi * i / 8
            r = 2.0 if i % 2 == 0 else 1.0
            vertices.append([
                cx + r * math.cos(angle),
                cy + r * math.sin(angle)
            ])
        obstacles.append({"type": "polygon", "vertices": vertices})
        
        # 梯形
        obstacles.append({
            "type": "polygon",
            "vertices": [
                [12.0, 14.0],
                [16.0, 14.0],
                [17.0, 17.0],
                [11.0, 17.0]
            ]
        })
        
        map_data["obstacles"] = obstacles
        return map_data
    
    def generate_polygon_medium(self):
        """生成中等异形多边形地图（不规则多边形混合）"""
        map_data = self.create_base_map("polygon_medium")
        obstacles = []
        
        # L形多边形
        obstacles.append({
            "type": "polygon",
            "vertices": [
                [3.0, 3.0],
                [7.0, 3.0],
                [7.0, 5.0],
                [5.0, 5.0],
                [5.0, 7.0],
                [3.0, 7.0]
            ]
        })
        
        # T形多边形
        obstacles.append({
            "type": "polygon",
            "vertices": [
                [9.0, 3.0],
                [15.0, 3.0],
                [15.0, 5.0],
                [13.0, 5.0],
                [13.0, 8.0],
                [11.0, 8.0],
                [11.0, 5.0],
                [9.0, 5.0]
            ]
        })
        
        # 凹多边形（箭头形）
        obstacles.append({
            "type": "polygon",
            "vertices": [
                [17.0, 6.0],
                [18.5, 8.0],
                [17.0, 10.0],
                [16.0, 10.0],
                [16.0, 7.0],
                [14.0, 7.0],
                [16.0, 5.0],
                [16.0, 6.0]
            ]
        })
        
        # 不规则星形
        cx, cy = 6.0, 12.0
        vertices = []
        for i in range(10):
            angle = 2 * math.pi * i / 10 - math.pi / 2
            r = 2.5 if i % 2 == 0 else 1.2
            vertices.append([
                cx + r * math.cos(angle),
                cy + r * math.sin(angle)
            ])
        obstacles.append({"type": "polygon", "vertices": vertices})
        
        # 不规则四边形
        obstacles.append({
            "type": "polygon",
            "vertices": [
                [10.0, 11.0],
                [14.0, 10.0],
                [15.0, 13.5],
                [11.0, 14.0]
            ]
        })
        
        # 复杂凹多边形
        obstacles.append({
            "type": "polygon",
            "vertices": [
                [3.0, 15.0],
                [5.0, 15.0],
                [5.0, 16.0],
                [4.5, 16.0],
                [4.5, 18.0],
                [5.5, 18.0],
                [5.5, 16.5],
                [6.0, 16.5],
                [6.0, 18.5],
                [3.0, 18.5]
            ]
        })
        
        # 不规则六边形
        obstacles.append({
            "type": "polygon",
            "vertices": [
                [16.5, 15.0],
                [18.0, 15.5],
                [18.5, 17.0],
                [17.5, 18.5],
                [15.5, 18.0],
                [15.0, 16.5]
            ]
        })
        
        map_data["obstacles"] = obstacles
        return map_data
    
    def generate_polygon_hard(self):
        """生成困难异形多边形地图（大量复杂不规则多边形）"""
        map_data = self.create_base_map("polygon_hard")
        obstacles = []
        
        # 随机生成多个不规则凹多边形
        for i in range(8):
            cx = random.uniform(4, 16)
            cy = random.uniform(4, 16)
            n_vertices = random.randint(5, 10)
            
            # 生成不规则多边形
            vertices = []
            base_radius = random.uniform(1.0, 2.0)
            for j in range(n_vertices):
                angle = 2 * math.pi * j / n_vertices + random.uniform(-0.3, 0.3)
                radius = base_radius * random.uniform(0.5, 1.5)
                vertices.append([
                    cx + radius * math.cos(angle),
                    cy + radius * math.sin(angle)
                ])
            obstacles.append({"type": "polygon", "vertices": vertices})
        
        # 添加几个特殊形状
        # 螺旋形多边形
        cx, cy = 10.0, 10.0
        vertices = []
        for i in range(12):
            angle = 3 * math.pi * i / 12
            radius = 0.5 + i * 0.3
            vertices.append([
                cx + radius * math.cos(angle),
                cy + radius * math.sin(angle)
            ])
        obstacles.append({"type": "polygon", "vertices": vertices})
        
        # 锯齿形
        vertices = []
        for i in range(10):
            x = 2.0 + i * 0.8
            y = 3.0 if i % 2 == 0 else 5.0
            vertices.append([x, y])
        obstacles.append({"type": "polygon", "vertices": vertices})
        
        # 波浪形多边形
        vertices = []
        for i in range(20):
            x = 2.0 + i * 0.4
            y = 17.0 + 1.5 * math.sin(i * 0.5)
            vertices.append([x, y])
        # 返回路径
        for i in range(20):
            x = 10.0 - i * 0.4
            y = 15.5
            vertices.append([x, y])
        obstacles.append({"type": "polygon", "vertices": vertices})
        
        # 十字形多边形
        obstacles.append({
            "type": "polygon",
            "vertices": [
                [14.0, 2.0],
                [16.0, 2.0],
                [16.0, 5.0],
                [18.0, 5.0],
                [18.0, 7.0],
                [16.0, 7.0],
                [16.0, 10.0],
                [14.0, 10.0],
                [14.0, 7.0],
                [12.0, 7.0],
                [12.0, 5.0],
                [14.0, 5.0]
            ]
        })
        
        map_data["obstacles"] = obstacles
        return map_data


def main():
    """主函数：生成所有地图"""
    output_dir = Path(__file__).parent / "maps" / "datasets"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    generator = MapGenerator(width=20.0, height=20.0)
    
    # 定义所有要生成的地图
    map_configs = [
        # 散点障碍物
        ("scattered_easy", generator.generate_scattered_easy),
        ("scattered_medium", generator.generate_scattered_medium),
        ("scattered_hard", generator.generate_scattered_hard),
        
        # 全包围障碍物
        ("enclosed_easy", generator.generate_enclosed_easy),
        ("enclosed_medium", generator.generate_enclosed_medium),
        ("enclosed_hard", generator.generate_enclosed_hard),
        
        # 半包围障碍物
        ("half_enclosed_easy", generator.generate_half_enclosed_easy),
        ("half_enclosed_medium", generator.generate_half_enclosed_medium),
        ("half_enclosed_hard", generator.generate_half_enclosed_hard),
        
        # 迷宫型
        ("maze_easy", generator.generate_maze_easy),
        ("maze_medium", generator.generate_maze_medium),
        ("maze_hard", generator.generate_maze_hard),
        
        # 长走廊型
        ("corridor_easy", generator.generate_corridor_easy),
        ("corridor_medium", generator.generate_corridor_medium),
        ("corridor_hard", generator.generate_corridor_hard),
        
        # 异形多边形
        ("polygon_easy", generator.generate_polygon_easy),
        ("polygon_medium", generator.generate_polygon_medium),
        ("polygon_hard", generator.generate_polygon_hard),
    ]
    
    print("开始批量生成地图...")
    print("=" * 60)
    
    for name, gen_func in map_configs:
        map_data = gen_func()
        output_file = output_dir / f"{name}.json"
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(map_data, f, indent=2, ensure_ascii=False)
        
        num_obstacles = len(map_data["obstacles"])
        print(f"✓ 已生成: {name:25s} | 障碍物数量: {num_obstacles:3d} | {output_file}")
    
    print("=" * 60)
    print(f"✓ 所有地图已生成完成！共 {len(map_configs)} 个地图")
    print(f"✓ 保存目录: {output_dir}")


if __name__ == "__main__":
    random.seed(42)  # 设置随机种子以保证可重复性
    main()
