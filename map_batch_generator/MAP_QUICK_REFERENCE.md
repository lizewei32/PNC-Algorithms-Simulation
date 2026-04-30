# 地图快速参考表

## 📋 所有地图汇总（18个）

| 类型 | 难度 | 文件名 | 障碍物数 | 主要特征 | 推荐算法 |
|------|------|--------|----------|----------|----------|
| **散点** | 简单 | `scattered_easy.json` | 5-8 | 稀疏圆形矩形障碍物 | A*, RRT, Pure Pursuit |
| **散点** | 中等 | `scattered_medium.json` | 12-18 | 中密度混合形状 | A*, RRT*, Stanley |
| **散点** | 困难 | `scattered_hard.json` | 25-35 | 高密度复杂分布 | Hybrid A*, MPC |
| **全包围** | 简单 | `enclosed_easy.json` | 5 | 中心障碍+四周墙 | A*, Dijkstra |
| **全包围** | 中等 | `enclosed_medium.json` | 6 | 十字分隔四房间 | A*, Hybrid A* |
| **全包围** | 困难 | `enclosed_hard.json` | 16 | 多层嵌套隔断 | Hybrid A*, RRT* |
| **半包围** | 简单 | `half_enclosed_easy.json` | 6 | C型结构 | A*, Pure Pursuit |
| **半包围** | 中等 | `half_enclosed_medium.json` | 8 | U型通道 | A*, Stanley |
| **半包围** | 困难 | `half_enclosed_hard.json` | 18 | 多重嵌套L/Z型 | Hybrid A*, MPC |
| **迷宫** | 简单 | `maze_easy.json` | 3 | 简单十字迷宫 | A*, BFS |
| **迷宫** | 中等 | `maze_medium.json` | 14 | 网格状随机出口 | A*, Dijkstra |
| **迷宫** | 困难 | `maze_hard.json` | 24 | 复杂分支密集墙 | A*, DFS, Dijkstra |
| **走廊** | 简单 | `corridor_easy.json` | 5 | 单一宽走廊 | Pure Pursuit, Stanley |
| **走廊** | 中等 | `corridor_medium.json` | 10 | Z型走廊转折 | Stanley, MPC |
| **走廊** | 困难 | `corridor_hard.json` | 29 | 窄走廊网络 | MPC, Stanley |
| **多边形** | 简单 | `polygon_easy.json` | 5 | 规则多边形 | A*, RRT |
| **多边形** | 中等 | `polygon_medium.json` | 7 | 不规则凹多边形 | A*, RRT* |
| **多边形** | 困难 | `polygon_hard.json` | 12 | 复杂异形多边形 | Hybrid A*, RRT* |

---

## 🎯 按应用场景选择地图

### 办公室/室内导航
- `scattered_medium.json` - 办公桌椅等散落物品
- `polygon_medium.json` - 不规则家具
- `half_enclosed_easy.json` - 半开放空间

### 仓库/物流
- `corridor_hard.json` - 货架通道
- `maze_medium.json` - 复杂仓库布局
- `enclosed_medium.json` - 多个存储区域

### 走廊/通道
- `corridor_easy.json` - 基础走廊
- `corridor_medium.json` - 带转角走廊
- `corridor_hard.json` - 复杂通道网络

### 复杂环境
- `scattered_hard.json` - 密集障碍物
- `polygon_hard.json` - 不规则形状
- `maze_hard.json` - 迷宫式布局

### 教学演示
- `scattered_easy.json` - 简单避障
- `enclosed_easy.json` - 基础规划
- `polygon_easy.json` - 几何形状

---

## 🔧 按算法类型选择测试地图

### 路径规划算法测试

#### A* / Dijkstra
推荐地图（按难度递增）：
1. `scattered_easy.json`
2. `maze_easy.json`
3. `enclosed_medium.json`
4. `maze_medium.json`
5. `maze_hard.json`

#### RRT / RRT*
推荐地图（按难度递增）：
1. `scattered_medium.json`
2. `polygon_easy.json`
3. `half_enclosed_medium.json`
4. `scattered_hard.json`
5. `polygon_hard.json`

#### Hybrid A*
推荐地图（按难度递增）：
1. `enclosed_medium.json`
2. `corridor_medium.json`
3. `enclosed_hard.json`
4. `corridor_hard.json`
5. 组合多个地图

### 路径跟踪控制器测试

#### Pure Pursuit
推荐地图：
- `scattered_easy.json` - 基础跟踪
- `corridor_easy.json` - 直线跟踪
- `half_enclosed_easy.json` - 曲线跟踪

#### Stanley
推荐地图：
- `scattered_medium.json` - 避障跟踪
- `corridor_medium.json` - 转角控制
- `half_enclosed_medium.json` - 复杂路径

#### MPC
推荐地图：
- `corridor_hard.json` - 窄通道控制
- `enclosed_hard.json` - 约束优化
- `polygon_hard.json` - 复杂避障

---

## 📊 难度梯度测试方案

### 方案1：同类型难度递增

**散点障碍物系列**：
```
scattered_easy → scattered_medium → scattered_hard
```
观察指标：规划时间、路径长度、避障次数

**走廊系列**：
```
corridor_easy → corridor_medium → corridor_hard
```
观察指标：横向偏差、完成时间、碰撞次数

**多边形系列**：
```
polygon_easy → polygon_medium → polygon_hard
```
观察指标：碰撞检测时间、路径安全距离

### 方案2：跨类型综合测试

**基础能力测试**：
```
scattered_easy → enclosed_easy → corridor_easy
```

**进阶能力测试**：
```
scattered_medium → maze_medium → polygon_medium
```

**高级挑战测试**：
```
corridor_hard → enclosed_hard → polygon_hard
```

### 方案3：特定场景测试

**窄通道挑战**：
```
corridor_easy → corridor_medium → corridor_hard → enclosed_hard
```

**复杂形状挑战**：
```
polygon_easy → polygon_medium → polygon_hard → scattered_hard
```

**迷宫导航挑战**：
```
maze_easy → maze_medium → maze_hard → enclosed_hard
```

---

## 🏆 性能基准参考

基于典型算法的性能基准（供参考）：

### A* 规划时间（秒）
| 地图 | 预期时间 |
|------|---------|
| scattered_easy | < 0.05 |
| maze_medium | < 0.15 |
| maze_hard | < 0.30 |
| enclosed_hard | < 0.25 |

### RRT* 规划时间（秒，1000次迭代）
| 地图 | 预期时间 |
|------|---------|
| scattered_medium | < 0.20 |
| polygon_medium | < 0.30 |
| scattered_hard | < 0.50 |
| polygon_hard | < 0.60 |

### Pure Pursuit 跟踪误差（米）
| 地图 | 预期误差 |
|------|---------|
| corridor_easy | < 0.15 |
| scattered_easy | < 0.20 |
| half_enclosed_easy | < 0.25 |

### Stanley 跟踪误差（米）
| 地图 | 预期误差 |
|------|---------|
| corridor_medium | < 0.10 |
| scattered_medium | < 0.15 |
| half_enclosed_medium | < 0.20 |

---

## 🎓 学习路径建议

### 初学者（刚接触路径规划）
1. `scattered_easy.json` - 理解基本避障
2. `corridor_easy.json` - 学习路径跟踪
3. `polygon_easy.json` - 认识不同形状
4. `maze_easy.json` - 理解全局规划

### 中级用户（有一定基础）
1. `scattered_medium.json` - 复杂避障场景
2. `corridor_medium.json` - 转角控制
3. `enclosed_medium.json` - 多房间规划
4. `polygon_medium.json` - 凹多边形处理

### 高级用户（追求极致性能）
1. `scattered_hard.json` - 密集障碍物
2. `corridor_hard.json` - 窄通道高精度
3. `maze_hard.json` - 复杂拓扑
4. `polygon_hard.json` - 极端异形

### 研究者（算法开发）
- 使用所有地图进行全面测试
- 关注边界情况和失败案例
- 进行性能对比分析
- 发现算法改进点

---

## 🔍 常见问题解答

**Q: 为什么我的算法在 corridor_hard 上失败？**  
A: 窄走廊（2.5米宽）对控制精度要求极高，建议：
- 降低最大速度
- 减小前视距离
- 增加控制频率
- 使用更精确的控制器（如MPC）

**Q: polygon_hard 的计算时间太长怎么办？**  
A: 复杂多边形碰撞检测开销大，建议：
- 使用空间索引（四叉树、R树）
- 多边形简化（减少顶点数）
- 凸分解（分解为多个凸多边形）
- GPU加速碰撞检测

**Q: 如何判断我的算法是否足够鲁棒？**  
A: 建议测试方案：
- 在每个难度级别测试成功率 > 95%
- 测试10次取平均性能
- 更改起点终点位置重新测试
- 添加随机扰动测试稳定性

**Q: 地图太简单或太难怎么办？**  
A: 可以修改 `generate_maps.py`：
- 调整障碍物数量
- 修改障碍物大小
- 改变起点终点位置
- 自定义生成新地图

---

## 📝 测试清单

### 规划算法测试清单
- [ ] 在 easy 级别地图测试成功
- [ ] 在 medium 级别地图测试成功  
- [ ] 在 hard 级别地图测试成功
- [ ] 记录规划时间
- [ ] 记录路径长度
- [ ] 计算路径平滑度
- [ ] 验证路径安全性（无碰撞）

### 控制算法测试清单
- [ ] 测试直线跟踪能力
- [ ] 测试曲线跟踪能力
- [ ] 测试转角处理
- [ ] 记录跟踪误差
- [ ] 检查控制输入平滑性
- [ ] 验证速度和角速度限制
- [ ] 测试不同速度下的表现

### 综合系统测试清单
- [ ] 规划+控制端到端测试
- [ ] 多次运行一致性测试
- [ ] 不同起点终点测试
- [ ] 性能对比测试（与基准算法）
- [ ] 边界情况测试
- [ ] 失败案例分析
- [ ] 生成测试报告

---

生成日期：2026年4月2日  
版本：v1.0
