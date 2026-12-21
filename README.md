# PNC Algorithm Simulation

A **Planning & Control (PNC) algorithm simulation and verification platform** for mobile robots, featuring a Streamlit-based web interface with interactive map editing, path planning simulation, algorithm comparison, and automated batch testing.

---

## Features

- **13 Path Planning Algorithms** — from classic graph search to sampling-based and optimization-based methods
- **4 Path Tracking Controllers** — PID, Pure Pursuit, Stanley, and MPC
- **Interactive Map Editor** — draw circle/polygon obstacles, set start/goal positions, and export maps as JSON
- **Simulation Page** — run planner + controller combinations with animated playback and performance charts
- **Algorithm Comparison** — run multiple planners side-by-side on the same map
- **Batch / Matrix Testing** — automatically test all selected planner × controller × map combinations, results visualized as a heatmap
- **27 Preset Maps** — maze, corridor, enclosed room, polygon, and scattered obstacle scenarios at easy / medium / hard difficulties
- **Docker Support** — one-command deployment via Docker

---

## Demo Result

Map: `maze_easy`. Blue dashed: planned path, red: actual trajectory. Right side: speed and angular speed curves.

### Planners (controller: Pure Pursuit)

| Planner | Plan time (ms) | Planned length (m) | Actual length (m) | Travel time (s) |
|---------|---------------:|-------------------:|------------------:|----------------:|
| A\* | 69.5 | 25.55 | 24.90 | 16.6 |
| Dijkstra | 242.7 | 22.88 | 22.73 | 15.2 |
| Bidirectional A\* | 39.4 | 24.54 | 24.00 | 16.0 |
| JPS | 16.5 | 22.89 | 22.28 | 14.9 |
| Theta\* | 456.1 | 21.87 | 21.60 | 14.4 |
| RRT | 19.6 | 29.58 | 28.05 | 18.7 |
| RRT\* | 74.6 | 30.57 | 25.80 | 17.2 |
| RRT-Connect | 2.0 | 28.11 | 21.38 | 14.3 |
| Hybrid A\* | 150.4 | 22.58 | 22.35 | 14.9 |
| DWA | 118.1 | 26.76 | 25.28 | 16.9 |
| TEB | 157.2 | 22.34 | 22.05 | 14.7 |
| TEB-GO | 198.0 | 22.79 | 22.88 | 15.3 |
| Voronoi | 54.7 | 35.46 | 34.65 | 23.1 |
| EM Planner | 609.3 | 22.89 | 22.57 | 15.1 |

<table>
<tr>
<td align="center">A*<br><img src="docs/astar_pure_pursuit.gif" width="400"></td>
<td align="center">Dijkstra<br><img src="docs/dijkstra_pure_pursuit.gif" width="400"></td>
</tr>
<tr>
<td align="center">Bidirectional A*<br><img src="docs/bidirectional_astar_pure_pursuit.gif" width="400"></td>
<td align="center">JPS<br><img src="docs/jps_pure_pursuit.gif" width="400"></td>
</tr>
<tr>
<td align="center">Theta*<br><img src="docs/theta_star_pure_pursuit.gif" width="400"></td>
<td align="center">RRT<br><img src="docs/rrt_pure_pursuit.gif" width="400"></td>
</tr>
<tr>
<td align="center">RRT*<br><img src="docs/rrt_star_pure_pursuit.gif" width="400"></td>
<td align="center">RRT-Connect<br><img src="docs/rrt_connect_pure_pursuit.gif" width="400"></td>
</tr>
<tr>
<td align="center">Hybrid A*<br><img src="docs/hybrid_astar_pure_pursuit.gif" width="400"></td>
<td align="center">DWA<br><img src="docs/dwa_pure_pursuit.gif" width="400"></td>
</tr>
<tr>
<td align="center">TEB<br><img src="docs/teb_pure_pursuit.gif" width="400"></td>
<td align="center">TEB-GO<br><img src="docs/teb_go_pure_pursuit.gif" width="400"></td>
</tr>
<tr>
<td align="center">Voronoi<br><img src="docs/voronoi_pure_pursuit.gif" width="400"></td>
<td align="center">EM Planner<br><img src="docs/em_planner_pure_pursuit.gif" width="400"></td>
</tr>
</table>

### Controllers (planner: A\*)

| Controller | Success | Actual length (m) | Travel time (s) | Peak accel (m/s²) |
|------------|:-------:|------------------:|----------------:|------------------:|
| Pure Pursuit | Yes | 24.90 | 16.6 | 30.0 |
| MPC | Yes | 24.52 | 17.1 | 2.0 |
| PID | No (2000 steps, goal not reached) | - | - | - |
| Stanley | No (2000 steps, goal not reached) | - | - | - |

<img src="docs/astar_mpc.gif" width="400">

---

## Supported Algorithms

### Path Planning

| Algorithm | Description |
|-----------|-------------|
| A\* | Heuristic graph search; guarantees shortest path |
| Dijkstra | Uniform-cost search |
| Bidirectional A\* | Bidirectional A\* for faster convergence |
| JPS | Jump Point Search; accelerated A\* on uniform grids |
| Theta\* | Any-angle path planning |
| RRT | Rapidly-exploring Random Tree |
| RRT\* | Asymptotically optimal RRT |
| RRT-Connect | Bidirectional RRT for faster exploration |
| Hybrid A\* | Kinematically-constrained A\* |
| DWA | Dynamic Window Approach; velocity-space local planning |
| TEB | Timed Elastic Band; trajectory optimization |
| Voronoi Planner | Generalized Voronoi diagram-based planning |
| EM Planner | Expectation-Maximization trajectory planner |

### Path Tracking Control

| Algorithm | Description |
|-----------|-------------|
| PID | Classic proportional–integral–derivative controller |
| Pure Pursuit | Geometric look-ahead path tracking |
| Stanley | Stanley lateral controller (front-axle error minimization) |
| MPC | Model Predictive Control via CasADi optimization |

---

## Project Structure

```
PNC_algorithm_sim/
├── config/                    # Global parameter configs (YAML)
│   ├── robot_params.yaml
│   ├── planner_params.yaml
│   └── controller_params.yaml
├── common/                    # Shared data structures and utilities
│   ├── robot_state.py
│   ├── path.py
│   ├── geometry.py
│   └── transforms.py
├── maps/                      # Map definitions and obstacle types
│   ├── datasets/              # 27 preset map JSON files
│   ├── map_base.py
│   ├── grid_map.py
│   └── obstacle.py            # Circle / rectangle / polygon obstacles
├── planning/                  # All planning algorithm implementations
├── control/                   # All controller implementations
├── visualization/             # Matplotlib-based visualizers
├── web_app/                   # Streamlit web application
│   ├── app.py                 # App entry point
│   ├── sim_engine.py          # Headless simulation engine
│   ├── simulation_page.py     # Single-run simulation page
│   ├── compare_page.py        # Algorithm comparison page
│   ├── plan_compare_page.py   # Planner comparison page
│   ├── batch_benchmark_page.py# Batch benchmark page
│   ├── auto_test_page.py      # Automated test page
│   └── map_editor_page.py     # Map editor page
├── tests/                     # Unit tests (pytest)
│   ├── test_planning.py
│   └── test_control.py
├── main.py                    # CLI simulation entry point
├── Dockerfile
└── requirements.txt
```

---

## Quick Start

### Option 1 — Run Locally

**Requirements:** Python 3.10+

```bash
# 1. Clone the repository
git clone https://github.com/your-username/PNC_algorithm_sim.git
cd PNC_algorithm_sim

# 2. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the web interface
streamlit run web_app/app.py
```

Open your browser at `http://localhost:8501`.

---

### Option 2 — Docker

```bash
# Pull and run the pre-built image
docker run -p 8000:8000 lizewei007/pnc_algorithm_sim:v3.0
```

Open your browser at `http://localhost:8000`.

To build the image yourself:

```bash
docker build -t pnc_algorithm_sim .
docker run -p 8000:8000 pnc_algorithm_sim
```

---

### Option 3 — Command-Line Simulation

```bash
# Run with default settings (A* + Pure Pursuit)
python main.py

# Specify planner, controller, and map
python main.py --planner rrt_star --controller mpc --map maze
```

---

## Web Interface Guide

The web app has several pages accessible from the left sidebar.

---

### Map Editor

Create, edit, and save simulation maps interactively.

| Action | How to |
|--------|--------|
| Load map | Select a map from the dropdown and click **Load** |
| New map | Click **New**, fill in name / width / height / resolution, then **Create** |
| Resize | Click **Resize**, adjust dimensions, then **Apply** |
| Save | Click **Save** to persist the map to `maps/datasets/` |
| Export | Click **Export JSON** to download the map file |

**Drawing obstacles:**
- **Circle** — click once to set the center, click again to set the radius
- **Polygon** — click to add vertices (≥ 3), then click **Submit Polygon**
- **Delete** — expand the obstacle list and click the trash icon, or clear all at once

**Start / Goal placement:**
- Click **Place Start** or **Place Goal**, then click anywhere on the map
- Fine-tune coordinates with the manual input panel

---

### Simulation

Run a planner + controller pair on a selected map and visualize the result.

1. Select **Map**, **Planner**, **Controller**, max steps, and goal tolerance
2. Click **Run** — a progress bar tracks execution
3. View the animated trajectory playback and performance charts (speed, lateral error, etc.)

---

### Algorithm Comparison

Run multiple planners on the same map simultaneously and compare path quality metrics side by side.

---

### Batch Benchmark

Select sets of planners, controllers, and maps, then click **Start** to run all combinations automatically. Results are shown as a color-coded matrix (green = success, red = failure/timeout). Click any cell for detailed metrics.

---

### Automated Tests

- **Unit tests** — runs `pytest` on `tests/` with selectable scope (planning only / control only / all)
- **Matrix test** — same as batch benchmark but driven from the test page

---

## Maps

The `maps/datasets/` directory ships with 27 pre-built maps across six scenario types:

| Type | Files |
|------|-------|
| Maze | `maze.json`, `maze_easy/medium/hard.json` |
| Corridor | `corridor.json`, `corridor_easy/medium/hard.json` |
| Closed Room | `closed_room_easy/hard.json`, `simple_room.json`, `two_rooms.json` |
| Enclosed | `enclosed_easy/medium/hard.json`, `half_enclosed_*.json` |
| Polygon | `polygon.json`, `polygon_easy/medium/hard.json` |
| Scattered | `scattered_easy/medium/hard.json` |

Custom maps can be created in the Map Editor and saved as JSON.

---

## Configuration

All algorithm parameters are stored in YAML files under `config/`:

| File | Content |
|------|---------|
| `robot_params.yaml` | Robot geometry, max velocity / acceleration |
| `planner_params.yaml` | Per-planner hyperparameters (step size, iterations, etc.) |
| `controller_params.yaml` | Per-controller gains and tuning parameters |

---

## Dependencies

| Library | Purpose |
|---------|---------|
| `numpy` | Numerical computation |
| `scipy` | Scientific computing utilities |
| `streamlit` | Web UI framework |
| `plotly` | Interactive charts and map visualization |
| `pandas` | Test result tables |
| `pyyaml` | YAML config parsing |
| `casadi` | Nonlinear optimization for MPC |

---

## License

This project is released for educational and research purposes.
