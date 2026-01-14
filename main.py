import numpy as np
from trajectory_generator import TrajectoryGenerator

# main.py
from flight_environment import FlightEnvironment
from path_planner import AStarPlanner3D  # 导入 A* 规划器

env = FlightEnvironment(50)
start = (1, 2, 0)
goal = (18, 18, 3)

# --------------------------------------------------------------------------------------------------- #
# 调用 A* 路径规划算法
planner = AStarPlanner3D(env, resolution=0.5)  # 分辨率 0.5 米
path = planner.plan(start, goal)

print(f"A* 规划完成！路径点数: {len(path)}")
print(f"路径长度: {sum(np.linalg.norm(path[i+1] - path[i]) for i in range(len(path)-1)):.2f} 米")
# --------------------------------------------------------------------------------------------------- #

env.plot_cylinders(path)

# --------------------------------------------------------------------------------------------------- #
# 轨迹规划部分（保持不变）
# --------------------------------------------------------------------------------------------------- #

# ===== 轨迹生成 =====
print("开始轨迹生成...")
traj_gen = TrajectoryGenerator(path, velocity=2.0)
t, x, y, z, time_points = traj_gen. generate()
print(f"轨迹生成完成！总时长: {t[-1]:.2f} 秒")

# 可视化轨迹
traj_gen.plot(t, x, y, z, time_points)



# --------------------------------------------------------------------------------------------------- #



# You must manage this entire project using Git. 
# When submitting your assignment, upload the project to a code-hosting platform 
# such as GitHub or GitLab. The repository must be accessible and directly cloneable. 
#
# After cloning, running `python3 main.py` in the project root directory 
# should successfully execute your program and display:
#   1) the 3D path visualization, and
#   2) the trajectory plot.
#
# You must also include the link to your GitHub/GitLab repository in your written report.
