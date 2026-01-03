# main.py

from flight_environment import FlightEnvironment
from path_planner import RRTPlanner
from trajectory_generator import TrajectoryGenerator

# 创建环境
env = FlightEnvironment(50)
start = (1, 2, 0)
goal = (18, 18, 3)

# ===== 路径规划 =====
print("开始路径规划...")
planner = RRTPlanner(env, start, goal, max_iter=5000, step_size=0.5)
path = planner.plan()
print(f"路径规划完成！找到包含 {len(path)} 个路径点的路径")

# 可视化路径和障碍物
env.plot_cylinders(path)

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
