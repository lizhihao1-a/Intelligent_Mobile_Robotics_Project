"""
In this file, you should implement your trajectory generation class or function.
Your method must generate a smooth 3-axis trajectory (x(t), y(t), z(t)) that 
passes through all the previously computed path points. A positional deviation 
up to 0.1 m from each path point is allowed.

You should output the generated trajectory and visualize it. The figure must
contain three subplots showing x, y, and z, respectively, with time t (in seconds)
as the horizontal axis. Additionally, you must plot the original discrete path 
points on the same figure for comparison.

You are expected to write the implementation yourself. Do NOT copy or reuse any 
existing trajectory generation code from others. Avoid using external packages 
beyond general scientific libraries such as numpy, math, or scipy. If you decide 
to use additional packages, you must clearly explain the reason in your report.
"""
# trajectory_generator.py

import numpy as np
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt


class TrajectoryGenerator:
    def __init__(self, path, velocity=1.0):
        """
        path: N×3 numpy数组
        velocity: 平均速度 (m/s)
        """
        self.path = path
        self.velocity = velocity

    def generate(self):
        """生成平滑轨迹"""
        # 1. 计算每段路径的长度
        path_lengths = np.zeros(len(self.path))
        for i in range(1, len(self.path)):
            path_lengths[i] = path_lengths[i - 1] + \
                              np.linalg.norm(self.path[i] - self.path[i - 1])

        # 2. 根据速度计算时间参数
        total_time = path_lengths[-1] / self.velocity
        time_points = path_lengths / self.velocity

        # 3. 对x, y, z分别进行三次样条插值
        cs_x = CubicSpline(time_points, self.path[:, 0])
        cs_y = CubicSpline(time_points, self.path[:, 1])
        cs_z = CubicSpline(time_points, self.path[:, 2])

        # 4. 生成密集的时间序列
        t_dense = np.linspace(0, total_time, int(total_time * 100))
        x_traj = cs_x(t_dense)
        y_traj = cs_y(t_dense)
        z_traj = cs_z(t_dense)

        return t_dense, x_traj, y_traj, z_traj, time_points

    def plot(self, t, x, y, z, time_points):
        """绘制轨迹"""
        fig, axes = plt.subplots(3, 1, figsize=(10, 8))

        # x-t 子图
        axes[0].plot(t, x, 'b-', linewidth=2, label='Trajectory')
        axes[0].plot(time_points, self.path[:, 0], 'ro', markersize=8, label='Path Points')
        axes[0].set_ylabel('x (m)', fontsize=12)
        axes[0].legend()
        axes[0].grid(True)

        # y-t 子图
        axes[1].plot(t, y, 'g-', linewidth=2, label='Trajectory')
        axes[1].plot(time_points, self.path[:, 1], 'ro', markersize=8, label='Path Points')
        axes[1].set_ylabel('y (m)', fontsize=12)
        axes[1].legend()
        axes[1].grid(True)

        # z-t 子图
        axes[2].plot(t, z, 'r-', linewidth=2, label='Trajectory')
        axes[2].plot(time_points, self.path[:, 2], 'ro', markersize=8, label='Path Points')
        axes[2].set_xlabel('Time (s)', fontsize=12)
        axes[2].set_ylabel('z (m)', fontsize=12)
        axes[2].legend()
        axes[2].grid(True)

        plt.tight_layout()
        plt.show()
