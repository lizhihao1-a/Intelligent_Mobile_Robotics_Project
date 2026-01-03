"""
In this file, you should implement your own path planning class or function.
Within your implementation, you may call `env.is_collide()` and `env.is_outside()`
to verify whether candidate path points collide with obstacles or exceed the
environment boundaries.

You are required to write the path planning algorithm by yourself. Copying or calling 
any existing path planning algorithms from others is strictly
prohibited. Please avoid using external packages beyond common Python libraries
such as `numpy`, `math`, or `scipy`. If you must use additional packages, you
must clearly explain the reason in your report.
"""
# path_planner.py

import numpy as np


class RRTPlanner:
    def __init__(self, env, start, goal, max_iter=5000, step_size=0.5):
        self.env = env
        self.start = np.array(start)
        self.goal = np.array(goal)
        self.max_iter = max_iter
        self.step_size = step_size
        self.tree = [self.start]
        self.parent = {0: None}

    def plan(self):
        for i in range(self.max_iter):
            # 1. 随机采样点（90%随机，10%目标点偏置）
            if np.random.rand() < 0.9:
                random_point = self.sample_random()
            else:
                random_point = self.goal

            # 2. 找到树中最近的节点
            nearest_idx = self.find_nearest(random_point)
            nearest_node = self.tree[nearest_idx]

            # 3. 向随机点方向扩展
            new_node = self.steer(nearest_node, random_point)

            # 4. 碰撞检测
            if not self.is_path_collision_free(nearest_node, new_node):
                continue

            # 5. 添加到树中
            self.tree.append(new_node)
            new_idx = len(self.tree) - 1
            self.parent[new_idx] = nearest_idx

            # 6. 检查是否到达目标
            if np.linalg.norm(new_node - self.goal) < self.step_size:
                # 连接目标点
                if self.is_path_collision_free(new_node, self.goal):
                    self.tree.append(self.goal)
                    self.parent[len(self.tree) - 1] = new_idx
                    return self.extract_path()

        raise Exception("无法找到有效路径！")

    def sample_random(self):
        """在环境中随机采样点"""
        x = np.random.uniform(0, self.env.env_width)
        y = np.random.uniform(0, self.env.env_length)
        z = np.random.uniform(0, self.env.env_height)
        return np.array([x, y, z])

    def find_nearest(self, point):
        """找到树中距离point最近的节点"""
        distances = [np.linalg.norm(node - point) for node in self.tree]
        return np.argmin(distances)

    def steer(self, from_node, to_point):
        """从from_node向to_point方向扩展step_size距离"""
        direction = to_point - from_node
        distance = np.linalg.norm(direction)
        if distance < self.step_size:
            return to_point
        return from_node + (direction / distance) * self.step_size

    def is_path_collision_free(self, from_node, to_node):
        """检查两点间的路径是否无碰撞"""
        # 在两点间插值若干点进行检测
        steps = int(np.linalg.norm(to_node - from_node) / 0.1) + 1
        for alpha in np.linspace(0, 1, steps):
            point = from_node + alpha * (to_node - from_node)
            if self.env.is_outside(point) or self.env.is_collide(point):
                return False
        return True

    def extract_path(self):
        """从树中提取路径"""
        path = []
        idx = len(self.tree) - 1
        while idx is not None:
            path.append(self.tree[idx])
            idx = self.parent[idx]
        return np.array(path[::-1])  # 反转路径











