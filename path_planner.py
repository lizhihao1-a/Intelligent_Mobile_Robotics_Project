# path_planner.py
import numpy as np
import heapq
from math import sqrt

class AStarPlanner3D:
    """
    3D A* 路径规划器
    适用于 FlightEnvironment（圆柱体障碍物环境）
    """
    def __init__(self, env, resolution=0.5):
        """
        env: FlightEnvironment 实例
        resolution: 网格分辨率（米），越小越精细但计算量越大
        """
        self. env = env
        self.resolution = resolution
        
        # 计算网格尺寸
        self.x_range = (0, env.env_width)
        self.y_range = (0, env.env_length)
        self.z_range = (0, env.env_height)
        
    def plan(self, start, goal):
        """
        使用 A* 算法规划路径
        
        Parameters:
            start: tuple (x, y, z) 起点坐标
            goal: tuple (x, y, z) 终点坐标
            
        Returns:
            path: N×3 numpy array，每行是 [x, y, z]
        """
        # 转换为网格坐标
        start_grid = self._world_to_grid(start)
        goal_grid = self._world_to_grid(goal)
        
        # 检查起点和终点是否有效
        if self. env.is_collide(start) or self.env.is_outside(start):
            raise ValueError(f"起点 {start} 碰撞或超出边界")
        if self.env.is_collide(goal) or self.env.is_outside(goal):
            raise ValueError(f"终点 {goal} 碰撞或超出边界")
        
        # A* 核心数据结构
        open_set = []  # 优先队列：(f_score, counter, grid_node)
        heapq.heappush(open_set, (0, 0, start_grid))
        
        came_from = {}  # 记录路径：node -> parent_node
        g_score = {start_grid: 0}  # 从起点到各节点的实际代价
        f_score = {start_grid:  self._heuristic(start_grid, goal_grid)}  # f = g + h
        
        closed_set = set()  # 已访问节点
        counter = 1  # 用于打破优先队列中相同 f_score 的tie
        
        while open_set: 
            _, _, current = heapq.heappop(open_set)
            
            # 到达目标
            if current == goal_grid:
                path_grid = self._reconstruct_path(came_from, current)
                path_world = [self._grid_to_world(node) for node in path_grid]
                return np.array(path_world)
            
            if current in closed_set:
                continue
            closed_set.add(current)
            
            # 扩展邻居（26连通：上下左右前后 + 对角线）
            for neighbor in self._get_neighbors(current):
                if neighbor in closed_set:
                    continue
                
                # 检查邻居是否有效
                neighbor_world = self._grid_to_world(neighbor)
                if self.env.is_collide(neighbor_world) or self.env.is_outside(neighbor_world):
                    continue
                
                # 计算代价
                tentative_g = g_score[current] + self._distance(current, neighbor)
                
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f = tentative_g + self._heuristic(neighbor, goal_grid)
                    f_score[neighbor] = f
                    heapq.heappush(open_set, (f, counter, neighbor))
                    counter += 1
        
        raise RuntimeError("A* 未找到路径！请检查起点终点或增大分辨率。")
    
    def _world_to_grid(self, pos):
        """世界坐标 -> 网格坐标"""
        x, y, z = pos
        ix = int(round(x / self.resolution))
        iy = int(round(y / self.resolution))
        iz = int(round(z / self.resolution))
        return (ix, iy, iz)
    
    def _grid_to_world(self, grid):
        """网格坐标 -> 世界坐标"""
        ix, iy, iz = grid
        x = ix * self.resolution
        y = iy * self.resolution
        z = iz * self.resolution
        return (x, y, z)
    
    def _heuristic(self, node1, node2):
        """启发式函数：欧几里得距离"""
        dx = node1[0] - node2[0]
        dy = node1[1] - node2[1]
        dz = node1[2] - node2[2]
        return sqrt(dx*dx + dy*dy + dz*dz)
    
    def _distance(self, node1, node2):
        """两节点间的实际距离（考虑分辨率）"""
        return self._heuristic(node1, node2) * self.resolution
    
    def _get_neighbors(self, node):
        """获取 26 连通邻居（3D）"""
        x, y, z = node
        neighbors = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]: 
                for dz in [-1, 0, 1]:
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    neighbors.append((x + dx, y + dy, z + dz))
        return neighbors
    
    def _reconstruct_path(self, came_from, current):
        """回溯路径"""
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path