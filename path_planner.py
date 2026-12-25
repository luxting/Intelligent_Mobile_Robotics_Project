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
import numpy as np
from flight_environment import FlightEnvironment
from dataclasses import dataclass
import math
import heapq

@dataclass
class Neighbor:
    forward=[(1,0,0,1),
              (-1,0,0,1),
              (0,1,0,1),
              (0,-1,0,1),
              (0,0,1,1),
              (0,0,-1,1),
              (1,1,0,np.sqrt(2)),
              (1,-1,0,np.sqrt(2)),
              (-1,1,0,np.sqrt(2)),  
              (-1,-1,0,np.sqrt(2)),
              (1,0,1,np.sqrt(2)),
              (1,0,-1,np.sqrt(2)),
              (-1,0,1,np.sqrt(2)),
              (-1,0,-1,np.sqrt(2)),
              (0,1,1,np.sqrt(2)),
              (0,1,-1,np.sqrt(2)),
              (0,-1,1,np.sqrt(2)),
              (0,-1,-1,np.sqrt(2)),
              (1,1,1,np.sqrt(3)),
              (1,1,-1,np.sqrt(3)),
              (1,-1,1,np.sqrt(3)),
              (1,-1,-1,np.sqrt(3)),
              (-1,1,1,np.sqrt(3)),
              (-1,1,-1,np.sqrt(3)),
              (-1,-1,1,np.sqrt(3)),
              (-1,-1,-1,np.sqrt(3))]


class PathPlanner:
    def __init__(self,env: FlightEnvironment,start,goal,res=0.5,epsilon=0.25,weight=1.0):
        self.env = env
        self.start = start
        self.goal = goal
        self.res = res
        self.epsilon = epsilon
        self.weight = weight

    def to_idx(self,point):
        """
        Convert a 3D point to its corresponding grid index based on the resolution.
        """
        return tuple(round(coord / self.res) for coord in point)

    def to_world(self,i):
        """
        Convert a grid index back to its corresponding 3D point based on the resolution.
        """
        return np.array([i[0] * self.res, i[1] * self.res, i[2] * self.res])

    def heuristic(self, point: tuple):
        """
        Compute the heuristic cost from a given point to the goal.
        Here, we use the Euclidean distance as the heuristic.
        """
        return np.linalg.norm(self.to_world(point) - np.array(self.goal))

    def is_node_free(self, idx, point, node_free_cache):
        """
        Check if a node is free (not colliding with obstacles and within boundaries).
        Uses caching to avoid redundant checks.
        """
        if idx in node_free_cache:
            return node_free_cache[idx]
        free = not self.env.is_outside(point) and not self.env.is_collide(point, epsilon=self.epsilon)
        node_free_cache[idx] = free
        return free

    def is_segment_free(self, start_pt, end_pt, step=0.1,ep=None):
        if ep is None:
            ep = self.epsilon
        start_pt = np.array(start_pt)
        end_pt = np.array(end_pt)
        diff = end_pt - start_pt
        dist = np.linalg.norm(diff)
        if dist < 1e-9:
            return (not self.env.is_collide(start_pt, epsilon=ep) and not self.env.is_outside(start_pt))
        A = np.array(start_pt[:2])
        B = np.array(end_pt[:2])
        for cx,cy,h,r in self.env.cylinders:
            C = np.array([cx,cy])
            t = np.dot(C - A,B - A) / np.linalg.norm(B - A)**2 if np.linalg.norm(B - A) > 1e-9 else 0
            t = np.clip(t,0,1)
            closest_point = A + t * (B - A)
            if np.linalg.norm(closest_point - C) <= r +ep:
                return False
        
        # n_samples = max(2,int(math.ceil(dist / step)) + 1)
        # for alpha in np.linspace(0,1,n_samples):
        #     pt = start_pt + alpha * diff
        #     if self.env.is_collide(pt, epsilon=ep) or self.env.is_outside(pt):
        #         return False
        return True

    def reconstruct_path(self, came_from, current, res):
        """
        Reconstruct the path from the start to the goal using the came_from dictionary.
        """
        total_path = [current]
        while current in came_from:
            current = came_from[current]
            total_path.append(current)
        total_path.reverse()
        path = np.array([self.to_world(i) for i in total_path])
        path[0] = self.start  # Ensure the first point is exactly the start
        path[-1] = self.goal  # Ensure the last point is exactly the goal
        return path

    def astar(self):
        if self.env.is_outside(self.start) or self.env.is_outside(self.goal) or self.env.is_collide(self.start, epsilon=self.epsilon) or self.env.is_collide(self.goal, epsilon=self.epsilon):
            raise ValueError("Start or goal point is outside the environment boundaries or collides with an obstacle.")
        s_idx = self.to_idx(self.start)
        g_idx = self.to_idx(self.goal)
        open_heap = [(self.heuristic(s_idx),0.0,s_idx)]
        g_scores = {s_idx: 0.0}
        came_from = {}
        closed = set()
        node_free_cache = {}

        while open_heap:
            _,cur_g,cur = heapq.heappop(open_heap)
            if cur in closed:
                continue
            if cur == g_idx:
                path = self.reconstruct_path(came_from,cur,self.res)
                return path
            closed.add(cur)
            cur_pt = self.to_world(cur)
            for dx,dy,dz,cost in Neighbor.forward:
                neighbor = (cur[0]+dx,cur[1]+dy,cur[2]+dz)
                if neighbor in closed:
                    continue
                neighbor_pt = self.to_world(neighbor)
                if not self.is_node_free(neighbor,neighbor_pt,node_free_cache):
                    continue
                tentative_g = cur_g + cost * self.res
                if tentative_g >=g_scores.get(neighbor,float('inf')):
                    continue
                if not self.is_segment_free(cur_pt,neighbor_pt,step=0.1):
                    continue
                g_scores[neighbor] = tentative_g
                came_from[neighbor] = cur
                f = tentative_g + self.heuristic(neighbor)*self.weight
                heapq.heappush(open_heap,(f,tentative_g,neighbor))
        raise RuntimeError("No path found from start to goal.")

    def simplify_path(self,path,step=0.1,max_seg_len=None):
        simplified = [path[0]]
        i = 0
        while i < len(path) - 1:
            found  = None
            for j in range(len(path)-1,i,-1):
                if max_seg_len is not None and np.linalg.norm(path[j]-path[i]) > max_seg_len:
                    continue
                if self.is_segment_free(path[i],path[j],step=step):
                    found = j
                    break
            if found is None: 
                raise RuntimeError(f"Cannot simplify path segment starting at index {i}.")
            simplified.append(path[found])
            i = found
        return np.array(simplified)











