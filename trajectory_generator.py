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
import numpy as np
import math

def Time_Allocation(path:np.ndarray,v_avg=2.0,t_min=0.3):
    t_k = np.zeros((path.shape[0]-1,1))
    for i in range(path.shape[0]-1):
        d_k = np.linalg.norm(path[i+1] - path[i])
        t_k[i] = max(d_k / v_avg, t_min)
    return t_k

def Q_build(t_k):
    Q = np.zeros((8*t_k.shape[0], 8*t_k.shape[0]))
    for index in range(t_k.shape[0]):
        Q_i = np.zeros((8,8))
        for i in range(4,9):
            for j in range(4,9):
                Q_i[i,j] = (1/t_k[index]**7)*(math.factorial(i)*math.factorial(j)/math.factorial(i-4)/math.factorial(j-4)/(i+j-7))

