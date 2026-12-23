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
    t_k = np.zeros(path.shape[0]-1)
    for i in range(path.shape[0]-1):
        d_k = np.linalg.norm(path[i+1] - path[i])
        t_k[i] = max(d_k / v_avg, t_min)
    return t_k

def Q_build(t_k):
    Q = np.zeros((8*t_k.shape[0], 8*t_k.shape[0]))
    for index in range(t_k.shape[0]):
        Q_i = np.zeros((8,8))
        for i in range(4,8):
            for j in range(4,8):
                Q_i[i,j] = (1/t_k[index]**7)*(math.factorial(i)*math.factorial(j)/math.factorial(i-4)/math.factorial(j-4)/(i+j-7))
        Q[8*index:8*index+8, 8*index:8*index+8] = Q_i
    return Q

def A_inv_build(t_k):
    A_inv = np.zeros((8*t_k.shape[0], 8*t_k.shape[0]))
    for index in range(t_k.shape[0]):
        A_i = np.zeros((8,8))
        for m in range(4):
            A_i[m,m] = math.factorial(m)/t_k[index]**m
            for i in range(m,8):
                A_i[m+4,i] = math.factorial(i)/math.factorial(i-m)/t_k[index]**m
        A_inv[8*index:8*index+8, 8*index:8*index+8] = np.linalg.solve(A_i, np.eye(8))
    return A_inv

def C_build(t_k):
    M = len(t_k)
    d_f = M + 7
    d_p = 3*(M-1)
    C = np.zeros((8*M, d_f + d_p))
    for m in range(4):
        C[m,m] = 1.0

    for w in range(1,M):
        row_left = 8*(w-1) + 4
        row_right = 8*w
        col_p = 3+w
        C[row_left,col_p] = 1.0
        C[row_right,col_p] = 1.0
        for m in range(1,4):
            col_d = d_f +3*(w-1)+(m-1)
            C[row_left+m,col_d] = 1.0
            C[row_right+m,col_d] = 1.0

    row_end = 8*(M-1) + 4
    for m in range(4):
        C[row_end+m,(M+3)+m] = 1.0
    assert np.all(C.sum(axis=1) == 1.0), "每行都有一个1"
    return C

def solve_min_snap(path, t_k):
    M = len(t_k)
    Q = Q_build(t_k)
    C = C_build(t_k)
    M_mat = A_inv_build(t_k) @ C

    R = M_mat.T @ Q @ M_mat
    R = 0.5 * (R + R.T)  # 消除浮点微小不对称

    n_F = M + 7
    R_FP = R[:n_F, n_F:]
    R_PP = R[n_F:, n_F:]

    all_coeffs = []
    for axis in range(3):
        pts = path[:, axis]
        d_F = np.zeros(n_F)
        d_F[0] = pts[0]            # p0（默认 v0=a0=j0=0）
        d_F[4:M + 3] = pts[1:M]    # 中间点位置（M=1 时切片为空，自动兼容）
        d_F[M + 3] = pts[M]        # pM（默认 vM=aM=jM=0）

        if M > 1:
            d_P = np.linalg.solve(R_PP, -R_FP.T @ d_F)
            d = np.concatenate([d_F, d_P])
        else:
            d = d_F

        coeffs_axis = (M_mat @ d).reshape(M, 8)  # shape: (M, 8)
        all_coeffs.append(coeffs_axis)
    return all_coeffs  # 长度为 3 的 list，对应 x, y, z

def sample_trajectory(all_coeffs,t_k,n_pts_per_seg=50):
    M = len(t_k)
    t_wp = np.concatenate([[0.0],np.cumsum(t_k)])#各点全局时间
    t_list,pos_list = [],[]
    for k in range(M):
        tau = np.linspace(0.0,1.0,n_pts_per_seg,endpoint=(k == M-1))
        powers = np.array([tau**i for i in range(8)])  # shape: (8, n_pts_per_seg)
        t_list.append(t_wp[k] + tau*t_k[k])
        pos_list.append(np.column_stack([all_coeffs[ax][k] @ powers for ax in range(3)]))
    return np.concatenate(t_list),np.vstack(pos_list),t_wp


