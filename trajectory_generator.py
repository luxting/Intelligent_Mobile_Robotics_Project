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
import matplotlib.pyplot as plt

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
            free = np.ones(R_PP.shape[0], dtype=bool)

            if axis == 2:
                free = np.repeat(pts[1:M] > 0, 3)

            d_P = np.zeros(R_PP.shape[0])
            rhs = -R_FP.T @ d_F

            if free.any():
                d_P[free] = np.linalg.solve(
                    R_PP[np.ix_(free, free)],
                    rhs[free]
                )

            d = np.concatenate([d_F, d_P])

        else:
            d = d_F

        coeffs_axis = (M_mat @ d).reshape(M, 8)  # shape: (M, 8)
        all_coeffs.append(coeffs_axis)
    return all_coeffs  # 长度为 3 的 list，对应 x, y, z

#---------------------------------膨胀检测-----------------------------------------
def eval_deriv(coeffs_k, Tk, tau, order=0):
    """计算单段多项式在归一化时刻 tau (标量或 1D 数组) 处的物理时间 order 阶导数。"""
    tau = np.asarray(tau, dtype=float)
    val = np.zeros_like(tau, dtype=float)
    for i in range(order, 8):
        coef = math.factorial(i) // math.factorial(i - order)
        val = val + coef * coeffs_k[i] * (tau ** (i - order))
    return val / (Tk ** order)

def sample_trajectory(all_coeffs, T, dt=0.02):
    """按不大于 dt 的间距采样整条轨迹，返回全局时间、位置、以及各路点全局时刻。"""
    M = len(T)
    t_wp = np.concatenate([[0.0], np.cumsum(T)])  # shape: (M+1,)
    t_list, pos_list = [], []
    for k in range(M):
        n_pts = max(2, int(math.ceil(T[k] / dt)) + 1)
        tau = np.linspace(0.0, 1.0, n_pts, endpoint=(k == M - 1))
        t_list.append(t_wp[k] + tau * T[k])
        pos_k = np.column_stack([
            eval_deriv(all_coeffs[ax][k], T[k], tau, order=0)
            for ax in range(3)
        ])
        pos_list.append(pos_k)
    return np.concatenate(t_list), np.vstack(pos_list), t_wp

def find_violating_segments(env, all_coeffs, T, dt=0.02, epsilon=0.2):
    bad_segs = []
    for k, Tk in enumerate(T):
        n_pts = max(5, int(math.ceil(Tk / dt)) + 1)
        tau = np.linspace(0.0, 1.0, n_pts)
        for u in tau:
            pt = np.array([
                eval_deriv(all_coeffs[ax][k], Tk, u, order=0)
                for ax in range(3)
            ])
            if env.is_outside(pt):
                print(f"Outside: segment={k}, point={pt}")
                bad_segs.append(k)
                break

            if env.is_collide(pt, epsilon=epsilon):
                print(f"Collision: segment={k}, point={pt}")
                bad_segs.append(k)
                break
    return bad_segs

def generate_safe_trajectory(
    env,
    path,
    time_alloc_fn,
    solve_fn,
    is_seg_free_fn,
    dt=0.02,
    check_epsilon=0.2,
    max_iters=10,
):
    path = np.asarray(path, dtype=float)
    work_pts = [pt.copy() for pt in path]
    orig_idx = list(range(len(path)))

    for it in range(max_iters + 1):
        work_arr = np.asarray(work_pts, dtype=float)
        T = np.asarray(time_alloc_fn(work_arr), dtype=float).reshape(-1)  # 强制 1D (M,)
        all_coeffs = solve_fn(work_arr, T)
        bad_segs = find_violating_segments(env, all_coeffs, T, dt=dt, epsilon=check_epsilon)

        if not bad_segs:
            t_traj, pos_traj, t_wp = sample_trajectory(all_coeffs, T, dt=dt)
            return {
                "t": t_traj,
                "pos": pos_traj,
                "t_wp": t_wp,
                "T": T,
                "coeffs": all_coeffs,
                "work_pts": work_arr,
                "orig_idx": np.asarray(orig_idx, dtype=int),
                "iters": it,
            }

        if it == max_iters:
            raise RuntimeError(f"Trajectory still collides on segments {bad_segs} after {max_iters} repairs.")

        # 从后往前插点，防止前面段下标错位
        for k in sorted(bad_segs, reverse=True):
            if not is_seg_free_fn(work_pts[k], work_pts[k + 1]):
                raise RuntimeError(f"Original segment {k} itself collides; replan path first.")
            mid = 0.5 * (work_pts[k] + work_pts[k + 1])
            work_pts.insert(k + 1, mid)
            orig_idx = [idx + 1 if idx > k else idx for idx in orig_idx]

def plot_trajectory(result, orig_path):
    t = result["t"]
    pos = result["pos"]
    t_wp = result["t_wp"]
    orig_idx = result["orig_idx"]
    work_pts = result["work_pts"]

    # 找出辅助插入的中点索引（可选标出）
    aux_mask = np.ones(len(work_pts), dtype=bool)
    aux_mask[orig_idx] = False

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 7))
    labels = ["x (m)", "y (m)", "z (m)"]

    for ax_idx, (ax, label) in enumerate(zip(axes, labels)):
        ax.plot(t, pos[:, ax_idx], linewidth=2, label="Minimum Snap trajectory")
        ax.scatter(
            t_wp[orig_idx],
            orig_path[:, ax_idx],
            color="tab:red",
            s=36,
            zorder=5,
            label="Original waypoints",
        )
        if np.any(aux_mask):
            ax.scatter(
                t_wp[aux_mask],
                work_pts[aux_mask, ax_idx],
                color="tab:orange",
                marker="x",
                s=36,
                zorder=4,
                label="Inserted midpoints",
            )
        ax.set_ylabel(label)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="best")

    axes[0].set_title("3-Axis Minimum Snap Trajectory vs. Discrete Waypoints")
    axes[-1].set_xlabel("Time t (s)")
    plt.tight_layout()
    plt.show()

