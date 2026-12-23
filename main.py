from flight_environment import FlightEnvironment
from path_planner import PathPlanner
from trajectory_generator import Time_Allocation, solve_min_snap ,generate_safe_trajectory,plot_trajectory

env = FlightEnvironment(50)
start = (1,2,0)
goal = (18,18,3)

# --------------------------------------------------------------------------------------------------- #
# Call your path planning algorithm here. 
# The planner should return a collision-free path and store it in the variable `path`. 
# `path` must be an N×3 numpy array, where:
#   - column 1 contains the x-coordinates of all path points
#   - column 2 contains the y-coordinates of all path points
#   - column 3 contains the z-coordinates of all path points
# This `path` array will be provided to the `env` object for visualization.

# path = [[0,0,0],[1,1,1],[2,2,2],[3,3,3]]
planner = PathPlanner(env,start,goal,res=0.5,epsilon=0.25,weight=1.0)
path = planner.astar()
path_simplified = planner.simplify_path(path,step=0.1,max_seg_len=4.0)
# --------------------------------------------------------------------------------------------------- #


env.plot_cylinders(path_simplified)


# --------------------------------------------------------------------------------------------------- #
#   Call your trajectory planning algorithm here. The algorithm should
#   generate a smooth trajectory that passes through all the previously
#   planned path points.
#
#   After generating the trajectory, plot it in a new figure.
#   The figure should contain three subplots showing the time histories of
#   x, y, and z respectively, where the horizontal axis represents time (in seconds).
#
#   Additionally, you must also plot the previously planned discrete path
#   points on the same figure to clearly show how the continuous trajectory
#   follows these path points.
result = generate_safe_trajectory(
    env=env,
    path=path_simplified,
    time_alloc_fn=lambda pts:Time_Allocation(pts, v_avg=2.0, t_min=0.3),
    solve_fn = solve_min_snap,
    is_seg_free_fn=lambda a,b: planner.is_segment_free(a,b,ep=0.2),
    dt=0.02,
    check_epsilon=0.2,
    max_iters=10,
)
plot_trajectory(result, path_simplified)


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
