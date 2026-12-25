# 路径与轨迹规划
## 依赖的python包：
```
numpy math matplotlib heapq dataclasses
```
## 运行代码
如有基础环境，进入项目目录，运行以下命令查看算法效果：
```
python3 main.py
```
如没有基础环境，可以使用项目中的uv库运行代码
```
uv sync
uv run python main.py
```
## 预期输出
![path-planning](./pic/path.png)

在地图上规划的路径

![trajectory](./pic/trajectory.png)
用minimum snap规划出的轨迹，包含处理碰撞段的中间插入点。
