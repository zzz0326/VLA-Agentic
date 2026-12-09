# LIBERO 推碗恢复规划经验

适用于 `libero_bowl_recovery.py` 的 `libero-bowl-recovery-v1`。这次成功的场景是黑碗已经释放、直立且稳定，碗已与盘子接触，LIBERO 仍判定任务未完成。调整的目标是让夹爪从碗外壁接触，再把碗沿盘子方向推入。

## 下次怎么用

把本文件和**本次**的 `decision_request.json`、`agentview.png`、`wrist.png`（如有）一起上传给 Codex。可以直接发送下面这句话。

> 参考这份成功经验，根据本次的坐标、机械臂姿态和图像生成可执行的 `arm_plan.json`。用本次请求的 `request_id`，重新计算接近路径、夹爪接触点和推移终点。检查接触前的可达性、关节限位和路径间隙。

优先从 `distances_and_contacts` 读取碗、目标、末端的世界坐标和当前接触状态。从 `scene.robot` 读取末端姿态、关节角、基座位姿、夹爪碰撞几何中心。用 `scene.bowl`、`scene.target`、`scene.nearby_object_centres` 和两张图判断从哪一侧接近，用 `recent_measurements` 检查碗是否已释放和稳定。

## 如何重新规划

1. **先定推移方向，再定接近方向。** 取碗到目标的 XY 差值并归一化，得到推移方向。选碗在该方向反侧的外壁作为接触区。机械臂的接近路径从当前 XYZ 出发，同时考虑横向对准、下降和碰撞间隙。通常先在高处对准碗外侧，再沿 Z 下降。
2. **把外壁接触点换算为末端目标。** 用碗的位姿和碰撞几何估计外壁的位置，结合闭合夹爪的朝向、指尖相对末端原点的偏移和指垫尺寸，确定实际可碰到外壁的 `eef_xyz_world_m`。高度要让指垫与外壁的高度区间重叠，并给盘沿、桌面留出间隙。`horizontal_radius_m` 和 `top_reference_xyz_world_m` 是模型参考值，需结合真实几何核对。本执行器用相对 `OSC_POSE` 发送平移和零旋转增量，规划依赖当前夹爪朝向。
3. **检查整段接近路径。** 看当前关节角和到外壁的移动方向。有机器人模型时，可沿路点之间的路径采样做逆运动学和碰撞检查。如果起点在伸直侧限位附近，先在安全高度选一个能够腾出关节余量的预调整方向，再转向碗外侧。本次的 `+X` 预调整方向和接触高度只适用于本局。
4. **将找接触和推移写成两个路点。** 提前闭合夹爪并给闭合留出时间。在碗外侧降到接触高度，短距离逼近外壁，接着沿目标方向推移。找接触、推移和刚离开外壁的撤回路点设 `allow_bowl_contact: true`，其余阶段设 `false`。该标志允许夹爪触碗且降低平移步长上限。完成后预留先沿反方向退出、再抬高的动作。若碗倾倒、悬空或接触路径被挡住，按新状态重新判断推碗是否适用。

`hold_steps` 表示进入 4 mm 末端位置容差后连续维持的控制步数。`0` 表示到位后立即切换。闭爪、下降到位和接触阶段可设置短暂停留。路点切换由末端位置决定，实际有没有触碗需要查 `gripper_touching_bowl`。

## 这次成功的路点

`libero_spatial` 任务 0，第 2 个 episode，分支步 278。起点的碗、目标、末端分别为 `(0.029982, 0.219138, 0.911416)`、`(0.068800, 0.210674, 0.902503)`、`(0.048478, 0.284456, 1.068582)` m。碗到目标的 XY 距离为 **39.7 mm**，末端到碗模型原点的 3D 距离为 **171.2 mm**。推移方向约为 `(0.977, −0.213)`。起点的第 4 关节约为 `−0.06978 rad`，接近伸直侧限位，因此先在原高度向 `+X` 移动约 15.5 mm，再去碗外侧。

| 路点 `label` | 末端世界坐标 `[x, y, z]`（m） | `gripper` | `allow_bowl_contact` | `hold_steps` |
| --- | --- | --- | --- | ---: |
| `preposition_elbow_outward` | `[0.063978, 0.284456, 1.068582]` | `close` | `false` | 8 |
| `align_above_outer_wall` | `[-0.038224, 0.234907, 1.054]` | `close` | `false` | 2 |
| `lower_to_wall_height` | `[-0.038224, 0.234907, 0.950]` | `close` | `false` | 2 |
| `seek_outer_wall_contact` | `[-0.002074, 0.227025, 0.950]` | `close` | `true` | 1 |
| `push_after_contact` | `[0.023330, 0.221487, 0.950]` | `close` | `true` | 2 |
| `retreat_from_bowl` | `[-0.038224, 0.234907, 0.950]` | `close` | `true` | 0 |
| `raise_clear` | `[-0.038224, 0.234907, 1.054]` | `open` | `false` | 2 |

旧版执行约 41 步时停止，用户观察到夹爪没有碰到碗。新版先调整肘部姿态，再从碗外侧降低夹爪，给找接触与后续推移分别安排约 37 mm 和 26 mm 的末端行程。用户确认新版成功。首次接触帧、结束距离和新版实际执行步数有待回放日志核对。表中数值供复盘，新一局根据新观测计算。

## 输出和回放

生成合法的 `arm_plan.json`。顶层 `request_id` 原样取自本次 `decision_request.json`，`coordinate_frame` 为 `mujoco_world`。`decision: "move"` 对应非空 `waypoints`，每条包含上表的五个字段，坐标字段名为 `eef_xyz_world_m`，使用绝对世界坐标和米。若无法规划可行的推移，可用 `decision: "stop"`、`waypoints: []`，并用 `reason` 说明。

把 JSON 放回生成这次请求的服务器目录。该目录保留配套的 `capture.json` 和 `replay_trace.json`。在原仿真环境中执行，重试时换一个输出目录。

```bash
python libero_bowl_recovery.py execute --case "$CASE_DIR" --out "$CASE_DIR/recovery_new"
```

| 回放观察 | 下一次怎么调整 |
| --- | --- |
| `result.json` 的 `success` 为 `true` | 以 LIBERO 判定为准。任务达成后执行器立即结束，可能直接在推移阶段停止。 |
| `status` 为 `waypoint_not_reached` | 用 `end_phase` 定位卡住的路点，比较 `execution_log.json` 中的实际 `eef_xyz_world_m` 和 `eef_goal_xyz_world_m`，核对可达性和预调整方向。 |
| 到了找接触或推移路点，全程 `gripper_touching_bowl` 为 `false` | 按回放核对指垫是否从碗上方、下方或侧面掠过，修正接触高度、横向对齐或逼近终点。 |
| `unexpected_bowl_contact` 或 `gripper_obstacle_contact` | 核对触碰发生的路点和 `gripper_obstacle_contacts`，修正下降位置或接近路径。 |
| 碰到了碗，任务仍失败 | 比较接触前后的碗 XY 位置和 `bowl_to_target_xy_m`，根据实际移动方向和盘沿接触情况修正施力位置及推移终点。 |

用 `recovery.gif` 看接近、接触和推移过程，用 `recovery_summary.png` 对照推前推后画面以及碗到目标、末端到碗的距离曲线。
