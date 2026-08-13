# new-lhy 真机部署分支

本目录从 2026-08-05 狗端部署快照完整复制，原目录未修改。`logs/loco/exported/policy.onnx` 保留当前狗上的模型，SHA256 为：

## 本地真机推理代码位置

这里有完整的 Go2 真机推理代码，实际执行入口不是 `agent_ppo`，也不是
`export_robust_loco_onnx.py`：

1. `deploy/robots/go2_loco/main.cpp`：创建 Unitree 控制器和 FSM，注册 `VisionLoco`。
2. `deploy/robots/go2_loco/src/State_VisionLoco.cpp`：真机控制循环，读取关节/IMU、深度和 UWB，组装输入，调用 ONNX，生成 12 个关节目标并发布 LowCmd。
3. `deploy/include/isaaclab/algorithms/loco_runner.h`：唯一的 ONNX Runtime 推理封装；`session_->Run()` 是模型实际推理调用。
4. `deploy/include/isaaclab/algorithms/goal_command_adapter_193386.h`：UWB 目标转换为 `vx/vy/wz`，同时参与 ONNX 的 `goal[4]` 输入。
5. `deploy/robots/go2_loco/include/DepthSource.h`：RealSense 取帧、无效深度填充和 `[0, 1]` 归一化。
6. `logs/loco/exported/policy.onnx`：狗端加载的模型；`logs/loco/params/deploy.yaml`：动作缩放、默认姿态、关节顺序等模型配套参数。

调用关系可以简化为：

`UWB + SportState + Joint/IMU + RealSense depth -> State_VisionLoco -> LocoRunner::act -> policy.onnx -> action scale/clip -> LowCmd`

### 真机可以调整的参数

统一在 `deploy/robots/go2_loco/config/config.yaml` 修改，按风险分三类：

- 常规调参：`command_source`、`fixed_cmd`、`uwb.max_vx/max_wz`、`yaw_kp`、`yaw_ema_alpha`、`slow_distance`、`maze_max_vx`、深度/UWB 超时和日志频率。
- 模型配套参数：`logs/loco/params/deploy.yaml` 中的动作 `scale`、`offset`、`default_joint_pos`、`joint_ids_map`、关节 `kp/kd`。这些必须和导出模型、真实电机顺序一致，不能凭感觉修改。
- 高风险保护参数：`safety.raw_action_soft_limit`、`raw_action_delta_limit`、`target_lower/upper`。这些会直接限制关节目标，改动前必须低速悬空/支撑测试。

配置文件已经逐项加了 `[可调]` 和 `[谨慎可调]` 备注。部署侧紧急深度避障/逃逸和楼梯恢复逻辑已移除，模型输出不会再被这两套规则替换；只保留传感器过期、NaN、姿态和连续推理异常等基础安全保护。`model_label` 和 `model_sha256` 只用于日志标识和核对，当前仍是旧的 `193386`，导出并确认新 ONNX 后再更新，不能只改标签冒充新模型。

`0ccc66330ffda772a81b03059c72e10ada282800f911bf579380be0c42ebb812`

## 193386 对齐内容

- ONNX 输入保持导出脚本定义的 8 入 8 出接口，`goal[4]` 为 `[bearing, pitch, slant_distance, yaw]`。
- ONNX 内部把目标转换为 `[local_x/10, local_y/10, planar_distance/20]`，并送入 80 维 Actor 输入，不再按“goal 未参与推理”处理。
- `proprio[6:9]` 与当前 ONNX goal 使用同一个已接受 UWB 样本生成，避免目标和速度命令错帧。
- 速度命令使用 `GoalCommandAdapter193386`：20 米内 `max_vx=0.22`，20 米及以上 `max_vx=0.55`，`max_wz=0.40`，到点距离 0.20/0.50 米迟滞，转向 EMA 为 0.22。
- 取消旧的 35 度原地转向、深度逃逸转向、非对称转向上限、命令斜率和手写转弯速度曲线。旧实现保留在 `command_for_frame_legacy()`，但运行时不会调用。
- UWB 预滤波系数改为 1.0。真实 UWB 的低频更新自然形成 sample-and-hold，与训练的低频传感器更新一致；转向平滑只在命令适配器中做一次。

## 蒸馏与真机保护

- 每次进入 `VisionLoco` 同时清零 LSTM 和命令适配器状态。
- ONNX 输入、动作输出、命令输出和四组循环状态全部检查维度、NaN/Inf 与异常量级。
- 只有一整帧输出全部通过检查，才提交新的 LSTM 状态，异常帧不会污染后续推理。
- 保留深度过期转 `FixStand`、翻倒转 `Passive`、物理关节限位、动作变化限幅和到点后的对称支撑姿态。
- UWB 无效、未使能、错误或过期时，同一控制帧内同时清零 goal 和 command；不会使用旧目标继续走。

## 构建与离线测试

目标机器需要 aarch64 ONNX Runtime 1.19.2、Unitree SDK2、yaml-cpp、Boost 和 librealsense2：

```bash
cd deploy/robots/go2_loco
cmake -S . -B build -DUSE_REALSENSE=ON
cmake --build build -j2
```

命令合同测试不依赖 Unitree SDK：

```bash
g++ -std=c++17 -Ideploy/include tests/test_goal_command_adapter_193386.cpp \
  -o /tmp/test_goal_command_adapter_193386
/tmp/test_goal_command_adapter_193386

g++ -std=c++17 -Wall -Wextra -Werror -Ideploy/include \
  tests/test_stair_recovery_supervisor.cpp -o /tmp/test_stair_recovery_supervisor
/tmp/test_stair_recovery_supervisor
```

## 首次真机验证顺序

1. 先架空四脚，确认日志中的 `out.cmd` 与 `theory_cmd` 每帧一致，动作无 NaN、突跳和连续裁剪。
2. 平地牵引保护下测试 3 米直线、正负 30 度目标和到点停止，不直接测试楼梯。
3. 检查 CSV 的 `raw_rate_clip_count`。若持续增长，说明模型动作与安全限幅不匹配，应分析模型或 PD/关节映射，不应继续放宽限幅。
4. 平地通过后再测试低台阶和标准楼梯；19 cm 以上能力主要由训练地形、足端净空、扭矩/PD 与深度标定决定，部署侧不能凭转向规则补出未学会的抬脚能力。

## 2026-08-05 部署状态

- 已在 Go2 aarch64/GCC 9.4 环境完成 RealSense 开启的全量构建和链接。
- 已部署到 `/home/unitree/Kaiwu-test/sim2real_test_loco/deploy_loco/runtime/unitree_rl_lab_test`。
- 回滚备份为 `deploy/robots/go2_loco/backup_stair_recovery_20260805_01`。
- 最终部署二进制 SHA256 为 `aa9d0171e913dfc0703356d58159660fcc56ff6d7a47162c598de3da7326cf06`。
- 部署后没有启动 `go2_loco_ctrl`，尚未做架空或负载真机验证。
