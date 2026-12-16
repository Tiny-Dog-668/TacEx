# Design Decisions and Known Issues

本文件第一部分记录设计取舍（`DEC-xxx`），第二部分记录已知问题、风险和临时补丁（`ISSUE-xxx`）。变更日志与实验记录见 `DEVLOG.md`，系统说明见 `ARCHITECTURE.md`。

## 第一部分 设计决策

### DEC-001 — 使用 Isaac Lab extension 拆分 core、assets、tasks、uipc

- 状态：已采用
- 背景：仓库需要同时维护触觉传感器实现、资产配置和 RL task。
- 决策：按 `source/tacex`、`source/tacex_assets`、`source/tacex_tasks`、`source/tacex_uipc` 拆分。
- 依据：`source/*/config/extension.toml`。
- 影响：模块边界清晰，但当前遮挡抓取主线是否依赖 `source/tacex_uipc` 待确认。

### DEC-002 — RL task 使用 Gymnasium registry 和 Isaac Lab task import 机制

- 状态：已采用
- 背景：训练/评估脚本需要通过 `--task` 选择环境和配置。
- 决策：`source/tacex_tasks/tacex_tasks/__init__.py` 通过 `import_packages` 导入任务包，`occluded_grasping/__init__.py` 调用 `gym.register` 注册 task。
- 依据：`source/tacex_tasks/tacex_tasks/__init__.py`；`source/tacex_tasks/tacex_tasks/occluded_grasping/__init__.py:_register_task`。
- 影响：训练入口只需传 task id；注册逻辑集中，但 legacy 和动态矩阵并存带来维护成本。

### DEC-003 — 遮挡抓取环境采用 DirectRLEnv

- 状态：已采用
- 背景：环境需要自定义 scene、传感器、动作控制、观测、奖励和 reset 流程。
- 决策：`OccludedGraspingVisionFourTactileBoxCfg(DirectRLEnvCfg)` 和 `OccludedGraspingVisionFourTactileBoxEnv(DirectRLEnv)`。
- 依据：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_box.py`。
- 影响：生命周期清晰，但 `vt_box.py` 单文件职责过重。

### DEC-004 — 动作空间固定为 5 维 xyz + yaw + gripper

- 状态：已采用
- 背景：抓取任务主要需要平移、绕 z/yaw 调整和夹爪开合。
- 决策：policy 输出 `[dx, dy, dz, dyaw, gripper]`；roll/pitch 固定为 0；通过 differential IK 转为关节目标。
- 依据：`vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.action_space`；`vt_box.py:OccludedGraspingVisionFourTactileBoxEnv._pre_physics_step`；`_apply_action`。
- 影响：简化动作学习；若未来需要完整 6D 末端姿态，旧 checkpoint 不能直接兼容。

### DEC-005 — Actor 使用视觉/触觉/本体，Critic 使用 privileged state

- 状态：已采用
- 背景：训练时可访问 object/gripper privileged state，但部署 policy 不应依赖这些信息。
- 决策：policy 输入 `third_resnet`、四路 tactile feature 和 `proprio_obs`；value network 使用 `critic_*` keys。
- 依据：`vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.observation_space`；`source/tacex_tasks/tacex_tasks/occluded_grasping/agents/ppo_vt_alpha_gru.yaml`。
- 影响：符合 asymmetric actor-critic；评估时需确保 observation dict 与训练一致。

### DEC-006 — Success 不直接终止 episode

- 状态：已采用
- 背景：任务需要统计抬升后是否保持稳定，并惩罚成功后掉落。
- 决策：success 用于 reward 和统计 latch；done 由 timeout 或 robot body 低于 `ground_height` 控制。
- 依据：`vt_box.py:OccludedGraspingVisionFourTactileBoxEnv._get_rewards`；`_get_dones`。
- 影响：episode 长度不因成功提前结束；成功率解释时必须区分 success 与 done。

### DEC-007 — 使用可组合 task id，同时保留 legacy task id

- 状态：已采用
- 背景：已有实验可能依赖旧 `TacEx-VT-...-v0` 命名，新实验需要 scene/object/fusion 组合矩阵。
- 决策：注册 `TacEx-{Fusion}-{Scene}-{Object}`，同时保留 `TacEx-VT-{Fusion}-{Scene}-{Object}-v0`。
- 依据：`source/tacex_tasks/tacex_tasks/occluded_grasping/__init__.py:_register_scene_object_fusion_matrix`。
- 影响：兼容旧实验；但推荐入口和重复注册风险需长期维护。

### DEC-008 — 固定网格 bucket evaluation 用于 checkpoint 对比

- 状态：已采用
- 背景：随机 reset 难以比较不同策略在不同遮挡/位置条件下的表现。
- 决策：`play_bucket.py` 构造固定物体位置网格，逐点评估并写 CSV。
- 依据：`scripts/reinforcement_learning/skrl/play_bucket.py:_build_bucket_positions`；`play_bucket.py:main`。
- 影响：便于离线分析；bbox occlusion 默认关闭时，occlusion ratio 可为 `nan`，结果需标注评估条件。

### DEC-009 — 通过 import-time monkey patch 支持 skrl custom model class

- 状态：已采用但有风险
- 背景：skrl Runner 默认 component 加载不完全匹配当前 `module:Class` 配置需求。
- 决策：在 `occluded_grasping/__init__.py:_patch_skrl_runner_for_custom_models` 中 patch `Runner._component`。
- 依据：`source/tacex_tasks/tacex_tasks/occluded_grasping/__init__.py:_patch_skrl_runner_for_custom_models`。
- 影响：custom policy 加载更方便；但 import-time 全局副作用可能影响其他 skrl Runner 行为。是否改为局部 loader 待确认。

### DEC-010 — 已确认 checkpoint 作为当前文档示例基线

- 状态：已采用为文档示例，不代表最佳模型
- 背景：文档需要使用真实存在的 checkpoint 和命令。
- 决策：使用 `logs/skrl/occluded_grasping/downsample/cube/2026-05-30_21-33-24_ppo_torch_vt_downsample_box/checkpoints/best_agent.pt` 作为普通评估和 bucket 评估示例。
- 依据：该 checkpoint、`params/agent.yaml`、`params/env.yaml` 和 metrics CSV 在仓库中存在。
- 影响：命令可追溯；该 checkpoint 是否为当前推荐 baseline 待确认。

### DEC-011 — Sim2real Cube 使用统一的 frozen-vision、history 和 bounded-mean contract

- 状态：已采用；需要按新 contract 重新训练
- 背景：训练时 BatchNorm statistics、策略看到的动作历史和导出 Actor mean 与真机推理存在漂移，会直接破坏 sim2real 输入/输出语义。
- 决策：ResNet18 参数冻结且每次编码前强制 `eval()`；`action_history(t+1)` 保存与 transition 对应、privileged `dz` gate 之前的 `processed_actions(t)`；Cube Gaussian Actor 在模型输出处使用 `tanh(ACTIONS)`。
- 依据：`cylinder_grasping_vision_only_resnet18.py`、`sim2real_grasp_env.py`、两个 `skrl_ppo_cube_*_cfg_resnet18.yaml`。
- 影响：观测 key、`512+15+4` Actor 输入维度和 4 维动作 shape 不变，但视觉、时间和 Actor mean 语义改变；修复前 checkpoint 不能继续训练或直接迁移。

### DEC-012 — Encoder provenance 作为 run-level artifact 保存并在导出时 fail closed

- 状态：已采用
- 背景：视觉 encoder 位于环境而不在 PPO Actor checkpoint 中；exporter 重新创建 ImageNet encoder 无法证明它与训练实际使用的 state 完全一致。
- 决策：训练 run 的 `params/` 保存 frozen ResNet18 state dict 和 manifest；manifest 记录架构、权重 ID、normalization、task、policy/history contract、agent/env config hash 和 encoder SHA-256。Resume/play/export 校验 run contract；exporter 恢复 saved env cfg，严格加载 encoder，并比较 eager/traced/reloaded output 与 embedded encoder hash。
- 依据：`scripts/reinforcement_learning/skrl/vision_encoder_artifact.py`、`train.py`、`export_sim2real_grasp_jit.py`。
- 影响：encoder 不重复写入每个 checkpoint，但 deployment artifact 必须与整个 run 的 `params/` 一起保存；缺失或 hash 不符时拒绝 RGB 导出。

### DEC-013 — Real-Alignment Cube 使用缓存总宽度增量控制夹爪

- 状态：已采用；需要重新训练
- 背景：Isaac Sim 的两个 finger joints 是资产实现细节，旧环境每个 physics substep 基于实测 finger position 重新累加 target，无法与真机总宽度接口形成稳定的一步一命令语义。
- 决策：第四维 clipped action `g` 每个 30 Hz policy step 请求 `0.01*g m` 总宽度增量；在缓存目标上累加并限制到 `[0,0.08] m`，两侧 target 均为总宽度一半；两个 60 Hz physics substep 只重发缓存 target。`action_history[3]` 保存请求的总宽度增量。
- 影响：动作和观测 shape 不变，XYZ scale 仍为 `0.05 m`；第四维 history 和夹爪 transition 语义改变，旧 Real-Alignment checkpoint 不兼容。当前真机仍为 `2 mm/step`，本次不修改 `franka`，只对齐总宽度接口语义。

### DEC-014 — Real-Alignment 仿真直接渲染现实中央 crop 的 224x224 等效视野

- 状态：已采用；需要重新训练
- 背景：仿真先渲染 640x480 再缩放到 224x224 会保留高分辨率相机缓冲，无法达到降低并行环境显存占用的目标；完整 4:3 帧直接压成正方形也不匹配当前真机的中央方形 crop。
- 决策：真机保持 `640x480 -> crop x=[80,560), y=[0,480) -> bilinear resize 224x224`；仿真将原始 K 按同一 crop 和 `224/480` scale 转换，直接渲染 224x224。
- 影响：Actor observation key、`wrist_resnet:512`、动作、奖励和 done 不变；相机 contract 和视觉分布改变，旧 Real-Alignment checkpoint 不得续训或部署。Omniverse 4.5 会近似非中心主点和非方形像素，仍需真机/仿真关键点对齐验证。

### DEC-015 — Real-Alignment 分离 Clean 与 broad DR task

- 状态：已采用；两个 profile 均需独立训练
- 背景：固定对齐误差与域随机化收益需要独立评估；在同一 task 中直接开关随机化会让 run provenance 和 checkpoint 语义不清晰。
- 决策：现有 `TacEx-Sim2Real-Cube-Real-Alignment-v0` 作为只随机 cube XY 的 Clean 基线；新增 `TacEx-Sim2Real-Cube-Real-Alignment-DR-v0`，仅通过配置继承增加视觉/场景随机化，并使用独立 Agent YAML/日志目录。具体 curriculum 和随机化范围由 DEC-018 约束。
- 影响：两个 task 的张量 shape、动作、控制、奖励和 done 完全相同，但 task id、env config hash 和视觉分布不同；checkpoint 不允许跨 profile resume。质量、摩擦和机器人动力学仍不随机化。

### DEC-016 — Real-Alignment 分离固定 IK TCP 与动态抓取中心

- 状态：已采用；需要重新训练
- 背景：旧实现把 `panda_hand` 固定偏移 `0.107 m` 同时用于 IK 和 reach reward，不能直接表达左右夹指实际位姿；现实 TCP 对齐中标准 Panda 几何为 hand 到 finger origin `0.0584 m` 加 finger origin 到 tip `0.045 m`，合计 `0.1034 m`。
- 决策：Differential IK/Jacobian 使用固定 `panda_hand+[0,0,0.1034] m`；reach reward、critic gripper position/target distance 和当时的 privileged `dz` gate 使用左右 finger link 各经本地 `[0,0,0.045] m` 变换后的世界坐标中点。Clean/DR 使用同一语义，基础 Cube/Cylinder 通过默认 hook 保留旧行为；Cube gate 后续由 DEC-020 删除。
- 影响：Actor keys、Actor 输入维度、action shape 和 done 不变；reward 距离、critic privileged state、安全 gate 和 IK TCP 数值改变。strict contract 增加 TCP/中心字段，缺少这些字段的旧 Real-Alignment checkpoint fail closed，必须重新训练。

### DEC-017 — Real-Alignment 外部控制链路统一为 30 Hz

- 状态：已采用；需要按新时间语义重新训练
- 背景：`decimation=1` 时 policy 为 60 Hz、camera 为 30 Hz，相邻 policy step 可能复用同一图像，且真机 30 Hz 动作/history 时间尺度不一致；直接把 physics 降到 30 Hz 又会降低抓取接触稳定性。
- 决策：physics 保持 `dt=1/60 s`，使用 `decimation=2`；camera `update_period=1/30 s`，render interval 跟随 decimation。camera/render/policy/action/observation/reward/history 均为 30 Hz，每个动作由两个 physics substep 执行。episode 设为 5 秒，即 150 个 policy steps。
- 影响：张量 shape、动作尺度、奖励阈值、success/done 类型不变；每秒动作累计幅度、history 时间尺度和 timeout horizon 改变。旧 60 Hz policy checkpoint 不得在当前 30 Hz 环境中续训或部署。

### DEC-018 — Real-Alignment DR 使用按训练步增长的 per-episode curriculum

- 状态：课程机制保留；10% 初值和旧颜色中心已由 DEC-027 取代
- 背景：一开始使用完整相机、光照和后处理范围会增加探索难度；但按帧重采样相机或曝光会形成现实中不存在的高速跳变，多环境中的共享 DomeLight 也不能被单个环境独立控制。
- 决策：DR range scale 在 0–20k policy step 为 `0.10`，20k–120k 线性增到 `1.00`，之后保持 full range。相机 `XYZ ±3 mm/RPY ±1°`、focal `0.985–1.015`、principal point `±2 px`、图像颜色/模糊强度、plate/backdrop 颜色按该 scale 收缩并在每环境 reset 时采样一次；Gaussian pixel noise 按 episode 固定 std 但逐帧采样。DomeLight intensity `1000–3000`、temperature `3800–7200 K` 只在 full-batch reset 更新，global ground 固定。
- 多环境语义：外参通过 `TiledCamera.set_world_poses(..., env_ids=...)` 独立设置；内参和图像后处理在 GPU 上批处理；plate/backdrop 使用每环境独立 material。部分 reset 不改变未 reset 环境缓存，也不改变共享 DomeLight。
- 影响：Actor/Critic key 和 shape、动作、奖励及 done 不变；视觉分布和 env config hash 改变，已有 DR checkpoint 不可直接作为新 profile 的等价训练结果。课程计数基于 `common_step_counter`，resume 时需显式设置 `dr_curriculum_step_offset`。

### DEC-019 — 两个 sim2real Cube task 使用质心 lift 与收紧 success 倾角课程

- 状态：已采用；需要重新训练
- 背景：旧奖励使用理论 reset 最低角点，而 cube/plate 两侧各 `0.5 mm` rest offset 使静止方块天然出现约 `1 mm` 的假 lift delta；最低角点还会把倾斜导致的包围盒变化混入质心抬升。控制台只打印某一时刻的 env mean，不能反映最近训练窗口的平均每步回报。
- 决策：`TacEx-Sim2Real-Cube-Grasp-v0` 和 Real-Alignment Clean/DR 都以 `reset center + cube rest offset + plate rest offset` 为稳定落桌质心基准，质心 `0–35 mm` 线性映射到 lift `[0,1]`。倾角不再清零 lift，只约束 success；最大允许倾角从 step 0 的 `40°` 线性收紧到 step 120k 的 `10°`，使策略先学习抓取/抬升，再提高姿态质量。控制台新增最近 `reward_print_interval` 个 policy steps 的平均每环境/每步总奖励。
- 影响：reward、success/done 和 env config hash 改变；Actor/Critic observation key/shape、4-D action、控制和部署输入输出不变。Policy contract 升级到 v3，strict Cube v2 contract 使用旧 lift 语义并 fail closed。

### DEC-020 — Sim2real Cube 删除 ground-truth object-XY `dz` gate

- 状态：已采用；需要重新训练
- 背景：旧 `_pre_physics_step()` 在 Actor 输出后读取仿真方块真实 XY 和指尖/台面高度，阻止或限制负向 `dz`。Actor 本身没有该输入，TorchScript export 也不包含 gate，真机因此无法复现训练时的实际控制链。
- 决策：父 Cylinder 环境增加 `privileged_dz_gate_enabled` 开关并默认保留旧行为；`TacEx-Sim2Real-Cube-Grasp-v0`、Real-Alignment Clean/DR 全部设为 false。Cube 的 XYZ processed action 直接送入 IK，`action_history` 与请求 XYZ 一致；普通 IK、关节和工作空间限制仍保留。
- 影响：Actor/Critic observation key/shape、4-D action、奖励和 done 不变，实际下降控制语义改变。Policy contract 升级到 v4并记录 `privileged_dz_gate=disabled`；Cube v1/v2/v3 checkpoint（包括 2026-07-25 22:01 的 200k run）fail closed，必须重新训练。

### DEC-021 — Real-Alignment v5 统一几何、视觉、奖励与真机动作 contract

- 状态：已采用；其中物体 x 范围后由 DEC-022 更新
- 背景：旧 Real-Alignment 的物体范围、台面高度、相机外参、XYZ/夹爪动作幅度和倾角 success gate 与当前真机设置不一致，也没有显式的机械臂撞桌学习信号。
- 决策：Clean/DR/Privileged Real-Alignment 共用 1 mm 台面、方块绝对范围 `x=[0.50,0.70], y=[-0.10,0.10] m` 及 20k–100k 位置课程；相机改用指定的 ROS optical 外参和 `640x480 -> x=[80,560) crop -> 224x224` contract。控制统一为 30 Hz XYZ `5 mm/step`、夹爪总宽度 `2 mm/step`、一拍逐维 history。Lift 仍使用质心 0–35 mm，success 只要求 35 mm 连续 5 步；倾角仅诊断。目标 Franka link 对台面接触力 `>1 N` 时奖励 `-10`，不直接终止。
- Clean/DR：Clean 固定近黑台面/背景和白方块；DR 保留视觉课程和 per-env 随机化，但继承同一几何、动作、奖励与 success。评估、bucket 和 rollout 强制完整物体范围。
- 部署：Policy contract 升级到 v5并记录相机/crop/序列号、动作/history、物体课程、台面和碰撞语义；旧 v4 Real-Alignment fail closed。新增独立真机 v5 配置并保留旧配置。
- 影响：Actor/Critic observation shape 和 4-D action shape 不变；动作物理幅度、视觉分布、reward/success、reset distribution 和 env config hash 改变。所有旧 Real-Alignment checkpoint 不得续训或部署。

### DEC-022 — Real-Alignment 方块 x 范围前移到相机完整可见区域

- 状态：已采用；需要从头训练
- 背景：在当前真实标定外参和 224x224 crop 等效视野下，5 cm 方块中心位于 `x=0.70 m` 时，其最下沿投影约为 `v=246`，超出图像；内参变换正确，问题来自工作区与相机外参覆盖范围不匹配。
- 决策：保持相机内外参、y 范围和动作尺度不变，将 Clean/DR/Privileged 共用的方块 nominal x 从 `0.60 m` 改为 `0.50 m`，完整范围由 `x=[0.50,0.70] m` 改为 `x=[0.40,0.60] m`。位置课程前 20k steps 相应使用 `x=[0.48,0.52] m`，100k 后覆盖完整范围。
- 影响：Actor/Critic observation shape、4-D action、奖励、success 和 done 不变；reset distribution 与 contract 中的 nominal/bounds 改变。按旧 x 范围生成的 Real-Alignment v5 checkpoint 会被 live contract 校验拒绝。

### DEC-023 — Real-Alignment XYZ 最大增量提高到 10 mm

- 状态：已采用；需要从头训练
- 背景：初始指尖中心到方块台面高度的垂直距离约 274 mm，5 mm 最大增量理论上至少需要约 55 个饱和 policy steps；用户确认该范围过小。
- 决策：Clean/DR/Privileged Real-Alignment 的 XYZ scale 从 `0.005` 提高为 `0.010 m/policy step`，夹爪总宽度 scale 保持 `0.002 m/policy step`。History 同步记录 `[0.010*u_x,0.010*u_y,0.010*u_z,0.002*g]`；真机部署配置使用完全相同的逐维 scale。
- 影响：Actor/Critic observation shape 和 4-D action shape 不变；XYZ transition 和 history 数值范围改变。Policy contract 升级到 v6，Real-Alignment v5 checkpoint fail closed，必须重新训练。

### DEC-024 — Real-Alignment 采用实测 400x398 crop 与有效 K

- 状态：已采用；需要从头训练
- 背景：2026-07-26 19:48 的 D435 样本确认真机实际使用 `x=[100,500), y=[34,432)` crop，再将 400x398 双线性缩放到 224x224；此前 v6 仍声明中央 480x480 crop。Omniverse 4.5 原生相机会强制居中主点与方形像素，直接把新 K 传给 USD 不会真实保留 `cx/cy` 和 `fx/fy` 差异。
- 决策：真机使用上述 crop；策略有效 K 固定为 `[338.742544,0,123.748857; 0,340.550811,120.393372; 0,0,1]`。仿真保持 224x224 camera buffer，原生渲染 centered `K_native=[300,0,112; 0,300,112; 0,0,1]` coverage view，再以固定 batched GPU affine warp 得到目标 K；native 300 px focal 覆盖全部目标像素光线。DR 在该固定映射后继续施加其每环境随机 intrinsic warp。
- 部署与兼容：Policy contract 升级到 v7并记录 raw K、crop、目标 K、native render K 和补偿模式；新增 `franka/configs/e2e_bundle_real_alignment_v7.json`，保留 v6/0712 配置。Real-Alignment v6 及更旧 checkpoint fail closed。
- 影响：Actor/Critic observation key/shape、4-D action、奖励、success、done 和 camera buffer resolution 不变；策略实际视觉分布与部署 crop 改变，必须从头训练。当前 `x=0.60 m` 方块在新 crop 下可能接近或越过底边，完整 reset 范围的可见性仍需单独 smoke。

### DEC-025 — Real-Alignment 以独立 v8 bundle 部署 25/2 mm checkpoint

- 状态：已采用；真机闭环待验证
- 背景：`2026-07-26_20-51-57_ppo_torch_vision_only_resnet18` 的保存环境明确使用 XYZ `0.025 m/step`、夹爪总宽度 `0.002 m/step`；强行套用固定 10/2 mm 的 v7 真机配置会同时破坏动作幅度和 action history 语义。
- 决策：保留 v7 的 10/2 mm 严格读取能力，新增 v8 严格绑定 `[0.025,0.025,0.025,0.002]`，并为该 run 新建 `franka/configs/e2e_bundle_real_alignment_v8_25mm.json`。不通过修改模型输出或仅修改 exporter 来补偿尺度。
- 影响：Actor/Critic observation shape、4-D action shape、相机和奖励不变；v7/v8 的张量 shape 相同但控制 transition 不同，部署时必须由 metadata 与配置双向精确校验。25 mm 单步平移在真机上风险较高，首次测试必须预览后单步确认。

### DEC-026 — Clean/DR 采用 5 mm 夹爪增量与 XY ±5 cm 范围

- 状态：已采用；需要从头训练
- 背景：用户要求缩小 Clean 的物体 XY reset 范围，并提高每个 30 Hz policy step 的夹爪总宽度控制幅度；DR 必须继承相同的物理、控制和 reset 语义。
- 决策：Clean/DR 保持 nominal cube `(0.50,0.00) m`，完整范围改为 `x=[0.45,0.55], y=[-0.05,0.05] m`；前 20k step 仍为 `x/y ±0.02 m`，20k–100k 线性扩展到 `±0.05 m`。第四维 clipped action 映射为总宽度增量 `0.005*g m/policy step`，XYZ 保持 `0.025 m/step`。Privileged 诊断变体显式保留旧 `0.002 m` 夹爪尺度和 `x/y ±0.10 m` reset 范围。
- 影响：动作与观测 shape、奖励、success、done、相机和频率不变；Clean/DR 的 action history 第四维、控制 transition、reset distribution 与 env hash 改变。Policy contract 升级为 v9；v7/v8 仍可按各自保存的语义读取，但不能在 v9 live 环境续训或播放。新真机 bundle 待 v9 策略训练完成后生成。

### DEC-027 — DR 严格以 Clean 视觉场景为零扰动基线

- 状态：已采用；取代 DEC-018 的 10% 初始范围和绿色背景中心
- 背景：旧 DR 虽继承 Clean 的物理、动作和奖励，但 plate 中心为灰绿色、backdrop 中心为绿色，DomeLight 也切换到另一套 renderer color-temperature 模型；因此 DR 即使在课程起点也不是 Clean 场景，不利于 Clean checkpoint 到 DR 的连续课程学习。
- 决策：DR scale 在 0–20k policy step 固定为 0，20k–120k 从 0 线性增至 1。plate/backdrop center 直接复用 Clean 的 `(0.02,0.02,0.02)` 和 `(0.01,0.01,0.01)`；full ranges 分别为每通道 `[0.01,0.05]` 与 `[0.005,0.03]`。DomeLight intensity/color 以 Clean `2000/(0.75,0.75,0.75)` 为中心，色温随机化改为相对 5500 K 的 RGB tint，避免 scale=0 切换 renderer 光照模型。相机、等效内参、GPU 后处理在 scale=0 全部为 identity/标定值。
- 影响：物理、动作、观测 key/shape、奖励、success、done，以及相机/内参/图像后处理/光照的 full ranges 不变；plate/backdrop full ranges、DR 视觉训练分布及 env config hash 改变。Clean 与 DR 的网络 shape/控制语义一致，但当前 strict resume 不跨 profile；如需用 Clean 权重初始化 DR，应另行实现并验证 weight-only warm start。旧 DR checkpoint 不作为新课程的等价续训起点。

### DEC-028 — DR 在物体位置课程完成后再启动

- 状态：已采用；取代 DEC-027 中的 20k–120k DR 时间表，不改变其 Clean-centered 随机化定义
- 背景：旧 200k DR run 在物体位置范围和视觉扰动从 20k 起同时扩大；训练曲线在课程后段出现 reach/lift 回退，且累计成功接近 0。用户确认不希望将零扰动阶段延长到 200k，选择 100k 作为 DR 起点。
- 决策：DR 在 0–100k 保持 `scale=0`，使继承的物体位置课程先扩展到完整 `x/y ±5 cm`；100k–220k 将所有 DR range 线性增至 1，220k–300k 保持 full range。DR Agent trainer 独立延长到 300k，并记录 `info/dr_curriculum_scale`；Clean Agent 仍为 200k，Clean 环境配置不变。
- 影响：只改变 DR 训练分布、训练时长、日志和 env config hash；Actor/Critic observation key/shape、4-D action、奖励、success、done、物理和 Clean task 均不变。旧 DR checkpoint 不得按当前 profile resume，必须从头训练。

### DEC-029 — Real-Alignment 使用单帧 RMA-style 教师学生蒸馏

- 状态：已实现；训练结果待确认
- 背景：视觉策略需要区分控制学习与物体定位误差，同时部署端不能使用仿真特权状态。
- 决策：新增独立 Teacher/Student task。Teacher 使用当前 Clean v9 物理与控制，并以机器人根坐标系 cube XYZ 作为唯一物体特权输入；共享 Actor 从 `proprio_obs[:7]` 通过固定 Panda FK 计算指尖中点 XYZ，并追加 cube-to-gripper XYZ，使网络输入为28维。Student 用冻结 ResNet18 layer4 和可训练 spatial-softmax head 预测 XYZ。Teacher Actor Core 冻结共享，逐步联合优化位置 SmoothL1 与动作 MSE，仿真只执行 Student action。Teacher 200k、Student 100k，不做 PPO fine-tune。当前固定末端朝向、位置动作与 position-only 成功语义不需要 cube/末端 quaternion，因此不加入姿态。
- 兼容性：不复用旧 Privileged checkpoint；RMA manifest/checkpoint 绑定 normalization、Panda FK、28维 feature order、25/5 mm action contract 和 Teacher/encoder 哈希。RMA v1 的22维 checkpoint fail closed，必须重新训练；现有 Clean/DR/Privileged checkpoint 与行为不变。
- 验收：固定100位置 Teacher success >=80%，Student success >=Teacher的90%，Student 3D RMSE <=15 mm；结果必须来自评估 JSON/CSV。

### DEC-030 — RMA Teacher 使用特权接触且 Student 从 RGB 预测接触

- 状态：已实现；训练结果待确认
- 背景：原 RMA Teacher 只有几何位置，训练日志中几乎没有 lift/success，缺少明确的夹持接触中间目标。部署端不能读取仿真接触真值。
- 决策：只在 RMA Teacher/Student task 注册 cube-to-left/right-finger 过滤 ContactSensor。每个30 Hz policy step取两个物理子步的最大力，0.5 N以上记为接触；单侧接触奖励0.1，双侧接触奖励2.0。Teacher Actor 接收真实二值接触；Student adaptation head 从单帧 RGB 预测两路 logits，以 BCE 监督，并向冻结 Actor 输入 sigmoid 概率。总蒸馏损失为位置 SmoothL1、接触 BCE 和动作 MSE 的加权和。
- 影响：RMA Actor feature 从28维增至30维，后续又将 success 改为非终止统计条件并降低 RMA-only finger actuator；model 仍为v3，manifest/student/export artifact 升至v5，v4及更早 RMA checkpoint fail closed并需重新训练。Student TorchScript 外部三输入和4维动作不变；Clean、DR、旧 Privileged 的观测、奖励和 checkpoint 不变。
- 边界：单帧 RGB 下接触可能因遮挡、形变不可见或时序而部分不可观，实际 precision/recall/F1 必须由固定网格评估确认。

### DEC-031 — RMA success 不再触发 episode done

- 状态：已实现；训练结果待确认
- 背景：RMA 教师训练中 success 终止会让策略刚抬起即重置，减少继续保持、调整接触和稳定夹持的样本。
- 决策：仅在 RMA Teacher/Student 中移除 success terminal；success 仍给奖励、更新 hold counter，并以 episode 内曾经达到 success 的方式进入滚动成功率。Done 只保留 timeout 和严重机器人穿地碰撞。
- 影响：Clean、DR 和旧 Privileged 的 done 语义不变。RMA manifest/student/export artifact 升至v4；后续 RMA-only finger actuator 变更又升至v5，旧 v4 RMA checkpoint 不再兼容并需重新训练。

### DEC-032 — RMA 单独降低 finger actuator 但保持5mm夹爪动作尺度

- 状态：已实现；训练结果待确认
- 背景：RMA 中 success 不终止后，策略会在成功后继续执行，强 finger 位置 PD 容易把 cube 压入夹指或桌面。用户明确要求不要把夹爪动作尺度改为2mm/step。
- 决策：只在 RMA Teacher/Student 的 copied robot cfg 中覆盖 `panda_hand` actuator 为 `effort_limit_sim=40`、`stiffness=400`、`damping=40`；`gripper_width_delta_scale` 仍继承 Clean 的 `0.005 m/policy step`。
- 影响：Clean、DR、旧 Privileged 和 GelSight asset 不变。RMA 环境物理/控制 contract 改变，manifest/student/export artifact 升至v5，v4及更早 RMA checkpoint 需重新训练。

### DEC-033 — RMA Student 增加显式 cube-center heatmap 辅助监督

- 状态：已实现；训练结果待确认
- 背景：单帧 RGB 直接回归 cube XYZ 时，position RMSE 不一定继续下降；显式像素级中心监督可以降低视觉定位分支对隐式回归的依赖，并提供可视化诊断。
- 决策：不改变 Student 部署 `forward()`、Actor 输入或4维动作输出。保留 ResNet18 layer4 spatial-softmax XYZ/contact 分支；从同一 ResNet18 layer3 `[N,256,14,14]` 新增 heatmap head，预测 `[N,1,14,14]`。用 robot-root 坐标中的 `cube_position_root`、相机 optical pose 和 Student 有效内参投影 cube center，生成 Gaussian GT heatmap；相机后方或图像外样本不计 loss。新增 Clean/DR heatmap Student task，旧 Student task 默认关闭 heatmap。
- Backbone：默认继续冻结全部 ResNet18；训练脚本可用 `--train_backbone_after_layer2` 只解冻 layer3/layer4。layer2 及以前保持冻结，BatchNorm 保持 eval，backbone 使用比 head 更小的独立学习率，默认 `3e-5`。
- 兼容性：新增层只在 Student 模型中存在，Teacher Actor、manifest model version、PandaHand policy部署输入输出均不变。RMA Student artifact 后续升至 v6 并记录输入契约；v5 及更早 Student checkpoint 不应继续 resume/export。同版本内仍允许 optional head missing keys 兼容。切换 backbone 解冻配置续训时 optimizer 状态会重新初始化。
- 影响：训练脚本日志增加 heatmap loss、uv center error、xyz MAE 和 valid fraction；debug overlay 默认关闭。Heatmap 分支不进入 TorchScript 部署输出，不给真机推理增加新输入或特权信息。

### DEC-034 — RMA 曾用世界 XY 接触力作为简单切向力惩罚

- 状态：已移除；历史设计记录保留
- 背景：真机现象显示策略能夹到方块但 lift 之前可能继续压/拖，导致接触力增大。相比维护“抓住后向下运动”的多条件 gate，直接惩罚 cube-finger 接触力中的切向分量更简单，且不改变观测或 Actor 输入。
- 决策：该项已从 RMA Teacher/Student reward、日志和 Teacher environment contract 中移除。当前只保留 contact reward 与 action-rate reward。
- 兼容性：移除该项改变 RMA Teacher reward contract；RMA Teacher manifest 升至 v10，v9 及更早 Teacher checkpoint 不应继续用于当前 Student 蒸馏。
- 边界：如果后续仍需要限制压/拖行为，应重新设计明确的力项或接触阶段 gate，并再次升级 manifest。

### DEC-035 — GelSight RMA 使用独立 robot profile 与 fail-closed 蒸馏 contract

- 状态：已实现；训练结果待确认
- 背景：用户需要训练带 Franka GelSight gripper 的 RMA Teacher，但当前 RMA Teacher/Student 已绑定旧 PandaHand robot profile。若只替换 asset 而不记录 contract，容易把 GelSight Teacher checkpoint 错用于旧 Student，或反向错配。
- 决策：新增 `sim2real_gelsight_rma` 子包作为薄封装，继承现有 Real-Alignment RMA Teacher/Student/Heatmap/DR 环境，只把 robot cfg 替换为 `FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_RIGID_CFG`。RMA 接触 filter 使用 GelSight 资产中的 `gelpad_left/right` 独立 rigid body；Teacher 默认不创建 tactile-rendering sensors。GelSight 不进入 Teacher Actor observation；Teacher 输入仍为 `proprio[15]+history[4]+cube_xyz[3]+contact[2]`。GelSight Student 默认创建左右 tactile sensors，用第三视角 RGB 预测 cube XYZ，用左右 `tactile_rgb` 预测 contact，TorchScript 外部调用顺序为 `RGB+proprio+history+gsmini_left_rgb+gsmini_right_rgb -> action[4]`。
- 兼容性：RMA manifest 的 environment contract 增加 `robot_profile`、`gelsight_enabled`、sensor names/prims、contact filter 和 `gelsight_actor_observation`。GelSight contact filter 进入当前 v10 Teacher manifest；v9 及更早 Teacher manifest 以 unsupported version 清晰拒绝。GelSight Teacher 与旧 PandaHand Student、旧 Teacher 与 GelSight Student 均会 fail closed。
- 边界：GelSight 触觉只用于 Student contact adaptation head，不改变冻结 Actor Core 或 Teacher 输入。FK 指尖中心仍沿用 PandaHand RMA 契约，GelSight gelpad 接触中心的 sim2real 偏移需后续重新标定。

### DEC-036 — PandaHand RMA Direct-Action Student 不使用运行时接触力或显式位置

- 状态：已采用；需要重新蒸馏和验证
- 背景：真机无法稳定提供与仿真 `rma_contact_force[2]` 同语义的双侧接触力；RGB-to-XY 中间任务也会把定位误差硬编码进 Teacher Actor 调用。
- 决策：新增独立 Direct-Action Student，直接以 `RGB[224,224,3] + proprio[15] + action_history[4]` 输出4维动作；Teacher 保留 cube XY/双侧力作为仅训练期 privileged action target，绝不作为部署模型参数或输入。
- 影响：不改变 RMA Teacher、4维动作尺度、奖励或 done；checkpoint/export/rollout 使用独立 fail-closed kind，旧 XY/force Student 只能作视觉 encoder 初始化，不能继续训练或部署为新 Student。

### DEC-037 — X040-Wide 以视觉 XYZ 辅助任务替代接触特权输入

- 决策：新增独立 X040-Wide profile。Teacher 只输入 proprio、历史动作与 robot-root cube XYZ；接触传感器不进入 Actor 或 Student，仍仅保留为仿真 grasp reward 的内部实现。Student 从 layer4 GAP 512 维视觉特征预测归一化 cube XYZ，并以权重 1.0 的 MSE 与动作蒸馏共同训练；导出仍只包含 RGB、proprio、history 三输入和动作输出。

### DEC-038 — Student 底座 LED 的视觉域独立覆写

- 决策：X040-Wide Student-DR 仅将 Panda 底座竖条 `panda_link0/visuals/panda_link0/subset_5` 覆写为绿色自发光材质；运行时只将底座 visual 分支去实例化，避免改动共享官方资产，腕部 LED 和 Teacher 保持原样。
- 影响：该像素区域是 Student 输入的一部分，因此 Student artifact 版本升至 v2，旧蓝灯 v1 策略不得 resume、评估、导出或部署，需重新蒸馏；Teacher 无需重训。
- 安全/分布：cube 固定 nominal x=0.40，reset x±8 cm/y±10 cm，Student pose DR 为 xyz±1 cm、XYZ±2°；TCP world z<0.011 m 每步增加 -10，既不钳制动作也不改变 done。
- 兼容性：Teacher Actor 变为无接触 28 维特征，normalizer、位置头、环境/奖励 contract 和 task id 都独立记录；旧 XY/force Teacher 与 direct-action Student fail-closed，必须重新训练。

### DEC-039 — X040-Wide Student 底座 LED 使用逐环境 HSV 随机化

- 决策：底座 LED 为每个 env 建立独立材质，并在每个 episode reset 时采样 H=`105°–135°`、S=`0.75–1.0`、V=`0.35–1.0`；episode 内固定，腕部蓝灯不参与该随机化。
- 影响：仅改变 `wrist_rgb` 视觉分布，不改观测 key/shape、动作、奖励或 done；Student artifact 升至 v3，固定绿色的 v2 及更早 Student 均拒绝加载并需重新蒸馏，Teacher/encoder checkpoint 不受影响。

### DEC-040 — 尺寸随机化使用预生成物理桶而非 reset 时缩放

- 决策：X040-Wide Size-Buckets 每个 env 预生成 8 个等间隔 `4–6 cm` 方块，reset 只切换当前目标并停放其余方块；不在 simulation playing 状态修改刚体 scale，因为 Isaac Lab 2.1.1 明确不保证该操作的 PhysX 行为。
- 接触：每个桶使用独立 cube→双指 one-to-many sensor，按当前桶恢复既有 `[left,right]` 内部接触奖励语义，避免 PhysX 不支持的多方块→多手指过滤。
- 影响：新 task 显式过滤跨 env 碰撞并保留全局 ground；奖励权重、done/success、Actor/Student 输入与动作维度不变。每 env 刚体和 contact sensor 数量增加 8 倍，训练吞吐与可用 `num_envs` 需通过 smoke/benchmark 再确定。

### DEC-041 — Size-Buckets 的 Franka 初始姿态使用小幅截断高斯随机化

- 决策：仅 Size-Buckets Teacher/Student 的 7 个臂关节在每次 reset 叠加 `N(0, 0.01²) rad` 噪声并截断到 `±0.03 rad`，随后按软关节限位裁剪；夹爪保持真实对齐宽度，全部关节速度清零。
- 影响：Teacher/Student 共享相同物理随机化，动作、观测 shape、奖励和 done 不变，但初始状态与 `proprio_obs` 分布改变；contract 使用 size-buckets v2 隔离旧 checkpoint，原 X040-Wide task 保持固定初始关节角。

### DEC-042 — 非选中尺寸桶保留物理并停到所有相机后方

- 背景：停车点对本环境相机位于后方，但叠加规则 env origin 后会落到相邻环境的 Franka 底座附近；碰撞过滤不隔离 TiledCamera，全可见 bucket 造成 env-index 相关的视觉泄漏。
- 决策：停车区局部 X 动态取 env-origin 的 X 跨度、腕部相机局部 X 与相机 X 向 DR 上界之和，再加 `0.5 m` 裕量；因此最靠前 env 的停车方块也在最靠后相机之后。保留 8 个可见刚体及接触传感器，不修改 USD visibility 或 PhysX 属性。
- 影响：当前选中方块的 Teacher 物理与 checkpoint 不变；Student `wrist_rgb` 分布修正，Size-Buckets Student artifact 必须记录全局安全停车契约，旧 smoke Student 拒绝加载并需重新蒸馏。

### DEC-043 — 三帧 Student 使用共享 ResNet 并将拼接特征压回 512 维

- 决策：新增独立 Size-Buckets Three-Frame Student；三个连续 30 Hz RGB frame 分别通过同一个共享 ResNet18，`3×512` 拼接后用 `1536→512` Linear+ELU 融合，而不是复制三套 ResNet 参数。reset 三槽均复制当前 episode 首帧，历史顺序固定 oldest→newest。
- 影响：动作头输入仍为 531 维，Teacher、奖励、success/done 和物理不变；运行时 RGB 输入变为 `[3,224,224,3]`，新 artifact 与单帧 checkpoint fail-closed 隔离并必须重新蒸馏。共享 encoder 可继续从原 encoder artifact 初始化；三帧推理计算量约为单帧的三倍。
- 验证：模型/契约/真实相机时序定向 pytest 3 项，2-env、2-update 蒸馏与保存后 2-step 回放，以及 RTX 3090 上 32-env/1-update smoke 通过；正式训练、真机时序和 TorchScript 导出未运行。

### DEC-044 — Appearance 使用逐环境 PreviewSurface 与真实 done reset

- 决策：每个 env 只拥有三个独立 PreviewSurface 材质，分别控制木板、背景和活动方块；移除 MDL/纹理流送/预热和 stage-global 光照随机化。局部 reset 只修改传入 env，未 done 的 env 不更新外观。
- 影响：Appearance task 不再使用固定 150-step timeout，只有逐 env 机器人碰地会 done；success 仍非终止。观测/动作维度、奖励、坐标系和物理参数不变；旧 v1 Student 可显式 rollout，但视觉域和终止分布不同，指标不可直接比较，训练 resume 仍 fail closed。

### DEC-045 — Appearance 的尺寸桶按 env 固定并等量分配

- 决策：Appearance task 每个 env 只保留 `/cube` 一个动态刚体，尺寸在 PhysX 启动前按 `env_id % 8` 固定为 4–6 cm 八档；`num_envs` 必须是 8 的倍数，reset 只重置位姿而不改变尺寸。材质关系也在启动前绑定，运行中只改逐 env shader 颜色。
- 影响：移除每 env 8 个 Cube/8 组传感器及停车区，恢复 GPU dynamics，并显式过滤跨 env 碰撞。动作、观测、奖励、success/done、坐标系不变；旧 Student 权重可 rollout，但尺寸的时间分布和物理后端不同，指标不可直接与原训练横比。

### DEC-046 — Appearance 场景资产必须逐环境空间隔离

- 决策：Appearance task 的 `env_spacing=3.5 m`，大于 3 m 木板最大水平尺寸并保留 0.5 m 间隙；每个 env 只允许一个木板和一个背景板。全局 GroundPlane 仅承担碰撞并强制隐藏，唯一可见地面是 env 自己的 `floor_panel`。
- 影响：消除相邻 env 木板/背景板重叠和共享网格视觉泄漏；固定全局 DomeLight 仍共享但不随机化。相机视觉分布改变，旧 Student 仅用于 rollout，正式指标不可与旧布局直接比较。

### DEC-047 — Appearance 保留统一 episode horizon，不使用独立相位

- 决策：恢复配置已有的 5 s/150 policy-step 最长 episode；碰地是 `terminated`，到时是 `truncated`，success 继续只记录不终止。不随机化初始计时器或每 env horizon，因此同期启动且均未提前 done 的 env 会在上限自然同时 reset。
- 影响：某个 env 若提前碰地，其计时器单独归零，之后 reset 自然异步；不再允许未触发物理失败的 episode 无限运行。Appearance profile 升至 v5，旧 Student 可 rollout但评测 done 分布不同。

### DEC-048 — GelSight 固定尺寸使用逐 env 参考帧和非法碰撞分级

- 状态：已采用
- 决策：新增独立 GelSight Size-Buckets task，每 env 仅一个固定尺寸 Cube；有效抓取接触只认左右 rigid gelpad。Cube—非 gelpad 机器人或非基座机器人—桌面统一记为 `illegal_collision`，惩罚阈值在0–100k policy step从20 N线性降至5 N，超过当前阈值总计 -10；`>10 N` terminated，Cube—桌面中性，timeout 独立 truncated。
- Student：每个 episode 首个有效左右触觉帧按 env 锁存；腕部 ResNet18 GAP 的512维视觉特征、共享 CNN 提取的左右各256维连续触觉特征及归一化 proprio/history 拼成1043维直接动作输入。cube XYZ、`14×14` heatmap 与左右 physics contact 只作辅助监督，动作蒸馏梯度可进入视觉和触觉编码器，不再经过3维位置/硬接触瓶颈。
- 影响：Teacher manifest 仍为v2且现有 Teacher 可复用；Student checkpoint 升至v3、model升至v2，部署七输入 key/shape 与4维动作不变。旧 v2/model-v1 Student 和 TorchScript fail closed，必须重新蒸馏并导出。

### DEC-049 — X040 GelSight 使用逐 env 静态尺寸而非 reset 选桶

- 状态：已采用
- 决策：X040 GelSight Teacher/三帧 Student 每个 env 仅保留一个 `/cube`，PhysX 启动前按 `env_id % 8` 等量写入 4–6 cm 八档 scale；reset 只重置位姿并保留尺寸，同时保持臂关节截断高斯噪声。异构场景使用 `replicate_physics=false`、3.5 m spacing、隐藏共享 GroundPlane、显式跨 env 碰撞过滤和 GPU dynamics。
- 影响：删除每 env 八刚体/八组传感器与停车区，尺寸分布从逐回合随机改为 batch 内固定等量。观测/动作、奖励、碰撞阈值课程和 done 不变；X040 Teacher manifest/Student checkpoint 升至v3，旧 selected-bucket checkpoint 不兼容并需重新训练/蒸馏。

### DEC-050 — X040 GelSight 底座 LED 仅作为 Student 视觉 DR

- 状态：已撤回
- 原因：GelSight robot 的该 visual branch 在场景构建期解除 instance 后会使 Kit 在创建训练日志前直接退出，不能作为可复现实验路径。
- 影响：Teacher、物理、动作、奖励、done 和 Student 输入 key/shape 不变；Student 恢复 v3 契约。需在专用可编辑 Student USD/material authoring 层实现后，才能重新引入该视觉 DR。

### DEC-051 — GelSight Size-Buckets 用独立 task 验证进展奖励和终止成功

- 状态：已实现，待训练验证
- 背景：旧 RMA task 按绝对 reach/lift/contact 状态每步给奖励，成功后继续到 timeout，允许保持状态重复累计回报；仅惩罚动作变化也无法限制恒定饱和命令。
- 决策：保留旧 task 作为基线，新增 Progress Teacher/Student 配对；三项 dense shaping 改为有符号进展，稳定成功只奖励一次并 terminated，另加归一化动作幅值与连续二次过力惩罚。
- 影响：观测 key/shape、4维动作、几何和模型结构不变；reward/done、episode 分布及 artifact task provenance 改变，必须重新训练 Teacher 并重新蒸馏 Student。

### DEC-052 — Pulled-Drawer Progress 保留抽屉强碰撞终止

- 状态：已实现，待训练验证
- 决策：新 Pulled-Drawer Progress Teacher–Student 组合 X040 Progress 的绝对 reach/绝对 lift、signed contact progress、一次性终止成功奖励与二次过力惩罚，但显式保留抽屉环境 `200→20 N` 课程阈值的强非法碰撞 terminated。
- 原因：抽屉中机器人—柜体/抽屉和 Cube—外柜碰撞是明确的安全失败，不应继承 X040 开放场景的非终止设置。
- 影响：几何、观测、4维动作和 Student 部署接口不变；新 reward/done 契约以独立 artifact 版本 fail-closed，旧抽屉 checkpoint 不迁移，新 Teacher/Student 必须重训/重新蒸馏。

### DEC-053 — Progress success reward 复用 done 已提交的保持计数

- 状态：已采用
- 背景：Isaac `DirectRLEnv.step()` 先调用 `_get_dones()` 更新 success hold counter，再调用 `_get_rewards()`；旧 Progress 实现在 reward 中再预加 1，导致第4个保持步提前获得 bonus，第5步才 terminated。
- 决策：reward 直接检查 done 阶段已提交的 counter；第4步无 bonus，第5步在同一 transition 同时获得一次性 bonus 和 terminated。
- 影响：全部 GelSight Progress task 的 reward/done 时序修正，权重、观测和动作不变；Progress artifact 单独升版并需重训/重新蒸馏，非 Progress artifact 保持兼容。

### DEC-054 — 四触觉抽屉按方向共享编码器且不改变成功条件

- 状态：已采用
- 决策：内侧左右共享一个二值触觉 CNN，下向左右共享另一个 CNN；四路接触用于 shaping、监督和最大力安全，不加入抬升成功条件。任一下向 GelPad 与 Cube 的力超过线性课程阈值时叠加每步 `-10`，阈值在全局 policy step `0→100k` 由 `50→10 N`，先不 done，以避免早期探索被大量急停截断。
- 影响：Teacher 接触输入扩为4维、Student 扩为11输入，旧双触觉 checkpoint 不兼容；阈值课程使四触觉环境/artifact 升为 v2，v1 checkpoint 结构可复用但不能按当前 fail-closed 契约直接续训。TCP 和 reach 仍以两内侧 GelSight 中点定义，最低点惩罚使用两下向 GelPad 底面8点的最低 world-Z。

### DEC-055 — 取消四触觉下向专用碰撞课程

- 状态：已采用
- 背景：首轮 Teacher 日志显示策略从早期接近且频繁非法碰撞退化为无接触局部最优；下向超限事件本身极少，继续与四路二次力惩罚叠加固定 `-10` 不利于隔离主要碰撞问题。
- 决策：移除 `50→10 N` 下向阈值课程、超限事件和独立固定惩罚；保留各路原始力及下向最大力诊断。四路 15 N 二次力惩罚和抽屉通用非法碰撞安全规则不变。
- 影响：改变四触觉奖励和日志契约，观测/动作/模型维度不变；artifact 升为 v4，旧权重结构可读但应新开 run 重训并重新蒸馏 Student。

### DEC-056 — 四触觉抽屉保留碰撞代价但不提前终止

- 状态：已采用
- 背景：v4 Teacher 在 20k 后进入抓取区域时非法碰撞快速升高，平均 episode 长度由149步降至约73步，内侧接触和抬升仍为零；开放 X040 对照保留碰撞惩罚但不按碰撞力 done。
- 决策：四触觉抽屉继续对超过 `20→5 N` 阈值的通用非法碰撞每步惩罚 `-10`，取消 `200→20 N` 强碰撞提前终止；成功、碰地与超时语义不变。
- 影响：只改变 done 契约，观测/动作/奖励权重/模型维度不变；artifact 升为 v5，旧权重结构可复用但应新开 run 重训并重新蒸馏 Student。

### DEC-057 — 下向 GelSight 以完整刚体组件旋转

- 状态：已采用
- 决策：V8 的左右下向 case 与对应 GelPad 弹性体围绕各自 case 原点施加相同的父坐标系90度旋转；Camera/plate 随 case 子树旋转，连接未旋转内侧 GelPad 的 FixedJoint 重新定向，不通过单独旋转外壳或 mesh 实现。
- 影响：下向触觉视角、碰撞轮廓和 clearance 八点改变，观测 key/shape、4维动作、奖励和 done 不变；四触觉 artifact 升为 v6，旧 Teacher/Student 不兼容并需重训/重新蒸馏。

### DEC-058 — 高圆柱复用 Cube 接口但隔离 artifact

- 状态：已采用
- 背景：高物体可让内侧 GelPad 接触时下向组件保持更大的桌面间隙，同时现有训练器、网络和传感器均以 `/cube`、`rma_cube_pos` 等接口组织。
- 决策：新增标称 `h=100 mm, r=25 mm` 的独立圆柱路线，内部保留 Cube 兼容命名，物理形状和 artifact 显式记录为 cylinder；8档 isotropic scale 每组8个 env seeded balanced 且生命周期固定，成功不要求直立。
- 影响：观测、4维动作和网络维度不变；圆柱与 Cube 使用不同 kind/profile，张量虽同形但 checkpoint 双向拒绝加载，圆柱 Teacher/Student 必须重新训练和蒸馏。

### DEC-059 — 高圆柱使用有界绝对四触觉接触奖励

- 状态：已采用
- 背景：首轮 Cylinder Teacher 在约35k步时左右内侧接触率约 `3%/0.03%`、双侧接触近零；接触变化量在整段 episode 内最多净贡献 `+5`，不足以引导稳定夹持。
- 决策：仅圆柱路线将接触项改为每步 `0.2 × Σ([1.5,1.5,1.0,1.0] × contact)`，四路满接触上限 `+1.0`；Cube 路线继续使用 signed contact delta，15 N 二次过力保护不变。
- 影响：观测/动作/网络维度不变，奖励 MDP 改变；Cylinder profile/Teacher manifest/Student checkpoint 升至 v2，旧 Cylinder Teacher 需从头重训并重新蒸馏 Student。

### DEC-060 — 大抽屉保持托盘标称抓取中心不变

- 状态：已采用
- 背景：只放大柜体与托盘时，若柜体中心不动，零接缝约束会把托盘和圆柱标称位置向机器人移动 `62.5 mm`，同时改变几何尺寸和抓取工作区。
- 决策：大抽屉柜体中心沿 X 后移到 `0.8525 m`，使 `400 mm` 柜深与 `250 mm` 托盘深在零接缝下仍得到原标称托盘中心 `x=0.5275 m`；尺寸含义统一为外尺寸的深×宽×高。
- 影响：新环境只隔离比较抽屉尺度，圆柱 reset 标称中心不变、X/Y 范围扩大到各 `±50 mm`；大抽屉使用独立 v2 task profile/artifact，标准抽屉不变。

### DEC-061 — 固定视觉下采样使用独立 Teacher–Student 配对

- 状态：部分被 DEC-062 取代（独立 task 保留）
- 背景：Large-Cylinder Student 需要评估低分辨率视觉，而在已有 task 上切换视觉退化会使同形 RGB 输入的 checkpoint 失去可追溯性。
- 决策：新增配对 task，Student 固定对每个 policy RGB frame 做 `224→32→224` bilinear 下采样/上采样，并关闭随机 Gaussian blur；Teacher 不消费 RGB，保留原 privileged MDP。
- 影响：观测 key/shape、4维动作、奖励和 done 不变；独立 Downsample Teacher/profile 继续保留，但六策略融合对比不再用其作为蒸馏 Teacher。

### DEC-062 — 六种融合 Student 统一复用标准 Large Cylinder Teacher

- 状态：已采用
- 背景：融合消融若分别训练 Teacher，会把 Teacher 方差和 Student 融合收益混在一起；Teacher 不读取相机或触觉图像，下采样并不改变其 privileged MDP。
- 决策：六个固定 `224→32→224` Student task 共享现有标准 Large Cylinder Teacher、物理和 reset 契约，只隔离运行模态、融合模型与 Student artifact；Cross 使用三个时序视觉 token，Aux gate 只消费可部署预测/触觉面积，GRU 状态显式跨步传递并按 reset mask 重建。
- 影响：标准 Teacher checkpoint 无需重训；现有 Downsample Student 因配对与 artifact 版本改变而 fail-closed，六个 Student 必须分别重新蒸馏。动作4维、奖励、success/done、RGB/触觉张量 shape 均不变。

### DEC-063 — 论文模态实验使用独立共享物理环境与严格评测契约

- 状态：已实现；Isaac 运行时验证待完成。
- 决策：独立保存场景/策略/PPO，四方案共享传感器、奖励和特权 Critic；TP/VTP 使用10帧GRU，只有 VTP 用 XY 伪标签监督，动作不读取真值；冻结编码器权重随 run 保存。
- 影响：18个新 task 必须从头训练；200步 horizon、终止前快照、固定800点队列和源代码/产物哈希禁止混用历史 checkpoint。bbox 缺失和 VTP 监督缺失均报错，不使用常量替代。

### DEC-064 — P保留光学接触奖励但跳过未使用的感知计算

- 状态：已实现；P感知执行优化补充DEC-063。
- 决策：P默认不创建第三视角RTX相机、不加载或运行图像编码器；四GelSight相机保留以维持光学接触奖励，标注采集可显式开启第三视角。未用观测槽置零而不改网络/标准化维度。
- 影响：不要求重训；只允许登记的完整前后源码哈希迁移，其他漂移仍报错。新manifest/评测记录实际感知执行状态；已有进程需重新启动才能使用优化，GPU提速尚未测量。

### DEC-065 — 四组统一移除接触奖励并按模态执行感知

- 状态：已实现；用户明确选择此协议，v1取代DEC-064作为新论文实验默认，v0保留历史语义。
- 决策：四组统一仅用接近、抬升、高度成功和掉落奖励；共享物理资产而不强制共享渲染，P无图像传感器，VP仅RGB，TP仅触觉，VTP两者；默认无界面。
- 影响：新奖励manifest版本2，P/VP观测48/304维、Critic30维；禁止v0权重直接续训v1，四组重新训练。28项CPU离线检查通过，Isaac/GPU运行和速度待验证。

### DEC-066 — 论文v2使用相对35 mm抬升与一次性成功终止

- 状态：已实现；用户要求复用sim2real截图中的三项逻辑，v2作为新实验默认，v0/v1保留各自历史契约。
- 决策：四组使用接近2.5/sigma0.1、相对解析稳态高度的抬升2.5、连续5步抬升35 mm一次+1000并终止；固定底板几何与双方rest_offset定义参考，不额外预热，原成功后掉落项关闭，最长200步。
- 影响：manifest奖励版本3，旧checkpoint不可跨版本；观测/动作/物理/随机化与PPO保持v1，四组重训；36项CPU检查通过，实际物理与成功帧Isaac smoke待用户运行。

### DEC-067 — 论文物理契约忽略GUI自动启用的查询支持

- 状态：已实现；本机Isaac Lab GUI会强制enable_scene_query_support=True，旧headless训练为False，导致评测在首次trial前误报场景漂移。
- 决策：只在契约副本中将该查询字段规范为False，兼容已有物理哈希；不修改实际GUI cfg，不放宽其他物理/控制/资产检查，并保留失败异常详情。
- 影响：无模型/奖励/MDP变化，无需重训；38项CPU检查及现有checkpoint/标签校验通过，实际GUI重跑待用户验证。

### DEC-068 — 使用终止前轨迹与固定高层序列诊断P的重复运动

- 状态：已实现；用户要求记录800点位置与轨迹并分析重复动作原因，保留当前实验契约。
- 决策：只读钩子记录Actor决策前/物理后reset前状态，保留原始与实际裁剪命令；用共同前缀和有效样本数控制早停偏差，指关节敏感性与固定序列配对比较分开解释，不把接近/物体运动代理说成真实接触。
- 影响：不改变策略、奖励或物理，不要求重训；遮挡分桶可选、记录完整性和来源严格校验。49项CPU检查通过，名义reset五通道饱和已有权重证据，实际800点轨迹/对照待用户执行。

### DEC-069 — 扩大位置范围和150步作为独立论文v3协议

- 状态：已实现；用户明确要求四组采用X=[0.515,0.640] m并将episode上限减为150步，训练Y维保留原范围。
- 决策：18个新v3任务共用范围/horizon和1300点网格，沿用v2三项奖励、5步保持/成功终止、Actor白名单与特权Critic；旧v0/v1/v2保持800点、原范围和200步。
- 影响：manifest版本4与场景契约隔离新分布，四组重新训练，VTP重建对应标签预测器；旧策略仍可在原版本评测。物理可抓诊断不保证新矩形全部位置可在150步内抓到，未将其成功样本数当作策略成功率。

### DEC-070 — 论文方法按目录隔离，GelFusion采用冻结特征PPO适配

- 状态：已实现；用户选择Paper内独立方法目录、四路触觉、两帧结构和仅完整GelFusion，不增加消融或Diffusion Policy。
- 决策：视觉Query对视觉＋四触觉KV做4头注意力，拼接视觉直连、8维二值差分统计和18维本体；冻结编码器，公共环境/奖励/Critic/PPO不变，无GRU/α/遮挡监督。潜维256、阈值0.05、相邻60 Hz帧为适配默认。
- 影响：新六任务必须重训，旧任务/权重经精确来源迁移保留；新方法不需要XY预测器。二值总体方差=p(1−p)，不能独立表示空间分布；与旧基线比较包含历史长度和结构差异，不把收益全部归因注意力。

### DEC-071 — Visuotactile-RL采用三帧冻结特征PPO与深度硬门控适配

- 状态：已实现；用户选择统一冻结编码器/PPO，仅门控方法六任务，使用已有触觉深度检测，不增消融、视觉dropout或随机图像增强。
- 决策：三帧按旧→新拼接，视觉768→256、四触觉3072→256，投影后由任一传感器当前接触控制总门；深度来自现有height_map，胶面距离来自光学配置。压入>0.05 mm/面积≥1%为明确适配默认，门控保留原始0/1。
- 影响：新Actor共3889维观测/530维动作MLP输入，五维动作、物理/奖励/Critic/150步终止不变；方法需重训，精确来源迁移保留旧产物。编码器已冻结，不能宣称复现原文无接触阻断编码器学习；与其他方法的差异也含三帧时序结构，真实门控阈值有效性待相机smoke验证。

### DEC-072 — VTT保留空间token和双辅助监督，使用统一冻结骨干与PPO

- 状态：已实现；用户选择冻结骨干空间特征、两项辅助监督和官方规模6层/384维/8头；仅完整方法六任务，不加入腕部F/T、SLAC或消融组。
- 决策：冻结ResNet18输出7×7空间token，四触觉各256维；55个token联合注意力，官方代码的线性QKV/每头缩放/FFN倍率4与LeakyReLU压缩结构。接触由现有深度定义监督，时序负例允许跨lane/episode但排除自配对、同刻及原始触觉近似相同配对；负例不进入动作头/Critic/接触头。
- 影响：观测13618维/融合288维＋本体18，标签和时间标识不参与动作计算；方法需重训，精确来源迁移保留旧产物，默认观测rollout约851 MiB但总显存待用户验证。与其他方法比较包含空间表示、辅助监督及当前帧上下文差异，不能全部归因Transformer。

### DEC-073 — VTPConcat使用单帧特征直接拼接作为简单融合基线

- 状态：已实现；用户要求VTP直接拼接且触觉不使用GRU，独立增加方法，不覆盖已有Cross-Alpha-Aux-GRU版VTP。
- 决策：共享原冻结视觉/触觉编码器，当前帧视觉256＋left/right/left_down/right_down各256＋本体18，1298维直接进入256→128→64 MLP；不加支路投影、时序历史、注意力、接触门控或辅助损失，无XY预测器依赖。
- 影响：六个新v3任务需从头训练；物理/奖励/动作/Critic/PPO和150步/1300点协议相同，旧策略经精确迁移保留但不可跨方法使用。与原VTP比较同时改变融合方式、触觉时序与辅助监督，不能把差异全部归因拼接。

### DEC-074 — α诊断复用实际决策输出并与终止快照按trial关联

- 状态：已实现；用于检查原VTP的模态门控，VTPConcat等无α方法不接受记录参数。
- 决策：逐步保存`agent.act`同次输出中的每环境α、视觉预测和接触比例；α为纯触觉分支系数，1−α为交叉分支系数。决策前状态与控制步对应，最终成败/初始遮挡率由既有trial快照连接，不额外Actor前向或改变随机数状态。
- 影响：新增可选CSV/JSON诊断产物，现有策略/轨迹协议和checkpoint权重不变；精确来源迁移保留已有产物。相关性分析不能直接证明门控对成功的因果作用，图像接触比例不是目标物体专属接触真值。

### DEC-075 — 旧普通VT仅迁移网络结构，使用当前论文实验协议

- 状态：已实现；新增独立`vt_legacy`方法，保留当前直接拼接和Cross-Alpha-Aux-GRU版VTP，三物体×两种视觉共六任务。
- 决策：对齐历史`ppo_vt.yaml`：触觉1024→256/ELU，视觉256＋触觉256＋本体18→512→256→128→64→5；共享冻结编码器、当前帧缓存与Actor白名单，无GRU/门控/辅助损失，无遮挡预测器依赖。
- 影响：观测1328维、动作MLP输入530维，当前三项奖励/物理/Critic/PPO/150步/1300点保持不变，新策略从头训练且禁止跨方法加载；与新拼接版比较同时改变独立触觉投影和MLP宽度，不解释成单一融合位置消融，也不等同复跑旧奖励实验。

### DEC-076 — 可靠性门控按独立模态分支实现，空间注意力采用多个视觉KV

- 状态：已实现为`ReliabilityGate`和`ReliabilityCross`独立方法，各六个v3任务；两组均须从头训练，旧VTP/拼接/论文对照与产物保留。
- 决策：视觉256与四路10帧GRU触觉256分别归一化后，按`[(1−α)V,αT,P]`拼接530维；`c_t=深度接触mask×sigmoid(MLP(T,P,接触面积))`，`α=c_t×sigmoid(b+softplus(k)×视觉遮挡预测)`，c_t不读取视觉/辅助标签/特权信息。Cross改为4触觉Q、49行优先视觉KV并加入位置/传感器编码，视觉注入在残差FFN前乘1−α。
- 影响：观测10549/23093维，深度接触像素>0.05 mm、面积≥1%沿用当前传感器定义；冻结编码器、物理、动作、三项奖励、Critic/PPO、150步/1300点不变。两组训练要求匹配遮挡预测器，评测动作无需标签；概率/标签不标准化，缺失异常深度报错。
- 边界：遮挡预测仅为固定场景难度代理，c_t是PPO学习的门控量而非校准置信度，深度接触非目标专属；α不是因果贡献率。Cross比较同时改变空间信息/注意力/注入位置，两处共用α约束较强，须消融与重复种子验证；不据单次排名解释机制有效性。

### DEC-077 — GelFusion-QKNorm按头约束实际Q/K分数尺度

- 状态：已实现独立`gelfusion_qknorm`六任务；用户要求保留原GelFusion作对照，新方法从头训练，不复用旧策略checkpoint。
- 决策：继承原两帧网络/初始化，对MHA内部线性投影后的每头64维Q/K做L2归一化，固定`score=2*cos(Q,K)`且不再除sqrt(64)，epsilon=1e-6；分数范围[-2,2]，五路无mask条件下单路权重上界约0.9317。此系受控适配参数，不称原文实现或已验证最优值。
- 影响：观测/动作/奖励/物理/冻结编码器/Critic/PPO配置保持一致；公共PPO仅新增可选诊断记录，aux_enable=false也可记录熵、最大权重、饱和比例与原始Q/K范数。raw范数仍可变化，分数边界有效不等于抓取成功，训练收益待验证。

### DEC-078 — VTT-QKNorm 单独检验注意力打分尺度

- 状态：新增 Cuboid Downsample32 独立对照。原 VTT 的 40k checkpoint 在离线输入上观察到多个层的注意力饱和，训练收益待仿真验证。
- 决策：沿用 DEC-077 的投影后逐头 L2 归一化、固定尺度 2 和 epsilon 1e-6，应用于 VTT 六层，保留原始 token、V 投影、接触与对齐损失及 PPO。
- 影响：新策略从头训练，原 VTT 仍用原 score 和 checkpoint；末层有限抽样记录注意力熵、最大权重及饱和比例。抓取收益用匹配训练步数和 1300 点协议核验。

### DEC-079 — 视觉位置监督通过Actor图像输入联合训练，触觉保持冻结

- 状态：已采用；独立`VTP-VisualPosAux`与`VTP-WeightedConcat-VisualPosAux`，原方法继续保留。
- 决策：rollout保存当前RGB32浮点图像，Actor重新编码并用当前env-local XY作loss-only标签；保留原两种融合/遮挡损失，禁止辅助真值进入动作路径，评测标签清零。
- 兼容与资源：训练视觉权重/优化器随checkpoint保存，`encoders.pt`仅初始化及冻结触觉；固定BN统计、分块梯度检查点与较小视觉学习率，视觉特征采用融合LayerNorm，GPU显存/训练收益待验收。

### DEC-080 — VisualPosAux 以分块梯度累积换取CNN吞吐

- 状态：已采用；两种VisualPosAux新训练默认throughput配置，初版checkpointed配置保留；恢复旧run不隐式切换。
- 决策：关闭CNN重算、128图一组反向并按样本数加权；原minibatch仅一次状态统计更新/梯度裁剪/Adam，保持PPO有效批量、更新次数及损失定义。原始观测、奖励、成功终止与模型参数维度不变。
- 兼容与验证：相同VisualPosAux checkpoint可显式切换执行配置，manifest记录选择；不保证浮点与随机序列逐位一致。CPU实际更新/梯度对比通过，128环境GPU吞吐1.605步/秒、峰值15413MiB；不是受控新旧A/B或最终成功率结论。

### DEC-081 — 位置监督编码器与缓存特征PPO分阶段更新

- 状态：已采用，独立`VTP-VisualPosSup`及`VTP-WeightedConcat-VisualPosSup`，端到端VisualPosAux继续保留。
- 决策：每个rollout固定视觉CNN，记录实际动作前向的特征；PPO用缓存训练4轮后，CNN/位置头单独用同批当前局部XY MSE训练1轮。优化器参数集合完全分离，保持原融合/遮挡监督及动作、奖励、终止，首版FP32且无EMA。
- 兼容与限制：两个优化器与训练视觉都随checkpoint保存；manifest标注缓存和更新顺序，task/spec隔离旧方法。监督更新造成的策略特征变化不受PPO裁剪约束，记录特征相对变化，成功率与长期稳定性需独立评测。

### DEC-082 — 静态双目标视觉预训练后冻结编码器训练原PPO

- 状态：已采用；独立`VTP-VisualPretrained`及WeightedConcat版本，原冻结ImageNet与两种在线视觉学习方法保留。
- 决策：仅采连续随机初始位置，从ImageNet初始化ResNet18，共享256维特征监督当前局部XY与Replicator几何遮挡；RGB采集完成后才创建辅助标注相机并分批无物理步回放。头部热身后微调ResNet，始终固定BN；PPO只导入冻结骨干，原运行标准化与遮挡辅助头从头训练。
- 兼容与边界：自包含编码器资产保存物体/场景/预处理、双目标和权重/数据/源码来源，旧SelectiveEncoders资产schema保持；缺失/错误资产拒绝新task启动。静态验证不代表动态夹爪遮挡或抓取收益，需正式PPO/1300点评测。

### DEC-083 — 在相同空间编码器上比较随机冻结与预训练冻结触觉

- B1、B2 统一使用 4×4 池化和种子43的初始 CNN，沿用各物体的同一冻结视觉权重。相同条件下 B1 与 B2 的比较用于估计触觉预训练的贡献。
- 仅采集时导出 Taxim 接触掩码与压入深度，三物体共享触觉 CNN，四项监督头不进入策略。旧1×1模型仍能按原任务加载。
- 验收以权重来源、冻结状态及多种子网格评测为准。短测与离线误差不能证明抓取成功率提升。

### DEC-084 — 使用原始全局池化编码器验证触觉预训练

- A2 与 A1 使用相同 1×1 池化和触觉初始权重，预训练的四个目标与 B2 一致。A2 和 B2 可在同一份数据上独立训练。
- A1 与 A2 张量形状相同，加载必须额外区分任务和权重来源。A2 使用独立导出目录，运行时核验原始 CNN 摘要与各物体视觉摘要。已有 4×4 导出和默认参数保持兼容。

## 第二部分 已知问题

### ISSUE-001 — train/play/play_bucket 重复实现配置和 checkpoint 逻辑

- 状态：未处理
- 严重性：中
- 位置：`scripts/reinforcement_learning/skrl/train.py`、`scripts/reinforcement_learning/skrl/play.py`、`scripts/reinforcement_learning/skrl/play_bucket.py`
- 关键函数：`_process_cfg`、`_load_component`、`_restore_env_cfg_from_data`、`_filter_cfg_overlay`、`main`
- 现象：训练、普通评估、bucket 评估都维护 custom component、cfg 恢复、checkpoint 兼容逻辑。
- 风险：不同入口行为漂移，旧 checkpoint 兼容修复可能只覆盖某个入口。
- 建议：在不改变行为的前提下抽共享 helper，并先补 smoke test。

### ISSUE-002 — import-time monkey patch skrl Runner

- 状态：未处理
- 严重性：中
- 位置：`source/tacex_tasks/tacex_tasks/occluded_grasping/__init__.py`
- 关键函数：`_patch_skrl_runner_for_custom_models`
- 现象：导入 `occluded_grasping` 时 patch `skrl.utils.runner.torch.Runner._component`。
- 风险：全局影响后续 skrl Runner 行为，排查加载问题时不直观。
- 建议：长期改为训练/评估入口内的显式 custom loader；改动前确认所有 YAML 中 `module:Class` 用法。

### ISSUE-003 — 本机绝对路径影响可移植性

- 状态：未处理
- 严重性：高
- 位置：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_box.py`、`source/tacex_tasks/tacex_tasks/sparch_grasp/vision_two_tactile_ijepa_env.py`
- 关键字段：`_DEFAULT_DINO_ENCODER_ROOT`、`OccludedGraspingVisionFourTactileBoxCfg.tactile_dino_repo_path`、`sparsh_repo_path`、`sparsh_checkpoint_path`
- 现象：路径包含 `/home/tinydog/桌面`、`/home/tinydog/Projects/sparsh` 等本机绝对路径。
- 风险：其他机器或容器中 DINO/Sparsh 路线无法复现。
- 建议：改为配置项、环境变量或仓库内相对路径；未确认 checkpoint 分发方式前不要删除旧路径记录。

### ISSUE-004 — `vt_box.py` 单文件职责过重

- 状态：未处理
- 严重性：中
- 位置：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_box.py`
- 关键类：`OccludedGraspingVisionFourTactileBoxCfg`、`OccludedGraspingVisionFourTactileBoxEnv`
- 现象：同一文件包含 scene/object/robot/sensor/action/observation/reward/reset/logging/encoder 逻辑。
- 风险：修改局部功能时容易影响观测维度、奖励或旧 checkpoint。
- 建议：先文档化数据流和测试入口，再拆分 reward、sensor encoding、reset/randomization、logging。

### ISSUE-005 — `vision_box.py` 与 `vt_box.py` 存在 drawer 配置重复

- 状态：未处理
- 严重性：低到中
- 位置：`source/tacex_tasks/tacex_tasks/occluded_grasping/vision_box.py`、`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_box.py`
- 关键类：`OccludedGraspingVisionOnlyBoxCfg`、`OccludedGraspingVisionFourTactileBoxCfg`
- 现象：drawer geometry、panel cfg 等常量存在重叠。
- 风险：scene 位置或遮挡几何调整时，视觉-only baseline 与 VT 环境可能不一致。
- 建议：抽共享 scene config；改动前用现有 task id 创建环境做 smoke test。

### ISSUE-006 — `GelSightSensor.reset` 假定 `height_map` 存在

- 状态：待确认
- 严重性：中
- 位置：`source/tacex/tacex/gelsight_sensor.py`
- 关键函数：`GelSightSensor.reset`
- 现象：代码直接访问 `self._data.output["height_map"]`。
- 风险：若某个 `GelSightSensorCfg.output_type` 不包含 `height_map`，reset 可能报错。
- 建议：确认所有使用场景是否固定包含 `height_map`；若不是，改为存在性检查。

### ISSUE-007 — torchvision 不可用时视觉特征可能静默退化为零向量

- 状态：未处理
- 严重性：中
- 位置：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_box.py`
- 关键函数：`OccludedGraspingVisionFourTactileBoxEnv.__init__`、`_get_observations`
- 现象：视觉 encoder 不可用时，`third_resnet` 可变成零向量。
- 风险：视觉策略可继续运行但实际失去视觉输入，实验结果容易被误读。
- 建议：训练和评估启动时显式记录 encoder 状态；必要时在关键视觉任务中 fail fast。

### ISSUE-008 — Bucket 评估默认 occlusion ratio 可为 `nan`

- 状态：已知行为
- 严重性：低到中
- 位置：`scripts/reinforcement_learning/skrl/play_bucket.py`
- 关键函数：`main`
- 现象：当前已确认 `play_bucket_20260531_152044_summary.csv` 中 `occlusion_ratio_mean` 为 `nan` 的行存在；代码默认可关闭 bbox occlusion。
- 风险：将 bucket 成功率按遮挡程度分析时，可能没有有效遮挡分桶。
- 建议：实验记录必须写明 bbox/occlusion 设置；需要遮挡分桶时打开并验证 bbox 输出。

### ISSUE-009 — 当前工作区存在未提交业务改动

- 状态：待确认
- 严重性：中
- 位置：`source/tacex_tasks/tacex_tasks/occluded_grasping/*`、`scripts/reinforcement_learning/skrl/play.py`、`scripts/occluded_grasping/*`
- 依据：`git status --short`
- 现象：存在修改、删除和新增文件，包含 visible-contact 删除、aux/visual-predict-visible 新增等。
- 风险：文档可能同时描述已提交代码和未提交实验状态；后续修改容易覆盖用户工作。
- 建议：每次工作前先检查 `git status --short`，只修改用户允许的文件。

### ISSUE-010 — 历史/实验入口脚本是否仍使用待确认

- 状态：待确认
- 严重性：低
- 位置：`scripts/reinforcement_learning/skrl/play_111.py`、`play_lstm.py`、`train_ori.py`、`play_ori.py`
- 现象：存在多个类似训练/评估入口。
- 风险：新协作者难以判断推荐入口；修复可能漏掉历史脚本。
- 建议：先在文档中标出推荐入口；清理前查询 Git 历史和使用记录。

### ISSUE-011 — 旧 sim2real Cube checkpoint 不兼容 strict deployment contract

- 状态：已知行为，需要重新训练
- 严重性：高
- 位置：`logs/skrl/sim2real_cube_grasp/`、`logs/skrl/sim2real_cube_real_alignment/`
- 现象：2026-07-12 修复前的 run 使用可能更新 BatchNorm running statistics 的 encoder、额外延迟一拍的 `action_history` 和 unbounded Actor mean；run 中也没有训练 encoder artifact/manifest。
- 风险：旧 checkpoint 即使参数 shape 可以加载，其视觉、时间和动作语义也与新训练/真机 contract 不一致；为旧模型仅在 exporter 中增加 `tanh` 会进一步改变策略。
- 当前处理：Cube train resume、play、play_bucket 和 exporter 都要求 v1 run contract；缺少 training-time `tanh`、task/config hash 或 verified encoder artifact 的旧 run fail closed。
- 建议：使用当前配置从头训练，不要 resume 旧 checkpoint；checkpoint、`params/agent.*` 和 `params/vision_encoder_resnet18.*` 必须作为同一个 run 一起保留。

### ISSUE-012 — `tanh` 约束 Actor mean，不是 squashed Gaussian sample

- 状态：已知范围边界
- 严重性：低到中
- 位置：`source/tacex_tasks/tacex_tasks/sim2real_grasp/agents/skrl_ppo_cube_*_cfg_resnet18.yaml`
- 现象：`output: "tanh(ACTIONS)"` 将 Gaussian mean 约束在 `[-1,1]`，确定性 play/export 因此有界；训练采样仍会叠加 Gaussian noise，单次 sampled action 理论上可越界。
- 当前处理：环境将 normalized action clamp 到 `[-1,1]` 后逐维缩放；通用 Cube 为 `0.05`，当前 Clean/DR Real-Alignment v9 为 XYZ `0.025 m/step`、夹爪总宽度 `0.005 m/step`；保留的 v8/v7 contract 分别为 25/2 mm 与 10/2 mm。Sim2real 环境额外 action noise 为 0。
- 建议：若未来要求概率分布样本本身严格有界，应单独实现 squashed Gaussian 及其 log-prob/Jacobian 修正，并重新训练；不能只在采样后静默加 `tanh`。

### ISSUE-013 — Real-Alignment v8 真机 contract 已静态对齐，硬件时序待验证

- 状态：部分解决；代码和独立配置已对齐，硬件闭环待验证
- 严重性：高
- 位置：`cylinder_grasping_vision_only_resnet18.py:_pre_physics_step`、`franka/configs/e2e_bundle_real_exported_0712.json`
- 当前处理：Cube 配置设 `privileged_dz_gate_enabled=false`；Clean/DR v9 使用 400x398 crop、XYZ `25 mm/step`、夹爪总宽度 `5 mm/step`、一拍 history 和 `x/y ±5 cm` reset。历史 `franka/configs/e2e_bundle_real_alignment_v8_25mm.json` 仍严格对应旧 v8 的 25/2 mm 与 `x/y ±10 cm`，不能用于 v9。Runner 保留 v7/v8 严格读取能力。
- 剩余现象：robot-root XYZ 符号、30 Hz 周期抖动、新 crop 边界和 GPU 有效 K 补偿仍需在真实硬件闭环验证；当前短训练策略没有稳定 lift/success。
- 风险：同 shape 的 v7/v8/v9 checkpoint 不能交换配置；25 mm 最大单步平移和 v9 的 5 mm 夹爪总宽度增量均需在第一轮硬件测试前生成匹配 bundle，并预览、逐步确认。
- 实测：该 v3 run 的 32-env、450-step exported-Actor rollout 共得到 98 个完成 episode，仅 7 个 success terminal（7.14%）；episode 第一步 Z/夹爪 action 近饱和比例分别为 93.08%/89.23%，夹爪目标有 76.51% transition 饱和在 80 mm。该批 rollout 中 legacy `dz` gate 实际触发率为 0%，所以本批失败不能归因于 gate 在执行时替 policy 兜底。
- 建议：历史 v8 run 只使用独立 v8 配置；当前 v9 必须从头训练并另行生成 v9 bundle。首次连接真机先执行 preview，再用 `--confirm-step --steps 1` 单步观察。

### ISSUE-014 — Run hashes 是一致性校验，不是签名认证

- 状态：已知边界
- 严重性：低
- 位置：`vision_encoder_artifact.py`、`export_sim2real_grasp_jit.py`
- 现象：manifest 绑定 config/encoder hash，export metadata 记录 checkpoint/TorchScript hash，可发现普通 config/encoder 误配和损坏；但训练时 manifest 尚未绑定之后产生的每个 checkpoint，当前依赖 `<run>/checkpoints/` 目录归属约定，sidecar 也没有数字签名。
- 风险：把另一个同 shape checkpoint 放进该 run，或同时替换 artifact/manifest，当前机制不能证明 checkpoint 同源或发布者身份。
- 建议：若未来需要供应链认证，对整个 deployment bundle 使用受信公钥签名；当前不要把 SHA-256 一致性描述为防篡改认证。

### ISSUE-015 — 测试 discovery 引用了不存在的 skip target

- 状态：未处理
- 严重性：低
- 位置：`tools/run_all_tests.py` 使用的 test skip 配置
- 复现：`TERM=xterm conda run -n isaaclab_2.1.1 --no-capture-output ./tacex.sh -p tools/run_all_tests.py --discover_only`
- 现象：Isaac warm start 成功后抛出 `ValueError: Test to skip 'test_argparser_launch.py' not found in tests.`。
- 风险：标准 discovery 命令退出码为 1，不能作为 CI 发现阶段的成功信号。
- 建议：从 skip 列表移除已不存在的测试，或把缺失 skip target 降级为 warning；修改前确认该测试是否应恢复。

### ISSUE-016 — DR task 的 DomeLight 仍是跨环境全局状态

- 状态：已缓解，保留批次级限制
- 严重性：中
- 位置：`sim2real_cube_real_alignment_env.py:Sim2RealCubeRealAlignmentDREnv._randomize_scene_visuals`
- 当前处理：Real-Alignment DR 和 RMA Student DR 都固定 global ground；plate/backdrop、相机和 GPU 后处理均为 per-env episode state；部分 reset 不再更新 DomeLight，只有 full-batch reset 才采样共享光照。
- 剩余限制：同一批并行环境不能同时拥有不同的真实 RTX DomeLight intensity/temperature；per-env brightness/white balance 只能在图像空间补充覆盖。
- 建议：若必须研究独立三维光照方向/阴影，应建立每环境局部 light prim 并验证 tiled rendering 隔离与性能，不能把图像曝光等同于物理光照。

### ISSUE-017 — Real-Alignment policy 与相机更新频率当前不一致

- 状态：已解决
- 严重性：高
- 位置：`sim2real_cube_real_alignment_env.py:Sim2RealCubeRealAlignmentEnvCfg`
- 原现象：`sim.dt=1/60`、`decimation=1` 曾使 physics/policy 为 60 Hz，但 camera 为 30 Hz；相邻 policy step 可能读取同一 RGB 帧。
- 当前处理：用户确认保留 60 Hz physics，并将 `decimation=2`、camera update period 和 render interval 对齐，使 camera/render/policy/action/observation/reward/history 均为 30 Hz；episode 改为 5 秒/150 policy steps。
- 剩余要求：真机部署必须同样按 30 Hz 更新 policy action 和 history；旧 60 Hz checkpoint 只能按其原配置复现，不得混用当前时间语义。

### ISSUE-018 — DR 与物体位置 curriculum resume offset 尚未自动恢复

- 状态：待处理
- 严重性：中
- 位置：`sim2real_cube_real_alignment_env.py` 的 `dr_curriculum_step_offset` 与 `cube_position_curriculum_step_offset`
- 现象：两类课程进度都使用环境进程内的 `common_step_counter`；重新启动进程 resume checkpoint 时该计数从 0 开始。配置提供显式 offset，但训练入口尚未从 checkpoint trainer timestep 自动写入。
- 风险：中断续训时未设置 offset 会把 DR 拉回零扰动 Clean 视觉场景，并把物体位置拉回中央 `±2 cm`；视觉与几何分布都不再对应预期训练阶段。
- 建议：当前 resume 前同步设置两个 offset；后续在明确 skrl checkpoint timestep 来源后，由训练入口自动恢复并写入 run metadata。play、bucket 与 rollout 已强制完整物体范围，不受该问题影响。

### ISSUE-019 — PandaHand RMA Student 的单帧视觉接触标签可能部分不可观

- 状态：GelSight Student 已改为用 tactile RGB 预测 contact；PandaHand RGB-only Student 仍待实验确认
- 严重性：中
- 位置：`rma_models.py:SpatialSoftmaxAdaptationHead`、`train_rma_student.py`
- 现象：PandaHand Teacher 的左右指接触来自0.2 N物理力阈值，但 PandaHand Student 只读取单帧腕部 RGB。遮挡、刚体无可见形变以及接触刚发生或刚消失的时序状态可能产生外观近似而标签不同的样本。
- 风险：接触 BCE 可能主要学到夹爪与方块几何接近，而不能可靠判断真实受力；高总体 accuracy 也可能来自无接触负样本占比高。
- 当前处理：训练使用正样本权重5.0；评估单独报告 precision、recall、F1、真实和预测双侧接触占比，不以总体 accuracy 单独判断效果。
- 建议：GelSight profile 优先评估 tactile-contact Student 的 precision/recall/F1；PandaHand RGB-only profile 若 recall 仍低，应增加短时图像/动作历史，而不是继续放大接触奖励。

### ISSUE-020 — Paper VTP相同checkpoint与seed的重复评测存在感知/动作差异

- 状态：待核查；2026-11-16 Downsample32原VTP两轮成功数为1097/1300和1125/1300，权重、编码器、场景、schedule哈希及seed/环境数相同，222个位置成败翻转。
- 证据：抽查10个初始lane，本体原始/标准化输入、物体/TCP初态和首步裁剪后命令完全相同，但原始均值动作从首步就不同；此前未保存完整感知特征，尚不能确认渲染、传感器预热或其他数值路径中的具体原因。
- 边界：α记录读取既有同次Actor输出，CPU检查确认无额外前向/RNG/scaler更新；本轮104303条α与全部1300个NPZ/终止快照一致。重复运行差异不得解读为记录功能提升性能或作为融合结构的稳定收益。
- 后续：优先保存并对照首帧完整感知特征/图像与预热状态，隔离渲染和Actor输入可复现性，再解释接触后的轨迹分化；暂不改变网络、动作、奖励或checkpoint。
- 2026-12-07进展：诊断脚本新增实际决策输入/现有图像缓冲/终止前状态对照记录，修正观察脚本覆盖环境seed；真实VTP权重合成输入的CPU单样本/128批次均值差约1.4e-5、该样本裁剪命令相同，不能外推GPU/实际图像。历史完整感知输入缺失，单环境闭环等价性仍待Isaac验证；新记录保留环境seed与schedule seed，标明拷贝同步开销和不完整回合。
- 2026-12-07授权运行：seed42/grid49的128环境两轮150步失败、单环境90步成功；两轮128首步仅视觉Actor输入不同，GPU视觉特征交换精确恢复对方动作。对齐原点/单个静态背景副本各自不足；单物理环境+静态背景+128路实时视觉拼图产生150步失败，触觉与策略批次仍1，源于自身实时观测而非历史输入。该条件仅一轮且轨迹不等价；不能归因DLSS单一设置或外推全网格。证据见`vtp_single_compare_20261207_6w3ybbkn/findings.json`，2次适配器初始化失败不计结果。
- 2026-12-07静态定位：同场景/同位姿深度近同，解除limitedOps后有效关闭DLSS/RR仍有RGB差；相同拼图内相邻相同视图的稳定法线/材质像素也有HDR差，最早定位为RTX直接光照着色链路，内部采样/视图状态未唯一分离。默认/关RR/关AA与RR的RGB平均差约3.92/5.91/3.42（8bit通道单位）；缓存/阴影/SPP/曝光对照不足以消除，采样式光照关闭请求被引擎覆盖。不能将结果描述为已证实DLSS跨tile污染；原配置未修改，证据见`vtp_render_cause_20261207_z_ty1cmw/findings.json`。
- 2026-12-07跨进程可逆对照：真实128环境/相机矩阵/设置/观测渲染帧号相同，无AA/RR及相关缓存/降噪时，对应帧RGB可完全一致；仅切直接光照`denoisingTechnique`0→5→0→5，差异出现/消失/再现，确认模式5执行或历史状态路径是一个来源，不能继续将逐帧采样噪声直接等同于跨进程随机。保留原AA/RR组合仅关直接降噪仍有残差，内部kernel与剩余路径待确认；8份完整静态采集/4500次render中7轮正常退出、1轮采集完整但监控143退出，另1轮记录器适配错误排除，未修改正式协议或运行闭环，详见`vtp_render_repeat_20261207_a9hq_et2/findings.json`。

### ISSUE-021 — ReliabilityCross 注意力饱和与触觉门控关闭

- 2026-11-23 诊断对应 `2026-11-22_09-56-56_889502` 的 200k checkpoint；12 位置原策略 0/12，约 95% 注意力查询的最大权重超过 0.99，接触样本仍可用时 α 接近零。
- 同帧表征／置信度头交换显示，最终头读取 60k 触觉表征的置信度均值约 0.80，读取 200k 表征约 4.7e-18；恢复旧置信度头、替换观测标准化统计均未恢复最终表征的置信度。
- 强制开启门控及冻结权重 Q/K 归一化均未恢复成功；同时替换 Cross 的夹爪和 Z 动作恢复 4/12，参考策略单换 Cross 夹爪或 Z 均从 7/12 降到 0/12。
- 证据位于 `logs/paper_grasping/diagnostics/reliability_cross_20261123_lMmOFe/`。注意力饱和与门控关闭的因果先后、重新训练修复效果待确认，小样本和 ISSUE-020 限制跨轮比例比较。

### ISSUE-022 — Cylinder并发启动时PhysX GPU 700后进程空转

- 2026-12-12两项128环境Cylinder任务在第3步报`convexCoreConvexNphase_Kernel fail to launch`/`GPU Narrowphase failed! 700`并对应驱动Xid31，进程存活6小时以上无有效训练；第一项启动时另一Cube尚未结束，第二项启动时第一项故障进程仍占显存，没有直接OOM证据。
- 当晚停止两项后分别原配置单独运行128步，均完成PPO更新64次Adam并保存/严格校验checkpoint；该结果支持独占运行作为规避，不能唯一证明并发显存压力是700根因，也不代表完整200k稳定性。
- 面板增加Cylinder训练/评测互斥、明确GPU致命日志检测、暂停及所属故障进程TERM→5秒KILL；用户停止30秒升级KILL、强制终止直接KILL。实验源码/碰撞/奖励/观测/动作及旧checkpoint不变；内部PhysX/驱动触发机制待确认，真实证据见`logs/paper_grasping/diagnostics/cylinder_gpu_fault_20261212/validation.json`。
