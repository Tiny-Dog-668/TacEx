# Architecture

本文件是 TacEx 的系统说明，分三部分：第一部分项目概览（做什么、当前状态、快速开始），第二部分模块架构（代码结构与各模块职责），第三部分数据流（张量在环境、策略、奖励之间如何流动）。变更日志与实验记录见 `DEVLOG.md`，设计取舍与已知问题见 `DECISIONS.md`。

## 第一部分 项目概览

### 1. 项目目标

TacEx 当前仓库的主线已由用户确认为 `occluded_grasping`：在 Isaac Sim / Isaac Lab 中构建可训练、可评估的遮挡视觉触觉机器人抓取实验平台。`source/tacex` 和 `source/tacex_assets` 提供 GelSight Mini 等 vision-based tactile sensor 的仿真输出与资产配置，作为当前主线的基础设施。

依据：`source/tacex/tacex/gelsight_sensor.py:GelSightSensor`；`source/tacex_assets/tacex_assets/sensors/gelsight_mini/gsmini_cfg.py:GelSightMiniCfg`；`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_box.py:OccludedGraspingVisionFourTactileBoxEnv`。

### 2. 当前任务

当前代码中的主要任务是 `occluded_grasping` 遮挡抓取：在 `Drawer-Occlusion` 或 `Self-Occlusion` 场景中，用 Franka Panda 末端夹爪抓取目标物体，并把物体稳定抬升到成功高度。

已确认任务注册矩阵支持：

- Scene：`Drawer-Occlusion`、`Self-Occlusion`
- Object：`Cylinder`、`Cube`、`Cuboid`、`SoftCylinder`、`SoftCube`、`SoftCuboid`
- Fusion/Policy 变体：V、T、VT、GelFusion、Alpha、GRU、Cross、Aux、Sparsh、Policy-Token-Transformer 等

依据：`source/tacex_tasks/tacex_tasks/occluded_grasping/__init__.py:_register_scene_object_fusion_matrix`。

### 3. 系统组成

| 组成 | 作用 | 依据 |
| --- | --- | --- |
| Isaac Lab extension | 组织 sensor、assets、tasks、uipc 扩展 | `source/*/config/extension.toml` |
| TacEx sensor core | 维护 GelSight 输出和触觉仿真更新 | `source/tacex/tacex/gelsight_sensor.py:GelSightSensor._update_buffers_impl` |
| TacEx assets | 提供 GelSight Mini、Franka、UR5 等资产配置 | `source/tacex_assets/tacex_assets/sensors/gelsight_mini/gsmini_cfg.py:GelSightMiniCfg` |
| TacEx tasks | 注册和实现 RL tasks | `source/tacex_tasks/tacex_tasks/__init__.py` |
| Occluded grasping env | 核心遮挡抓取环境 | `source/tacex_tasks/tacex_tasks/occluded_grasping/vt_box.py:OccludedGraspingVisionFourTactileBoxEnv` |
| UR10 + Robotiq direct tasks | 从本机 IsaacLab 迁移的 UR10 + Robotiq 2F85/2F140 direct RL 环境 | `source/tacex_tasks/tacex_tasks/direct/ur10_robotiq_pickplace/__init__.py`、`source/tacex_tasks/tacex_tasks/direct/ur10_robotiq_gripper_close/__init__.py` |
| skrl scripts | 训练、回放、bucket 评估 | `scripts/reinforcement_learning/skrl/train.py:main`、`play.py:main`、`play_bucket.py:main` |
| logs | 保存 skrl 参数、checkpoint、评估 CSV | `logs/skrl/occluded_grasping/` |

### 4. 当前已实现功能

- 现实参考对齐的 vision-only Cube clean task：`TacEx-Sim2Real-Cube-Real-Alignment-v0`。它使用 5x5x5 cm 白色方块、1 mm 近黑色木板和近黑色背景；方块在 robot-root frame 的完整范围为 `x=[0.45,0.55] m, y=[-0.05,0.05] m`，20k 前使用 `x=[0.48,0.52] m, y=[-0.02,0.02] m`，并在 100k 扩至完整范围。物理保持 60 Hz，camera/render/policy/action/observation/reward/history 对齐为 30 Hz；5 秒 episode 对应 150 个 policy steps。
- 对应的 curriculum DR task：`TacEx-Sim2Real-Cube-Real-Alignment-DR-v0`。它严格以 Clean 为零扰动基线，继承完全相同的机器人、224x224 有效 K 相机、方块、动作、观测、奖励和 done；plate/backdrop/DomeLight 中心值也与 Clean 相同。固定 GPU warp 先将 centered coverage render 映射到 400x398 crop 对应的目标 K，之后每环境每 episode 再随机相机外参、GPU 等效内参、图像后处理和近黑材质。DomeLight 只在整批 reset 时更新，global ground 固定。DR scale 在 100k policy step 前为 0，100k–220k 线性增至 100%，220k–300k 保持 full range，并记录 `info/dr_curriculum_scale`。两个 profile 使用独立日志目录，旧 DR checkpoint 不作为新视觉分布的续训起点。
- 奖励/控制上界诊断 task：`TacEx-Sim2Real-Cube-Real-Alignment-Privileged-v0`。它继承 clean task 的场景、奖励、success 和 150-step horizon，但显式保留旧的夹爪 `2 mm/step` 与 `x/y ±10 cm` reset 配置；它不创建 RGB camera 或 ResNet18。Actor 输入为 `proprio [N,15] + history [N,4] + cube/gripper/relative-target position [N,9]`。三个位置均去除并行环境 origin，使用 robot-root-aligned frame。该策略含仿真真值，只用于判断视觉之外的抓取可学习性，不能部署到真机。
- Sim2real Cube strict policy contract：ResNet18 参数冻结且始终 `eval()`，Actor deterministic mean 在模型内通过 `tanh` 约束到 `[-1,1]`。当前 Clean/DR 的逐维 action/history scale 为 `[0.025,0.025,0.025,0.005] m`；第四维是每个 policy step 请求的总夹爪宽度增量，缓存总宽度目标后对称映射到两个 finger joints。IK TCP 为 `panda_hand+0.1034 m`，reward/critic 中心为两侧 `finger link+0.045 m` 指尖的世界坐标中点。Real-Alignment contract v9 绑定 25/5 mm 尺度与 `x/y ±5 cm` 范围；v8 和 v7 继续严格读取各自的旧 25/2 mm 与 10/2 mm contract，不能混用。
- Real-Alignment 以考虑 cube/plate rest offset 的稳定落桌质心高度为零点，`0–35 mm` 线性映射到 lift `[0,1]`；success 只要求达到 35 mm 并连续保持 5 个 policy steps，倾角仅记录日志。任一活动 Panda arm/hand/finger link 对木板的过滤接触力超过 1 N 时，该 policy step 加 `-10`，但不直接终止。控制台同时打印碰撞统计、当前 env mean total 和最近打印窗口平均奖励。
- Franka Panda + GS Mini gripper 任务配置：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.robot` 使用 `source/tacex_assets/tacex_assets/robots/franka/franka_gsmini_gripper_rigid.py:FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_RIGID_CFG`。
- 第三视角 RGB 相机：`vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.third_person_camera`。
- 四路触觉输入：`vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.gsmini_left`、`gsmini_right`、`gsmini_left_down`、`gsmini_right_down`。
- 5 维动作空间 `[dx, dy, dz, dyaw, gripper]`：`vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.action_space`、`OccludedGraspingVisionFourTactileBoxEnv._pre_physics_step`。
- 观测字典：`proprio_obs`、`third_resnet`、四路 tactile feature、critic privileged keys：`vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.observation_space`、`_get_observations`。
- 触觉 + 本体 baseline：`vt_tactile_box.py` 暴露 `proprio_obs` 和四路 tactile feature 给 actor，注册 task 包括 `TacEx-T-Drawer-Occlusion-Cube` 等矩阵组合。
- GelFusion 风格 RL 分支：`vt_gelfusion_box.py` 额外提供 8 维 `tactile_dynamic_stats`，`vt_gelfusion_policy.py` 实现 vision-led cross attention actor；注册 task 包括 `TacEx-GelFusion-Drawer-Occlusion-Cube` 和 `TacEx-GelFusion-Downsample-Drawer-Occlusion-Cube` 等矩阵组合。
- Hansen-style hard tactile gate 对比：`vt_hard_gate_box.py` 在环境层用 tactile depth baseline contact ratio 对四路 tactile feature 做硬门控；注册 task 包括 `TacEx-Hard-Gate-Drawer-Occlusion-Cube` 和 `TacEx-Hard-Gate-Downsample-Drawer-Occlusion-Cube` 等矩阵组合。
- 奖励：reach、lift、success、drop-after-success、inner/down tactile contact：`vt_box.py:OccludedGraspingVisionFourTactileBoxEnv._get_rewards`、`_compute_tactile_contact_rewards`。
- done：timeout 或 robot body 低于 `ground_height`；success 只统计不终止：`vt_box.py:OccludedGraspingVisionFourTactileBoxEnv._get_dones`。
- skrl PPO 训练入口：`scripts/reinforcement_learning/skrl/train.py:main`。
- 普通 checkpoint 回放入口：`scripts/reinforcement_learning/skrl/play.py:main`。
- 固定物体位置 bucket 评估入口：`scripts/reinforcement_learning/skrl/play_bucket.py:main`。
- UR10 + Robotiq direct RL 任务：
  - `Isaac-UR10-Robotiq-Pick-Place-Direct-v0`
  - `Isaac-UR10-Robotiq-2F85-Pick-Place-Direct-v0`
  - `Isaac-UR10-Robotiq-2F85-Third-Person-Pick-Place-Direct-v0`
  - `Isaac-UR10-Robotiq-2F85-Grasp-Direct-v0`
  - `Isaac-UR10-Robotiq-Gripper-Close-Direct-v0`
  - 2F85 pick-place 使用 27 维状态观测和 4 维动作 `[dx, dy, dz, gripper]`，`finger_joint` 是策略直接控制的夹爪主关节，其余 2F85 指关节由环境代码按 coupling rules 设置目标位置。
  - 2F85 third-person pick-place 变体是独立 `DirectRLEnv` 实现，便于单独改参数；新增 224x224 RGB `third_person_camera` 传感器，相机内参和位姿参考 `source/tacex_tasks/tacex_tasks/sim2real_grasp/sim2real_cube_grasp_env.py`，默认 PPO policy 输入仍保持 27 维状态观测。
  - 资产已迁移到 `source/tacex_assets/tacex_assets/data/Robots/URRobotiq/`。

### 5. 部分实现功能

- 多策略实验矩阵已经存在，但配置和实现数量较多，推荐主线仍需确认。依据：`source/tacex_tasks/tacex_tasks/occluded_grasping/agents/*.yaml`、`vt_alpha_gru_policy.py`、`vt_cross_policy.py`、`vt_tactile_cross_alpha_aux_policy.py`。
- Auxiliary PPO 已实现可读取 `aux_loss` 等 policy outputs，但具体实验稳定性待确认。依据：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_aux_ppo_agent.py:PPOWithAuxHeadsLoss._update`。
- Soft object 注册和 deformable 分支存在，但 UIPC/FEM 运行链路在当前遮挡抓取主线中的依赖关系待确认。依据：`source/tacex_tasks/tacex_tasks/occluded_grasping/__init__.py:_register_scene_object_fusion_matrix`、`vt_box.py:_is_can_deformable`。
- DINO/Sparsh 触觉编码路径存在，但包含本机绝对路径，跨机器可复现性待确认。依据：`vt_box.py:_DEFAULT_DINO_ENCODER_ROOT`、`OccludedGraspingVisionFourTactileBoxCfg.tactile_dino_repo_path`。

### 6. 尚未实现或待确认功能

- 是否将通用 TacEx sensor framework 从 `occluded_grasping` 主线中拆分为独立仓库或继续作为内部基础设施维护：待确认。
- 是否去除 `occluded_grasping/__init__.py:_patch_skrl_runner_for_custom_models` 的 import-time monkey patch：待确认。
- 是否统一 `train.py`、`play.py`、`play_bucket.py` 的重复 cfg/checkpoint/custom component 加载逻辑：待确认。
- 是否清理 legacy task id、历史入口脚本和未使用 policy 文件：待确认。
- CPU-only GelSight Mini 路径是否可运行：待确认。依据：`source/tacex_assets/tacex_assets/sensors/gelsight_mini/gsmini_cfg.py:GelSightMiniCfg.device` 默认 `cuda`。

### 7. 当前主要技术路线

当前主线是 Isaac Lab `DirectRLEnv` + skrl PPO：

1. `scripts/reinforcement_learning/skrl/train.py:main` 启动 Isaac Sim。
2. `import tacex_tasks` 触发 task 注册。
3. `gym.make(args_cli.task, cfg=env_cfg)` 创建环境。
4. 环境生成视觉、触觉、本体和 privileged critic 观测。
5. policy 读取视觉/触觉/proprio，critic 读取 privileged state。
6. PPO 更新 policy 和 value network。

依据：`scripts/reinforcement_learning/skrl/train.py:main`；`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_box.py`；`source/tacex_tasks/tacex_tasks/occluded_grasping/agents/ppo_vt_alpha_gru.yaml`。

### 8. 当前基线方法

- Vision-only baseline：`source/tacex_tasks/tacex_tasks/occluded_grasping/vision_box.py:OccludedGraspingVisionOnlyBoxEnv`。
- Tactile-proprioception baseline：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_tactile_box.py:OccludedGraspingTactileProprioBoxEnv`，配置 `source/tacex_tasks/tacex_tasks/occluded_grasping/agents/ppo_tactile.yaml`。
- Vision + tactile feature concat/downsample baseline：已确认 checkpoint 目录 `logs/skrl/occluded_grasping/downsample/cube/2026-05-30_21-33-24_ppo_torch_vt_downsample_box/`。
- Alpha-GRU 策略：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_alpha_gru_policy.py:OccludedGraspingVTAlphaGRUPolicy`，配置 `source/tacex_tasks/tacex_tasks/occluded_grasping/agents/ppo_vt_alpha_gru.yaml`。
- Cross attention 策略：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_cross_policy.py:OccludedGraspingVisionTactileCrossAttentionPolicy`。
- Aux heads 策略：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_tactile_cross_alpha_aux_policy.py:OccludedGraspingVTTactileCrossAlphaAuxPolicy`。
- GelFusion-style 策略：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_gelfusion_policy.py:OccludedGraspingVTGelFusionPolicy`。
- Real-Alignment RMA-style：PandaHand 使用独立 XY/force Teacher–Student 契约：Teacher 接收 cube XY 和左右接触力，Student 仅从第三视角 RGB 预测 XY；Actor 从本体 FK 生成夹爪 XY，组成26维特征。每策略步的两次物理子步接触力取最大值，左右均 `>=1 N` 时仅生成一个 `grasped` 特征；Student TorchScript 输入为 `RGB + proprio[15] + history[4] + contact_force_n[2]`。接触 reward 仅在 grasped 时给出，旧 PandaHand RMA checkpoint 不兼容并需重训。GelSight RMA profile 仍保持原有配置、触觉接触预测与 artifact 契约，未随 PandaHand XY/force 路线变更。
- X040-Wide RMA（独立 profile）：Teacher Actor 只接收 `proprio[15] + history[4] + cube_position_root[3]`，并由本体 FK 派生 TCP 与相对 cube 的 XYZ，形成 28 维特征；不接收接触力或接触状态。Student 部署仍严格为 `RGB[224,224,3] + proprio[15] + history[4] -> action[4]`，训练时以 simulator cube XYZ 作 ResNet-512-GAP 位置头的辅助 MSE 标签。该 profile 的 cube reset 是 x=0.40、x±8 cm、y±10 cm，无 curriculum；Student 相机 pose DR 是局部 xyz±1 cm、XYZ±2°；仅 Student 把底座 `panda_link0/visuals/panda_link0/subset_5` 绑定为逐 env、逐 episode 的 HSV 自发光材质（H 105°–135°、S 0.75–1.0、V 0.35–1.0），腕部 LED 仍是蓝色。TCP world z<0.011 m 每步额外 -10，但不改变动作或 done。
- X040-Wide Size-Buckets（独立实验 task）：每个 env 预生成 8 个等间隔 `4–6 cm` 物理方块，reset 均匀选择一个作为当前 `_cube`；其余方块的停车区根据 env-origin X 跨度、腕部相机 X 向 DR 上界和 `0.5 m` 裕量动态移到所有相机后方，避免规则 env 网格中相邻环境的停车方块出现在本环境 Franka 底座旁，同时不修改 USD visibility 或 PhysX 属性。reset 同时为 Franka 7 个臂关节采样截断高斯初始角偏移（`σ=0.01 rad`、`|Δq|≤0.03 rad`），夹爪角固定、关节速度清零。位置、速度、critic、奖励、success 与 Student `rma_cube_pos` 标签都通过 selected-cube adapter 只读取当前桶；每个桶各有一个 cube→双指 one-to-many contact sensor，环境按当前桶汇总回原 `[left,right]` 内部奖励语义。Actor/Student 输入维度与导出签名不变，cube center Z 随尺寸覆盖 `0.021–0.031 m`。
- X040-Wide Size-Buckets Three-Frame Student（独立实验 task）：环境把连续 3 个 30 Hz policy frame 缓存为 `wrist_rgb_history[N,3,224,224,3] uint8`，顺序为 oldest→newest；reset 将首张新 episode 图复制到三个槽，禁止跨 episode 图像泄漏。三帧分别进入同一个共享、BatchNorm-eval 的 ResNet18，各得 512 维 GAP，拼接的 1536 维经 Linear+ELU 压回 512，再与 `proprio[15] + history[4]` 组成原 531 维动作头输入；当前位置辅助头也读取融合后的 512 维。该 task 复用 Size-Buckets Teacher、物理、DR、奖励与 done，但使用独立 Student artifact，单帧 checkpoint 不兼容并需重新蒸馏；训练与评测入口位于 `rma_x040_wide_three_frame_direct_action_student/`。
- X040-Wide Three-Frame Independent-Appearance（独立实验 task）：原 Appearance task id 现注册到 `sim2real_cube_real_alignment_rma_x040_wide_three_frame_independent_appearance_env.py`，物理基类位于新增的 `sim2real_cube_real_alignment_rma_x040_wide_static_size_buckets_env.py`。每个 env 仅创建一个 `/cube`，在 PhysX 启动前按 `env_id % 8` 固定为 4–6 cm 八档；环境数必须为 8 的倍数，故每档数量严格相同且 reset 不换尺寸。该异构场景保持 `replicate_physics=False`、显式过滤跨 env 碰撞，同时启用 PhysX GPU dynamics。场景使用 3.5 m env spacing，3×3 m 木板之间至少留 0.5 m；每个 env 精确拥有一个 `floor_panel` 和一个 `real_alignment_backdrop`，共享 GroundPlane 保留碰撞但不可见，避免相邻场景重叠或共享网格进入图像。每个 env 在 `/World/Looks/X040IndependentAppearance/env_<id>` 下拥有木板、背景、方块三个独立 PreviewSurface；材质关系启动前绑定，局部 reset 只修改对应 env 的 shader 颜色，未 done env 的物理和外观均不更新。episode horizon 沿用 5 s/150 policy steps：机器人碰地返回 `terminated`，达到时限返回 `truncated`，二者只 reset 对应 env；success 仍非终止。不使用独立相位，同期启动且没有提前 done 的 env 在时限处同时 reset 属于预期。Appearance profile v5 记录静态分桶、隔离布局和 timeout，旧 Appearance v1 Student 仅允许显式 rollout，指标不可直接横比。三帧输入、动作、奖励和坐标系不变。
- Size-Buckets 自动训练入口为 `scripts/reinforcement_learning/skrl/train_rma_x040_wide_size_buckets_pipeline.py`。它在独立 Isaac 子进程中先运行 Teacher，只把“进程正常退出 + 新 run 唯一 + manifest task 匹配 + 精确最终 checkpoint 存在”视为完成；随后显式选择 best/final Teacher 文件并启动 Student，Student artifact 继续记录 Teacher 与 encoder 的路径和 hash。

### 9. 当前主要实验变量

| 变量 | 已确认来源 |
| --- | --- |
| Scene | `source/tacex_tasks/tacex_tasks/occluded_grasping/__init__.py:_register_scene_object_fusion_matrix` |
| Object | `source/tacex_tasks/tacex_tasks/occluded_grasping/__init__.py:_register_scene_object_fusion_matrix` |
| Fusion/policy variant | `source/tacex_tasks/tacex_tasks/occluded_grasping/agents/*.yaml` |
| 视觉退化 | `source/tacex_tasks/tacex_tasks/occluded_grasping/vt_box.py:_degrade_third_person_rgb` |
| 触觉 encoder | `vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.tactile_encoder_type`、`_get_observations` |
| 触觉时间窗 | `source/tacex_tasks/tacex_tasks/occluded_grasping/agents/ppo_vt_alpha_gru.yaml:tactile_time_window` |
| 奖励权重 | `source/tacex_tasks/tacex_tasks/occluded_grasping/vt_box.py:OccludedGraspingVisionFourTactileBoxCfg` |
| bucket 物体位置 | `scripts/reinforcement_learning/skrl/play_bucket.py:_build_bucket_positions` |

### 10. 当前项目状态

- 当前分支：`dev/0517`。
- 当前 HEAD：`c388bdd add the heatmap`，统计为 14 files changed, 814 insertions, 27 deletions。依据：`git show --stat --oneline HEAD`。
- 当前工作区存在未提交改动，集中在 `source/tacex_tasks/tacex_tasks/sim2real_grasp`、新增的 `source/tacex_tasks/tacex_tasks/sim2real_gelsight_rma`、`scripts/reinforcement_learning/skrl/*` 和 `docs/*`。依据：`git status --short`。
- 本文档只描述已从仓库和用户说明确认的信息；未提交改动的作者、意图和最终去留均为待确认。

### 11. 下一步建议

1. 先固定一个推荐训练入口、一个推荐评估入口和一个推荐 task id，减少 README/AGENTS/docs 之间的漂移。
2. 把 `train.py`、`play.py`、`play_bucket.py` 中重复的 cfg/checkpoint/custom component 逻辑抽成共享 helper。
3. 把 `vt_box.py` 中 scene/sensor encoding/reward/reset/logging 职责拆分前，先补充 smoke test 和文档化张量契约。
4. 将本机绝对路径改成配置项或环境变量，尤其是 DINO/Sparsh checkpoint 和 repo 路径。
5. 对已存在 checkpoint 和 metrics 建立 `docs/DEVLOG.md` 第二部分中的实验索引。

### 12. 快速开始

现实参考对齐 Cube task：

```bash
python scripts/reinforcement_learning/skrl/train.py --task TacEx-Sim2Real-Cube-Real-Alignment-v0 --num_envs 4 --enable_cameras --headless
```

RMA Teacher 与 Student：

```bash
python scripts/reinforcement_learning/skrl/train.py --task TacEx-Sim2Real-Cube-Real-Alignment-RMA-Teacher-v0 --num_envs 256 --headless
python scripts/reinforcement_learning/skrl/train_rma_student.py --teacher_checkpoint <teacher.pt> --num_envs 4 --timesteps 100000 --enable_cameras --headless
python scripts/reinforcement_learning/skrl/train_rma_student.py --task TacEx-Sim2Real-Cube-Real-Alignment-RMA-Student-Heatmap-DR-v0 --teacher_checkpoint <teacher.pt> --num_envs 128 --timesteps 100000 --train_backbone_after_layer2 --backbone_learning_rate 3e-5 --headless
python scripts/reinforcement_learning/skrl/train.py --task TacEx-Sim2Real-Cube-Real-Alignment-RMA-GelSight-Teacher-v0 --num_envs 256 --headless
python scripts/reinforcement_learning/skrl/train_rma_student.py --task TacEx-Sim2Real-Cube-Real-Alignment-RMA-GelSight-Student-Heatmap-DR-v0 --teacher_checkpoint <gelsight-teacher.pt> --num_envs 128 --timesteps 100000 --train_backbone_after_layer2 --backbone_learning_rate 3e-5 --headless
python scripts/reinforcement_learning/skrl/train.py --task TacEx-Sim2Real-Cube-Real-Alignment-RMA-GelSight-Size-Buckets-Teacher-v0 --num_envs 256 --headless
python scripts/reinforcement_learning/skrl/rma_gelsight_size_buckets_student/train.py --teacher_checkpoint <new-gelsight-size-teacher.pt> --num_envs 128 --timesteps 100000 --train_backbone_after_layer2 --headless
```

已确认训练命令示例：

```bash
python scripts/reinforcement_learning/skrl/train.py --task TacEx-Alpha-GRU-Drawer-Occlusion-Cube --num_envs 4 --enable_cameras
```

已确认普通评估命令示例：

```bash
python scripts/reinforcement_learning/skrl/play.py --task TacEx-VT-Downsample-Drawer-Occlusion-Cube --checkpoint logs/skrl/occluded_grasping/downsample/cube/2026-05-30_21-33-24_ppo_torch_vt_downsample_box/checkpoints/best_agent.pt --num_envs 16 --enable_cameras
```

已确认 bucket 评估命令示例：

```bash
python scripts/reinforcement_learning/skrl/play_bucket.py --task TacEx-VT-Downsample-Drawer-Occlusion-Cube --checkpoint logs/skrl/occluded_grasping/downsample/cube/2026-05-30_21-33-24_ppo_torch_vt_downsample_box/checkpoints/best_agent.pt --num_envs 16 --enable_cameras
```

已确认轻量验证命令：

```bash
python -m compileall source scripts tools
./tacex.sh -p tools/run_all_tests.py --discover_only
```

UR10 + Robotiq 2F85 pick-place 训练示例：

```bash
python scripts/reinforcement_learning/skrl/train.py --task Isaac-UR10-Robotiq-2F85-Pick-Place-Direct-v0 --num_envs 64 --headless
```

UR10 + Robotiq 2F85 third-person camera 训练示例：

```bash
python scripts/reinforcement_learning/skrl/train.py --task Isaac-UR10-Robotiq-2F85-Third-Person-Pick-Place-Direct-v0 --num_envs 64 --enable_cameras --headless
```

UR10 + Robotiq 2F85 pick-place checkpoint 回放示例：

```bash
python scripts/reinforcement_learning/skrl/play.py --task Isaac-UR10-Robotiq-2F85-Pick-Place-Direct-v0 --checkpoint logs/skrl/ur10_robotiq_pick_place_direct/2026-04-08_15-44-54_ppo_torch/checkpoints/best_agent.pt --num_envs 16
```

## 第二部分 模块架构

### 1. 系统总体结构

TacEx 采用 Isaac Lab extension 结构组织代码：

1. `source/tacex` 提供 GelSight sensor core 和触觉仿真方法。
2. `source/tacex_assets` 提供传感器、机器人和物体资产配置。
3. `source/tacex_tasks` 提供 RL task 注册和环境实现。
4. `source/tacex_uipc` 提供 UIPC/pyuipc 集成，当前遮挡抓取主线依赖关系待确认。
5. `scripts/reinforcement_learning/skrl` 提供 skrl 训练、回放和评估脚本。
6. `logs/skrl/occluded_grasping` 保存训练参数、checkpoint 和评估 CSV。

### 2. 目录结构

| 目录 | 职责 | 关键文件 |
| --- | --- | --- |
| `source/tacex/tacex` | 核心触觉传感器和仿真接口 | `gelsight_sensor.py`、`gelsight_sensor_cfg.py`、`simulation_approaches/*` |
| `source/tacex_assets/tacex_assets` | 资产配置 | `sensors/gelsight_mini/gsmini_cfg.py`、`robots/franka/franka_gsmini_gripper_rigid.py` |
| `source/tacex_tasks/tacex_tasks` | RL task 包 | `__init__.py`、`occluded_grasping/*` |
| `source/tacex_tasks/tacex_tasks/occluded_grasping` | 遮挡抓取环境、策略、agent YAML | `vt_box.py`、`vision_box.py`、`agents/ppo_vt_alpha_gru.yaml` |
| `source/tacex_tasks/tacex_tasks/sim2real_grasp` | Franka vision-only sim2real Cube/Bottle、现实参考对齐和 privileged diagnostic 变体 | `sim2real_cube_grasp_env.py`、`sim2real_cube_real_alignment_env.py`、`sim2real_cube_real_alignment_privileged_env.py`、`agents/skrl_ppo_cube_real_alignment_cfg_resnet18.yaml` |
| `source/tacex_tasks/tacex_tasks/direct/ur10_robotiq_pickplace` | UR10 + Robotiq pick-place/grasp direct RL 环境 | `ur10_robotiq_pick_place_env.py`、`ur10_robotiq_2f85_pick_place_env_cfg.py`、`ur10_robotiq_2f85_third_person_pick_place_env.py`、`agents/skrl_ppo_cfg.yaml` |
| `source/tacex_tasks/tacex_tasks/direct/ur10_robotiq_gripper_close` | UR10 + Robotiq 夹爪关闭 direct RL 环境 | `ur10_robotiq_gripper_close_env.py`、`agents/rsl_rl_ppo_cfg.py` |
| `source/tacex_assets/tacex_assets/data/Robots/URRobotiq` | 迁移的 UR10 + Robotiq USD 资产 | `ur10_robotiq_2f85.usda`、`ur10_robotiq_140.usda`、`ur10_robotiq_f140.usda` |
| `scripts/reinforcement_learning/skrl` | skrl CLI 入口 | `train.py`、`play.py`、`play_bucket.py` |
| `scripts/occluded_grasping` | 分析/辅助脚本 | bbox、bucket、occlusion predictor 相关脚本 |
| `tools` | 测试工具 | `run_all_tests.py` |
| `docs` | 项目长期维护文档 | `ARCHITECTURE.md`、`DEVLOG.md`、`DECISIONS.md`、`archive/` |

### 3. 训练入口

训练入口是 `scripts/reinforcement_learning/skrl/train.py:main`。

主要调用关系：

1. `AppLauncher` 启动 Isaac Sim。
2. `import tacex_tasks` 触发 task 注册。
3. `hydra_task_config(args_cli.task, agent_cfg_entry_point)` 读取 env 和 agent cfg。
4. `gym.make(args_cli.task, cfg=env_cfg, render_mode=...)` 创建 Isaac Lab 环境。
5. `SkrlVecEnvWrapper` 包装环境。
6. 根据 agent/model class 是否为 `module:Class`，选择 skrl Runner 或手动 custom agent/trainer 路径。

关键 helper：`train.py:_process_cfg`、`train.py:_load_component`。

### 4. 评估入口

普通评估入口是 `scripts/reinforcement_learning/skrl/play.py:main`。

职责：

- 读取 `--task`、`--checkpoint`、`--num_envs` 等 CLI 参数。
- 在 checkpoint 未指定时查找 skrl 日志目录中的 checkpoint。
- 从 checkpoint 附近的 `params/env.yaml`、`params/agent.yaml` 恢复配置。
- 创建环境并加载 agent。
- 循环执行 `agent.act` 和 `env.step`，写 play metrics。

固定位置评估入口是 `scripts/reinforcement_learning/skrl/play_bucket.py:main`。

新增职责：

- `play_bucket.py:_build_bucket_positions` 生成固定物体位置网格。
- `play_bucket.py:_write_bucket_object_positions` 将目标物体写入环境。
- 输出 bucket trial CSV 和 summary CSV。

### 5. 环境模块

核心配置类：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_box.py:OccludedGraspingVisionFourTactileBoxCfg`。

核心环境类：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_box.py:OccludedGraspingVisionFourTactileBoxEnv`。

继承关系：

- `OccludedGraspingVisionFourTactileBoxCfg(DirectRLEnvCfg)`
- `OccludedGraspingVisionFourTactileBoxEnv(DirectRLEnv)`

生命周期方法：

- `_setup_scene`
- `_pre_physics_step`
- `_apply_action`
- `_get_observations`
- `_get_rewards`
- `_get_dones`
- `_reset_idx`

视觉-only 基线：`source/tacex_tasks/tacex_tasks/occluded_grasping/vision_box.py:OccludedGraspingVisionOnlyBoxEnv`。

触觉 + 本体 baseline：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_tactile_box.py:OccludedGraspingTactileProprioBoxEnv`，继承 full VT 环境但从 actor policy observation 中移除 `third_resnet`。

### 6. 机器人与控制模块

机器人资产来源：`source/tacex_assets/tacex_assets/robots/franka/franka_gsmini_gripper_rigid.py:FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_RIGID_CFG`。

任务内配置位置：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.robot`。

控制方式：

- policy 输出 5 维 action。
- `_pre_physics_step` 将 `[dx, dy, dz, dyaw, gripper]` 变成 IK command `[dx, dy, dz, 0, 0, dyaw]`。
- `_apply_action` 调用 `DifferentialIKController.compute` 得到 arm joint target，并用第 5 维 action 更新夹爪 joint target。

UR10 + Robotiq 2F85 direct task 的控制方式：

- `source/tacex_tasks/tacex_tasks/direct/ur10_robotiq_pickplace/ur10_robotiq_pick_place_env.py` 使用 `DifferentialIKController` 控制 UR10 末端位姿。
- action space 为 4，语义是 `[dx, dy, dz, gripper]`。
- `finger_joint` 是 Robotiq 2F85 的策略直接控制关节。
- 原 2F85 pick-place 任务的其他 2F85 指关节通过 `UR10Robotiq2F85PickPlaceEnvCfg.gripper_coupling_rules` 由环境代码设置跟随目标，而不是 policy 独立输出；third-person 独立变体在自己的 cfg 文件中单独定义同类 coupling rules。
- 2F85 pick-place 默认 USD 路径为 `source/tacex_assets/tacex_assets/data/Robots/URRobotiq/ur10_robotiq_2f85.usda`，可用 `UR10_ROBOTIQ_2F85_USD_PATH` 覆盖。
- `UR10Robotiq2F85ThirdPersonPickPlaceEnv` 是独立 `DirectRLEnv` 实现，不继承 `UR10RobotiqPickPlaceEnv` 或 `UR10Robotiq2F85PickPlaceEnvCfg`，便于后续单独改环境参数。

Clean/DR Real-Alignment Cube 的第四维使用总夹爪宽度增量控制。每个 30 Hz policy step 将 clipped action `g` 映射为 `delta_width=0.005*g m`，在上一缓存目标上累加并 clamp 到 `[0,0.08] m`；两个 60 Hz physics substep 都发送相同的 `left_target=right_target=desired_width/2`，不会在 `_apply_action()` 中重复累加。`action_history[3]` 保存请求的总宽度增量；当前 v9 的前三维为最大 `0.025 m` 的 XYZ processed command。Privileged 诊断变体显式保留旧 `0.002 m` 夹爪尺度，基础 Cube/Cylinder 保留 legacy per-finger 行为。

Real-Alignment 的控制 TCP 与奖励中心使用两个明确不同但几何一致的来源。Differential IK/Jacobian 使用 `panda_hand` 沿本地 z 轴固定偏移 `0.1034 m`；reach reward、critic 的 gripper position/target distance 以及近台面 `dz` gate，使用左右 `panda_*finger` link 各沿本地 z 轴偏移 `0.045 m` 后的世界坐标中点。这样 reward 会跟随两侧夹指真实位姿，而不再把固定 `panda_hand+0.107 m` 当作抓取中心。基础 Cube/Cylinder 通过默认 hook 保留原中心语义。

`sim2real_cube_real_alignment_privileged_env.py` 提供独立的无相机上界任务。其 `_setup_scene()` 不创建 `TiledCamera`，配置关闭继承链中的 ResNet18 构造；Actor 使用 28-D 向量：`proprio 15 + history 4 + cube position 3 + fingertip-midpoint position 3 + relative target 3`。位置从 world position 减去 `scene.env_origins`，因此多环境共享 robot-root-aligned 数值范围。Critic 保持 49-D privileged contract。这个任务不进入 strict vision encoder/export allowlist，checkpoint 只用于仿真诊断。

### 7. 视觉模块

第三视角相机配置：`vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.third_person_camera`。

现实参考对齐相机配置：`sim2real_cube_real_alignment_env.py:Sim2RealCubeRealAlignmentEnvCfg.wrist_camera`。现实 D435 原始内参为 `fx=604.897400, fy=605.085815, cx=320.980103, cy=247.913223 @ 640x480`；部署侧裁剪 `x=[100,500), y=[34,432)` 后将 400x398 双线性缩放到 224x224，得到策略有效内参 `fx=338.742544, fy=340.550811, cx=123.748857, cy=120.393372`。Omniverse 4.5 不支持非方形像素和 aperture offset，因此仿真先用 centered `K_native=[300,0,112;0,300,112;0,0,1]` 直接渲染 224x224 coverage view，再以固定 batched GPU affine warp 映射到目标 K；300 px native focal 能覆盖全部目标光线而不依赖 padding。Panda base 的 world 平移为 `(0,0,0.02) m`，以匹配真机 20 mm 垫高。当前 `base_T_camera_color_optical` 为 `pos=(1.166091088407,0.035901608197,0.514200335898)`、ROS optical `rot(wxyz)=(0.378248136306,-0.604227000834,-0.586824979121,0.384024117374)`；它来自输入的 ROS `xyzw=(-0.604227000834,-0.586824979121,0.384024117374,0.378248136306)`。由于 TiledCamera 是独立 world prim，实际仿真 world camera position 为 `(1.166091088407,0.035901608197,0.534200335898)`，从而仍严格保持上述 base 外参。物理保持 60 Hz；`decimation=2`、camera `update_period=1/30 s` 和 render interval 共同使 camera/render/policy/action/observation/reward/history 对齐为 30 Hz。episode 为 5 秒，即 150 个 policy steps。

随机化 profile 在同一模块内通过配置继承分离：`Sim2RealCubeRealAlignmentEnvCfg` 是 clean 基线，关闭所有视觉、光照和场景颜色随机化，只保留 cube XY reset；`Sim2RealCubeRealAlignmentDREnvCfg` 继承 clean 配置并开启 curriculum DR。DR 的 plate/backdrop/DomeLight 中心值直接复用 Clean 常量，scale=0 时 camera `delta XYZ/RPY=0`、GPU focal/principal-point warp 为 identity、后处理为 identity、材质和光照与 Clean 完全一致。DR 每环境每 episode 缓存各扰动参数；Gaussian pixel noise 每帧重采样。`TiledCamera.set_world_poses(env_ids=...)` 支持多环境外参，图像后处理在 `[N,3,224,224]` 上批处理。stage-global DomeLight 只在 full-batch reset 更新，global ground 固定。对应 task id 分别为 `TacEx-Sim2Real-Cube-Real-Alignment-v0` 和 `TacEx-Sim2Real-Cube-Real-Alignment-DR-v0`，DR 使用独立 Agent YAML 和 `sim2real_cube_real_alignment_dr` 日志目录。

DR curriculum 使用 `DirectRLEnv.common_step_counter`（每个 30 Hz outer/policy step 加一，与 `num_envs` 无关）：0–100k step 的范围系数为 0，使物体位置课程先扩展完成；100k–220k 从 0 线性增到 1.0，220k–300k 保持 full range。当前 scale 同时写入 `info/dr_curriculum_scale`。`dr_curriculum_step_offset` 是显式 resume hook；当前训练入口不会自动从 checkpoint 推导该值。

Sim2real Cube 的 ResNet18 使用 `ResNet18_Weights.IMAGENET1K_V1`，参数冻结且模块始终处于 `eval()`。训练入口在每个 run 的 `params/` 下保存一次完整 encoder state artifact 和 manifest；encoder 不重复写入每个 PPO checkpoint。当前 v9 manifest 额外绑定 Real-Alignment 的逐维 action/history scale、ROS optical 相机位姿、原始内参/裁剪、D435 serial、物体完整范围与位置课程、1 mm 木板、桌面碰撞过滤和无倾角 success。训练 resume、普通 play、bucket play、rollout 和 exporter 都验证该 contract；v7、v8、v9 分别严格接受 10/2 mm、25/2 mm、25/5 mm 及各自保存的 reset bounds，防止同 shape checkpoint 被错误部署。

Real-Alignment 木板以一个 kinematic 1 mm Cuboid 表示，顶面为 `z=0.001 m`。每环境木板附加一个 ContactSensor，filter 对象为 `panda_link1–7`、`panda_hand`、`panda_leftfinger` 和 `panda_rightfinger`；其历史长度为 2，对应一个 policy step 内的两个 physics substeps。奖励读取 `[N,2,1,10,3]` filtered force matrix 的最大法向力，超过 1 N 时返回固定 `-10`，但不修改 observation 或 done。

Real-Alignment 在 `_get_dones()` 后按 policy step 记录该步并行环境中完成和成功的 episode 数。两个长度为 200 的环形缓冲保存最近 200 个 policy steps 的计数，窗口成功率为 `sum(successes)/sum(completed)`；无完成 episode 时为 0。日志同时发布 `recent_success_rate`、`episode_success_rate_window`、累计成功率和窗口/累计计数，并在每 200 步的奖励行中一起打印。统计不进入 observation、reward 或 policy contract。

视觉数据生成：`vt_box.py:OccludedGraspingVisionFourTactileBoxEnv._get_observations` 从 `self.third_person_camera.data.output["rgb"]` 读取 RGB。

UR10 + Robotiq 2F85 third-person 变体的相机配置在 `source/tacex_tasks/tacex_tasks/direct/ur10_robotiq_pickplace/ur10_robotiq_2f85_third_person_pick_place_env.py:UR10Robotiq2F85ThirdPersonPickPlaceEnvCfg.third_person_camera`。该相机使用 224x224 RGB 输出，内参和位姿参考 `source/tacex_tasks/tacex_tasks/sim2real_grasp/sim2real_cube_grasp_env.py:Sim2RealCubeGraspEnvCfg.wrist_camera`。当前变体默认不把 RGB 加入 policy observation，因此现有 `agents/skrl_ppo_cfg.yaml` 的 MLP 输入仍是 `STATES`。该文件内同时独立定义 2F85 的 USD 路径、coupling rules、初始关节、噪声、夹爪目标角度、桌面、物体、奖励和 camera 参数。

视觉退化：`vt_box.py:OccludedGraspingVisionFourTactileBoxEnv._degrade_third_person_rgb`。

视觉编码：`OccludedGraspingVisionFourTactileBoxEnv.__init__` 初始化 frozen ResNet18；`_get_observations` 输出 `third_resnet`。torchvision 不可用时，代码会输出零向量，风险记录见 `docs/DECISIONS.md` 的 ISSUE-007。

### 8. 触觉模块

传感器实现：`source/tacex/tacex/gelsight_sensor.py:GelSightSensor`。

GelSight Mini 配置：`source/tacex_assets/tacex_assets/sensors/gelsight_mini/gsmini_cfg.py:GelSightMiniCfg`。

任务内四路触觉：

- `vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.gsmini_left`
- `vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.gsmini_right`
- `vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.gsmini_left_down`
- `vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.gsmini_right_down`

触觉观测输出 key：

- `tactile_left_depth_resnet`
- `tactile_right_depth_resnet`
- `tactile_left_down_depth_resnet`
- `tactile_right_down_depth_resnet`
- GelFusion 分支额外输出 `tactile_dynamic_stats`，维度为 8，对应四路触觉相邻帧二值差分的 mean/variance。
- `T` baseline 的 actor 只读取上述四路触觉 feature 和 `proprio_obs`；critic 仍读取 privileged state。

依据：`vt_box.py:OccludedGraspingVisionFourTactileBoxEnv._get_observations`。

### 9. 本体状态模块

本体观测 key `proprio_obs`，默认维度 18，由 `vt_box.py:OccludedGraspingVisionFourTactileBoxEnv._get_observations` 拼接 robot joint position 与 joint velocity 生成。维度定义见 `OccludedGraspingVisionFourTactileBoxCfg.observation_space`，数据流见第三部分第 5 节。

### 10. 视触融合模块

已确认策略实现包括：

- Alpha-GRU：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_alpha_gru_policy.py:OccludedGraspingVTAlphaGRUPolicy`。
- Cross attention：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_cross_policy.py:OccludedGraspingVisionTactileCrossAttentionPolicy`。
- Aux heads：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_tactile_cross_alpha_aux_policy.py:OccludedGraspingVTTactileCrossAlphaAuxPolicy`。
- GelFusion-style：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_gelfusion_policy.py:OccludedGraspingVTGelFusionPolicy`，视觉作为 query，视觉和四路触觉静态特征作为 key/value，动态触觉统计单独拼接。

代表配置：`source/tacex_tasks/tacex_tasks/occluded_grasping/agents/ppo_vt_alpha_gru.yaml`。其中 policy 输入包括 `third_resnet`、四路 tactile keys 和 `proprio_obs`，并包含 `tactile_time_window`、`tactile_gru_hidden_dim`、`fused_dim` 等字段。

### 11. Actor

Actor 由 skrl policy model 实现。以 `ppo_vt_alpha_gru.yaml` 为例：

- class：`tacex_tasks.occluded_grasping.vt_alpha_gru_policy:OccludedGraspingVTAlphaGRUPolicy`
- vision key：`third_resnet`
- tactile keys：四路 `*_depth_resnet`
- vector/proprio key：`proprio_obs`
- action 输出维度：由环境 `action_space = 5` 决定

关键函数：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_alpha_gru_policy.py:OccludedGraspingVTAlphaGRUPolicy.compute`。

### 12. Critic

Critic 多数使用 privileged state，而不是原始视觉/触觉 feature。

代表配置：`source/tacex_tasks/tacex_tasks/occluded_grasping/agents/ppo_vt_alpha_gru.yaml:models.value.network.input`。

环境提供的 critic keys 包括：

- `critic_can_position`
- `critic_can_quat`
- `critic_can_lin_vel`
- `critic_can_ang_vel`
- `critic_gripper_position`
- `critic_gripper_quat`
- `critic_gripper_lin_vel`
- `critic_gripper_ang_vel`
- `critic_target_relative_position`
- `critic_target_distance`

定义和生成位置：`vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.observation_space`、`OccludedGraspingVisionFourTactileBoxEnv._get_observations`。

### 13. 奖励与终止条件

奖励函数：`vt_box.py:OccludedGraspingVisionFourTactileBoxEnv._get_rewards`。

奖励项：

- reach reward
- lift reward
- success reward
- drop-after-success penalty
- inner tactile contact reward
- down tactile contact reward

触觉 contact reward：`vt_box.py:OccludedGraspingVisionFourTactileBoxEnv._compute_tactile_contact_rewards`。

终止函数：`vt_box.py:OccludedGraspingVisionFourTactileBoxEnv._get_dones`；done 条件与 success 语义见第三部分第 11 节。

### 14. 配置系统

任务注册中通过 `gym.register(..., kwargs={"env_cfg_entry_point": ..., "skrl_cfg_entry_point": ...})` 绑定环境配置和 agent YAML。依据：`source/tacex_tasks/tacex_tasks/occluded_grasping/__init__.py:_register_task`。

训练脚本通过 `hydra_task_config(args_cli.task, agent_cfg_entry_point)` 加载配置。依据：`scripts/reinforcement_learning/skrl/train.py:main`。

代表 agent YAML：`source/tacex_tasks/tacex_tasks/occluded_grasping/agents/ppo_vt_alpha_gru.yaml`。

### 15. 模型保存与加载

训练日志和模型默认位于 `logs/skrl/occluded_grasping/`。

Sim2real RGB run 额外保存：

- `params/vision_encoder_resnet18.pt`：训练实际使用的 frozen encoder state dict。
- `params/vision_encoder_resnet18.json`：架构、权重 ID、eval/frozen 状态、torch/torchvision 版本、ImageNet normalization、artifact/state SHA-256，以及 task/agent/env/action/history/timing policy contract。

Cube train resume/play/play_bucket/export 均要求 checkpoint run manifest。Exporter 恢复 run 自己的 `params/agent.yaml` 和 `params/env.pkl`，并校验 task 与四份 agent/env artifact hash，避免当前 registry 或错 task 改变模型语义。新 Cube checkpoint 必须声明 `models.policy.output: "tanh(ACTIONS)"`；旧 checkpoint 即使参数 shape 可加载，也会被拒绝 resume/play/export。

已确认存在 checkpoint：

```text
logs/skrl/occluded_grasping/downsample/cube/2026-05-30_21-33-24_ppo_torch_vt_downsample_box/checkpoints/best_agent.pt
```

同一实验目录下存在：

- `params/agent.yaml`
- `params/env.yaml`
- `metrics/play/play_metrics_20260531_131229.csv`
- `metrics/play_bucket/play_bucket_20260531_152044.csv`
- `metrics/play_bucket/play_bucket_20260531_152044_summary.csv`

普通评估加载路径：`scripts/reinforcement_learning/skrl/play.py:main`。

Bucket 评估加载路径：`scripts/reinforcement_learning/skrl/play_bucket.py:main`。

Sim2real Cube 批量诊断入口：

- `scripts/reinforcement_learning/skrl/collect_sim2real_cube_rollouts.py`：从 export metadata 找到并恢复 run 自己的 `env.pkl`，校验 TorchScript SHA-256，在 CPU 执行部署 Actor，并保存全部并行环境的 `T x N` action/state transition。正常路径继续拒绝旧 contract；仅显式 `--allow_legacy_contract` 可复现旧 run 用于离线诊断。
- `scripts/reinforcement_learning/skrl/analyze_sim2real_cube_rollouts.py`：不启动 Isaac Sim，读取 collector NPZ，生成逐 transition CSV、分 episode step 的 action/state PNG 和 analysis JSON。
- `cylinder_grasping_vision_only_resnet18.py` 中 `_last_requested_arm_command`、`_last_ik_arm_command`、`_last_privileged_dz_gate_active` 是只读诊断缓存，不改变控制输出。

### 16. 关键调用关系

```text
train.py / play.py / play_bucket.py
  -> import tacex_tasks
    -> tacex_tasks.__init__.py:import_packages
      -> occluded_grasping.__init__.py:_register_scene_object_fusion_matrix
        -> gym.register(task_id, entry_point, env_cfg_entry_point, skrl_cfg_entry_point)
  -> hydra_task_config(task_id, agent_cfg_entry_point)
  -> gym.make(task_id, cfg=env_cfg)
    -> OccludedGraspingVisionFourTactileBoxEnv.__init__
      -> _setup_scene
      -> DirectRLEnv loop
        -> _pre_physics_step
        -> _apply_action
        -> _get_observations
        -> _get_rewards
        -> _get_dones
        -> _reset_idx
  -> SkrlVecEnvWrapper
  -> skrl Runner / custom PPO agent
```

### 17. Real-Alignment RMA 路线

RMA Teacher/Student 使用新增 task，不修改 Clean、DR 或旧 Privileged：

- PandaHand Teacher：无相机，外部输入为15维本体、4维 history、cube XY 和左右真实接触力；`RMAXYActorCore` 从关节角执行 Panda FK 并仅使用夹爪 XY 与 cube-to-gripper XY，再加单一 bilateral `grasped` 状态，形成26维特征后输出4维 tanh action；Z 不是物体输入特征。
- PandaHand Student：环境输出 `wrist_rgb[224,224,3] uint8`、15维本体、4维 history、仅用于位置损失的 cube XY，以及部署时必须提供的 `contact_force_n[2]`。Student 仅从 RGB 预测 XY，不预测接触。
- PandaHand Direct-Action Student：`TacEx-Sim2Real-Cube-Real-Alignment-RMA-Direct-Action-Student-DR-v0` 复用同一 full-strength DR 环境和训练标签，但模型独立位于 `rma_direct_action_student/`。ResNet18 layer4 做 global average pooling 得512维视觉特征，与归一化 `proprio[15]`、`history[4]` 拼成531维，经 `531→512→256→128→64→4` ELU MLP 与 `tanh` 直接给出动作；运行时/导出/rollout 不接收或存储 cube XY、左右接触力，这些张量仅由训练端冻结 Teacher 使用以构造动作标签。新 artifact kind/version fail-closed，不能加载原四输入 XY Student。
- Archived PandaHand RMA v5 replay：`TacEx-Sim2Real-Cube-Real-Alignment-RMA-Legacy-Student-Heatmap-DR-v0` 仅供采集旧 `tacex_rma_student` v5 / model v3 artifact；它保留 RGB 预测 XYZ 和左右接触概率的 30 维 Actor，不能用于训练或与当前 XY/force v2 artifact 混用。
- `train_rma_student.py` 冻结 Teacher Actor，并训练 spatial-softmax XY 分支；Student 与 Teacher 均在 Actor 内将左右接触力以每侧 `>=1 N` 二值化，双侧为真时才认为 grasped。接触 BCE 已移除，保留动作 MSE 与动作平滑约束。
- `TacEx-Sim2Real-Cube-Real-Alignment-RMA-Student-DR-v0` 是独立的 Student-only profile：复用通用 DR 的相机外参、GPU 内参 warp、颜色/模糊/噪声、板/背景和 DomeLight 扰动，但 `dr_curriculum_enabled=false`，因此从第一个 update 起始终为 full scale。它不改变 Teacher、接触标签、物理、奖励、动作或部署 TorchScript 输入；Student artifact 会记录 Clean 或 DR task，resume 只能在同一 profile 内进行。
- 当前 Real-Alignment visual nominal 基于用户提供的裁剪 D435 图作首轮人工对齐：保留测得的相机外参/内参，将近黑桌面、近黑背景和较暗中性 DomeLight 作为中心；DR 仅覆盖小残差（camera XYZ ±1.5 mm、RPY ±0.5°、focal ±1%、principal point ±1 px，以及受限的曝光、色彩、模糊和噪声）。画面中的真实导轨尚未建模，不能由 camera/photometric DR 代替；这是待确认的 scene-geometry gap。
- `evaluate_rma.py` 使用固定10x10 XY 网格；`export_rma_student_jit.py` 导出不含 privileged 输入的端到端 Actor，并对可用 CUDA 执行 CPU/CUDA reload 前向一致性验证；导出文件可由 `map_location="cpu"` 或 `"cuda:0"` 加载。
- `play_rma_student.py` 专门读取蒸馏 Student artifact，而不实例化 skrl Agent；它根据 checkpoint 的 task 选择 Clean 或全强度 DR 环境，校验 Teacher 环境 contract 与 encoder/Actor 哈希，在完整随机 XY 范围回放确定性 Student 动作，并写 CSV/JSON 成功率摘要。
- `train_rma_student.py --save_start_frame --start_frame_count N` 会在首次 reset 后将最多 `N` 个不同环境的 `wrist_rgb` 写到本次 run 的 `camera_frames/`；这是 Student 真正接收的 224×224 uint8 输入，DR task 的每张图保留各自 episode 的相机和外观随机化，不额外推进环境。
- PandaHand RMA 单独注册 cube ContactSensor，以每个30 Hz策略步内两次物理子步的左右最大力作为输入；每侧 `>=1 N` 且双侧同时满足才给 `contact_reward_weight=3.0` 的抓取奖励。动作变化惩罚保持 `rma_action_rate_penalty_weight=0.05`；当前 PandaHand RMA reward 不含单侧接触或切向力项。
- RMA 的 success 只作为奖励和统计条件，不触发 done；episode 只因 timeout 或严重机器人穿地碰撞结束，窗口成功率按 episode 内是否曾达到 success 统计。
- RMA 保持 Clean 的 `10 mm/step` 夹爪总宽度动作尺度，但单独降低 Panda finger actuator 到 `effort_limit_sim=40`、`stiffness=400`、`damping=40`。
- `source/tacex_tasks/tacex_tasks/sim2real_gelsight_rma` 是 RMA 的 GelSight robot profile 薄封装；已注册 task 统一加载持久组合资产 `franka_gsmini_standard_arm_visuals_v7.usd`，Franka 根位姿统一为 `(0,0,0.015) m`。v7 保持 `panda_hand` 与 `panda_link8` 原点重合，只将左右 finger、GelSight case/GelPad 和中心指尖参考相对原始 v5 资产沿 hand 局部 `+Z` 延长 `21 mm`（即较 v6 向上回移 5 mm）；hand→GelPad 中心/最低点统一为 `0.1392/0.1563 m`，IK、reach/critic/safety 和 Teacher FK 使用同一几何。外部相机继续保持原 base_T_camera 标定。全部 GelSight task 以 Cube→`gelpad_left/right` 每策略步最大过滤力生成标签：每侧严格 `>2 N` 算接触，单侧/双侧奖励为 `+1.5/+3.0`；任一侧严格 `>15 N` 每步惩罚 `-5`。Cube 相对本 episode 稳态高度曾抬升 `>=20 mm` 后回落到 `<5 mm` 时，一次性惩罚 `-10` 且不终止。GelSight `tactile_rgb` 不进入 Teacher Actor observation，Teacher 仍是 `proprio[15]+history[4]+cube_xyz[3]+contact[2]`；Student 使用第三视角 RGB 预测 Cube XYZ、左右 tactile RGB 预测 contact。
- GelSight Size-Buckets 是独立契约：8 个 4–6 cm 等间距尺寸按 `env_id % 8` 固定，一 env 一 Cube、reset 不缩放，环境数必须为 8 的倍数；3.5 m spacing、不可见共享 GroundPlane 和显式 collision filtering 隔离环境。Cube—非 gelpad 机器人或机器人—桌面统一为 `illegal_collision`，惩罚阈值在0–100k policy step从20 N线性降至5 N、权重固定 -10，`>10 N` 独立 terminated，Cube—桌面中性，5 s timeout 只 truncated。当前 Teacher manifest/Student checkpoint 为 v6/v7，环境 profile 为 v5。
- GelSight Size-Buckets Progress 是不覆盖旧 task 的奖励对照：Teacher/Student 分别使用 `...-Progress-Teacher-v0` 与 `...-Progress-Student-DR-v0`。Reach proximity、归一化 lift 和接触奖励都只支付有符号状态进展，回退会扣回先前 shaping；成功高度连续保持 5 步时，done 先提交的 hold counter 在同一 transition 产生一次 `+100` 和 terminated，timeout 仍只 truncated。动作幅值按环境动作尺度归一化后每步 `-0.05 mean(a²)`；任一 GelPad 超过 15 N 后按最大侧归一化超量施加权重 5 的二次惩罚。Progress profile/Teacher/Student 分别为 v6/v7/v8；非 Progress v5/v6/v7 保持不变。
- GelSight X040-DR Size-Buckets Teacher/三帧 Student 同样使用一 env 一 Cube：启动前按 `env_id % 8` 固定 4–6 cm 尺寸，reset 保持尺寸并继续采样 `x=0.40±0.08 m/y=±0.10 m` 与7臂关节截断高斯噪声。Student 的位置辅助头使用 X040-Wide robot-root XYZ 归一化，中心为 `[0.40,0,0.026] m`、尺度为 `[0.08,0.10,0.10] m`；ResNet18 必须从经 artifact 校验的 RMA XY Heatmap-DR Student encoder 初始化。RTX 渲染以 `render_interval=decimation=2` 对齐30 Hz策略步；左右内部 depth camera 不回读 latest pose，Taxim `[0,1]` 输出固定乘255转 `uint8`。异构碰撞几何采用 `replicate_physics=false`、3.5 m spacing、可见黑色共享 GroundPlane、显式跨 env 过滤和 GPU dynamics；`floor_panel` 为 `3.5×3.5 m`，visual-only backdrop 同宽。该路线与其他 GelSight task 一样加载统一 v7 USD。Teacher manifest/Student checkpoint 为 v7/v10；illegal-collision 惩罚阈值仍在0–100k从100 N收紧至10 N、权重为 -10，但接触力不触发 terminated；机器人刚体原点穿过 ground 仍 terminated，timeout 仍只 truncated。观测、4维动作和 success 语义不变。
- GelSight X040 Progress 是隔离的新配对 task：场景、Cube `x=0.40±0.08 m/y=±0.10 m`、七臂关节截断高斯 reset 噪声、三帧七路 Student 输入和 full-strength DR 与 X040-DR 路线一致，继续使用 v7 21 mm USD。Reach 每步使用权重2.5的绝对距离 proximity，lift 每步使用权重2.5的 reset-relative 归一化绝对高度，contact 使用 signed progress；同时采用20→5 N非法碰撞惩罚、归一化动作幅值/变化率惩罚和15 N二次过力惩罚。相对初始高度抬升35 mm并连续保持5步时，在同一 transition 一次性 `+1000` 且 terminated/reset。Progress profile/Teacher/Student 为 v6/v8/v11；非 Progress v7/v7/v10 保持不变。
- X040 Progress Binary-Tactile 是新增的 Student-only 对照 task，复用上述 Progress Teacher、MDP 和 full-strength DR。环境继续输出左右 current/reference `uint8 RGB[96,128,3]`；Student/TorchScript 内部按像素计算 RGB 三通道绝对差值的最大值，严格 `>5` 后得到 `float32[1,96,128]` 的 0/1 mask，再由独立的一通道共享 CNN 编码。七路运行时输入与三路输出保持不变，但 model/input artifact 契约与 signed-delta Student 隔离，必须重新蒸馏。
- 双 GelSight Pulled-Drawer 是与 X040 隔离的独立 profile，并按 `occluded_grasping` 的抽屉拓扑建模：Franka 根位姿为 `(0,0,0.015) m`；白色外柜为开口朝 `-X` 的四板壳体，拉出的抽屉为 8 mm 底板及四壁组成的顶部开口刚体布局。每个 env 在 PhysX 启动前按 seed 采样一个共享 isotropic scale `0.9–1.1×` 并同时应用到外柜/内抽屉 XYZ，另采样柜体 XY `±0.02 m` 与抽屉 Y `±0.02 m`；抽屉 X 由零接缝约束计算，标称中心为 `(0.5275,0) m`，此后 reset 不改几何。Cube 的 4–6 cm 八档尺寸在每组8个 env 内 seeded permutation 且固定，episode reset 相对抽屉中心采样 XY `±0.03 m`，Z 为底板顶面加 Cube 半边长。Student 逐 env reset 更新外柜/抽屉颜色和左右 GelSight reference，但 opacity 固定 `1.0`。Cube—抽屉与 Cube—GelPad 合法，机器人—外柜/抽屉及 Cube—外柜进入渐进碰撞惩罚与强碰撞终止；板件和机器人 solver 保持 `32/4`。Pulled-Drawer 复用全局 v7 USD 和 `0.1392/0.1563 m` 末端偏移；Teacher 输入、Student 七路输入及三路输出不变。geometry 仍为 v10，Teacher manifest/Student artifact 为 v11，Teacher model/Student model 为 v5/v4、normalizer 为 v3；旧完整 checkpoint fail-closed，仅允许显式复用经校验的旧视觉 encoder 初始化。
- Pulled-Drawer Progress Binary-Tactile 是不覆盖旧路线的新 Teacher–Student 配对：完全继承抽屉的固定几何实例、8档 Cube 和 Student 外观 DR，使用 X040 Progress 的绝对 reach、绝对 lift、signed contact progress、同帧一次性 `+1000` 终止成功奖励与 15 N 二次过力惩罚，并显式保留抽屉 `200→20 N` 强碰撞终止。Teacher Actor 仍为抽屉 normalizer 的 30 维输入；Student 内部以严格 `>5` 的单通道二值触觉代替 signed delta，对外仍为七输入/三输出。环境 profile 为 `rma_gelsight_pulled_drawer_progress_v2`，Teacher/Student artifact 各用独立 v2 kind/version，新 Teacher 需重训并重新蒸馏 Student。
- Four-Tactile Pulled-Drawer Progress 使用独立 V8 资产，在 V7 两内侧 GelSight 基础上增加左右下向 GelSight；两个下向 case、Camera/plate 子树和 GelPad 弹性体作为完整组件绕各自 case 原点旋转90度，FixedJoint 同步重定向。Teacher 接触顺序为 `[left_inner,right_inner,left_down,right_down]`，Actor 为32维；Student 为三帧视觉加四组 current/reference 的11输入，输出 action4/contact4/cube_xyz3，融合维度1555。内侧和下向各自左右共享 CNN、方向间不共享；接触 signed progress 权重为 `1.5/1.5/1.0/1.0`，四路 `>15 N` 使用最大超额二次惩罚。下向 GelPad 不再设置独立阈值、固定惩罚或终止，只保留四路各自的原始接触力及下向最大力诊断。通用非法碰撞仍按 `20→5 N` 阈值每步惩罚 `-10`，但不再按 `200→20 N` 强碰撞阈值提前 done。TCP/reach 仍取内侧中点，clearance 对旋转后的下向 GelPad 底面8个 hand-frame 点变换后取最低 world-Z（最远 hand-Z `0.18331 m`）；环境/Teacher manifest/Student checkpoint profile 为 v6，模型结构版本不变，其余抽屉 Progress MDP 和成功终止不变。
- High-Cylinder Four-Tactile Pulled-Drawer 是与 Cube 隔离的独立 Teacher–Student 路线：目标为标称高 `0.100 m`、半径 `0.025 m`、密度 `1000 kg/m³` 的圆柱，按 `[0.90,0.93,0.96,0.99,1.01,1.04,1.07,1.10]` 做 isotropic scale；每组8个 env 由 seed 均衡排列并在 PhysX 启动前固定，实际高 `90–110 mm`、直径 `45–55 mm`、质量约 `143–261 g`，初始质心 Z 为抽屉底板顶面加实际半高。内部保留 `/cube`、`_cube`、`rma_cube_pos` 兼容接口，圆柱最低点使用有限圆柱的轴向半高与径向投影计算；成功为质心相对 reset 抬升 `35 mm` 并保持5步，不限制倾角。圆柱专用四触觉奖励按每步绝对接触状态计算：`0.2 × [1.5,1.5,1.0,1.0]`，满接触上限 `+1.0`，Cube 路线仍使用接触变化量。Teacher Actor 仍为32维，Student 仍为11输入/1555维融合和4维动作；环境 profile 为 `rma_gelsight_pulled_drawer_progress_four_tactile_cylinder_v2`，Teacher/Student 使用独立 artifact kind，拒绝 Cube checkpoint。
- Large-Pulled-Drawer High-Cylinder 是上述圆柱路线的独立几何变体：柜体/托盘标称外尺寸分别为 `400×350×180 mm` 与 `250×320×150 mm`（深×宽×高），共享 `0.9–1.1×` 每 env 固定缩放和原有位置扰动。柜体标称中心后移到 `(0.8525,-0.01) m`，使零接缝托盘标称中心继续保持 `(0.5275,0) m`；圆柱分桶不变，每 episode 相对实际托盘中心做 X/Y 各 `±50 mm` reset。观测/动作/奖励/done 均不变；新 task 使用独立 v2 profile/artifact，避免与标准抽屉及早期 `±30 mm` 大抽屉 checkpoint 混用。
- Large-Pulled-Drawer High-Cylinder 的六策略融合消融共享同一标准 Teacher 和物理 MDP。六个 Student 都在颜色/内参视觉 DR 后、传感器噪声和 `uint8` history 写入前固定执行 `bilinear 224→32→224`，关闭 Gaussian blur，history 保持 `[N,3,224,224,3]`；原独立 Downsample Teacher task 仍保留，但不用于这组对比。Vision-Only 运行接口不接触觉；VT 保留 1555 维 concat；Cross 系列由四个触觉 token 查询三个带时序位置编码的视觉 token，Alpha 由本体状态或“预测遮挡率+四路二值触觉面积+本体状态”产生；GRU 版本显式传入 `[N,4,9,256]` 历史并返回下一状态。六种 Student artifact identity 相互隔离，标准 Teacher checkpoint 可复用，所有 Student 均需重新蒸馏。
- 配套数据链路先按多个 geometry seed 扫描当前相机的 Replicator bbox occlusion，再按 geometry seed 隔离训练/验证/测试来拟合 `XY→64→64→occlusion` 伪标签器；伪标签器只在 Aux Student 蒸馏期使用，部署策略仅使用其视觉遮挡头。联合评测保存统一 XY/尺寸桶/geometry-seed/reset-seed schedule，逐一回放六个 checkpoint，并用每次实际 reset 后的 Replicator bbox occlusion 分桶，报告 `[0.0,0.1)` 至 `[0.6,0.7)`、`[0.7,1.0]` 成功率、Wilson 95% 区间、总体 micro、跨非空桶 macro、四路接触率、alpha/遮挡预测、参数量及模型前向延迟。
- Size-Buckets Student 每个 episode 在首个 post-reset 触觉更新时分别锁存左右 reference，局部 reset 不修改其他 env。腕部 ResNet18 layer4 GAP 保留 512 维视觉特征；共享单侧 CNN 从左右 `(current-reference)/255` 各提取 256 维连续触觉特征，与归一化 `proprio[15]+history[4]` 拼成 1043 维，经独立 MLP 直接输出 `action[4]`。训练端以 Teacher mean action、cube XYZ、投影的 `14×14` cube-center heatmap 和左右 physics contact 分别监督动作、位置、heatmap 与接触头；这些 privileged label 不进入部署模型。部署七输入 key/shape 不变，v2/model-v1 的 XYZ/硬接触瓶颈 Student 不兼容。
- Teacher `params/rma_manifest.json` 绑定动作、位置/接触坐标语义、30维 feature order、Panda FK、归一化、RMA finger actuator、动作平滑 reward、robot/GelSight profile、contact filter 和配置哈希；Student checkpoint 绑定 Teacher/encoder/Actor 哈希。物体与末端姿态不进入 Actor；RMA v9 及更早 Teacher manifest 与当前 v10 训练目标不兼容。GelSight Teacher manifest 只能给 GelSight Student 使用，旧 PandaHand Teacher 与 GelSight Student 也会被 contract 拒绝。

### 18. 独立论文抓取实验：paper_grasping

代码位于 `source/tacex_tasks/tacex_tasks/paper_grasping/`，入口位于 `scripts/paper_grasping/`。
场景、刚体环境、四路触觉历史、Actor/Critic 和 PPO 为独立固定实现，不导入旧 `occluded_grasping` 实验模块；公共机器人 USD、GelSight 仿真和 Isaac/skrl 基础设施继续复用。

#### 18.1 任务与输入

当前协议使用任务后缀 `v2`（manifest奖励版本3，`terminal_lift35_v3`）。每种物体 `Cube`、`Cuboid`、`Cylinder` 注册以下6个任务，共18个；另保留各18个 `v0` 光学接触奖励任务和 `v1` 非终止高度奖励任务，总计54个注册任务。

| Task ID（替换 `{Object}`） | Actor 输入 |
| --- | --- |
| `TacEx-Paper-P-Drawer-Occlusion-{Object}-v2` | 本体18维 |
| `TacEx-Paper-TP-Drawer-Occlusion-{Object}-v2` | 本体＋四路10帧触觉 GRU |
| `TacEx-Paper-VP-Full-Drawer-Occlusion-{Object}-v2` | 本体＋完整视觉 |
| `TacEx-Paper-VP-Downsample32-Drawer-Occlusion-{Object}-v2` | 本体＋降采样视觉 |
| `TacEx-Paper-VTP-Full-Drawer-Occlusion-{Object}-v2` | Cross-Alpha-Aux-GRU，完整视觉 |
| `TacEx-Paper-VTP-Downsample32-Drawer-Occlusion-{Object}-v2` | Cross-Alpha-Aux-GRU，降采样视觉 |

全部任务使用同一 Franka USD、四个 GelSight 的物理夹爪和相同碰撞/动力学；图像传感器按 Actor 所需模态创建。四组均不计算接触奖励。

| 模态 | 第三视角相机 | GelSight 光学仿真 | 图像编码 | rollout 观测总维度 |
| --- | --- | --- | --- | --- |
| P | 关闭 | 关闭 | 无 | 48 |
| VP | 开启 | 关闭 | 视觉 | 304 |
| TP | 关闭 | 四路 | 触觉 | 10549 |
| VTP | 开启 | 四路 | 视觉＋触觉 | 10549 |

Actor 按显式白名单选择输入；Critic 统一只读取30维特权状态，网络一致。P 的48维为本体18维加 Critic 30维，Actor 只读取前者；VP 另有256维视觉特征。TP/VTP 保留四个 `tactile_*_depth_resnet[2560]`、`tactile_contact_ratio[4]`、`aux_occlusion_gt[1]` 等完整字典，TP 未用视觉槽置零。辅助遮挡标签仅进入 VTP 的训练损失，推理不需要标签或物体XY。概率/比例字段不经状态标准化。

视觉为冻结 ImageNet ResNet18，512维相邻成对均值降到256维；触觉为冻结随机CNN。新协议按分支独立初始化（视觉 seed=42、触觉 seed=43），VP/VTP 视觉以及 TP/VTP 触觉权重分别一致，随 run 保存和恢复。P 的 `encoders.pt` 为 `unused=true` 的无权重占位文件，不下载预训练视觉权重。TP/VTP 的每路 GRU 均为10帧、2层、hidden=64、latent=128；重复读观测不推进历史，reset 新帧复制填充窗口。
`Full` 使用224×224图像；`Downsample32` 固定执行 bilinear `224→32→224`。P/TP 不读取视觉，两个视觉条件共用同一基线。

#### 18.2 共享物理、奖励和终止

训练位置为 `x=[0.5395,0.6212] m`、`y=[-0.1192,0.1326] m`，不随机旋转或尺寸；臂关节位置噪声±0.03 rad、速度噪声±0.1 rad/s，动作噪声0.01且不扰动yaw。评测将这些噪声全部关闭。
控制保留五维 `[dx,dy,dz,dyaw,gripper]`，XYZ/yaw尺度0.05，夹爪每指请求增量尺度0.01 m，Panda hand到IK TCP偏移0.11841 m。

| 物体 | 几何尺寸 | reset放置中心Z | 稳态参考中心Z | 成功中心Z |
| --- | --- | --- | --- | --- |
| Cube | 5×5×5 cm | 0.0548 m | 0.0548 m | 0.0898 m |
| Cuboid | 5×5×6 cm | 0.0598 m | 0.0598 m | 0.0948 m |
| Cylinder | 半径3 cm、高7 cm | 0.0688 m | 0.0648 m | 0.0998 m |

v2四方案统一只使用三个奖励项：`2.5*(1-tanh(d/0.1))`、`2.5*clip((z-z_ref)/0.035,0,1)`、连续5个控制步达到35 mm抬升时一次性 `+1000`。`d`为TCP到物体中心距离，`z`为环境局部物体中心高度，单位m；不要求直立。成功高度为包含边界的判断，留1微米浮点误差容限。新协议不启用接触、掉落或其他安全/动作惩罚。
`z_ref`按固定水平底板顶面＋物体半高＋物体/底板两侧rest_offset之和计算；当前两侧各0.5 mm。这是固定几何下的解析平衡高度，不使用策略运动后测量值，不额外推进物理或渲染预热。Cylinder原始放置有悬空量，因此稳态参考不同于reset放置高度；实际接触稳定性需Isaac smoke确认。该参考、成功阈值和模式保存在env配置及评测metadata中。
物理/控制为60 Hz，episode最长200个控制步；第5个达标步同时发放成功奖励并 `terminated`/reset，穿地也 `terminated`，无终止时到200步仅 `truncated`。成功发生在第200步时以终止优先，不同时标超时。成功状态在done前更新且同一transition幂等，奖励只消费一次成功事件，终止帧结果在自动reset前锁存；逐trial原因区分success/collision/timeout，固定800点队列不因提前成功改分配。
历史v0/v1仍使用reach×5、lift×15、瞬时高度达标每步×100和首次成功后掉落−150，v0另有内/下向接触各×1；成功不提前结束，完整200步。历史Cube/Cuboid/Cylinder的lift起点分别为0.0548/0.0598/0.065 m，成功中心Z分别为0.1048/0.1198/0.135 m；统计为严格超过阈值保持5步。新协议与这些旧结果分开比较。

#### 18.3 准备遮挡监督

以下命令在仓库根目录、已安装 Isaac Lab 的 Python 环境执行。Cube、Cuboid、Cylinder 分别准备一次；完整与降采样视觉共用对应物体的预测器。

```bash
python scripts/paper_grasping/prepare_occlusion.py \
  --object Cuboid --num_envs 32 --headless \
  --output logs/paper_grasping/occlusion/Cuboid-v1

python scripts/paper_grasping/train_occlusion_predictor.py \
  --csv logs/paper_grasping/occlusion/Cuboid-v1/random_positions.csv
```

第一条启动Isaac，在P场景中显式设置`capture_third_person=true`以创建标注相机，采集4096个不同随机XY的 `random_positions.csv` 以及原800点的 `grid800.csv` 和对应JSON。相机、机器人初始姿态与场景固定；任何缺失、非有限的 Replicator `bounding_box_3d.occlusionRatio` 均报错，不补常量或几何估计。已有输出目录拒绝覆盖。
第二条只使用CPU，按固定种子划分70%/15%/15%，只用训练集计算标准化，训练 `XY→64→64→1` ELU/Sigmoid模型，以验证MAE早停并选择权重；默认写同目录 `predictor.pt` 和JSON，记录划分、数据/权重/代码哈希及验证/测试误差。
预测器提供的是固定场景的**XY伪标签**，不是真实动态遮挡测量。800点标签仅用于初始难度分桶，不用于预测器训练或checkpoint选择，也不宣称是未见几何测试。

#### 18.4 训练与固定800点评测

P、VP、TP 可以独立训练；VTP 必须提供上述新预测器，缺失或物体/场景/代码契约不匹配即报错。

```bash
# P基线；其他方案使用18.1节对应的task ID。
python scripts/paper_grasping/train.py \
  --task TacEx-Paper-P-Drawer-Occlusion-Cuboid-v2 \
  --num_envs 128 --seed 42 --timesteps 500000 --headless

# VTP完整视觉；降采样实验将 Full 替换为 Downsample32。
python scripts/paper_grasping/train.py \
  --task TacEx-Paper-VTP-Full-Drawer-Occlusion-Cuboid-v2 \
  --occlusion_predictor logs/paper_grasping/occlusion/Cuboid-v1/predictor.pt \
  --num_envs 128 --seed 42 --timesteps 500000 --headless

python scripts/paper_grasping/evaluate_800.py \
  --task TacEx-Paper-P-Drawer-Occlusion-Cuboid-v2 \
  --checkpoint <run>/checkpoints/agent_500000.pt \
  --occlusion_grid logs/paper_grasping/occlusion/Cuboid-v1/grid800.csv \
  --num_envs 128 --rounds 1 --seed 42 --headless
```

训练终端默认每200个向量控制步打印 `[PAPER] step=... window_steps=... reward_mean=... reach=... lift=... success=... success_rate=...`。`reward_mean` 与各奖励贡献为窗口内跨环境的原始每步奖励均值，在PPO奖励处理/超时bootstrap之前统计；`success_rate` 为当前打印窗口内结束的episode中曾成功的数量 / 该窗口内结束的episode总数，按episode计数加权，不对逐步比例取平均；同时打印 `successful_episodes` 与 `completed_episodes`，无结束episode时显示 `N/A`，每次打印后清空窗口。窗口长度跟随打印间隔（默认200个向量控制步），首个续训窗口及最后尾窗口可能不足200步。终止帧在reset前取数，提前终止和超时均计入；它仍不是800点评测成功率。累计值仅作为明确命名的TensorBoard字段 `success_rate_cumulative` 保留。可用 `--reward_log_interval N` 调整，0关闭；最后不足窗口仍打印，续训使用全局步数边界。该参数保存在run的 `params/agent.yaml`，日志不进入模型checkpoint。当前进程不会热更新；同一奖励版本内的日志改动已登记精确源码兼容，无需重训。切换到v2奖励仍必须重新训练。

训练预算以向量控制步计，默认500000步×128环境；四方案共用PPO超参和更新实现，只有VTP启用辅助损失。参数/编码器/预测器/manifest存放在 `logs/paper_grasping/training/<task>/<run>/params/`，checkpoint在同一run的 `checkpoints/`。每个周期/best/final checkpoint均绑定run身份；不加载旧实验权重。
`--checkpoint` 可续训新论文checkpoint，恢复模型、优化器、标准化和冻结编码器；`--timesteps` 为包含已有步数的目标总预算。续训重新reset物理轨迹和rollout缓存，不是逐位恢复仿真。训练seed及环境数量必须与原run相同。
v2修改奖励、成功高度与终止语义，四组必须从头训练，`v0/v1` checkpoint不能用于 `v2` 续训或评测。v2观测维度和网络保持v1设置，旧任务仍按各自语义加载同版本checkpoint，并输出旧协议提示。源码迁移白名单只用于已登记的来源校验，不允许跨奖励版本加载策略；几何标签与编码器文件的schema独立保持版本1；场景、物体和来源校验均通过的既有标签/预测器可复用，不因奖励升版而静默替换。manifest 和评测的 `perception_execution` 记录实际相机、光学仿真、编码器及奖励协议。
训练、评测和 smoke 默认无界面（也可显式加 `--headless`）；需要窗口时用 `--gui`。场景契约仅将Isaac Lab在GUI下自动启用的 `sim.enable_scene_query_support` 规范为旧版headless值False；该字段用于窗口查询，实际cfg不改，其他物理/控制字段和资产哈希仍严格校验。这样同一checkpoint/遮挡标签可以在headless与GUI间切换，无需重训；完整env.json保留实际开关。评测异常会在Kit关闭前打印traceback，并在失败summary中保存 `error_type/error/traceback`，避免只看到窗口关闭日志。P-v2 不启用 RTX 相机扩展，不创建任何图像传感器或触觉历史，也不执行渲染预热；VP 仅启用第三视角，TP/VTP 才启用 GelSight 光学仿真。旧运行进程不会自动切换协议，应使用新 task 新开 run。

评测要求显式checkpoint，默认均值动作。`--occlusion_grid`可选：提供完整800点标签才生成遮挡分桶；省略时仍完成800点评测，遮挡值留空，不用0替代。X为0.540～0.615 m、Y为−0.120～0.125 m，5 mm间隔；16×50=800点，排除原上界0.62/0.13，顺序为X-major。`--rounds`增加重复次数；并行队列按trial预先分配，提前终止不改变其他环境的测试点。

2026-11-30：`evaluate_800.py`及其`evaluate_grid.py`入口默认启用评测专用优化：Taxim按实例缓存固定高斯核FFT（最多32种形状/参数组合），reset首次完整计算后复用同一标定的零高度/零压入图像；终止帧按原顺序一次打包取回CPU，保持字段值和计数。训练、随机回放入口不启用这些缓存；不改变lane分配、相机分辨率/更新频率、reset重渲染、Actor前向/采样RNG或成功判定。`--reference_execution`关闭缓存及批量快照，供同设置对照；不是切换评测协议。旧产物经精确源码迁移继续加载，新来源身份另覆盖GelSight/Taxim三个后端文件；旧manifest没有这些后端哈希，不能反向证明当时的后端版本。

每次评测输出`performance.json`，记录预热后循环墙钟、向量步速及有效lane比例；不包含启动、加载/预热与最终汇总。`--profile_performance`额外同步CUDA并计时策略、仿真/渲染、reset、观测/编码、Taxim及记录阶段；分段为包含子调用的时间，不能相加，且测量本身有开销。比较加速比使用不开该开关的相同设置多轮结果，不将成功更早导致的步数减少解释为每步加速。

CPU离线检查（不启动Isaac）与用户GPU同输入数值检查：

```bash
conda run --no-capture-output -n isaaclab_2.1.1 python source/tacex_tasks/test/test_paper_evaluation_performance_offline.py
conda run --no-capture-output -n isaaclab_2.1.1 env TACEX_TEST_TAXIM_DEVICE=cuda python source/tacex_tasks/test/test_paper_evaluation_performance_offline.py EvaluationPerformanceTests.test_selected_device_taxim_images_and_partial_reset_cache_match
```

GPU检查通过标准为实际标定下相同输入的触觉图像及局部reset缓存逐元素完全相同。整轮对照由用户运行，示例沿用原VTP真实权重与128环境/1300点/seed42，不开启额外记录：

```bash
PAPER_PERF_CHECKPOINT=logs/paper_grasping/training/TacEx-Paper-VTP-Downsample32-Drawer-Occlusion-Cuboid-v3/2026-11-14_17-06-22_123185/checkpoints/agent_200000.pt
PAPER_PERF_OUTPUT="logs/paper_grasping/evaluation/perf_compare_$(date +%Y%m%d_%H%M%S)"
conda run --no-capture-output -n isaaclab_2.1.1 python scripts/paper_grasping/evaluate_grid.py --task TacEx-Paper-VTP-Downsample32-Drawer-Occlusion-Cuboid-v3 --checkpoint "$PAPER_PERF_CHECKPOINT" --num_envs 128 --rounds 1 --seed 42 --headless --reference_execution --output "$PAPER_PERF_OUTPUT/reference"
conda run --no-capture-output -n isaaclab_2.1.1 python scripts/paper_grasping/evaluate_grid.py --task TacEx-Paper-VTP-Downsample32-Drawer-Occlusion-Cuboid-v3 --checkpoint "$PAPER_PERF_CHECKPOINT" --num_envs 128 --rounds 1 --seed 42 --headless --output "$PAPER_PERF_OUTPUT/optimized"
```

两次均须`summary.complete=true`、1300个唯一trial、schedule哈希及测试点/lane对应一致、每trial≤150步；核对成功/done/终止帧字段。ISSUE-020记录了未优化时重复评测已有感知分化，因此整轮成败差异须结合参考路径自身重复结果分析，不能仅凭两轮成功率证明缓存等价或不等价。当前仅CPU数值与契约检查已执行；GPU/Isaac和实际加速比待验证。
输出 `trials.csv`、`grid800_summary.csv`、`summary.json`，提供遮挡标签时另有 `occlusion_bins.csv`；summary明确记录 `occlusion_bins_available`，包含总成功率和Wilson95%区间；`schedule.json`、`env.json`、`metadata.json`保存重置位置、配置、seed、命令和代码/模型/监督哈希。缺点、重复、提前中断不能生成成功完成的汇总。新协议不测量首次接触，`first_contact_step=-1` 并在元数据中标记未测量；VTP 仍可从触觉图像计算接触比例用于动作门控，但不用于奖励。历史 v0 的首次接触来自任意GelSight，可能来自抽屉，不能解释为首次目标接触。
模型、物理、编码器或来源校验失败必须重新准备/训练对应新版本，不能静默换配置；本节没有完成任何新的抓取成功率测量。

#### 18.5 验证入口

```bash
# 不启动Isaac或GPU；包含小数据预测器训练和一次CPU PPO更新。
python source/tacex_tasks/test/test_paper_grasping_offline.py

# 用户运行：默认P无相机路径、观测、reset、200步上限和第5步成功奖励/终止检查。
# TP/VP/VTP传入相应 --task 可检查其必需相机/历史；VTP训练需提供预测器。
python scripts/paper_grasping/smoke.py --num_envs 2 --steps 205 --headless

# 用户运行：最小PPO训练smoke，不代表策略已学会抓取。
python scripts/paper_grasping/train.py \
  --task TacEx-Paper-P-Drawer-Occlusion-Cuboid-v2 \
  --num_envs 2 --timesteps 256 --headless
```

离线测试覆盖18个新任务及36个旧任务注册、独立实现和共享配置、禁止输入扰动不影响动作、GRU结构一致、概率单位、编码器恢复、监督契约、终止帧快照、800点多轮/提前终止/尾批次计数及checkpoint身份。
Isaac smoke通过标准：输出 `smoke passed`、传感器数量符合模态（P=0、VP=1、TP=4、VTP=5）、全部必需RGB存在、观测/奖励有限、历史不因重复读取推进、无成功/穿地时episode精确200步超时；额外注入物体高度验证前4步无成功奖励、第5步同时+1000/终止、reset后不重复奖励（仅验证记账，不代表学会抓取）；短训练生成新manifest、编码器和最终checkpoint。正式800点评测还需确认 `complete=true`、`trials=800×rounds`，逐trial成功数与汇总相等。
2026-11-10 已通过36项CPU离线测试，新增三物体/四模态配置的实际post_init检查、解析稳态参考、保持计数幂等、一次成功奖励、终止帧成功/碰撞/超时及三奖励版本互斥加载。原有48/304维PPO更新、编码器、窗口成功率、800点多轮/提前终止/尾批次检查继续通过。Isaac、短训练和完整800点评测未运行。可先运行 `python scripts/paper_grasping/smoke.py --num_envs 2 --steps 5 --headless`，应输出 `smoke passed`，P所有图像开关为False，奖励协议为 `terminal_lift35_v3`。


#### 18.6 逐步轨迹、动作饱和与固定序列诊断

`evaluate_800.py --record_trajectories`在不改Actor输入、奖励、终止、随机化或传感器的前提下记录轨迹。默认不开启，以保留普通训练/评测性能；开启后只在CPU缓存活跃episode，终止即按trial写压缩NPZ。`--output`可指定新目录，已有目录拒绝覆盖。旧checkpoint经精确源码迁移校验后可直接使用，无需重训；旧 `trials.csv`不能反向恢复逐步轨迹。
`trajectories/index.csv`保存全部trial/round/grid/env ID、计划XY、实际首帧XYZ、初始XY误差、步数、终止信息及NPZ哈希；每局 `trial_XXXXXX.npz`保存逐步关节位置/速度、TCP/物体位置和四元数、物体线/角速度的before/after两阶段，以及Actor原始/标准化18维本体输入、当前policy均值、实际请求动作、缩放裁剪后命令、各奖励、hold与终止标志。物体真值仅用于离线诊断，不反馈给Actor。位置采用env-local坐标（m），四元数wxyz，姿态/速度单位和数组shape见schema；其他模态图像/特征不在本记录格式中。after帧由环境 `_get_rewards`在自动reset前保存，绝不以返回的reset状态替代。记录器拒绝漏步、重复trial、位置偏移>10微米和非有限值，空闲lane不产生多余记录，只有覆盖全schedule才标complete。

```bash
# 在仓库根目录执行；替换checkpoint，所有输出目录均须尚不存在。
PAPER_CHECKPOINT="<run>/checkpoints/agent_200000.pt"
PAPER_EVAL="logs/paper_grasping/evaluation/P_Cuboid_v2_trajectories"
python scripts/paper_grasping/evaluate_800.py \
  --task TacEx-Paper-P-Drawer-Occlusion-Cuboid-v2 \
  --checkpoint "$PAPER_CHECKPOINT" --num_envs 128 --rounds 1 --seed 42 \
  --record_trajectories --output "$PAPER_EVAL" --headless

# CPU离线分析；P的 --sensitivity 额外验证checkpoint复现，并诊断指关节反馈敏感性。
python scripts/paper_grasping/analyze_trajectories.py --run "$PAPER_EVAL" --sensitivity

# 仅检查checkpoint在名义初态的输出，无需Isaac或轨迹数据。
python scripts/paper_grasping/analyze_trajectories.py --inspect_checkpoint "$PAPER_CHECKPOINT"
```

分析输出到新的 `trajectory_analysis_<timestamp>/`：`analysis.json`、`timewise.csv`、`per_trial_diagnostics.csv`、`position_success.csv`，以及TCP/物体轨迹、成功位置、动作/TCP/指关节离散度和有效样本数的PNG/PDF；逐trial诊断还记录终止时TCP距离、物体线/角速度、最大保持计数和指关节位置和，辅助检查短暂抬升，但不将其自动判作稳定夹持。按episode控制步对齐，分别量化原始动作与归一化实际命令的相同前缀（最大通道跨度默认容限1e-4）、RMS离散度及逐通道饱和比例；所有trial共同的前缀长度单独记录，后期曲线明确显示剩余样本数，避免把提前成功造成的样本变化误当作反馈变化。物体横向位移>1 mm、TCP距离≤60 mm仅是可调交互代理，不称为实际接触测量。
`--sensitivity`只适用于P：用同一控制步的跨trial均值替换两指位置/速度，其他输入保持原样，再在CPU计算Actor动作变化；先要求原Actor重现记录均值（最大误差≤1e-3）。这是观测状态上的离线敏感性，不等价于闭环成功率消融。`--inspect_checkpoint`按配置构造名义reset姿态，明确记录关节顺序假设，输出不冒充实际在线帧；初态动作饱和只能说明该构造姿态的裁剪行为，不能单独证明整局开环。

```bash
# 固定策略级动作序列基线：参考trial需事先指定；下例仅为诊断示范。
PAPER_REPLAY="logs/paper_grasping/evaluation/P_Cuboid_v2_fixed_sequence"
python scripts/paper_grasping/evaluate_800.py \
  --task TacEx-Paper-P-Drawer-Occlusion-Cuboid-v2 \
  --checkpoint "$PAPER_CHECKPOINT" --num_envs 128 --rounds 1 --seed 42 \
  --replay_trajectory "$PAPER_EVAL/trajectories/trial_000425.npz" \
  --replay_padding zero --record_trajectories --output "$PAPER_REPLAY" --headless
python scripts/paper_grasping/analyze_trajectories.py \
  --run "$PAPER_REPLAY" --compare_run "$PAPER_EVAL"
```

固定序列按各env自己的episode步数回放，提前reset从第一个命令重启，不使用全局向量步索引。参考成功后可能不足200步，默认余下步数发送零增量以保持当前目标；可显式选择last补齐，两者均写metadata。固定的是高层动作序列，底层IK/PD仍闭环；参考NPZ必须匹配checkpoint/task/场景/奖励/控制dt与尺度。配对比较要求相同schedule、seed、并行数、checkpoint和成功契约，报告双方均成功、仅当前成功、仅参考成功、均失败及成功率差；不同并行数的GUI演示不能直接充当严格配对基线。不要在800点上筛选最佳参考再当独立测试结论，单条参考属于探索性诊断。

验证：`python source/tacex_tasks/test/test_paper_trajectories_offline.py`；与原38项合计49项CPU检查通过，覆盖终止前快照、异步重置/多轮/尾批次、来源校验、记录不改变Actor/scaler/RNG、裁剪识别、离线敏感性及固定序列。绘图已用合成数据检查，不代表实际策略轨迹。Isaac记录与固定序列800点对照未运行；用户执行上述命令后应检查两个summary均complete、轨迹manifest完整、index有800行且各NPZ步数与trials一致。

#### 18.7 当前论文v3：扩大X、150步和1300点评测

当前新增18个`-v3`任务（manifest协议4，`terminal_lift35_wide150_v4`），P/VP/TP/VTP及Cube/Cuboid/Cylinder统一训练X=[0.515,0.640] m、Y=[−0.1192,0.1326] m，episode最多150控制步（60 Hz时2.5秒）。v2的接近/抬升/一次成功三项奖励、保持5步成功终止、动作、Actor/Critic和PPO不变。v0/v1/v2的54个旧任务保留原X范围、200步和800点；本节为当前入口，上节的v2命令继续对应旧实验。

`evaluate_grid.py`与保留的`evaluate_800.py`共用实现，按任务版本自动选网格：v3为X=0.515…0.640、Y=−0.120…0.125 m、间隔5 mm，共1300点；旧版本仍800点。输出`grid1300_summary.csv`（旧任务仍`grid800_summary.csv`），轨迹/多轮schedule/终止快照和成功置信区间沿用现有定义并按150/200上限校验。评测Y最小值比训练范围低0.8 mm，属于保留的原网格定义。

`play_random.py --task <task> --checkpoint <run>/checkpoints/agent_200000.pt --num_envs 4 --seed 42 --gui`用于并行观察冻结策略：每个环境首次reset及成功/碰撞/超时后的reset均在保存的训练XY范围连续均匀采样，v3为X=[0.515,0.640]、Y=[−0.1192,0.1326] m。仅关闭网格lane调度，保留evaluation模式、均值动作、冻结运行标准化及零额外关节/动作噪声；观测/动作/物理/奖励/终止和旧checkpoint契约不变，无需重训。默认持续运行到关闭窗口，`--steps 300`可限制向量控制步数；控制台输出随机回合计数，不生成正式网格评测报告。同seed也不保证两策略异步reset后的初始位置逐回合配对。语法/静态契约与旧权重兼容检查通过；Isaac多环境画面待用户验证，应观察到位置分散且回合结束后重新随机生成。

训练使用`TacEx-Paper-{P|TP}-Drawer-Occlusion-{Object}-v3`，或`TacEx-Paper-{VP|VTP}-{Full|Downsample32}-Drawer-Occlusion-{Object}-v3`。新增版本必须从头训练；旧checkpoint不可跨版本续训。新场景契约包含扩大的reset范围和150步上限，旧遮挡预测器/800点标签会明确拒绝；P/VP/TP不依赖预测器。

```bash
# Cuboid P；其余模态替换为上述对应v3任务。训练预算默认200000向量控制步，可用--timesteps覆盖。
python scripts/paper_grasping/train.py --task TacEx-Paper-P-Drawer-Occlusion-Cuboid-v3 --num_envs 128 --seed 42

# VTP准备（相同物体的Full/Downsample32共用，三种物体分别执行）
python scripts/paper_grasping/prepare_occlusion.py --object Cuboid --task_version 3 --samples 4096 --num_envs 32 --seed 42 --headless --output logs/paper_grasping/occlusion/Cuboid_v3
python scripts/paper_grasping/train_occlusion_predictor.py --csv logs/paper_grasping/occlusion/Cuboid_v3/random_positions.csv
python scripts/paper_grasping/train.py --task TacEx-Paper-VTP-Full-Drawer-Occlusion-Cuboid-v3 --num_envs 128 --seed 42 --occlusion_predictor logs/paper_grasping/occlusion/Cuboid_v3/predictor.pt

# 显式指定本次v3的checkpoint；P可不提供遮挡分桶标签。
python scripts/paper_grasping/evaluate_grid.py --task TacEx-Paper-P-Drawer-Occlusion-Cuboid-v3 --checkpoint /path/to/v3-run/checkpoints/agent_200000.pt --num_envs 128 --record_trajectories

# 用户执行的最小Isaac smoke：验证150步超时和第5步成功终止。
python scripts/paper_grasping/smoke.py --task TacEx-Paper-P-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --steps 155
```

smoke通过标准为正常退出、所有结束episode≤150步且普通超时仅truncated、注入高度第5步仅terminated。实际1300点评测须`complete=true`、每轮1300个唯一位置、每trial≤150帧；标签分桶可加`--occlusion_grid logs/paper_grasping/occlusion/Cuboid_v3/grid1300.csv`。本次未启动Isaac或训练，原物理诊断的扩展时间预算不能证明这些位置均可在150步内成功。

#### 18.8 独立论文方法：GelFusion-style PPO

新增`paper_grasping/methods/`轻量方法查找；`gelfusion/`内集中放置`actor.py`、`observations.py`、`config.py`、`registration.py`、`agents/ppo.yaml`和`tests/test_offline.py`。后续论文各占同级目录。已有四组不迁移；公共场景、编码器、PPO、Critic、训练与评测入口继续复用，新算法不导入旧`occluded_grasping`代码。方法包配置可无Isaac导入，注册模块延迟加载；配置类名与模块路径稳定可序列化。

任务名为`TacEx-Paper-GelFusion-{Full|Downsample32}-Drawer-Occlusion-{Cube|Cuboid|Cylinder}-v3`，共6个；传感模态仍为VTP，额外以`policy_variant=gelfusion`选择专用Actor、观测状态与YAML。加入18.9～18.11方法后全注册共96个，当前基线与方法共42个；旧任务名、配置类名和行为保留。CLI默认128环境、200000向量步、seed42，物理/动作/三项奖励/Critic与v3基线一致，最多150步。

观测为`vision_history:512`、四路`tactile_*_depth_resnet:512`、`tactile_dynamic_stats:8`、`proprio_obs:18`及共享特权Critic30维，总2616维。使用现有冻结视觉ResNet18和共享冻结随机触觉CNN；每个模态最近两帧256维特征按旧→新拼接，经LayerNorm/512→256线性层/ELU投影。视觉为Query，视觉＋四路触觉为5个KV token，4头/dropout0注意力输出256维。视觉投影直连＋注意力输出＋动态8维＋本体18维共538维，经256→128→64 MLP输出原五维高斯动作；无GRU、α、额外注意力残差或辅助监督。`compute`返回每头五模态注意力权重供诊断，权重本身不是成功率贡献的因果证据。

动态统计顺序为left_mean/var、right_mean/var、left_down_mean/var、right_down_mean/var；RGB归一化到[0,1]，相邻图像绝对差对通道求均值，按≥0.05二值化，输出像素均值p与总体方差p(1−p)。两者保留原数值，不经通用状态标准化。方差不独立表达空间分布。每控制步仅更新一次；reset首帧复制为两帧且差分为零，重复观测和渲染预热不推进历史，局部reset仅重置对应lane。

新方法训练、保存、续跑均不要求遮挡预测器，原VTP要求保留。源码身份递归覆盖方法Python/YAML、排除tests/cache；只登记明确的来源迁移，旧checkpoint/标签仍可用于原协议，跨方法策略拒绝。新方法必须从头训练；该实现与原文CLIP微调、触觉ResNet18从零训练、双传感器、30 Hz采样和Diffusion Policy存在差异，称为GelFusion-style PPO，不声称原版完整复现；与当前VP/TP/VTP比较还包含时序差异。

```bash
# CPU快速回归：不启动Isaac/GPU。
python -m unittest discover -s source/tacex_tasks/test -p 'test_paper*offline.py' -q
python -m unittest discover -s source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/tests -p 'test_offline.py' -q

# 用户运行的最小相机/150步终止smoke及短训练。
python scripts/paper_grasping/smoke.py --task TacEx-Paper-GelFusion-Full-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --steps 155
python scripts/paper_grasping/train.py --task TacEx-Paper-GelFusion-Full-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --timesteps 256 --reward_log_interval 128 --seed 42

# 正式训练；Downsample32或其他物体只替换任务名。
python scripts/paper_grasping/train.py --task TacEx-Paper-GelFusion-Full-Drawer-Occlusion-Cuboid-v3 --num_envs 128 --seed 42

# 1300点评测，替换为本次GelFusion训练的checkpoint。
python scripts/paper_grasping/evaluate_grid.py --task TacEx-Paper-GelFusion-Full-Drawer-Occlusion-Cuboid-v3 --checkpoint /path/to/gelfusion-run/checkpoints/agent_200000.pt --num_envs 128 --seed 42 --record_trajectories --occlusion_grid logs/paper_grasping/occlusion/Cuboid-v3_grid1300_20261111_072215_batch32/grid1300.csv
```

smoke通过标准：RGB＋四触觉图像有效、2616维观测有限、实际Actor为GelFusion、重复读取不改变历史、所有episode≤150步、注入高度第5步仅terminated；短训练须得到`agent_256.pt`且loss/动作有限，无预测器依赖。正式评测须每轮1300唯一点、`complete=true`、终止帧记录一致。提供匹配标签时除保留旧`occlusion_bins.csv`外，还输出0%、(0,20%)、[20,40%)、[40,60%)、[60,100%]五档`occlusion_levels.csv`及`occlusion_10pct_bins.csv`，含Wilson区间；空桶为null/空值，不伪造0成功率。Cube/Cylinder缺少匹配标签时可省略分桶参数，正常评测并标记不可用；Cuboid Full/Downsample32共用已采初始标签。未自动执行Isaac或训练，运行结果待用户验证。

#### 18.9 独立论文方法：Visuotactile-RL-style PPO

`paper_grasping/methods/visuotactile_rl/`管理Actor、三帧观测/接触逻辑、方法配置、延迟注册、`agents/ppo.yaml`及专用CPU检查。任务清单如下，统一`policy_variant=visuotactile_rl`，注册配置类具有独立且稳定可序列化的名称。

| 物体 | Full | Downsample32 |
| --- | --- | --- |
| Cube | `TacEx-Paper-VisuotactileRL-Full-Drawer-Occlusion-Cube-v3` | `TacEx-Paper-VisuotactileRL-Downsample32-Drawer-Occlusion-Cube-v3` |
| Cuboid | `TacEx-Paper-VisuotactileRL-Full-Drawer-Occlusion-Cuboid-v3` | `TacEx-Paper-VisuotactileRL-Downsample32-Drawer-Occlusion-Cuboid-v3` |
| Cylinder | `TacEx-Paper-VisuotactileRL-Full-Drawer-Occlusion-Cylinder-v3` | `TacEx-Paper-VisuotactileRL-Downsample32-Drawer-Occlusion-Cylinder-v3` |

沿用当前冻结视觉ResNet18/共享冻结随机触觉CNN及其初始化、保存恢复；三帧256维特征按旧→新拼接。观测为`vision_history:768`、四路`tactile_*_depth_resnet:768`、`tactile_gate:1`、当前`proprio_obs:18`和共享特权Critic30，共3889维。视觉支路LayerNorm/768→256/ELU，触觉按left/right/left_down/right_down拼接为3072，经LayerNorm/3072→256/ELU。触觉投影后乘单一硬门，和视觉256、本体18组成530维，经256→128→64 MLP输出原五维高斯动作；无GRU、注意力、α、辅助监督或预测器。门控0/1绕过状态标准化，其余逐维标准化；动作不读取Critic、物体真值、XY或标签。

门控来自已有GelSight内部毫米`height_map`，不增加相机/传感器或修改物理。胶面距离=`(gelpad_to_camera_min_distance+gelpad_height)*1000`，每像素压入量=`clip(胶面距离-depth_mm,0,gelpad_height*1000)`；压入量严格>0.05 mm为接触像素，一路面积比例≥1%则当前总门=1，否则0。关闭时触觉投影偏置和梯度也被屏蔽；原始深度/每路面积仅在观测状态内部计算，不直接进入Actor/Critic。缺失、形状错误、非有限或非正深度报错，无RGB/物理真值回退。阈值和公式、三帧顺序保存于env配置，窗口/网络保存于YAML，编码器权重及来源哈希随run保存。

三帧对应60 Hz相邻控制观测：每控制步仅推进一次，reset由新首帧填满三帧且门控按新深度计算，重复读取和渲染预热不推进历史，局部reset仅更新对应lane。公共环境仅提供可选`observation_extras`钩子，公共smoke可调用方法`validate_observations`检查实测深度/门控一致；原基线/GelFusion输入和行为保留。来源哈希递归覆盖运行时代码和YAML，排除测试/缓存；新增精确迁移保留旧来源与标签，拒绝跨任务/方法策略及未知代码漂移。

环境/训练与当前v3对齐：X=[0.515,0.640] m、Y=[−0.1192,0.1326] m、最多150步，成功抬升35 mm保持5步终止；接近2.5、抬升2.5、成功一次1000，Critic/PPO相同。默认128环境、200000向量控制步、seed42，训练/续跑每200步打印奖励窗口。新策略必须从头训练，无XY预测器依赖；Full/Downsample32使用同一门控定义和三帧协议。

```bash
# CPU检查，不启动Isaac或GPU。
python -m unittest discover -s source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/tests -p 'test_offline.py' -q

# 用户先运行相机smoke，再做短训练检查。
python scripts/paper_grasping/smoke.py --task TacEx-Paper-VisuotactileRL-Full-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --steps 155
python scripts/paper_grasping/train.py --task TacEx-Paper-VisuotactileRL-Full-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --timesteps 256 --seed 42

# 正式训练；其他五任务只替换任务名。
python scripts/paper_grasping/train.py --task TacEx-Paper-VisuotactileRL-Full-Drawer-Occlusion-Cuboid-v3 --num_envs 128 --seed 42

# 续跑示例：保留原训练环境数/seed，目标总步数必须大于checkpoint已完成步数。
python scripts/paper_grasping/train.py --task TacEx-Paper-VisuotactileRL-Full-Drawer-Occlusion-Cuboid-v3 --checkpoint /path/to/run/checkpoints/agent_100000.pt --timesteps 200000

# 1300点评测：显式使用新方法checkpoint，可记录轨迹并复用Cuboid初始遮挡标签。
python scripts/paper_grasping/evaluate_grid.py --task TacEx-Paper-VisuotactileRL-Full-Drawer-Occlusion-Cuboid-v3 --checkpoint /path/to/run/checkpoints/agent_200000.pt --num_envs 128 --seed 42 --record_trajectories --occlusion_grid logs/paper_grasping/occlusion/Cuboid-v3_grid1300_20261111_072215_batch32/grid1300.csv
```

smoke须输出`smoke passed`，RGB/四路深度有效、3889维观测有限、门控为0/1且等于独立深度重算、重复观测不推进、150步和成功第5步终止检查通过。smoke结构检查不替代真实接触阈值验证：正式训练前需在无接触→接触→解除接触过程中确认门控变化，阈值不得按评测成功率挑选。短训练须产生`agent_256.pt`且动作/loss有限、无预测器依赖。评测每轮1300唯一点、`complete=true`、终止快照与轨迹一致；有匹配标签输出五档/10%细分和Wilson区间，无标签正常评测并标记分桶不可用。Cube/Cylinder省略未匹配标签，不沿用Cuboid标签。

此实现为Hansen等ICRA 2022论文的统一编码器PPO适配。原文为DrQ-v2、可训练像素CNN、84×84深度触觉及三帧输入，并研究触觉增强/视觉dropout；本次不加入增强/dropout，不复现原Robosuite任务。冻结编码器无法检验原文“无接触阻断编码器学习”的收益。0.05 mm、1%面积、256维投影与MLP为当前适配默认；比较含历史长度/结构差异，不能将收益全部归因硬门控。代理未启动Isaac、短训练或实际评测，真实阈值有效性待用户验证。

新增消融任务 `TacEx-Paper-VisuotactileRL-NoGate-Downsample32-Drawer-Occlusion-Cuboid-v3`，由 `config_nogate.py` 与 `agents/ppo_nogate.yaml` 管理，`policy_variant=visuotactile_rl_nogate`。触觉投影直接进入动作拼接，有效门控恒为 1；观测中的 `tactile_gate` 仍记录实测接触，Actor 的同名诊断输出表示有效门控。三帧历史、3889 维观测、530 维动作头输入、五维动作、PPO 与环境协议一致，新任务从头训练且按 task 隔离 checkpoint，可复用原版编码器。CPU 验证通过，Isaac smoke 与训练待验证。最小短训练命令为 `python scripts/paper_grasping/train.py --task TacEx-Paper-VisuotactileRL-NoGate-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --timesteps 256 --seed 42`，通过标准为生成 `agent_256.pt` 且动作／loss 有限。

#### 18.10 独立论文方法：VTT-style PPO

`paper_grasping/methods/vtt/`独立管理配置、注册、观测缓存、Transformer/Actor、双辅助损失、YAML和CPU测试。方法为`policy_variant=vtt`，三物体×两种视觉共六任务，配置类名稳定可pickle，注册依赖延迟加载，方法测试不启动Isaac。

| 物体 | Full | Downsample32 |
| --- | --- | --- |
| Cube | `TacEx-Paper-VTT-Full-Drawer-Occlusion-Cube-v3` | `TacEx-Paper-VTT-Downsample32-Drawer-Occlusion-Cube-v3` |
| Cuboid | `TacEx-Paper-VTT-Full-Drawer-Occlusion-Cuboid-v3` | `TacEx-Paper-VTT-Downsample32-Drawer-Occlusion-Cuboid-v3` |
| Cylinder | `TacEx-Paper-VTT-Full-Drawer-Occlusion-Cylinder-v3` | `TacEx-Paper-VTT-Downsample32-Drawer-Occlusion-Cylinder-v3` |

共享冻结编码器新增`forward_spatial`，原`forward`及权重保存结构保持不变。视觉在现有ResNet18的avgpool之前取512×7×7，每空间位置将相邻通道两两平均为256维，按行形成49个token；四路当前触觉仍由同一冻结CNN各输出256维。Full输入224，Downsample32先224→32→224；空间均值与原全局视觉向量在浮点容差内一致。空间输出不新增可训练图像骨干或重复注册权重。公共环境仅通过可选`encode_features`分发新接口，旧方法走原全局路径。

观测为`vision_spatial:12544`、四路`tactile_*_depth_resnet:256`、`proprio_obs:18`、共享特权Critic30、`aux_contact_gt:1`及`aux_pair_time:1`，共13618维。VTT融合当前帧，不额外叠帧/GRU；按控制步缓存，每步一次、重复读取不重算，渲染预热不推进时间，reset从新episode首帧更新，局部reset不影响其他lane。标签/时间标识保留原值，其余逐维标准化；动作白名单仅为视觉、触觉和本体。

视觉和触觉各线性投影到384维，token顺序为alignment、contact、49个行优先视觉位置、left/right/left_down/right_down四触觉，加入可学习55×384位置/模态编码。采用6个Pre-LN残差block、8头联合注意力、384→1536→384/GELU前馈，dropout/drop-path均为0，最后LayerNorm。每token经384→96→32和LeakyReLU压缩，55×32展平后1760→640→288，再与18维本体组成306维，256→128→64 MLP输出原五维高斯动作。没有硬门控/α或遮挡预测器。

结构依据[官方encoder.py](https://github.com/YizhouChen7045/Visuo-Tactile-Transformers-for-Manipulation/blob/256677fc6b150fd2e01eed95570f3fc50778600e/slac/network/encoder.py)，参考提交`256677fc6b150fd2e01eed95570f3fc50778600e`。按该代码使用无bias线性QKV、每头维数平方根缩放、FFN倍率4及LeakyReLU压缩；与论文附录的QKV两层MLP、压缩中间维40和ReLU描述不同，来源及取舍明确记录。正常前向使用零dropout SDPA；显式`return_attention`可返回末层[B,8,55,55]权重供诊断，不改变动作计算，权重不作为因果贡献证据。

contact token经线性head输出logits，对原始`aux_contact_gt`计算BCEWithLogitsLoss。标签沿用18.9的深度定义：胶面距离减毫米height_map并clip到胶厚，像素压入>0.05 mm、一路接触面积≥1%，四路任一接触为1；只监督，不向动作路径输入门控。缺失/非有限/非正或形状错误深度报错，不替换为物体状态或常量。

alignment token预测同刻视触为1、错时配对为0。PPO更新mini-batch随机排列触觉，允许跨环境/episode；排除自身、同一时间标识及四路原始触觉最大差异≤1e-6的配对。时间标识=控制步模65536，原值精确保留；128步rollout中不会混淆同刻标识。每个有效负例配一个正例，两类BCE均值再平均；无有效负例时alignment loss=0，并记录有效配对比例。负例仅前向融合骨干/alignment head，不计算压缩头、动作、PPO概率比、Critic或接触损失。

总辅助损失=`contact_loss+alignment_loss`，两项权重及公共aux总权重默认均1；仅训练更新、梯度开启时计算。公共PPO保留原更新参数/旧辅助行为，仅为声明需要的Actor传入原始mini-batch，保证触觉近似判据不受标准化增益改变；通用`aux_metrics`记录`Auxiliary / contact_loss`、`alignment_loss`、`contact_accuracy`、`alignment_accuracy`及`alignment_valid_fraction`。产生新方法指标的训练在结束时写入剩余指标并flush，256步短训也可查看，无需达到1000步周期；没有有效对时accuracy的0表示占位，须结合valid_fraction解释，不作为有效分类准确率。

新方法无需遮挡预测器、必须从头训练；参数配置保存token顺序、深度阈值/公式、官方提交、配对规则、容差和时间模数，YAML保存网络/损失结构，run保存实际编码器权重和哈希。源码身份包含方法运行时代码和嵌套YAML，排除tests/cache；精确迁移保留旧P/VP/TP/VTP/GelFusion/Visuotactile-RL及标签，拒绝跨任务/方法策略或未知源码漂移。当前环境X=[0.515,0.640] m、Y=[−0.1192,0.1326] m、最多150步、35 mm/保持5步成功终止；奖励、动作、Critic/PPO与当前v3一致，默认128环境/200000向量步/seed42。

```bash
# CPU快速检查，不启动Isaac/GPU。
python -m unittest discover -s source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtt/tests -p 'test_offline.py' -q

# 用户先运行最小相机smoke，再做短训练确认两项辅助损失及配对指标。
python scripts/paper_grasping/smoke.py --task TacEx-Paper-VTT-Full-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --steps 155
python scripts/paper_grasping/train.py --task TacEx-Paper-VTT-Full-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --timesteps 256 --seed 42

# 正式训练；其他五任务只替换任务名。
python scripts/paper_grasping/train.py --task TacEx-Paper-VTT-Full-Drawer-Occlusion-Cuboid-v3 --num_envs 128 --seed 42

# 续跑目标总步数须大于checkpoint已完成步数，保持原训练seed和环境数。
python scripts/paper_grasping/train.py --task TacEx-Paper-VTT-Full-Drawer-Occlusion-Cuboid-v3 --checkpoint /path/to/run/checkpoints/agent_100000.pt --timesteps 200000

# 1300点评测：显式新方法checkpoint，轨迹和Cuboid五档/10%细分遮挡统计。
python scripts/paper_grasping/evaluate_grid.py --task TacEx-Paper-VTT-Full-Drawer-Occlusion-Cuboid-v3 --checkpoint /path/to/run/checkpoints/agent_200000.pt --num_envs 128 --seed 42 --record_trajectories --occlusion_grid logs/paper_grasping/occlusion/Cuboid-v3_grid1300_20261111_072215_batch32/grid1300.csv
```

smoke通过标准：输出`smoke passed`，RGB/深度及49×256空间特征有效、13618维观测有限、接触标签与测量一致、重复读取不重算、150步和成功终止检查通过。短训练须产生`agent_256.pt`，PPO与两项辅助损失有限并记录有效配对比例；静态触觉批次允许有效配对为0，不伪造负例。正式评测每轮1300唯一点、`complete=true`、终止快照与轨迹一致；无匹配标签省略分桶参数，正常评测并标记分桶不可用，Cube/Cylinder不借用Cuboid标签。

默认float32观测rollout为128×128×13618×4≈851 MiB，仅为状态缓冲，不含网络/优化器/训练激活和仿真。实际128环境总显存待用户相机smoke/短训练确认，不自动缩减网络或PPO参数。本次为冻结骨干、四GelSight图像特征和当前帧PPO适配；原文使用腕部六维F/T、可训练图像patch及SLAC潜变量/重建/SAC联合训练，且Critic梯度经过其表征，本适配的特权Critic保持独立。比较同时含空间表示、辅助监督和时序上下文差异，不能全部归因Transformer；阈值不以评测成功率挑选。代理未启动Isaac或长训练。

#### 18.11 VTPConcat：当前帧直接拼接基线

`paper_grasping/methods/vtp_concat/`独立保存Actor、当前帧观测缓存、配置、延迟注册、`agents/ppo.yaml`和CPU测试。共6个任务：`TacEx-Paper-VTPConcat-{Full|Downsample32}-Drawer-Occlusion-{Cube|Cuboid|Cylinder}-v3`，通过`policy_variant=vtp_concat`选择，原VTP任务保留原网络。

冻结编码器、实际初始化/权重和预处理与现有实验一致：视觉224×224 RGB→冻结ResNet18全局256维；四路128×96触觉RGB→共享冻结随机CNN各256维。Downsample32沿用224→32→224视觉预处理。直接按vision/left/right/left_down/right_down/proprio拼接为1298维，输入256→128→64/ELU MLP，输出原五维高斯动作，log_std规则不变。无独立支路投影、GRU、注意力、α、接触门控、辅助预测头或辅助损失。

观测为`third_resnet:256`、四路`tactile_*_depth_resnet:256`、`proprio_obs:18`及共享特权Critic30，共1328维；特征沿用逐维标准化。Actor白名单只读取前1298维对应模态，物体真值/Critic、标签/接触比例不参与动作。只缓存当前控制帧，不堆叠历史；重复读取不更新、局部reset只替换对应lane，渲染预热不推进历史或控制步。

训练、续跑、smoke及评测复用公共入口，不依赖遮挡预测器；公共运行代码只新增方法查找项和精确源码迁移。场景、奖励、动作、Critic和PPO更新参数保持当前v3设置，aux_enable=false；训练X=[0.515,0.640] m、Y=[−0.1192,0.1326] m、最多150控制步，默认128环境、200000向量步、seed42。新策略必须从头训练，旧任务/权重/标签保留，跨方法策略拒绝。比较原VTP时同时改变时序和辅助监督，不能当作仅拼接算子的单因素消融。

```bash
# CPU定向检查，不启动Isaac/GPU。
python -m unittest discover -s source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_concat/tests -p 'test_offline.py' -q

# 用户运行的最小相机/终止smoke与短训练。
python scripts/paper_grasping/smoke.py --task TacEx-Paper-VTPConcat-Full-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --steps 155
python scripts/paper_grasping/train.py --task TacEx-Paper-VTPConcat-Full-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --timesteps 256 --seed 42

# 正式训练；Downsample32或其他物体只替换任务名，无需准备遮挡预测器。
python scripts/paper_grasping/train.py --task TacEx-Paper-VTPConcat-Full-Drawer-Occlusion-Cuboid-v3 --num_envs 128 --timesteps 200000 --seed 42

# 续跑：保持原训练seed/环境数，目标总步数大于checkpoint已完成步数。
python scripts/paper_grasping/train.py --task TacEx-Paper-VTPConcat-Full-Drawer-Occlusion-Cuboid-v3 --checkpoint /path/to/run/checkpoints/agent_100000.pt --timesteps 200000

# 1300点评测；Cuboid可复用现有遮挡标签并记录轨迹。
python scripts/paper_grasping/evaluate_grid.py --task TacEx-Paper-VTPConcat-Full-Drawer-Occlusion-Cuboid-v3 --checkpoint /path/to/run/checkpoints/agent_200000.pt --num_envs 128 --seed 42 --record_trajectories --occlusion_grid logs/paper_grasping/occlusion/Cuboid-v3_grid1300_20261111_072215_batch32/grid1300.csv
```

smoke通过标准：输出`smoke passed`，第三视角与四触觉图像有效、1328维观测/奖励/动作有限，当前帧重复读取一致，150步及成功保持5步终止检查通过。短训练须生成`agent_256.pt`且无预测器依赖。正式评测须每轮1300唯一点、`complete=true`、终止快照/轨迹一致；匹配标签输出五档/10%细分和Wilson区间，其他物体无匹配标签可省略分桶参数。代理未启动Isaac/训练/实际评测。

指定失败位置观察（2026-12-03）：同一Cuboid Downsample32 seed42权重的`repeat5_20261126_114851_r1…r5`中48点五次均150步超时，坐标/原lane/初始遮挡和来源记录保存在`logs/paper_grasping/diagnostics/vtpconcat_cuboid_seed42_fail5_20261203/cases.csv`与`cases.json`；只适用于该权重及这五次记录，不表示任意后续运行必失败。
独立入口`scripts/diagnostics/play_paper_positions.py`读取该JSON并核对checkpoint SHA256，沿用`restored_cfg/build_agent/assert_scene`及冻结scaler/均值动作，在首次reset前替换位置队列，观测/动作/奖励/成功/物理不变；脚本位于原Paper源码身份范围外，旧权重无需重训。坐标为env-local世界轴，物体初始中心Z沿用Cuboid的0.0598m。
CPU列点：`python scripts/diagnostics/play_paper_positions.py --cases logs/paper_grasping/diagnostics/vtpconcat_cuboid_seed42_fail5_20261203/cases.json --list`；用Isaac环境加`--check`可校验原源码与权重。GUI单点：`conda run --no-capture-output -n isaaclab_2.1.1 python scripts/diagnostics/play_paper_positions.py --cases logs/paper_grasping/diagnostics/vtpconcat_cuboid_seed42_fail5_20261203/cases.json --grid_indices 199 --num_envs 1 --step_delay 0.05 --gui --enable_cameras`。
省略`--grid_indices`按顺序循环48点；可传多个编号及`--repeat_each 3`，`--steps 0`默认持续到关闭窗口。仅打印开始位置和结束success/reason/steps/max_height，不生成正式网格成功率；原reset_seed仅保留调度标识，不额外逐局重置RNG。历史为128环境，单环境位置lane与渲染条件改变，受ISSUE-020限制不能保证成败或逐帧一致；GUI未运行，用户应确认grid199的XY=(0.530,0.125)m、每局≤150步且自动在所选位置重置。

2026-12-03用户实际单环境GUI日志中grid199连续三局成功（117/102/98步）；不能将上述48点称为脱离评测条件的“必失败位置”。新增`--source_schedule`模式，只允许一个目标且保持原环境数/每点单次，校验首个来源summary/schedule哈希及完整队列身份，保留原lane和前序trial；grid199位于env71，先执行grid71再199，视口相对env71的origin定位，目标完成即退出，不循环也不产出正式成功率。
原调度观察命令：`conda run --no-capture-output -n isaaclab_2.1.1 python scripts/diagnostics/play_paper_positions.py --cases logs/paper_grasping/diagnostics/vtpconcat_cuboid_seed42_fail5_20261203/cases.json --source_schedule --grid_indices 199 --num_envs 128 --step_delay 0.05 --gui --enable_cameras`；`--list`/`--check`可先CPU核对watch_env和predecessors。仍创建128环境并保留其他lane的运行，不能只用128份grid199替代完整调度。
10项CPU小检查验证完整队列/前序/lane、环境数与单目标限制、来源篡改及旧模式循环；源码和checkpoint CPU校验通过。GUI未运行，用户应先看到env71/grid71，再看到grid199及其结束结果后退出；视口跟随不改Actor相机/触觉输入，GUI/headless、渲染及已知跨启动分化仍使历史成败一致性待确认。

2026-12-03用户原调度GUI实际确认grid199超时（150步、max_height=0.06260m），128环境卡顿时可改用独立`scripts/diagnostics/view_paper_trajectory.py`：只生成单场景机器人/物体/抽屉，无Actor或图像传感器，默认CPU写入记录的关节和物体姿态，`forward/render`刷新运动学与视口，不调用物理step；暂停、逐帧、进度条、速度与Oblique/Side/Top视角在“Recorded paper trajectory”窗口中操作。
命令：`conda run --no-capture-output -n isaaclab_2.1.1 python scripts/diagnostics/view_paper_trajectory.py --run logs/paper_grasping/evaluation/TacEx-Paper-VTPConcat-Downsample32-Drawer-Occlusion-Cuboid-v3/2026-11-16_12-58-48_564276 --grid_index 199 --device cpu --speed 0.2 --start_paused`；不要加`--enable_cameras`，窗口默认开启。默认循环，速度0.2为五倍慢放；`--check`只做CPU记录校验，不启动Isaac。
播放器核对完整manifest/index/schema/NPZ哈希及选中记录身份/终止状态，再校验原checkpoint与场景资产；按关节名映射9维关节、env-local世界轴米和wxyz姿态迁到单场景，包含初帧+150个自动reset前post帧，运行时TCP误差>2mm拒绝显示。已存记录来自11月16日另一轮同权重失败，缺图像/触觉记录，不能称为刚才那一局或新的物理/成功率验证；8项CPU检查及真实记录验证通过，GUI与显存尚未测，仍有单视口显存开销。

2026-12-07新增独立多记录入口`scripts/diagnostics/view_paper_failure_cases.py`：读取位置分析JSON的全部来源，核对summary/trials/schedule哈希并从CSV重新计算全失败交集；原VTP Cuboid Downsample32的12次（seed42 checkpoint 7次、seed43 checkpoint 5次）共同失败grid为45/48/49/102。只有E01/E02具有完整历史轨迹，界面按位置优先排列两次seed42记录，共8条150步超时轨迹，不冒充其他10次的行为。

```bash
conda run --no-capture-output -n isaaclab_2.1.1 \
  python scripts/diagnostics/view_paper_failure_cases.py \
  --analysis logs/paper_grasping/diagnostics/vtp_cuboid_12eval_positions_20261207/analysis.json \
  --device cpu --speed 0.2
```

启动后自动五倍慢放、默认顺序播放8条记录并在最后停止。按钮`E01/45`等可直接选择，手动切换会暂停；支持Play/Pause、前后一步、进度条、速度与执行后状态勾选。`Third-person camera | RE-RENDERED replay`为当前单场景的实时第三视角：恢复原相机offset/wxyz轴约定、焦距/光圈等配置，固定224×224视口，可放大窗口；主视口可自由观察，两者均由记录姿态驱动，不重新推理或积分物理。仅创建USD相机，不创建TiledCamera、RGB/触觉传感器或图像保存任务；不要传`--enable_cameras`或`--headless`。图像用于用户接受的肉眼几何/时序分析，不保证等于历史policy RGB。

默认第t项显示明确的`before[t]`及同一步policy mean/processed command，`Show result of selected action`切到`after[t]`但保留该动作说明；终止项只显示最后执行后状态，不伪造新决策。动作按记录的机器人基座系dx/dy/dz/dyaw和夹爪显示，夹爪负闭/正开；保留按关节名映射、来源/场景检查与2mm TCP FK拒绝阈值。`--grid_indices 49`只看该点两次记录，`--evaluation_ids E02`只看第二次，`--start_paused`从首帧暂停；`--list`仅列出来源，`--check`核验所选NPZ，不启动Isaac。11项新增/8项旧播放器CPU检查及8条真实记录校验通过；GUI/双视口与运行时FK尚未实测，通过标准为两个视口姿态同步、切换8条记录不启动新环境、末帧保留超时状态、动作和执行前后帧对应正确。

后续GUI验收（2026-12-07）：Isaac Lab2.1.1实际转换函数位于`isaaclab.utils.math`，首次启动因错误导入进入关闭流程，该版本STOP回调等待PLAY导致黑屏；已修正导入并在`app.close()`前清理SimulationContext，错误会先打印。新增`--render_frames 3`可限制显示刷新后退出（0保持窗口），单记录CPU场景/第三视角/运行时FK与3次渲染通过、约21.4秒正常退出，采样总显存峰值3659MiB；12项当前离线检查通过。该检查覆盖启动与退出，未等同于全部8条轨迹全程的GUI验收，日志在`logs/paper_grasping/diagnostics/paper_failure_viewer_startup_20261207_h8a1mx_q/`。

回放列表补充（2026-12-07）：按用户要求，不增加新模式或按钮；`scripts/diagnostics/paper_replay_extra_recordings.json`仅向上述VTP列表追加已保存的VTPConcat grid102成功轨迹（73步），原8条VTP失败记录保留，默认9条。原命令追加`--grid_indices 102`即显示E01/102、E02/102两条150步失败与VTPConcat/102一条73步成功；仍使用现有按钮切换，进度条随所选记录长度调整。该参考轨迹不进入VTP的12次统计，保持独立task/checkpoint/来源核验，仅在scene_hash/关节/尺度/dt/奖励协议一致时复用显示场景；显式`--evaluation_ids`仍只筛选原分析来源。14项离线检查、3条102/默认9条真实记录校验通过，新增记录的GUI切换未复验。

回放目录浏览（2026-12-08）：同一`view_paper_failure_cases.py`省略`--analysis`后，通过`paper_replay_catalog.py`扫描完整原始policy评测；`--batch`筛目录前缀、`--policies`筛方法名或task id、`--training_seeds`筛训练种子，或用`--runs`指定目录。仅合并场景/相机/关节/尺度/dt/奖励与成功协议一致的记录；其他场景提示单独打开，明确指定的不兼容run拒绝混播。GUI的Policy下拉含训练seed和checkpoint摘要，Evaluation下拉选择具体评测，Grid index输入配合Go及前后位置按钮切换；切换策略/评测保留点号，不存在的点显示错误且保持原记录。成功和失败均可查看，`--start_grid`仅指定初始点，`--grid_indices`限制可浏览点；默认浏览全部位置、单条播完停止，可勾选原自动切换/循环选项。NPZ按需校验加载，最多缓存4条；旧`--analysis`命令、来源交集及附加102参考不变。

```bash
# 四种seed42策略、各五次评测；从WeightedConcat grid1245暂停开始，仍可浏览全部1300点。
conda run --no-capture-output -n isaaclab_2.1.1 \
  python scripts/diagnostics/view_paper_failure_cases.py \
  --batch repeat5_traj_20261207_195915 \
  --policies VTP-WeightedConcat VTP VTPConcat VTLegacy \
  --training_seeds 42 --start_grid 1245 --device cpu --speed 0.2 --start_paused
# 不启动Isaac：核验三个代表位置的60条实际记录（四种方法×五次评测×三个点）。
python scripts/diagnostics/view_paper_failure_cases.py \
  --batch repeat5_traj_20261207_195915 --training_seeds 42 \
  --policies VTP-WeightedConcat VTP VTPConcat VTLegacy \
  --grid_indices 1245 1258 1296 --check
```

移除`--training_seeds 42`可浏览本批全部7个checkpoint/35次评测/45500条轨迹索引；`--list`不读取NPZ，未限制位置时按run列出目录，`--check`在目录模式要求显式点号以限制CPU工作量。21项离线检查、上述60条真实记录和旧模式9条记录核验通过；GUI本次未运行，验收时切换VTP/WeightedConcat及r1…r5应保留1245，改1258/1296应显示对应成功/超时与动作，成功短轨迹进度条随长度更新，两视口同步且只创建一个显示场景；第三视角仍为已接受的重渲染画面。

实时闭环交互（2026-12-03）：`play_paper_positions.py`原本就每步使用当前观测/冻结scaler重新计算均值动作并推进物理；需要实时而非记录姿态回放时使用该入口，新增`--interactive --start_paused`可在“Live paper policy controls”窗口Run/Pause、One control step、调整墙钟间隔及Oblique/Side/Top视角，并显示决策前grid/步数/物体位置和归一化裁剪命令。
单环境命令：`conda run --no-capture-output -n isaaclab_2.1.1 python scripts/diagnostics/play_paper_positions.py --cases logs/paper_grasping/diagnostics/vtpconcat_cuboid_seed42_fail5_20261203/cases.json --grid_indices 199 --num_envs 1 --step_delay 0.1 --interactive --start_paused --gui --enable_cameras`；使用该控制窗口的暂停键，不操作Isaac时间轴暂停。每局成功/150步超时仍自动reset循环，闭窗退出；原调度模式仍需原环境数，并在目标完成后退出。
暂停/间隔等待时只render以响应界面，不调用Actor、编码器或物理step；单步执行原一次闭环transition，不改dt、动作尺度或成功规则。实时VTP保留视觉/触觉相机与编码器，显存高于纯姿态查看；单环境与额外render均不能保证历史成败一致。14项CPU小检查和语法通过，GUI/暂停计数/单步/显存待用户实测，未改变训练或checkpoint兼容性。

#### 18.12 原VTP逐决策α记录

公共`evaluate_grid.py`/`evaluate_800.py`新增可选`--record_alpha`，仅支持原VTP（`modality=VTP, policy_variant=default`）。`alpha_recording.py`读取实际产生本步均值动作的同次输出，不重新调用Actor或更新scaler；独立于`--record_trajectories`，可同时使用。网络、观测、动作、奖励和PPO均不变，旧策略和遮挡预测器经精确源码迁移恢复，无需重训。

`alpha_steps.csv`逐环境、逐trial、逐控制步记录α、1−α、遮挡预测、left/right/left_down/right_down图像接触比例及决策前物体高度；首个决策时间为0，episode_step从1起，包含终止动作。`alpha_trials.csv`与既有终止快照连接，包含位置、初始遮挡率、成败、步数及α均值/极值/首末值/标准差/≥0.9和≤0.1比例；`alpha_summary.json`区分按帧与按trial等权平均，`alpha_schema.json`保存定义与来源。提前reset、并行尾批和多轮均按trial ID隔离；未完成、帧数不符、非法概率或缺失诊断拒绝标记完整。

α是`alpha*tactile+(1-alpha)*tactile_cross`中的纯触觉系数，不是视觉权重或遮挡率。接触比例来自图像且非目标物体专属；Actor遮挡预测不是实时遮挡真值。诊断只作观察，不把标签反馈给Actor或根据评测结果调整门控。

```bash
python scripts/paper_grasping/evaluate_grid.py --task TacEx-Paper-VTP-Downsample32-Drawer-Occlusion-Cuboid-v3 --checkpoint /path/to/run/checkpoints/agent_200000.pt --num_envs 128 --seed 42 --record_alpha --record_trajectories --occlusion_grid logs/paper_grasping/occlusion/Cuboid-v3_grid1300_20261111_072215_batch32/grid1300.csv
```

通过标准：1300个唯一trial、`complete=true`，每trial的α行数=episode_steps=轨迹帧数，α与1−α均有限且和为1；初始位置和成败与不记录诊断的同checkpoint评测对照。CPU检查覆盖同次真实agent输出、无额外前向/RNG/scaler变化、并行reset/尾批/多轮及未知源码漂移拒绝。

#### 18.13 VTLegacy：旧普通VT结构的当前协议对照

`paper_grasping/methods/vt_legacy/`独立保存Actor、当前帧缓存、配置、延迟注册、PPO YAML及CPU测试。六个任务为`TacEx-Paper-VTLegacy-{Full|Downsample32}-Drawer-Occlusion-{Cube|Cuboid|Cylinder}-v3`，`policy_variant=vt_legacy`。训练、续跑、smoke和评测均复用公共入口，产物按任务名分开保存。

冻结视觉全局256维、四路触觉各256维、本体18维和共享Critic30维组成1328维观测。四路触觉按left/right/left_down/right_down拼接1024维，独立Linear(1024,256)→ELU后，按视觉256/触觉256/本体18拼接530维，输入512→256→128→64/ELU MLP和五维高斯动作头。无LayerNorm、视觉投影、GRU、注意力、α、辅助损失或XY预测器；Actor只读取声明的感知/本体白名单，缓存每控制步更新一次并隔离局部reset，返回观测快照。

此方法只迁移历史普通VT网络，不恢复旧训练奖励、60 mm成功高度或历史checkpoint。共享当前X=[0.515,0.640] m、Y=[−0.1192,0.1326] m、最多150步、35 mm连续保持5步成功终止、接近2.5/抬升2.5/一次性成功1000三项奖励，无接触奖励。默认128环境、200000向量步、seed42，保持共同Critic/PPO超参；显式复用冻结编码器产物保证与已有两组权重对齐。新策略从头训练，精确源码迁移保留所有已有任务/标签，禁止跨方法策略加载。

```bash
# 专用CPU检查，不启动Isaac/GPU。
python -m unittest discover -s source/tacex_tasks/tacex_tasks/paper_grasping/methods/vt_legacy/tests -p 'test_offline.py' -q

# 用户执行相机/终止smoke，以及小规模短训练。
python scripts/paper_grasping/smoke.py --task TacEx-Paper-VTLegacy-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --steps 155
python scripts/paper_grasping/train.py --task TacEx-Paper-VTLegacy-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --timesteps 256 --seed 42

# 正式训练，复用已存在的VTP冻结编码器；Full只替换任务名中的Downsample32。
python scripts/paper_grasping/train.py --task TacEx-Paper-VTLegacy-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 128 --timesteps 200000 --seed 42 --encoder_artifact logs/paper_grasping/training/TacEx-Paper-VTP-Full-Drawer-Occlusion-Cuboid-v3/2026-11-12_10-54-14_643028/params/encoders.pt

# 续跑保持原训练seed/环境数，目标步数超过已完成步数。
python scripts/paper_grasping/train.py --task TacEx-Paper-VTLegacy-Downsample32-Drawer-Occlusion-Cuboid-v3 --checkpoint /path/to/run/checkpoints/agent_100000.pt --timesteps 200000

# 1300点固定网格评测，可记录轨迹；该网络没有α，不使用--record_alpha。
python scripts/paper_grasping/evaluate_grid.py --task TacEx-Paper-VTLegacy-Downsample32-Drawer-Occlusion-Cuboid-v3 --checkpoint /path/to/run/checkpoints/agent_200000.pt --num_envs 128 --seed 42 --record_trajectories --occlusion_grid logs/paper_grasping/occlusion/Cuboid-v3_grid1300_20261111_072215_batch32/grid1300.csv
```

smoke通过标准：RGB与四触觉图像有效、1328维观测和五维动作有限、重复读取不推进缓存，150步超时/成功保持5步终止检查通过。短训练须生成`agent_256.pt`且PPO损失有限、无预测器依赖；正式评测须`complete=true`且1300唯一点、终止快照与轨迹一致。代理只运行CPU检查，未启动Isaac或训练；跨方法约1个百分点差异还须考虑ISSUE-020的重复运行可复现性，以及不同训练种子的波动。

#### 18.14 ReliabilityGate / ReliabilityCross：可靠性门控对照

两种方法分别放在`methods/reliability_gate/`和`methods/reliability_cross/`，复用公共训练、续跑、smoke和评测入口；后者继承前者的GRU/门控实现，只增加空间注意力。注册`TacEx-Paper-{ReliabilityGate|ReliabilityCross}-{Full|Downsample32}-Drawer-Occlusion-{Cube|Cuboid|Cylinder}-v3`共12任务，配置类独立可序列化、`policy_variant`分别为`reliability_gate`和`reliability_cross`。

- 两组均使用冻结视觉/触觉编码器；四路触觉顺序left/right/left_down/right_down，各10×256→两层GRU(hidden64)→128，纯触觉拼接512→256。视觉全局256和触觉256末端分别LayerNorm，缩放后不再对单支归一化，拼接`[(1−α)V,αT,P18]`为530维，动作MLP256→128→64→5。
- `c_t=any(四路深度接触面积≥0.01)×sigmoid(MLP(T256,P18,面积4))`；`α=c_t×sigmoid(b+softplus(k)×视觉遮挡预测)`。视觉遮挡头256→128→1/Sigmoid以现有XY预测器伪标签做MSE，权重1；标签只参与训练损失，c_t不读取视觉或标签。深度来自毫米单位height_map，压入量clip(surface−depth,0,gel)，像素>0.05 mm计接触。异常深度报错，接触并非目标物体专属。
- Gate观测为视觉256、四路历史10240、原始深度面积4、本体18、Critic30、原始辅助标签1，共10549维。Cross额外保留49×256=12544维行优先空间特征，共23093维；冻结骨干的空间均值作为独立全局视觉特征，空间/全局分别经过状态标准化。4个触觉Q对49视觉KV做256维/4头/dropout0注意力，学习位置及传感器编码，`U=Q+(1−α)Attention`，`U'=U+FFN(LN(U))`后四路展平1024→256并替换最终触觉分支。固定α=1时视觉注入和直接通路都关闭；真实门控本身仍读取视觉遮挡预测。
- 历史每控制步更新一次、reset首帧填满10帧、局部reset隔离、预热/重复读取不推进，观测返回快照。场景/动作/三项奖励/Critic/PPO/150步/1300点不变；默认128环境/200000向量步/seed42。仅一个rollout观测缓冲约659.3 MiB/1443.3 MiB，实际总显存需短训练确认。新策略从头训练，训练/续跑保存恢复匹配预测器与编码器；精确源码迁移保留旧checkpoint和标签，拒绝跨方法加载及未知漂移。
- `--record_alpha`复用同次Actor决策输出并按trial记录，方法schema将`cross_weight`明确解释为视觉系数1−α、接触比例为深度压入面积；原VTP记录语义不变。训练记录遮挡MSE、c_t、深度接触可用比例和视觉权重。α仅为特征通路系数；遮挡预测不等于动态视觉可靠性，c_t未经可靠性标定，不据权重曲线证明触觉主导。当前没有增加视觉随机退化训练或新的场景随机化。

```bash
# 相机/接触/历史/150步终止检查；Cross检查将任务名替换为ReliabilityCross。
python scripts/paper_grasping/smoke.py --task TacEx-Paper-ReliabilityGate-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --steps 155

# 小规模训练检查；训练需要对应物体、当前场景的预测器。
python scripts/paper_grasping/train.py --task TacEx-Paper-ReliabilityGate-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --timesteps 256 --seed 42 --occlusion_predictor logs/paper_grasping/occlusion/Cuboid_v3/predictor.pt

# 正式训练，显式复用前面实验的编码器；两组使用相同预测器与编码器。
python scripts/paper_grasping/train.py --task TacEx-Paper-ReliabilityGate-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 128 --timesteps 200000 --seed 42 --occlusion_predictor logs/paper_grasping/occlusion/Cuboid_v3/predictor.pt --encoder_artifact logs/paper_grasping/training/TacEx-Paper-VTP-Full-Drawer-Occlusion-Cuboid-v3/2026-11-12_10-54-14_643028/params/encoders.pt
python scripts/paper_grasping/train.py --task TacEx-Paper-ReliabilityCross-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 128 --timesteps 200000 --seed 42 --occlusion_predictor logs/paper_grasping/occlusion/Cuboid_v3/predictor.pt --encoder_artifact logs/paper_grasping/training/TacEx-Paper-VTP-Full-Drawer-Occlusion-Cuboid-v3/2026-11-12_10-54-14_643028/params/encoders.pt

# 续跑不再传编码器/预测器，保持原环境数/seed；替换checkpoint，目标步数须大于已完成步数。
python scripts/paper_grasping/train.py --task TacEx-Paper-ReliabilityGate-Downsample32-Drawer-Occlusion-Cuboid-v3 --checkpoint /path/to/run/checkpoints/agent_100000.pt --timesteps 200000

# 1300点评测，记录轨迹、α及初始遮挡分桶；Cross替换任务名和它自己的checkpoint。
python scripts/paper_grasping/evaluate_grid.py --task TacEx-Paper-ReliabilityGate-Downsample32-Drawer-Occlusion-Cuboid-v3 --checkpoint /path/to/run/checkpoints/agent_200000.pt --num_envs 128 --seed 42 --record_trajectories --record_alpha --occlusion_grid logs/paper_grasping/occlusion/Cuboid-v3_grid1300_20261111_072215_batch32/grid1300.csv
```

Full只替换任务名中的Downsample32；Cube/Cylinder需先准备匹配预测器，不能使用Cuboid预测器。smoke通过标准：RGB/四路深度有效、10549或23093维观测和动作有限、面积与深度公式一致、重复读取不推进历史、150步超时和连续5步成功终止检查通过。短训练须生成`agent_256.pt`、PPO/MSE有限且记录门控指标；正式评测须`complete=true`且1300唯一位置/轨迹/α帧数一致。代理仅执行CPU检查，Isaac相机/接触阈值有效性、显存和正式训练待用户运行；仍须关注ISSUE-020的评测重复性。

#### 18.15 GelFusion-QKNorm：实际Q/K归一化的独立对照

新增`methods/gelfusion_qknorm/`独立Actor、配置、注册、YAML和CPU测试，任务名为`TacEx-Paper-GelFusion-QKNorm-{Full|Downsample32}-Drawer-Occlusion-{Cube|Cuboid|Cylinder}-v3`，`policy_variant=gelfusion_qknorm`；新增六任务后方法任务48个、全注册120个。复用原GelFusion两帧观测状态：视觉512、四触觉各512、动态统计8、本体18和Critic30，共2616维；Actor输入538维、四头和五维高斯动作与原方法相同，网络参数布局与初始化顺序一致。

仅改变注意力分数：先计算各头实际Q/K/V（每头64维），对Q/K沿头维做FP32 L2归一化，epsilon=1e-6，然后计算`softmax(2*q_unit@k_unit.T)`；不再除sqrt(64)，固定乘数2不参与学习。每个分数在[-2,2]，当前五路完整上下文的最大单路权重不超过`1/(1+4*exp(-4))≈0.9317`；原输入LayerNorm/线性投影/ELU、V/输出投影、视觉直连与MLP均保留。此为尺度受控的PPO比较，未引入接触门控、额外监督或原文Diffusion Policy。

PPO超参与原GelFusion YAML一致，默认128环境、200000向量步、seed42；共用物理、三项奖励、35 mm保持5步成功终止、150步和1300点网格。新任务从头训练，无需遮挡预测器，可显式复用已有冻结编码器。旧任务/策略通过精确来源迁移保留，跨方法策略加载拒绝；仅原始Q/K范数增长不再意味着分数增长，成功率改善仍待训练验证。

训练记录`Policy / qknorm_entropy`、`qknorm_max_weight`、`qknorm_saturation_99`、`qknorm_logit_abs_mean`、`qknorm_raw_q_rms`/`raw_k_rms`以及四头各自熵/最大权重，均为更新minibatch上的诊断汇总，不是单独的在线评测；无需开启辅助损失，短训练最后一次更新亦写盘。Actor返回的注意力权重只供诊断，熵增加或饱和比例为0不代表策略已经学会抓取。

```bash
# CPU检查，不启动Isaac或GPU。
python -m unittest discover -s source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion_qknorm/tests -p 'test_offline.py' -q

# 用户执行相机/历史/150步终止检查，以及小规模短训练。
python scripts/paper_grasping/smoke.py --task TacEx-Paper-GelFusion-QKNorm-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --steps 155
python scripts/paper_grasping/train.py --task TacEx-Paper-GelFusion-QKNorm-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --timesteps 256 --seed 42

# 正式训练；复用当前GelFusion对照使用的同一份编码器。
python scripts/paper_grasping/train.py --task TacEx-Paper-GelFusion-QKNorm-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 128 --timesteps 200000 --seed 42 --reward_log_interval 200 --encoder_artifact logs/paper_grasping/training/TacEx-Paper-VTP-Full-Drawer-Occlusion-Cuboid-v3/2026-11-12_10-54-14_643028/params/encoders.pt
```

已通过27项CPU检查和11个已有run的来源/Actor权重加载检查；Isaac/训练未运行。用户smoke须得到有效四触觉/视觉观测、有限五维动作和150步/成功终止通过；短训练须生成`agent_256.pt`，指标有限且`qknorm_saturation_99=0`、`qknorm_max_weight≤0.932`。正式评测沿用`evaluate_grid.py`并指定新任务自己的checkpoint，需`complete=true`和1300唯一点；Full替换任务名中的Downsample32即可。

#### 18.16 VTT-QKNorm：Cuboid Downsample32 独立对照

- `TacEx-Paper-VTT-QKNorm-Downsample32-Drawer-Occlusion-Cuboid-v3` 由 `methods/vtt_qknorm/` 注册。沿用 VTT 的 13618 维观测、306 维动作 MLP 输入、五维动作、冻结编码器、接触与对齐损失、Critic/PPO、三项奖励和 150 步/1300 点协议。
- 六层八头均在实际 Q/K 投影后沿每头 48 维用 FP32 做 L2 归一化（`eps=1e-6`），SDPA 固定用 `2*cos(Q,K)`，V 和输出投影沿用原实现。55 个 token 的任一单项注意力权重上界约 0.503。
- 新任务从头训练，默认 128 环境、200000 向量步、seed 42，无需遮挡预测器。原 VTT checkpoint 和同场景遮挡标签经精确来源迁移可继续使用，checkpoint 按任务隔离。评测沿用 `evaluate_grid.py` 并指定新任务 checkpoint。
- 短训练可运行 `python scripts/paper_grasping/train.py --task TacEx-Paper-VTT-QKNorm-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --timesteps 256 --seed 42`。应生成 `agent_256.pt`，最后一层抽样诊断满足 `Policy / qknorm_saturation_99=0`、`qknorm_max_weight≤0.504`，两项辅助损失有限。Isaac 和正式训练结果待验证。

#### 18.17 VTT-QKNorm-Dim256

- `TacEx-Paper-VTT-QKNorm-Dim256-Downsample32-Drawer-Occlusion-Cuboid-v3` 复用上述协议。49 个 256 维视觉 token 和 4 个 256 维触觉 token 直接拼上 256 维的 alignment、contact 与位置嵌入。六层八头，每头 32 维，FFN 中间维度为 1024。
- 输出 `[B, 55, 256]`，每 token 压缩到 32 维，再聚合到 288 维，与 18 维本体状态拼接后预测五维动作。辅助头读取各自的 256 维 token。新任务使用独立 YAML 和 checkpoint，加入无接触门控消融时 v3 共 69 个任务，含历史共 123 个；后续新增见 18.18。

#### 18.18 ReTac-ACT 融合公式的 PPO 适配

`methods/retac/`实现 Ruan 等（2026）第 III-C 节公式(1)–(3)：两组独立八头注意力同时读取原始 V/T，`Vtilde=LN(V+MHA(V,T,T))`、`Ttilde=LN(T+MHA(T,V,V))`；三层本体门控 `α=sigmoid(g(P)/max(τg,0.1))`，温度可学习且初始为1。互补融合为 `Vstar=(1−α)V+αVtilde`、`Tstar=αT+(1−α)Ttilde`。α控制原始/增强表示的混合，在端点也不会屏蔽整个视觉或触觉模态，不能解释成实际触觉贡献百分比。

六个独立任务为 `TacEx-Paper-ReTac-{Full|Downsample32}-Drawer-Occlusion-{Cube|Cuboid|Cylinder}-v3`，`policy_variant=retac`。沿用当前冻结编码器：单相机49×256视觉空间特征、四路各256当前触觉特征、本体18和Critic30，共13616维，无历史/接触/遮挡标签。可学习投影、视觉位置和传感器嵌入得到512维token，融合后分别均值池化，拼接本体为1042维，经256→128→64→5高斯动作头；门控隐藏宽度128/64及池化是适配选择。新增ReTac时 v3 共75个、方法57个、含历史共129个任务；后续独立对照见18.19。

范围仅复现上述融合公式；论文的三相机、196触觉空间token、可训练专用CNN、TacRecon、InfoNCE、四层动作Transformer、CVAE和100步ACT动作块均未纳入。共享现有PPO、五维动作`[dx,dy,dz,dyaw,gripper]`、物理/坐标系、接近2.5/抬升2.5/成功一次性1000、连续5步成功与150步上限、1300点协议。新策略需从头训练，可用`--encoder_artifact`复用已有编码器；无需遮挡预测器。已有方法/checkpoint通过精确来源迁移保留，禁止跨方法加载。

```bash
# CPU定向检查，不启动Isaac
python -m unittest discover -s source/tacex_tasks/tacex_tasks/paper_grasping/methods/retac/tests -p test_offline.py -q
# 用户运行：相机/观测/reset/成功/timeout smoke
python scripts/paper_grasping/smoke.py --task TacEx-Paper-ReTac-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --steps 155
# 用户运行：PPO短训练
python scripts/paper_grasping/train.py --task TacEx-Paper-ReTac-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --timesteps 256 --seed 42
# 正式训练；编码器复用时另加 --encoder_artifact <已有run>/params/encoders.pt
python scripts/paper_grasping/train.py --task TacEx-Paper-ReTac-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 128 --timesteps 200000 --seed 42
```

smoke通过标准为`smoke passed`、13616维有限观测、五维有限动作、局部reset/150步timeout及成功终止检查通过；短训练须生成`agent_256.pt`，损失与`Policy / retac_alpha`有限、`Policy / retac_temperature≥0.1`。产物保存在`logs/paper_grasping/training/<task>/<run>/{params,checkpoints}`；评测复用`evaluate_grid.py`及该任务checkpoint，应得到`complete=true`和1300唯一点。专用α/温度诊断不依赖辅助损失，按需可返回两向注意力；`--record_alpha`不支持本方法，避免沿用旧门控/接触语义。Isaac运行、128环境显存及训练效果待用户验证。

#### 18.19 VTPPerSensor3Frame：四路触觉各自三帧压缩再拼接

新增独立 `TacEx-Paper-VTPPerSensor3Frame-Downsample32-Drawer-Occlusion-Cuboid-v3`，方法目录为 `methods/vtp_per_sensor_3frame/`，`policy_variant=vtp_per_sensor_3frame`。按用户选择沿用 NoGate 的三帧视觉，而不是单帧视觉。复用同一三帧缓存、编码器、深度诊断和3889维观测；历史固定 oldest→newest、reset用首帧填满、同一步不重复推进，局部reset不会带入旧episode历史。新增时v3任务76个、方法58个、含历史130个；后续分组门控实验见18.20。

```text
三帧视觉 3×256=768 ── LayerNorm(768)→Linear(768,256)→ELU ── 256
左侧三帧     768 ── 独立的同结构投影 ── 256
右侧三帧     768 ── 独立的同结构投影 ── 256
左下三帧     768 ── 独立的同结构投影 ── 256
右下三帧     768 ── 独立的同结构投影 ── 256
                                        拼接本体18 → 1298 → 256→128→64→5
```

四路触觉参数不共享，每个投影只读取自身三帧；传感器顺序固定为left/right/left_down/right_down。本体在五路投影之后拼接，四个触觉256维块不再先合并成一个256维摘要。无GRU、注意力、接触门控或辅助损失，观测中的`tactile_gate`仅诊断且不影响动作。视觉投影结构和同seed初始化与NoGate一致；两者都使用冻结全局触觉特征，本实验不恢复胶面内部二维空间布局，也不是只改变网络宽度的纯容量对照。

可训练Actor共1366026参数，原NoGate为1168650；观测key/维度、五维动作`[dx,dy,dz,dyaw,gripper]`、Critic/PPO、物理/坐标系、接近2.5/抬升2.5/成功一次性1000、连续5步成功、150步上限及1300点协议一致。新策略从头训练，复用NoGate的`params/encoders.pt`；旧策略不可跨方法加载。精确来源迁移保留已有方法/旧checkpoint和遮挡标签的校验，不放宽未知源码变更。

```bash
# CPU定向检查，不启动Isaac
python -m unittest discover -s source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_per_sensor_3frame/tests -p test_offline.py -q
# 用户运行：相机/观测/reset/成功/timeout smoke
python scripts/paper_grasping/smoke.py --task TacEx-Paper-VTPPerSensor3Frame-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --steps 155
# 用户运行：短训练，应生成agent_256.pt且损失有限
python scripts/paper_grasping/train.py --task TacEx-Paper-VTPPerSensor3Frame-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --timesteps 256 --seed 42
# 正式训练，复用NoGate编码器
python scripts/paper_grasping/train.py --task TacEx-Paper-VTPPerSensor3Frame-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 128 --timesteps 200000 --seed 42 --encoder_artifact logs/paper_grasping/training/TacEx-Paper-VisuotactileRL-NoGate-Downsample32-Drawer-Occlusion-Cuboid-v3/2026-11-23_18-56-06_868886/params/encoders.pt
```

已通过8项新方法CPU检查及8项相关注册/物理回归，覆盖传感器分支隔离、三帧梯度/顺序、首帧填充/局部reset、实际环境观测接口、PPO更新、保存恢复与跨方法拒绝。Isaac、显存和训练效果未运行。smoke通过标准为`smoke passed`、3889维有限观测、五维有限动作及150步/成功终止检查通过；产物按新任务隔离在`logs/paper_grasping/training/<task>/<run>/`。正式评测复用`evaluate_grid.py`及新任务自身checkpoint，需`complete=true`和1300唯一点；不支持`--record_alpha`。

#### 18.20 GroupedTactileGate：下侧/内侧分组自注意力与互补接触门控

新增单独的 `TacEx-Paper-GroupedTactileGate-Downsample32-Drawer-Occlusion-Cuboid-v3`，目录为`methods/grouped_tactile_gate/`、`policy_variant=grouped_tactile_gate`。当前帧视觉256、四路各256触觉、本体18、四路深度接触面积4、遮挡辅助标签1和Critic30，共1333维；不使用图像历史。原冻结编码器和逐维运行标准化沿用，接触面积及标签保留[0,1]原始单位。新增后当前v3共77任务、方法59个、含历史131个。

```text
left_down/right_down 两个256维token ── 独立4头自注意力＋残差 ── 展平T1 512维
left/right           两个256维token ── 独立4头自注意力＋残差 ── 展平T2 512维
视觉256 → 遮挡预测1 ─┐
本体18＋接触面积4 ──┴─ MLP(23→64→1, ELU/Sigmoid) → α
V256＋(c下×α)T1 512＋(c内×(1−α))T2 512＋P18 → 1298→256→128→64→5
```

四个固定传感器身份使用可学习嵌入；每组`Y=X+MHA(X,X,X)`，左右顺序保持，下侧组先于内侧组拼接。两组注意力参数独立、256维/4头、dropout=0，不增加LayerNorm、FFN或分组压缩。视觉/本体不受触觉权重影响；这里仍是每个传感器的全局特征token，不是胶面局部空间patch。

压入量用现有毫米height_map计算；单传感器中压入量>0.05 mm的像素面积≥1%即有效，任一路有效即打开该组。接触只表示测得压入，不区分目标与柜体。实际权重`w下=c下×α`、`w内=c内×(1−α)`，在注意力/残差之后应用，组关闭时整个512维归零；单组接触时不重新分配剩余权重。组内未接触token不单独屏蔽，视觉和本体保持直通。α是分组特征系数，不是因果贡献率，也不是视触模态占比。

视觉特征经`256→128→1`、ELU/Sigmoid预测遮挡，训练时使用现有冻结XY遮挡代理监督，MSE权重1；标签不进入动作，评测无需标签。这是固定场景几何遮挡代理，不等于操作时的动态真实遮挡率，也不强制α随预测遮挡单调变化。可训练Actor936012参数；PPO除启用遮挡辅助损失外沿用单帧拼接配置。五维动作、物理/坐标系、接近2.5/抬升2.5/成功一次性1000、连续5步成功、150步和1300点协议保持一致。

```bash
# CPU定向检查，不启动Isaac
python -m unittest discover -s source/tacex_tasks/tacex_tasks/paper_grasping/methods/grouped_tactile_gate/tests -p test_offline.py -q
# 用户运行：相机/观测/reset/成功/timeout smoke；应输出smoke passed
python scripts/paper_grasping/smoke.py --task TacEx-Paper-GroupedTactileGate-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --steps 155
# 用户运行：短训练；应生成agent_256.pt且损失有限
python scripts/paper_grasping/train.py --task TacEx-Paper-GroupedTactileGate-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --timesteps 256 --seed 42 --occlusion_predictor logs/paper_grasping/occlusion/Cuboid_v3/predictor.pt --encoder_artifact logs/paper_grasping/training/TacEx-Paper-VTPConcat-Downsample32-Drawer-Occlusion-Cuboid-v3/2026-11-15_14-11-02_090626/params/encoders.pt
# 正式训练：新策略从头训练，复用基线冻结编码器与已有遮挡代理
python scripts/paper_grasping/train.py --task TacEx-Paper-GroupedTactileGate-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 128 --timesteps 200000 --seed 42 --occlusion_predictor logs/paper_grasping/occlusion/Cuboid_v3/predictor.pt --encoder_artifact logs/paper_grasping/training/TacEx-Paper-VTPConcat-Downsample32-Drawer-Occlusion-Cuboid-v3/2026-11-15_14-11-02_090626/params/encoders.pt
```

正式评测示例（将checkpoint替换为本任务的新run）：

```bash
python scripts/paper_grasping/evaluate_grid.py --task TacEx-Paper-GroupedTactileGate-Downsample32-Drawer-Occlusion-Cuboid-v3 --checkpoint <new_run>/checkpoints/agent_200000.pt --num_envs 128 --seed 42 --record_trajectories --occlusion_grid logs/paper_grasping/occlusion/Cuboid-v3_grid1300_20261111_072215_batch32/grid1300.csv
```

跨方法结果应以`trials.csv`中的grid_index、round_index、reset_seed和XY位置对齐；分别统计“两者成功、仅新策略成功、仅基线成功、两者失败”。单帧拼接参考为`evaluation/TacEx-Paper-VTPConcat-Downsample32-Drawer-Occlusion-Cuboid-v3/2026-11-16_12-58-48_564276`，其完整评测为1086/1300。现有轨迹工具的`--compare_run`限定同任务同checkpoint，不用于这个跨方法比较。

日志提供`Policy / grouped_alpha`、`grouped_down_weight`、`grouped_inner_weight`、两组接触有效比例、预测遮挡及`Auxiliary / grouped_occlusion_mse`；Actor输出同时保留逐环境值，可按需请求两组注意力矩阵。当前不支持沿用含义不同的`--record_alpha`CSV格式。权重必须位于[0,1]、两者和≤1，相应组无接触时权重必须为0；这是特征系数诊断，不是因果重要度评测。

已通过12项新方法CPU检查和7项注册/物理回归，覆盖两token注意力与Q/K梯度、组间隔离、四种接触状态、原始比例单位、标签白名单、环境接口、PPO更新/诊断及保存恢复。34个已有训练run来源身份通过校验，旧VTPConcat及四路三帧Actor权重和Cuboid冻结遮挡预测器加载通过。精确来源迁移保留旧产物，新策略不可跨方法加载；不改全局契约版本。Isaac、显存及训练效果未运行。新run按任务隔离保存到`logs/paper_grasping/training/<task>/<run>/`；正式评测复用`evaluate_grid.py`，需`complete=true`且1300唯一位置，比较基线1086成功，并报告挽回与新增失败位置。收益待验证。

#### 18.21 PrivilegedState：1300点特权状态控制参考

新增独立`TacEx-Paper-PrivilegedState-Drawer-Occlusion-Cuboid-v3`，`policy_variant=privileged_state`、模态P；沿用同一Cuboid物理场景、五维动作、35毫米/5步成功终止、150步上限及1300点网格，训练仍128环境/seed42/200000向量步。当前v3共78任务，全注册132（方法60）。原P Actor仍只读本体18维，不能当作物体状态特权策略。

新Actor按固定白名单读取本体18、物体中心相对IK TCP位置3、物体四元数4/线速度3/角速度3，以及`panda_hand`四元数4/线速度3/角速度3，共41维；经逐维运行标准化进入256→128→64→5 MLP。位置差使用世界轴，姿态为wxyz，速度沿用世界轴；所有lane机器人根朝向一致。不读绝对物体/机械手位置，避免并行环境origin泄漏；机械手状态不是偏移TCP状态。不含接触力、Actor阶段标签、时间或轨迹ID。

复用原P的48维观测字典（本体18＋Critic30），Critic及PPO/熵/标准化/奖励配置不变、无辅助损失。方法以`USES_IMAGE_FEATURES=False`跳过图像特征分支，P模式不创建相机或光学触觉、不加载编码器权重/遮挡预测器，物理夹爪/碰撞资产仍保留；旧图像方法的默认分支不变。独立新策略需从头训练，不跨加载旧P或视触策略；精确来源迁移保留已有checkpoint和遮挡标签。

```bash
# 用户运行：先确认有限48维观测/五维动作、局部reset及150步终止。
python scripts/paper_grasping/smoke.py --task TacEx-Paper-PrivilegedState-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --steps 155 --headless

python scripts/paper_grasping/train.py --task TacEx-Paper-PrivilegedState-Drawer-Occlusion-Cuboid-v3 --num_envs 128 --timesteps 200000 --seed 42 --headless

# 将 <run> 换成新训练的实际目录；固定权重下的单进程五轮评测。
python scripts/paper_grasping/evaluate_grid.py --task TacEx-Paper-PrivilegedState-Drawer-Occlusion-Cuboid-v3 --checkpoint <run>/checkpoints/agent_200000.pt --num_envs 128 --rounds 5 --seed 42 --headless --occlusion_grid logs/paper_grasping/occlusion/Cuboid-v3_grid1300_20261111_072215_batch32/grid1300.csv
```

4项新方法CPU检查覆盖实际环境观测无图像依赖、平移不同lane动作一致、真值输入敏感性与旧P隔离、实际PPO更新及策略/标准化保存恢复；4项相关注册/物理/奖励回归通过。语法及静态契约、旧训练产物来源校验通过；Isaac、正式训练与评测未运行。用户smoke须输出`smoke passed`，训练须生成新任务checkpoint；评测须`complete=true`、每轮1300唯一位置（5轮6500条）。它衡量给定状态输入/网络/PPO预算下的经验可达水平；未收敛或仍失败不能据此判定对应位置物理不可解。五次独立启动用于跨启动波动，`--rounds 5`仅用于同一进程多轮统计，二者分别报告。

#### 18.22 原VTP消融：NoAlpha求和 / NoGRU当前帧

新增两个独立Cuboid Downsample32 v3任务，方法目录为`methods/vtp_noalpha/`、`methods/vtp_nogru/`；原VTP实现和YAML不变。两者均保留固定编码器、30维Critic、PPO超参、遮挡MSE权重1、五维动作、物理/随机化/三项奖励、35毫米/5步成功终止、150步及1300点网格。当前v3共80、全注册134（方法62）任务；旧策略/编码器/预测器/网格标签通过精确来源迁移继续使用，新任务不跨加载旧策略，必须从头训练。

- `TacEx-Paper-VTP-NoAlpha-Downsample32-Drawer-Occlusion-Cuboid-v3`：保留四路10帧GRU及纯触觉/交叉分支，删除α门控模块，以`T + Tcross`（权重1和1，不平均、不重新归一化）替换原凸组合；拼本体18后仍274维。10549维观测和RGB接触比例槽保留，但接触比例与遮挡预测均不再影响动作；遮挡头仅保留辅助监督。改变同时包含去门控和特征尺度变化，不能仅据结果归因于自适应性。拒绝`--record_alpha`，不伪造α。
- `TacEx-Paper-VTP-NoGRU-Downsample32-Drawer-Occlusion-Cuboid-v3`：四路各只保留当前帧256维，以独立`Linear256→64＋ELU`替代GRU隐藏状态，再接原`LN64→Linear64→128→ELU`头；后续两分支、注意力/残差、α及274维动作头完全复用原实现。观测1333维，循环结构和十帧历史同时移除，不等同于只移除GRU、保留历史的消融。支持原α记录格式及RGB接触比例语义。

两个方法以`USES_BASELINE_OBSERVATIONS=True`复用原VTP观测分支，历史长度分别10/1；其他方法默认分支不变。四路编码、RGB接触定义（相对本回合首帧变化）、运行标准化和reset逻辑沿用。构造时保持原共享层初始化顺序；NoAlpha不保留α参数，NoGRU不保留任何GRU参数。两个新任务均使用各自独立YAML和checkpoint。

```bash
# 用户运行：先做最小Isaac检查；两者都应输出smoke passed、五维有限动作、150步终止。
python scripts/paper_grasping/smoke.py --task TacEx-Paper-VTP-NoAlpha-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --steps 155 --headless
python scripts/paper_grasping/smoke.py --task TacEx-Paper-VTP-NoGRU-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --steps 155 --headless

# 复用原VTP seed42的冻结产物，三个新训练均用seed43；不传--checkpoint。
PAPER_VTP_BASE=logs/paper_grasping/training/TacEx-Paper-VTP-Downsample32-Drawer-Occlusion-Cuboid-v3/2026-11-14_17-06-22_123185
python scripts/paper_grasping/train.py --task TacEx-Paper-VTP-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 128 --timesteps 200000 --seed 43 --headless --encoder_artifact "$PAPER_VTP_BASE/params/encoders.pt" --occlusion_predictor "$PAPER_VTP_BASE/params/occlusion_predictor.pt"
python scripts/paper_grasping/train.py --task TacEx-Paper-VTP-NoAlpha-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 128 --timesteps 200000 --seed 43 --headless --encoder_artifact "$PAPER_VTP_BASE/params/encoders.pt" --occlusion_predictor "$PAPER_VTP_BASE/params/occlusion_predictor.pt"
python scripts/paper_grasping/train.py --task TacEx-Paper-VTP-NoGRU-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 128 --timesteps 200000 --seed 43 --headless --encoder_artifact "$PAPER_VTP_BASE/params/encoders.pt" --occlusion_predictor "$PAPER_VTP_BASE/params/occlusion_predictor.pt"
```

6项新方法CPU检查覆盖注册/参数、共享层同种子初始化、无α精确求和、无GRU输入与梯度、实际环境历史/重复读取/局部reset、两方法真实PPO更新及策略/标准化保存恢复；4项注册与物理/奖励回归通过。语法/静态契约和35个旧run来源、原VTP权重来源、冻结预测器及旧网格标签通过校验。Isaac/GPU显存/训练/评测未运行；用户smoke应分别得到10549/1333维有限观测，正式训练生成新任务自己的`agent_200000.pt`。评测沿用`evaluate_grid.py`、128环境/seed42及该任务checkpoint，单轮应`complete=true`且1300唯一点；先不记录轨迹以减少开销。

2026-12-03兼容修复：NoGRU `2026-11-30_10-16-27_874622`保存时评测优化尚在完成，manifest记录的是未登记的中间源码版本。已从历史补丁恢复`env.py`、`evaluation_performance.py`、`evaluate_800.py`、`taxim_torch.py`并逐一精确匹配其SHA256；与最终优化版的差异为评测计时/开关和禁用缓存时的键构造。可审计重建片段见`source/tacex_tasks/test/fixtures/paper_nogru_source_audit.json`，兼容表只允许此完整来源映射，不放宽未知改动。环境非RGB方法AST完全一致，RGB与禁用Taxim缓存的CPU输出逐值一致；真实200k权重/附属产物完整校验与Actor严格加载通过，1333维观测、五维动作、奖励/成功/done/PPO均保留，无需重训。真实GPU网格尚未重评，加载通过不代表已获得成功率。

用户可刷新评测中心后重新点击该模型“开始评测（5次）”；旧失败批次保留并显示当时的源码校验错误，新批次使用独立输出目录。单次最小验证命令：`python scripts/paper_grasping/evaluate_grid.py --task TacEx-Paper-VTP-NoGRU-Downsample32-Drawer-Occlusion-Cuboid-v3 --checkpoint logs/paper_grasping/training/TacEx-Paper-VTP-NoGRU-Downsample32-Drawer-Occlusion-Cuboid-v3/2026-11-30_10-16-27_874622/checkpoints/agent_200000.pt --num_envs 128 --rounds 1 --seed 42 --headless --enable_cameras`；通过标准为加载继续至`completed=1300/1300`且新目录`summary.json`中`complete=true`。需要遮挡分桶时附加原先的`--occlusion_grid`参数；此处命令未由代理执行。

#### 18.23 原VTP加权分支拼接：VTP-WeightedConcat

新增`TacEx-Paper-VTP-WeightedConcat-Downsample32-Drawer-Occlusion-Cuboid-v3`，方法目录`methods/vtp_weighted_concat/`，`policy_variant=vtp_weighted_concat`；复用公共训练/评测/smoke入口，训练面板从注册表发现任务。当前v3任务81个、全注册135个，历史任务保留。
融合为`concat(αT,(1−α)Tcross,P)`：两路各256维、本体18维，动作头输入530维（原274维），第一层增加65536个参数；其余共享层保持同种子初始化。保留四路10帧/两层GRU、单全局视觉token注意力、RGB接触比例门控和权重1的遮挡MSE，支持原α记录；本消融也改变动作头参数量，单视觉token的注意力限制仍在，效果待验证。
总观测10549维、5维动作、30维Critic、PPO、共享物理与三项奖励、35mm/连续5步成功终止、150步和1300点评测沿用v3。新策略从头训练，拒绝跨task/method权重；旧任务来源匹配结果保持，冻结编码器和同物体/场景遮挡预测器可复用，未放宽来源检查。
已通过5项CPU离线检查和语法/静态检查；Isaac/训练/评测未运行。用户先运行下方smoke，须输出`smoke passed`且5个传感器、10549维有限观测、5维有限动作及终止/超时检查通过；正式训练须生成新run的`agent_200000.pt`，评测须`complete=true`且单轮1300唯一点。

```bash
python scripts/paper_grasping/smoke.py --task TacEx-Paper-VTP-WeightedConcat-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 2 --steps 155 --enable_cameras --headless
python scripts/paper_grasping/train.py --task TacEx-Paper-VTP-WeightedConcat-Downsample32-Drawer-Occlusion-Cuboid-v3 --num_envs 128 --timesteps 200000 --seed 43 --enable_cameras --headless --encoder_artifact logs/paper_grasping/training/TacEx-Paper-VTP-Downsample32-Drawer-Occlusion-Cuboid-v3/2026-11-14_17-06-22_123185/params/encoders.pt --occlusion_predictor logs/paper_grasping/training/TacEx-Paper-VTP-Downsample32-Drawer-Occlusion-Cuboid-v3/2026-11-14_17-06-22_123185/params/occlusion_predictor.pt
```

#### 18.24 全部 Paper 方法覆盖 Cube / Cuboid / Cylinder（2026-12-03）

WeightedConcat、NoAlpha、NoGRU、PrivilegedState、GroupedTactileGate、PerSensor3Frame、VTT-QKNorm、VTT-QKNorm-Dim256、VisuotactileRL-NoGate各新增Cube/Cylinder，合计18个任务。当前Paper共99个任务（基线18、独立方法81），保留历史后共153个；前文数量记录对应各功能新增时。全部方法均覆盖三种物体，原视觉档位保留：上述视觉方法仍仅Downsample32，PrivilegedState仍无视觉输入。任务名沿用各方法原格式，仅将物体段替换为`Cube`、`Cuboid`或`Cylinder`，面板由注册表发现并按物体匹配遮挡预测器。

每个物体使用独立、可序列化的配置类，Cuboid原任务ID及类名保持。各方法的观测key/张量维度、五维动作、奖励/成功/done、网络与PPO不变，复用原YAML与共享场景的对应物体物理配置；精确源码迁移只承认此次注册扩展，未知修改仍拒绝。既有可接受checkpoint无需重训；新增物体任务需独立训练，不允许把Cuboid权重作为Cube/Cylinder任务加载。离线注册与来源校验已通过，仿真接触、reset和渲染尚待验证，不能据此宣称已验证训练效果。

用户在Isaac Lab环境运行以下最小验证（会启动仿真/GPU，代理未运行）：

```bash
for paper_object in Cube Cylinder; do
  python scripts/paper_grasping/smoke.py --task "TacEx-Paper-VTP-WeightedConcat-Downsample32-Drawer-Occlusion-${paper_object}-v3" --num_envs 2 --steps 155 --enable_cameras --headless
done
```

通过标准：两次均输出`smoke passed`，全部配置物理签名同物体一致，10549维观测/五维动作有限，局部reset与150步超时断言通过。此命令验证共享场景在新增物体上的运行；其他方法如需运行时验证，替换task方法段并沿用其已有视觉档位。

#### 18.25 VTP-VisualWeightedConcat：纯视觉与视触分支加权拼接

新增独立`methods/vtp_visual_weighted_concat/`，注册`TacEx-Paper-VTP-VisualWeightedConcat-Downsample32-Drawer-Occlusion-{Cube|Cuboid|Cylinder}-v3`三个任务，`policy_variant=vtp_visual_weighted_concat`；当前102个任务（基线18、独立方法84），保留历史后156个。原WeightedConcat及其他task/配置/产物保留，训练面板新增“视觉/视触分支加权拼接”名称，复用既有任务发现和评测队列；运行中的面板需下次加载注册表才能显示新项，本次不重启服务或提交任务。

融合公式为`[αV;(1−α)Tcross;P]`：V复用现有`vision_proj`的256维输出，Tcross保留四路10帧/两层GRU、单全局视觉token交叉注意力及原残差/FFN，P为18维，动作头仍为530→256→128→64→5。新Actor先按旧WeightedConcat顺序初始化，保留层同seed初值一致，再移除不使用的`tactile_base_proj`（减少132352个参数），不称为等参数消融；原Actor不改。α输入仍是视觉预测遮挡率1＋RGB接触比例4＋本体18，保留遮挡MSE及PPO设置，α不反转/不硬编码；α记录通过方法自有schema标注“纯视觉系数”，而非旧方法的纯触觉系数。

完整观测仍10549维、Critic30维、动作5维；共享物理/坐标系、三项奖励、35mm/连续5步成功终止、150步和每轮1300点不变。新task需从头训练，拒绝旧WeightedConcat或其他物体/方法的完整checkpoint；可复用冻结编码器和同物体/场景预测器，推理不读辅助遮挡标签。精确来源迁移保留旧产物原判定，未知修改仍拒绝，不改变全局版本；新run仍按task独立保存到`logs/paper_grasping/training/<task>/<run>/`。

18项CPU检查通过（新方法7、相关回归11；旧迁移比较基准修正后对应项复验通过），覆盖真实PPO更新/恢复、融合与梯度、白名单、三物体可序列化注册、面板产物/命令及α记录；153个旧task、147个受保护运行文件和49份旧训练manifest来源判定保留，两个真实旧WeightedConcat/Concat权重及scaler的CPU加载通过。Isaac、训练效果、GPU和实际1300点评测未运行；用户在空闲时运行下列命令，分别以smoke通过、新权重可恢复、summary完整且1300唯一点/轨迹与α步数一致为判据，不能把离线检查当作成功率结果。

```bash
# 三物体共享场景的最小smoke；会启动Isaac/GPU，未由代理运行。
for paper_object in Cube Cuboid Cylinder; do
  conda run --no-capture-output -n isaaclab_2.1.1 python scripts/paper_grasping/smoke.py \
    --task "TacEx-Paper-VTP-VisualWeightedConcat-Downsample32-Drawer-Occlusion-${paper_object}-v3" \
    --num_envs 2 --steps 155 --headless --enable_cameras
done

# 选择一个物体；改成Cube或Cylinder可使用另两个独立task。
paper_object=Cuboid
PAPER_TASK="TacEx-Paper-VTP-VisualWeightedConcat-Downsample32-Drawer-Occlusion-${paper_object}-v3"
# 显式复用原WeightedConcat编码器，以便比较；该VTP编码器不绑定物体。
PAPER_ENCODER="logs/paper_grasping/training/TacEx-Paper-VTP-WeightedConcat-Downsample32-Drawer-Occlusion-Cuboid-v3/2026-11-30_20-29-54_088911/params/encoders.pt"
conda run --no-capture-output -n isaaclab_2.1.1 python scripts/paper_grasping/train.py \
  --task "$PAPER_TASK" --num_envs 128 --timesteps 200000 --seed 42 --headless --enable_cameras \
  --encoder_artifact "$PAPER_ENCODER" \
  --occlusion_predictor "logs/paper_grasping/occlusion/${paper_object}_v3/predictor.pt"

# 必须替换为上述物体新task自己训练的权重；--checkpoint也可用于该task的续训。
PAPER_CHECKPOINT="<该物体新run>/checkpoints/agent_200000.pt"
conda run --no-capture-output -n isaaclab_2.1.1 python scripts/paper_grasping/evaluate_grid.py \
  --task "$PAPER_TASK" --checkpoint "$PAPER_CHECKPOINT" --num_envs 128 --rounds 1 --seed 42 \
  --headless --enable_cameras --record_trajectories --record_alpha \
  --occlusion_grid "logs/paper_grasping/occlusion/${paper_object}_v3/grid1300.csv"
```

#### 18.26 VTP-VisionConcat：原VTP融合后额外拼接视觉

新增独立`methods/vtp_vision_concat/`，注册`TacEx-Paper-VTP-VisionConcat-Downsample32-Drawer-Occlusion-{Cube|Cuboid|Cylinder}-v3`三个任务，`policy_variant=vtp_vision_concat`；当前105个任务（基线18、独立方法87），含历史159个。与单帧VTPConcat、WeightedConcat、VisualWeightedConcat分别保存，原方法不改；复用训练/续训/smoke/1300点评测、轨迹和α入口，面板名称为“原VTP融合后拼接视觉”。运行中的面板需重新加载注册表才能显示新项，本次不重启服务或提交任务。

融合为`F=αT+(1−α)Tcross; z=[F;V;P]`：保留原VTP的256维混合结果、四路10帧/两层GRU、纯触觉投影、单全局视觉token交叉注意力/残差/FFN及遮挡辅助损失；额外V复用`vision_proj`的256维输出，位于attention context normalization之前，不是原始编码器特征，且不乘α。动作头530→256→128→64→5，比原VTP的274维输入增加65536个参数；同seed保留层初值与原VTP一致，完整参数形状及初值与WeightedConcat一致，但融合公式不同。α仍由视觉遮挡预测1＋RGB接触比例4＋本体18产生，自有schema注明它只控制F内的纯触觉/视触比例，额外视觉始终直连。

完整观测10549维、Critic30维、动作5维，原标准化/PPO、物理/坐标系、接近2.5/抬升2.5/一次成功1000奖励、35mm连续5步成功及150步规则不变。新任务从头训练，冻结编码器与同物体/场景预测器可复用；旧checkpoint仍用于旧task，不能因与WeightedConcat形状相同就跨方法加载，公共入口继续校验task/method/manifest。新run按`logs/paper_grasping/training/<task>/<run>/`保存；精确源码迁移只承认本次独立方法扩展，不改全局协议版本、不修改旧manifest或放宽未知源码校验。

25项CPU检查通过（新增7、相关回归18），验证α=0/0.3/1时精确拼接与视觉段不变、共享初始化/参数量、梯度/白名单、真实PPO更新/恢复、三物体注册/面板命令和α语义；156个旧task、153个受保护运行文件、49份旧manifest判定保留，两个真实旧VTP/WeightedConcat权重和scaler的CPU加载通过，且拒绝作为新task加载。Isaac、GPU和实际训练/评测未运行，收益待确认；用户在空闲时执行下列命令，smoke须三物体均通过，训练须生成可恢复的新task权重，评测须complete=true且每轮1300唯一点、终止快照/轨迹/α步数一致。

```bash
# 三物体最小smoke，会启动Isaac/GPU，未由代理执行。
for paper_object in Cube Cuboid Cylinder; do
  conda run --no-capture-output -n isaaclab_2.1.1 python scripts/paper_grasping/smoke.py \
    --task "TacEx-Paper-VTP-VisionConcat-Downsample32-Drawer-Occlusion-${paper_object}-v3" \
    --num_envs 2 --steps 155 --headless --enable_cameras
done

# 替换物体即可训练另外两个独立task；显式复用原VTP冻结编码器便于比较。
paper_object=Cuboid
PAPER_TASK="TacEx-Paper-VTP-VisionConcat-Downsample32-Drawer-Occlusion-${paper_object}-v3"
PAPER_ENCODER="logs/paper_grasping/training/TacEx-Paper-VTP-Downsample32-Drawer-Occlusion-Cuboid-v3/2026-11-14_17-06-22_123185/params/encoders.pt"
conda run --no-capture-output -n isaaclab_2.1.1 python scripts/paper_grasping/train.py \
  --task "$PAPER_TASK" --num_envs 128 --timesteps 200000 --seed 42 --headless --enable_cameras \
  --encoder_artifact "$PAPER_ENCODER" \
  --occlusion_predictor "logs/paper_grasping/occlusion/${paper_object}_v3/predictor.pt"

# 必须替换成该物体新task自己的run；train.py --checkpoint也可续训同task。
PAPER_CHECKPOINT="<该物体新run>/checkpoints/agent_200000.pt"
conda run --no-capture-output -n isaaclab_2.1.1 python scripts/paper_grasping/evaluate_grid.py \
  --task "$PAPER_TASK" --checkpoint "$PAPER_CHECKPOINT" --num_envs 128 --rounds 1 --seed 42 \
  --headless --enable_cameras --record_trajectories --record_alpha \
  --occlusion_grid "logs/paper_grasping/occlusion/${paper_object}_v3/grid1300.csv"
```

#### 18.27 VTP / WeightedConcat VisualPosAux：可训练视觉与局部位置监督

独立方法`methods/visual_pos_aux/`注册`TacEx-Paper-VTP-VisualPosAux-Downsample32-Drawer-Occlusion-{Cube|Cuboid|Cylinder}-v3`和`TacEx-Paper-VTP-WeightedConcat-VisualPosAux-Downsample32-Drawer-Occlusion-{Cube|Cuboid|Cylinder}-v3`，分别保留`[αT+(1−α)Tcross;P]`与`[αT;(1−α)Tcross;P]`，不额外拼接预测位置。当前111个任务、保留历史后165个；旧环境/YAML/产物保留，不能用旧VTP完整checkpoint直接续训新task，三物体支持同task续训、网格评测、轨迹和α记录。面板增加方法标签，已在队列暂停且无运行任务时重载服务，API确认6项可选、队列仍暂停；未提交训练。

环境输出当前`third_rgb32:[N,3072]`（RGB/CHW/float32/[0,1]）取代`third_resnet:[N,256]`；增加`aux_object_xy:[N,2]`，从当前物体世界XY减env origin得到，训练时真实、评测时全零，禁止进入动作路径。四路冻结触觉CNN仍输出原10×256历史、接触比例与proprio18维不变；总观测13367维，Critic仍只读原30维特权状态。Actor重新执行32→224、ImageNet像素归一化和ResNet18→PairwiseMean256；视觉特征用原融合LayerNorm，取消原冻结视觉特征的运行均值/方差，其他状态按原规则标准化。动作头274/530维、5维动作、物理/奖励/35mm连续5步成功终止及150步时限保持原样。

ResNet全部参数可训练、BN运行统计固定；位置头由共用视觉256维特征预测归一化XY，目标按训练矩形中心/半宽缩放且不裁剪移动后的越界位置。训练损失为原PPO＋原遮挡MSE＋位置MSE（两项辅助权重默认1）；三者均可影响视觉CNN，位置头和真值不直接控制动作。视觉学习率2.5e-5、其他参数5e-4；初版配置按16帧分块并启用梯度检查点，保存在原`agents/ppo_vtp.yaml`和`ppo_weighted.yaml`。rollout只缓存当前RGB32浮点图像（128×128时约192MiB的图像字段），无需原始触觉图像/视觉历史；这不是总显存估计。

2026-12-08新增独立`ppo_vtp_throughput.yaml`/`ppo_weighted_throughput.yaml`，两种新任务的从头训练默认使用它们：关闭CNN梯度检查点、图像块128；`microbatch_update.py`将原1024样本minibatch分成8份，每份损失按样本数加权反向，整个minibatch只更新一次状态统计、裁剪一次梯度、执行一次Adam。128环境×rollout128、epochs4、minibatches16及两组学习率保持，仍为每轮64次Adam更新。旧run续训/评测读取保存配置；训练显式加`--visual_memory_profile throughput`才覆盖旧执行设置，`checkpointed`可恢复初版执行方式。manifest的`visual_encoder.training_execution`记录profile/分块/重算/累积设置；已有VisualPosAux模型与优化器形状不变，可继续训练，无需因该优化重训，但不保证浮点归约和随机数消耗顺序逐位相同。

`params/encoders.pt`是不可变的视觉初始化/冻结触觉资产，`agent_*.pt`保存实际训练的`policy.vision_encoder`、位置头和优化器；新run manifest明确两者语义，评测在加载checkpoint后另记录训练视觉state哈希，避免把初始化SHA当成训练视觉身份。恢复时先初始化，再由该checkpoint覆盖训练权重；新task与其他方法/物体仍按task/spec/源码/文件hash严格隔离，旧来源使用精确迁移链，未放宽未知修改。

45项CPU检查通过（新增13、协议7、物体矩阵5、两个既有方法各7、原模型/PPO6），覆盖实际PPO更新、CNN梯度/冻结触觉、BN/分块、标签隔离、坐标系、保存恢复、六task与面板、旧来源保护。64份旧训练manifest来源判定不变，真实旧VTP/WeightedConcat checkpoint/scaler严格加载，两个新CNN初始化与实际保存编码器逐项一致；证据在`logs/paper_grasping/diagnostics/visual_pos_aux_implementation_20261208/`。本次未启动Isaac/GPU/训练，位置误差与成功率改善尚未验证。CPU复验：`PYTHONPATH=. conda run -n isaaclab_2.1.1 python source/tacex_tasks/test/test_paper_visual_pos_aux_offline.py`。

后续throughput验收另见`logs/paper_grasping/diagnostics/visual_memory_throughput_20261208/`：3项累积损失/梯度/实际更新对比和上述13项CPU检查通过，64份旧来源判定保持、已停VisualPosAux来源兼容。RTX3090上128环境运行256步、前128步热身，后128步含PPO耗时79.756秒，即1.605策略步/秒；整进程显存峰值15413MiB（含Isaac），PyTorch测量轮allocated/reserved峰值约4.24/5.61GiB。此前正式训练日志约1.2步/秒，两者不是同时温度条件下的受控A/B；新短测最高89°C，不能外推为长期速度或成功率改善。

WeightedConcat VisualPosAux的2环境155步GPU smoke已输出`smoke passed`，检查相机/全部观测/Actor有限性、150步超时和受控成功重置，并检查所有当前task物理配置一致；日志`weighted_smoke_unbuffered.log`。这是场景契约检查，不代表策略学会抓取。诊断工具后续会把执行配置及现有Performance/Auxiliary/Loss日志写入报告；此次已保存的wall报告以原始工具摘要为准，不回写历史测量。

```bash
# 最小相机/场景smoke（用户运行）：应输出smoke passed，图像/13367维观测有限，成功/150步检查通过。
conda run --no-capture-output -n isaaclab_2.1.1 python scripts/paper_grasping/smoke.py \
  --task TacEx-Paper-VTP-VisualPosAux-Downsample32-Drawer-Occlusion-Cuboid-v3 \
  --num_envs 2 --steps 155 --headless --enable_cameras

# 新建训练默认throughput；方法换成VTP-WeightedConcat-VisualPosAux，物体换成Cube/Cylinder即可复用。
paper_object=Cuboid
paper_method=VTP-VisualPosAux
PAPER_TASK="TacEx-Paper-${paper_method}-Downsample32-Drawer-Occlusion-${paper_object}-v3"
conda run --no-capture-output -n isaaclab_2.1.1 python scripts/paper_grasping/train.py \
  --task "$PAPER_TASK" --num_envs 128 --timesteps 200000 --seed 42 --headless --enable_cameras \
  --occlusion_predictor "logs/paper_grasping/occlusion/${paper_object}_v3/predictor.pt"

# 可选先把上条预算改为256、环境数改为2，检查训练视觉参数确实更新并生成agent_256.pt。
# TensorBoard应出现Auxiliary / visual_position_loss、visual_position_x_mae_mm/y_mae_mm/l2_mm；
# loss有限并不等于抓取改善，需看正式评测。训练CNN在policy权重内，触觉CNN不更新。
PAPER_CHECKPOINT="<上述新task的run>/checkpoints/agent_200000.pt"
conda run --no-capture-output -n isaaclab_2.1.1 python scripts/paper_grasping/evaluate_grid.py \
  --task "$PAPER_TASK" --checkpoint "$PAPER_CHECKPOINT" --num_envs 128 --seed 42 --rounds 1 \
  --headless --enable_cameras --record_trajectories --record_alpha
# 通过标准：summary.complete=true、1300唯一位置；轨迹/α与完成步数对应，
# visual_encoder.trained_state_sha256对应checkpoint，现有回放器可读取其物体/关节轨迹。
```

#### 18.28 VTP / WeightedConcat VisualPosSup：CNN独立位置监督、PPO缓存特征

独立`methods/visual_pos_supervised/`注册`TacEx-Paper-VTP-VisualPosSup-Downsample32-Drawer-Occlusion-{Cube|Cuboid|Cylinder}-v3`和`TacEx-Paper-VTP-WeightedConcat-VisualPosSup-Downsample32-Drawer-Occlusion-{Cube|Cuboid|Cylinder}-v3`，当前117/含历史171个task。复用VisualPosAux的RGB32/当前env-local XY标签、视觉初始化/固定BN、冻结触觉CNN/十帧历史和原两种融合；观测13367、动作头274/530、动作5、Critic30、物理/奖励/150步/成功终止不变。新增配置不覆盖现有方法，作为新实验从头训练；旧checkpoint不能跨task直接续训新方法。

`actor.py`采集/评测时对CNN执行无梯度前向，动作只依赖256维特征和原输入；Agent将该次动作使用的特征写入私有`visual_features:[T,N,256]`，与原状态/动作/log_prob在同一行，环形缓冲回绕也保持对齐。128×128额外特征缓存约16MiB，RGB32保留供监督使用。PPO四轮从同一minibatch索引读取缓存并绕过CNN/位置头，原遮挡MSE保留，但不向CNN传梯度；特征不经过running scaler，仍使用原融合LayerNorm。原GAE、running统计更新、clip及64次PPO Adam更新保留，主优化器仅包含融合/动作/遮挡头/Critic，学习率5e-4。

每轮PPO之后，监督优化器仅更新CNN和位置头，使用同批原始图像和当前局部XY的归一化MSE；默认1轮、与PPO同样16个有效minibatch，128图分块按样本数累积梯度、整minibatch裁剪一次并执行一次Adam（2.5e-5）。128环境/rollout128时监督处理16384张图、16次Adam，CNN不接收PPO或遮挡损失；首版FP32、不加EMA。下一rollout使用更新后的CNN，监督更新造成的策略变化不受PPO裁剪约束；`Auxiliary / visual_feature_relative_change`在首个minibatch的一个图像块上记录相对特征变化，这是漂移诊断而非验证集准确率。位置误差为训练批次指标，需正式评测判断抓取效果。

`checkpoint.policy`保存训练CNN/位置头，`optimizer`保存PPO Adam，`supervised_optimizer`保存视觉Adam；`encoders.pt`仍仅用于视觉初始化/冻结触觉。续训按保存配置恢复两种优化器，rollout缓存与原PPO一样重新采集；评测从checkpoint视觉权重推理，不需要缓存或XY真值。manifest的`visual_encoder.learning`写明目标、阶段顺序、缓存、监督轮数/批量及EMA关闭状态，标准评测继续记录训练CNN state摘要，支持原NPZ轨迹、α记录和回放。新方法使用自身YAML，无需传仅适用于端到端方法的`--visual_memory_profile`。

CPU已通过8项新检查（两种方法的真实PPO/监督分阶段更新、无CNN调用/梯度泄漏、缓存/旧log_prob对应、ring回绕、标签隔离、固定BN/冻结触觉、两优化器保存恢复后继续更新、六task/面板及manifest跨方法拒绝），加原VisualPosAux13、梯度累积3、协议4、物体矩阵5、两个既有方法各7，共47项；65份旧训练来源判定不变、未知修改仍拒绝。证据目录`logs/paper_grasping/diagnostics/visual_pos_supervised_20261208/`。CPU命令：`PYTHONPATH=. conda run -n isaaclab_2.1.1 python source/tacex_tasks/test/test_paper_visual_pos_supervised_offline.py`。

GPU定向验证：VTP Cuboid在RTX3090/128环境运行256步，前128步热身、后128步wall测量43.455秒（2.946策略步/秒）；测量轮PPO64次更新耗时0.606秒，位置监督16次更新/16384图耗时11.011秒。监控窗口峰值15123MiB、最高83°C；首两轮探测特征相对变化约0.41，不能当作稳定性或成功率结论。WeightedConcat Cuboid完成2环境128步真实训练，保存`2026-12-08_15-12-48_137898/checkpoints/agent_128.pt`，CPU严格加载确认训练CNN已变化、PPO/监督Adam计数64/16、评测推理输出有限；另2环境155步场景smoke通过（当前117个task物理签名、相机/观测、超时/成功重置）。完整1300点评测和长训练未运行，速度对比不是控温A/B，用户按下方正式训练/评测命令验收最终成功率。

```bash
# 新实验训练；物体可换Cube/Cylinder，方法可换VTP-WeightedConcat-VisualPosSup。
paper_object=Cuboid
paper_method=VTP-VisualPosSup
PAPER_TASK="TacEx-Paper-${paper_method}-Downsample32-Drawer-Occlusion-${paper_object}-v3"
conda run --no-capture-output -n isaaclab_2.1.1 python -u scripts/paper_grasping/train.py \
  --task "$PAPER_TASK" --num_envs 128 --timesteps 200000 --seed 42 --headless --enable_cameras \
  --occlusion_predictor "logs/paper_grasping/occlusion/${paper_object}_v3/predictor.pt"

# 最小训练验收：上条先改成num_envs=2、timesteps=128。
# 应有128步最终checkpoint、两个优化器非空、CNN/位置头更新；PPO阶段无CNN反向。
# TensorBoard：位置误差/特征相对变化，以及PPO与Visual supervised各自耗时、更新次数。
PAPER_CHECKPOINT="<本task的run>/checkpoints/agent_200000.pt"
conda run --no-capture-output -n isaaclab_2.1.1 python scripts/paper_grasping/evaluate_grid.py \
  --task "$PAPER_TASK" --checkpoint "$PAPER_CHECKPOINT" --num_envs 128 --seed 42 --rounds 1 \
  --headless --enable_cameras --record_trajectories --record_alpha
# 评测应complete=true、1300唯一位置，metadata含训练CNN摘要，现有回放器可读轨迹。
```

#### 18.29 双目标ResNet预训练与冻结视觉PPO

`visual_pretraining/`提供纯PyTorch数据/模型/训练/资产校验及延迟加载的几何标注辅助。`prepare_visual_pretraining.py`默认128环境、seed42、每物体20000个训练范围内连续随机初始位置，不运行策略，不继承PPO视觉权重；保留原VTP相机和四路触觉渲染条件，关闭reset/action噪声，仅reset和render、不推进控制/物理。先写RGB32 float32、当前物体env-local XY、初始位置和全环境机器人/物体姿态，再创建几何标注相机，`sim.forward()/render()`回放同一姿态读取`bounding_box_3d.occlusionRatio`（0–1）。辅助相机默认最多8个同时存在，按批detach/destroy；不在RGB采集阶段附加相机。缺失/NaN/越界标注失败并留下`complete=false`元数据，禁止伪标签或零值填补。

数组以NPY memmap保存，RGB部分20000点约234MiB，另含姿态和初始化权重；分组按初始XY的5mm空间单元，train/validation/test约70/15/15，同组不跨集合，正式1300点不作为训练样本。初始化资产由此次采集的ImageNet ResNet18及原seed43触觉CNN生成；后续离线训练从该已校验的初始化资产开始，数据/初始化/源码/场景摘要均保存。`pretrain_visual_encoder.py`不启动Isaac，RGB32→224和ImageNet均值/方差与原环境相同；ResNet18→PairwiseMean256共享两个独立LN256→Linear128→ELU预测头，XY输出2维、遮挡输出Sigmoid1维，默认损失为训练矩形归一化XY MSE＋遮挡MSE，两项权重1。

默认FP32、batch128、最多50轮、patience10，Adam：ResNet2.5e-5、两头1e-3，整梯度裁剪1；前5轮仅训练头部，之后微调ResNet全部卷积/affine参数，BN运行统计始终固定。仅微调阶段的验证集组合损失选best，warmup不作为导出候选，训练预算须大于warmup；最终best报告各集合XY毫米误差/遮挡MAE及基于训练均值的常数预测基线。`last.pt`保存模型/Adam/最佳模型/数据与配置/RNG，用`--resume`续训到新目录且保持数据及优化设置；`best.pt`保存选定双头模型，`encoders.pt`仅导出训练视觉＋原冻结触觉/像素归一化，不导入两个头部，`encoders.json`和`summary.json`记录来源及指标。

新任务`TacEx-Paper-VTP-VisualPretrained-Downsample32-Drawer-Occlusion-{Cube|Cuboid|Cylinder}-v3`及`TacEx-Paper-VTP-WeightedConcat-VisualPretrained-Downsample32-Drawer-Occlusion-{Cube|Cuboid|Cylinder}-v3`，当前123/含历史177个任务。`VisualPretrainedEnv`在创建场景前要求匹配物体/当前scene hash、双目标/ImageNet来源/预处理与tensor摘要的资产；SelectiveEncoders保留可选预训练元数据，旧资产读写不增字段。PPO复用原PaperActor/WeightedConcatActor、PaperPPO及running scaler：观测10549、动作5、动作头274/530、Critic30、4轮更新与奖励/成功/150步规则不变，骨干和BN全程冻结；融合/原遮挡头/动作/Critic从头初始化，仍沿用原XY遮挡伪标签训练遮挡头。没有在线位置损失、EMA或PPO图像反向。原方法保留，不能用它们的checkpoint跨task续训新实验。

训练/续训复制冻结资产到run的`params/encoders.pt`并在manifest的`visual_pretraining`保存来源/视觉摘要；评测校验同一冻结权重，现有轨迹/α记录及回放复用。面板从`logs/paper_grasping/visual_pretraining/<Object>/training/<timestamp>/encoders.json`匹配最近完成的导出；新方法必须同时具备编码器及原遮挡预测器，缺失时显示准备提示，不静默回退ImageNet。诊断小数据资产放在diagnostics目录，不自动作为正式候选。

本次11项新增CPU检查通过（空间分组/文件完整性、两损失对骨干梯度、BN/触觉不变、微调阶段选模、导出/续训、六task/旧模型初始化及PPO冻结、面板/manifest、分批标注释放）；2环境真实16点采集和按单相机分批的12点回放标注、两轮CPU小数据预训练导出通过，证据在`logs/paper_grasping/diagnostics/visual_pretrained_20261209/`。完整20000点/50轮和最终成功率未运行；静态预训练不能证明动态遮挡泛化。CPU复验：`PYTHONPATH=. conda run -n isaaclab_2.1.1 python source/tacex_tasks/test/test_paper_visual_pretraining_offline.py`。

最终验收共64项CPU检查（新增11、在线监督8、端到端辅助13、协议4、物体矩阵5、两个既有方法各7、梯度累积3、面板6），69份既有训练来源判定保持且未知修改仍拒绝。两套新方法完成Cuboid/2环境/128步真实PPO，保存`agent_128.pt`并严格加载确认64次Adam、有限的5维评测输出、相同冻结视觉摘要；WeightedConcat另通过2环境155步评测态场景smoke（当前123个task物理签名、相机/观测/超时/成功重置）。面板重载后API确认6项新任务，缺失正式资产时提示先预训练，原训练PID2636738及`paused=false/max_parallel=1`设置保留。小数据导出留在diagnostics目录，不能据其验证误差或短PPO推断正式效果。

```bash
# 1. 正式静态数据采集；输出必须是新目录。物体可换Cube/Cylinder。
PAPER_OBJECT=Cuboid
PAPER_DATA="logs/paper_grasping/visual_pretraining/${PAPER_OBJECT}/datasets/static_seed42"
conda run --no-capture-output -n isaaclab_2.1.1 python -u scripts/paper_grasping/prepare_visual_pretraining.py \
  --object "$PAPER_OBJECT" --num_envs 128 --samples 20000 --seed 42 \
  --output "$PAPER_DATA" --headless --enable_cameras
# 通过标准：metadata.complete=true、20000条有效XY/遮挡标签、三组空间单元不重叠。

# 2. 离线预训练；不启动Isaac。该目录用于面板自动发现。
PAPER_PRETRAIN="logs/paper_grasping/visual_pretraining/${PAPER_OBJECT}/training/$(date +%Y-%m-%d_%H-%M-%S)"
conda run --no-capture-output -n isaaclab_2.1.1 python -u scripts/paper_grasping/pretrain_visual_encoder.py \
  --dataset "$PAPER_DATA" --output "$PAPER_PRETRAIN" --device cuda --seed 42 \
  --epochs 50 --warmup_epochs 5 --batch_size 128
# 通过标准：summary.complete=true、best来自微调阶段、模型/常数基线指标均有记录。
# 检查独立验证/测试误差再决定用于PPO；完成导出并不等于定位或抓取有效。

# 3. 冻结视觉训练原PPO；方法可换VTP-WeightedConcat-VisualPretrained。
PAPER_METHOD=VTP-VisualPretrained
PAPER_TASK="TacEx-Paper-${PAPER_METHOD}-Downsample32-Drawer-Occlusion-${PAPER_OBJECT}-v3"
conda run --no-capture-output -n isaaclab_2.1.1 python -u scripts/paper_grasping/train.py \
  --task "$PAPER_TASK" --num_envs 128 --timesteps 200000 --seed 42 \
  --encoder_artifact "$PAPER_PRETRAIN/encoders.pt" \
  --occlusion_predictor "logs/paper_grasping/occlusion/${PAPER_OBJECT}_v3/predictor.pt" \
  --headless --enable_cameras
# 最小smoke：上条改num_envs=2、timesteps=128；也可用smoke.py传同一encoder_artifact。
# 预训练续训：pretrain_visual_encoder.py加--resume <原last.pt>，使用新output、增加epochs。
# PPO续训：train.py加--checkpoint <本task checkpoint>，不再传encoder/predictor，预算增加。

PAPER_CHECKPOINT="<上述PPO run>/checkpoints/agent_200000.pt"
conda run --no-capture-output -n isaaclab_2.1.1 python scripts/paper_grasping/evaluate_grid.py \
  --task "$PAPER_TASK" --checkpoint "$PAPER_CHECKPOINT" --num_envs 128 --seed 42 --rounds 1 \
  --record_trajectories --record_alpha --headless --enable_cameras
# 通过标准：1300唯一位置、summary.complete=true，metadata的冻结视觉摘要与训练一致。
```

#### 18.30 VTP 4×4 空间触觉预训练对照

在项目根目录使用 `isaaclab_2.1.1`。两种方法各支持 Cube、Cuboid、Cylinder，当前共129个任务，含历史版本共183个。B1 为 `VTP-VisualPretrained-Spatial`，B2 为 `VTP-DualPretrained-Spatial`。两者共享每物体原有的冻结位置／遮挡 ResNet18、4路 GelSight 和原 VTP 10帧 GRU、α 门控、Actor 与 PPO。触觉 RGB [3,96,128] 经三层卷积、4×4池化、2048→256 线性层与 ReLU。B1 的 CNN 用种子43初始化，B2 在相同初始值上预训练，PPO 均冻结。完整观测10549、动作5、Actor 输入274、Critic 30、奖励、抬升35 mm保持5步的成功判定与150步上限不变。两组均需独立重训 PPO。仅允许相同任务续训，旧任务和旧资产保留。

采集器按物体串行启动 Isaac。每个物体自动选择包含50k、100k、200k的最新完整原 VTP-VisualPretrained 运行，手动指定可加 `--checkpoint Cylinder:200000=/绝对路径/checkpoints/agent_200000.pt`，其余两步取同一目录。三物体按30%、30%、40%分配回合，每物体按15%、25%、40%、20%分配给50k、100k、200k和200k扰动组，按最大余数取整。均用策略均值，扰动只施加在归一化 XYZ 上，标准差0.05、截断±0.15。训练范围内连续随机 XY，排除固定评测点，5 mm 初始位置单元跨物体统一划分70/15/15。传感器数据是动作前同帧快照，Taxim 渲染掩码涵盖各类接触，不能区分物体与抽屉，压入深度以毫米计量，不代表真实力。

按回合和传感器保留接触切换前后各3帧、RGB接触比变化≥0.01的帧、每5步稳定接触和最多2个额外背景帧。去重后按每回合配额随机截取，默认总上限为回合数×40，`--max_samples` 可调。按物体保存 float32 RGB、压缩掩码和目标的二进制分片，metadata.json 记录每回合、策略、传感器计数、来源哈希和划分。500回合最多约3 GB，5000回合最多约30 GB，实际以事件数为准。

四个预测头从256维特征预测面积、归一化中心、相对凝胶厚度的深度和12×16分布。前三项用 Smooth L1，空接触不计中心项，分布用 BCE 加 Dice 损失，默认权重0.5、2、1、2。训练默认 AdamW、学习率0.0003、权重衰减0.0001、余弦退火、50轮、批量256、早停10轮。验证集选模，独立测试集报告面积 MAE、中心像素误差、深度毫米误差、IoU 和 Dice。仅将 CNN 合入各物体原视觉资产。面板依据完成标记、视觉哈希、物体和场景匹配正式导出，缺少匹配权重时禁止 B2 自动启动。

**短测与正式命令**

以下命令分阶段运行。先等 GPU 空闲。短测使用隔离目录 `logs/paper_grasping/diagnostics/spatial_*`，只采 Cylinder 20 回合、触觉预训练2轮，两组各2环境128步并验证恢复与推理。以 `[SPATIAL] PASS` 为通过标志。短测权重不会被面板自动选用。

```bash
conda activate isaaclab_2.1.1
python scripts/paper_grasping/smoke_spatial.py
```

正式采集、预训练与导出使用以下命令。试采可将 full 改为 pilot，训练器默认在预训练结束时自动导出。pilot 与 full 都是三物体数据，均可生成供面板选择的权重，正式比较前应核对实际数据及导出路径。

```bash
STAMP=$(date +%Y%m%d_%H%M%S)
ROOT=logs/paper_grasping/tactile_pretraining
DATA="$ROOT/datasets/$STAMP"
RUN="$ROOT/training/$STAMP"
EXPORT="$ROOT/exports/$STAMP"
python scripts/paper_grasping/prepare_tactile_pretraining.py --profile full --num_envs 8 --output "$DATA"
python scripts/paper_grasping/pretrain_tactile_encoder.py --dataset "$DATA" --output "$RUN" --export_dir "$EXPORT"
# 中断后以相同训练设置续训，使用尚不存在的导出目录
# python scripts/paper_grasping/pretrain_tactile_encoder.py --dataset "$DATA" --resume "$RUN/last.pt" --export_dir "$EXPORT"
# 已完成的训练也可单独重新导出至新目录
# python scripts/paper_grasping/pretrain_tactile_encoder.py --export_only "$RUN" --export_dir "$ROOT/exports/new_$STAMP"
```

先在面板选择 Cylinder 的 B1 和 B2，或使用下列等价命令分别训练和评测。两组使用配对种子和相同预算。B1 使用采集时的视觉来源文件，B2 使用同一视觉分支和共享触觉权重。

```bash
OBJ=Cylinder
METHOD=VTP-VisualPretrained-Spatial
# B2 将 METHOD 改成 VTP-DualPretrained-Spatial
TASK="TacEx-Paper-${METHOD}-Downsample32-Drawer-Occlusion-${OBJ}-v3"
ENCODER=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["sources"][sys.argv[2]]["visual"])' "$DATA/metadata.json" "$OBJ")
if [ "$METHOD" = VTP-DualPretrained-Spatial ]; then ENCODER="$EXPORT/$OBJ/encoders.pt"; fi
python scripts/paper_grasping/train.py --task "$TASK" --num_envs 128 --timesteps 200000 --seed 42 \
  --encoder_artifact "$ENCODER" --occlusion_predictor "logs/paper_grasping/occlusion/${OBJ}_v3/predictor.pt" --headless
# 将 CKPT 设为该次训练输出的完整 checkpoint 路径
python scripts/paper_grasping/evaluate_grid.py --task "$TASK" --checkpoint "$CKPT" --num_envs 128 \
  --seed 42 --rounds 1 --record_alpha --record_trajectories --headless
```

验收时对照两份 manifest 的 `spatial_tactile`。两组 `vision_state_hash` 和 `initial_hash` 分别相同，B1 的 `state_hash` 等于初始值，B2 的不同。续训只传同任务 `--checkpoint`，不传编码器和遮挡预测器。1300点完整评测与多种子结果用于判断实际收益。

#### 18.31 VTP-DualPretrained（A2，1×1 池化）

新增 `TacEx-Paper-VTP-DualPretrained-Downsample32-Drawer-Occlusion-{Cube|Cuboid|Cylinder}-v3`，共132个当前任务、186个含历史任务。和 A1（VTP-VisualPretrained）一样，四路共享 CNN 的末端为 1×1 全局池化、128→256 投影和 ReLU。A2 从同一份种子43初始参数出发，沿用 A1 各物体冻结视觉权重。PPO 冻结预训练 CNN，重新训练 GRU、门控、Actor、Critic 和标准化。10549维观测、5维动作、274维动作头输入、30维 Critic、奖励和成功终止规则沿用 A1。旧任务无需重训，跨任务加载被拒绝。

沿用 18.30 的采集脚本。同一份三物体数据可分别训练 A2 和 B2，四种监督、划分和超参数相同。训练入口默认 4×4，指定 `--pool 1x1` 选择 A2。续训和单独导出按存档推断尺寸，旧存档按 4×4 处理，显式冲突会报错。A2 的默认训练和导出子目录为 `training_1x1` 和 `exports_1x1`，B2 保留 `training` 和 `exports`。面板自动查找对应目录下完成的三物体导出，校验物体、场景、视觉权重与触觉初始化。采集、预训练和 PPO 分别启动。

```bash
conda activate isaaclab_2.1.1
# GPU 空闲时用隔离目录短测。验证 A1/A2 视觉与初始触觉哈希、PPO 冻结、保存与恢复。
python scripts/paper_grasping/smoke_spatial.py --pool 1x1

# 已有三物体数据时，直接将 DATA 指向其目录并跳过采集。
ROOT=logs/paper_grasping/tactile_pretraining
STAMP=$(date +%Y%m%d_%H%M%S)
DATA="$ROOT/datasets/$STAMP"
python scripts/paper_grasping/prepare_tactile_pretraining.py --profile full --output "$DATA"
python scripts/paper_grasping/pretrain_tactile_encoder.py --dataset "$DATA" --pool 1x1 \
  --output "$ROOT/training_1x1/$STAMP" --export_dir "$ROOT/exports_1x1/$STAMP"
# 需要 B2 时复用上述 DATA，保存到默认的 4×4 目录。
# python scripts/paper_grasping/pretrain_tactile_encoder.py --dataset "$DATA" --pool 4x4

OBJ=Cylinder
TASK="TacEx-Paper-VTP-DualPretrained-Downsample32-Drawer-Occlusion-${OBJ}-v3"
python scripts/paper_grasping/train.py --task "$TASK" --num_envs 128 --seed 42 --timesteps 200000 \
  --encoder_artifact "$ROOT/exports_1x1/$STAMP/$OBJ/encoders.pt" \
  --occlusion_predictor "logs/paper_grasping/occlusion/${OBJ}_v3/predictor.pt" --headless
```

验收以短测输出 `PASS paired Cylinder A1/A2` 为准。按 18.30 同任务方式评测、续训。对比 A2 与 B2 时核对两份 manifest 的 `spatial_tactile.dataset_sha256`，确保复用同一批数据。正式预训练的有效性需配对种子和网格评测验证。

### 19. 本机训练队列面板：training_dashboard

面板新增实验的策略随机种子默认为 42，可手动修改。切换任务时保留已填写的种子。重试沿用原实验配置，触觉 CNN 的初始化种子独立固定为 43。

2026-12-12更新：按注册任务的`object_name`识别Cylinder，面板内Cylinder训练和评测均独占GPU，其他任务等待，其他物体保留原单开/双开设置；不更改环境数或实验配置。致命PhysX GPU内核启动失败、CUDA非法访问及OOM会暂停队列；面板所属故障进程TERM后5秒仍未退出则KILL，确认退出后记失败，禁止权重验收。用户停止30秒未退出则KILL，强制终止直接KILL；发信号前复核PID/创建时间及独立进程组，外部任务仍仅监控。两项Cylinder原配置各128环境/128步及严格checkpoint校验通过，但完整训练稳定性与700内部根因仍待确认，证据见`logs/paper_grasping/diagnostics/cylinder_gpu_fault_20261212/validation.json`。

评测中心`/evaluations`支持对至少200000步的已完成模型单项启动、勾选/全选批量评测，复制命令仍保留。`evaluation_queue.py`将显式请求存入同一SQLite的`evaluations`表；只接受服务器扫描出的候选ID，复用原`evaluate_grid.py`，每个模型默认生成5次独立进程评测（4个模型共20次），每次128环境/评测seed42/单轮及匹配遮挡标签，各任务分配唯一输出与日志目录。新记录保存batch_id和repeat_index/repeat_count，重复提交复用同组任务，旧单次记录保留原意；首轮结果出现后后续四次继续按manifest/权重身份校验，既有待评测筛选缓存与含已评测产物的内部校验缓存隔离。页面显示第几次/5及选择模型的总次数，复制命令同样独立启动5次。已有训练结束后串行评测，等待和执行期间训练队列不补新任务；每个调度周期最多启动一项，完成后按原自动接续设置恢复训练。页面每3秒读取完成点数、结果与日志，待评测产物每30秒扫描；等待项可取消，失败保留日志并继续后续明确提交的任务。服务重启按PID和创建时间接入既有评测，不终止或重复启动；成功要求进程正常退出（重启接入时退出码可能未知）及原排行榜逐条网格/调度/权重身份检查通过。日志与请求仅用于运行管理，不改变实验契约或旧checkpoint兼容性；真实Isaac评测效果待用户点击验收。

根目录`training_dashboard/`独立提供Paper训练队列，使用Python标准库HTTP/SQLite、现有psutil/TensorBoard和原生网页，无需安装Web框架。当前支持`paper_grasping`注册表中的当前任务，从头训练；不执行任意shell命令、不隐式续训。代码与队列数据均在Paper源码身份哈希范围之外，不改变观测、五维动作、奖励、成功/终止、网络输入维度或旧checkpoint兼容性，无需重训。

```bash
conda activate isaaclab_2.1.1
python -m training_dashboard.app
# 浏览器访问 http://127.0.0.1:8787
# 快速离线检查，不启动Isaac：
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q training_dashboard/tests/test_dashboard.py
```

2026-12-08本机已配置用户级`~/.config/systemd/user/tacex-training-dashboard.service`并启用linger，开机无需登录即启动8787网页，异常退出自动重启；复用原SQLite数据和Isaac Lab Python，训练队列仍启动默认暂停。`KillMode=process`仅停止面板主进程，保留已有训练/评测子进程。状态/重启/日志分别使用`systemctl --user status tacex-training-dashboard`、`systemctl --user restart tacex-training-dashboard`、`journalctl --user -u tacex-training-dashboard -n 50`；已验证单元配置、enabled/active、linger及首页/状态接口HTTP 200，整机重启验证待实际重启后访问`http://127.0.0.1:8787`确认。

`app.py`负责本机HTTP接口与单实例锁；`catalog.py`只读真实任务注册和产物元数据。原先从同物体/模态run填充手动路径，2026-11-30起新任务改为自动选择：编码器使用原固定初始化（视觉ImageNet、触觉seed43，按模态启用），预测器按物体/协议/场景元数据优先查找`logs/paper_grasping/occlusion/`，回退到已有run中校验文件摘要的预测器；同条件优先`{Object}_v3/predictor.pt`，其余按路径稳定排序。缺失时禁止提交，可点击“重新匹配”发现新文件；资源来源可展开查看，真正启动时仍执行原加载器的权重/源码/当前场景严格校验。旧排队任务显式路径保留，新任务入队后固定解析结果；`manager.py`以argv直接启动原`train.py`，headless、环境数/种子/预算显式传参；`metrics.py`读取实际日志/TensorBoard；`verify_checkpoint.py`在独立CPU进程调用原严格来源加载并核对task/seed/envs/预算与`completed_steps`。队列、控制台日志存于被忽略的`training_dashboard/data/`，权重仍保存至原`logs/paper_grasping/training/<task>/<run>/`。

服务启动/重启默认暂停；当前Paper训练按Python脚本路径＋PID创建时间接入并仅监控。初版只允许单任务串行；2026-11-30新增单开/双开选择，已有训练占用相应名额。添加任务可编辑名称/配置/预估分钟，支持排序、移除和从头重新排队；移除保留历史，不删除run。开启自动接续后按所选上限补充空位，进程结束后仍占用名额，最终权重校验成功才释放；非零退出或校验失败自动暂停后续启动，其他正在运行的任务继续。面板启动的进程可单独停止，身份不符拒绝信号；暂停队列、关闭网页和退出面板服务均不停止训练子进程。训练速度/ETA来自实际策略步与日志时间；新方法无足够记录时显示待估计，手动预计耗时只用于展示。训练窗口/累计成功率明确分列，不能替代1300点正式评测。

验证：11项CPU离线检查使用短模拟进程覆盖串行、校验等待、失败暂停、PID身份、外部监控、停止、队列持久化/编辑/排序/移除、目录绑定、ETA及HTTP请求令牌；真实浏览器1440/390宽度、快捷配置/详情及隔离队列增删改排序无脚本异常，旧VTP 200k权重严格CPU校验通过。未启动Isaac或真实排队训练。用户待验证：空闲时运行上述服务，添加一个实际需要的任务并开启自动接续；应仅有一个Paper训练进程，结束后显示已完成并保留`agent_<预算>.pt`，下一任务随后启动；失败时应暂停。耗时训练沿用原命令及预算，由用户运行。

2026-11-27补充：`leaderboard.py`和`GET /api/leaderboard`只读扫描已有评测，核对summary、schedule与trials的完整性/计数/位置，并按环境ID＋checkpoint哈希＋评测协议合并；回放和未完成结果不排名。物体/视觉配置/场景/奖励成功定义/评测种子/并行环境数/轮数等不同则分组；默认选择Cuboid Downsample32 v3、128环境、评测seed42的一轮协议和200k训练预算，训练种子分别列出。页面提供均值、同权重评测样本标准差、次数/总计数、训练开始时间/耗时、种子/预算/并行数、checkpoint与逐次结果明细，支持筛选和CSV导出；默认包含全部完整评测，次数可超过之前指定的五次，不代表多个独立训练。时间优先队列进程记录，历史TensorBoard首末事件窗口标注近似，缺失显示未知；预算来自训练manifest，不从权重文件名推断实际训练步数。结果约30秒自动更新，手动刷新可立即重扫；完整快速检查为`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q training_dashboard/tests`，22项通过，桌面/手机浏览器及CSV导出已验证，未启动Isaac或训练。

排行榜独立地址为`http://127.0.0.1:8787/leaderboard`，队列页与排行榜分别加载控制脚本，公共格式化/HTTP函数位于`static/shared.js`；旧`/#leaderboard`链接自动跳转。显示数量可选5/10/全部，默认10条并在浏览器保存选择；数量限制在筛选之后应用，CSV导出完整筛选结果，不受页面显示上限影响。

2026-11-30更新：前端将相同环境ID、评测协议、训练预算与训练环境数的权重归为一组，组内按训练种子排列，保留各权重的成功率/时间/来源明细并支持折叠。先对单权重全部评测求均值，再平均同种子多份权重，最后对不同种子等权平均用于组排名；种子间样本标准差单列，单种子不估计该波动，不与同权重的重复评测波动混用。5/10/全部改为环境组数量，筛选后重算分组与排名；CSV按组导出全部匹配权重，并追加组均值、种子间标准差、种子数。接口、原始评测统计与调度不变，无需重启服务；快速分组检查：`node --test training_dashboard/tests/test_leaderboard_groups.cjs`（6项通过）。

添加/编辑任务使用注册表驱动的“融合方式→物体→视觉输入”联动选择，`Catalog.public().task_options`保留真实task ID与对应元数据；不解析/拼造task名称，也不新增注册组合。无视觉模态显示“不使用视觉”，单一组合自动固定；高级入口支持按完整ID搜索并反向同步选择。切换任务保留用户填写的训练参数和自定义名称，重新匹配编码器/预测器；原`tasks`列表和任务提交接口保持兼容。相关离线检查增至24项，新增元数据一一对应及消融/拼接有效组合覆盖；浏览器已用拦截请求核对新增与编辑payload，不创建实际任务。

2026-11-30补充：队列页“同时训练”可选单开1项/双开2项，`PUT /api/queue/settings`严格接受整数`max_parallel=1|2`并沿用请求令牌保护，设置保存在原SQLite；重启保留上限但队列仍默认暂停。发现进程与持久化活跃任务去重计数，权重校验保留名额；每个调度周期最多新启一项，双开按周期补足空位。切回单开不终止现有任务，暂停时修改上限不启动任务；原训练配置和checkpoint均不变。
验证仅使用短CPU模拟进程、隔离HTTP和Node DOM/请求桩，不启动Isaac或真实训练。用户刷新面板后可选择双开，再明确开启自动接续；有两项已排队任务时最多同时启动两项，第三项等待空位；切回单开后两项继续、后续不再补满双开。显存容量和同时训练吞吐尚未验证；设置交互快速检查为`node --test training_dashboard/tests/test_parallel_ui.cjs`。

2026-11-30补充GPU监控：`gpu.py`使用独立后台线程，每3秒通过只读`nvidia-smi`查询全部GPU及计算进程，每条查询超时2秒；`GET /api/gpu`只返回缓存，不进入队列锁或执行采样。初版独立GPU区已收进顶部原“已完成”摘要卡，以GiB显示显存并附利用率/温度；点击详情打开弹窗，运行记录保留已完成任务。详情保留MiB显存占用/总量/驱动报告可用量、GPU利用率、显存读写忙碌比例、温度、功耗/上限、风扇及驱动/P-state，并可展开按GPU UUID归属的PID/进程显存；活跃任务按PID关联名称，图形进程未列入计算进程表，整卡占用包含所有用途。
`N/A`/不支持/非有限数不补零；整卡采样失败保留原读数与成功时间并标记过期，进程查询失败不隐藏整卡指标，HTTP故障也不影响队列显示。真实3090采样与11项CPU/HTTP检查、10项Node交互回归通过，未启动新训练或进行浏览器视觉验证。用户刷新后检查采样时间持续更新，并与`nvidia-smi`即时值近似一致（采样时刻不同允许波动）；快速检查：`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q training_dashboard/tests/test_gpu.py`及`node --test training_dashboard/tests/test_gpu_ui.cjs`。

2026-12-03更新评测展示与调度：`static/evaluations.js`按每个模型的`batch_id`合并五次独立评测，一组一张卡片，显示已完成次数、累计点数进度、成功率与整组预计剩余/结束时间；没有批次的历史单次记录保持独立。成功率仅汇总通过完整结果校验的次数（成功数之和/回合数之和），失败/取消不作为零成功率混入；预计耗时使用当前轮有效ETA及已完成轮次平均耗时，无有效采样或停滞时不推算。展开保留每次进度、错误、日志、取消排队操作并跨刷新保持展开；原SQLite记录、独立输出与评测协议不变。

`manager.py`与`evaluation_queue.py`在共享锁下允许最多1个训练和1个评测并行，评测之间仍串行；有待评测或外部评测时训练有效上限为1，所选`max_parallel`保持并在评测清空后恢复。若已有两个训练/权重校验占位，继续原任务，空出一个名额后开始评测；发现进程和面板任务去重占位，重启按PID/创建时间接入。训练暂停只暂停新训练，不暂停已预约评测；训练失败暂停与原有身份/权重检查保留。训练页通过`effective_max_parallel`和`evaluation_reserved`解释临时上限，评测无需等待整个训练队列清空；不改变环境数、种子、五次独立启动或checkpoint。

快速回归命令：`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q training_dashboard/tests/test_evaluation_queue.py training_dashboard/tests/test_dashboard.py`（44项通过）和`node --test training_dashboard/tests/test_pending_ui.cjs training_dashboard/tests/test_parallel_ui.cjs`（20项通过）。用户验收：刷新`/evaluations`应看到每模型五次一张卡，展开能查看逐次日志；自动接续开启且已有1训练时点击评测，应同时保留1训练PID与1评测PID，第二个训练等待，评测清空后按原设置补位。代理未新启动Isaac/训练/评测，实际GPU显存、吞吐和浏览器视觉待验证。

2026-12-03补充失败记录删除：整组均为`failed`的评测卡片显示“删除失败记录”，通过带令牌的`POST /api/evaluations/<batch_id或旧单次id>/delete`整组移出列表。服务端在共享锁内重新验证全部状态、PID/创建时间及子进程退出状态，事务写入`deleted_at`，默认查询和调度过滤已删除项；重复请求幂等。SQLite留档、模型、日志和评测目录均保留，不影响其他批次或正在运行的任务；含成功/排队/启动/运行/取消项的组不可删除。用户点击后卡片应消失、刷新和服务重启后保持；快速回归为`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q training_dashboard/tests/test_evaluation_queue.py`（29项）和`node --test training_dashboard/tests/test_pending_ui.cjs`（19项），浏览器视觉点击未由代理验证。

### 20. 独立两层柜内取出：paper_cabinet_grasping

- `TacEx-Paper-Cabinet-VTPConcat-Full-Cuboid-v1` 位于独立同名任务包/脚本目录，日志在 `logs/paper_cabinet_grasping/`；复用冻结编码器、VTPConcat及PPO，独立控制/环境/manifest，不改变旧Paper源码身份。局部+X向柜内；上层支撑面0.72m、柜口X=0.50m、两层开放柜/下层为空；初始TCP(0.40,0,0.79)m，七关节弧度及完整几何见新包protocol/scene。
- 五维XYZ/yaw/开合，每步追踪水平完整朝向；Actor视觉256＋四路触觉1024＋本体18=1298，Critic30，合计1328。靠近2.5、无接触门控的归一化物体向外位移2.5、一次性成功1000；物体角点全部X<0.45m、最低点>0.73m、左右内GelPad目标法向接触各≥1N且线速<0.1m/s连续15步成功。跌落至支撑面下10cm或机器人低于地面失败，300步timeout；柜体接触仅统计。新任务从头训练，拒绝旧抽屉完整checkpoint，源码/资产/场景绑定独立校验。
- CPU检查：`python source/tacex_tasks/test/test_paper_cabinet_offline.py`。用户仿真验收：`python scripts/paper_cabinet_grasping/smoke.py --num_envs 2 --steps 310 --enable_cameras --headless`；要求`smoke passed`、实际USD初始TCP≤5mm/朝向≤3°、水平跟踪和局部reset/超时及有限维度通过。该检查不证明成功抓取；再运行`python scripts/paper_cabinet_grasping/preview.py --num_envs 1 --enable_cameras --scripted`，观察全景和实际策略相机窗口，要求局部可见、无穿插，并完成至少一次真值辅助取出保持。实际USD/接触/遮挡/抓取均待验证；诊断动作不能作为策略结果。
- 短训练：`python scripts/paper_cabinet_grasping/train.py --task TacEx-Paper-Cabinet-VTPConcat-Full-Cuboid-v1 --num_envs 2 --timesteps 256 --seed 42 --enable_cameras --headless`，要求损失有限并生成可恢复`agent_256.pt`；正式默认128环境/seed42/200000向量步。回放：`python scripts/paper_cabinet_grasping/play.py --checkpoint <run>/checkpoints/agent_200000.pt --gui`；评估：`python scripts/paper_cabinet_grasping/evaluate_grid.py --checkpoint <run>/checkpoints/agent_200000.pt --num_envs 32 --rounds 1 --enable_cameras --headless`，要求`complete=true`、273个唯一位置，输出trials.csv与summary.json。所有Isaac/GPU运行未由代理执行。

#### 20.1 v1 奖励修订与旧协议

- v0原定义为`outward=2.5×progress×双侧目标接触≥1N`，保留其注册和历史产物；v1改为`outward=2.5×progress`。progress仍为`clamp((reset_x−object_x)/(reset_x−0.425),0,1)`，向内移动/未越过初始位置为0，空手后退不改变progress；推动可获部分奖励。最终成功仍须双侧夹持、离架、整体出柜与低速连续保持15步，未改变观测、动作或网络维度。
- v1元数据为reward version2、`cabinet_extract_ungated_outward_v1`，v0为version1、`cabinet_extract_three_terms_v0`。严格task/version/source校验不放宽，旧柜内完整checkpoint不能作为v1续训；本次未登记旧源码兼容迁移，旧产物严格加载仍受源码身份限制。新实验使用上述v1命令从头训练，物理与评估网格不变。
- 已完成compileall/diff及静态契约检查；更新离线用例但按用户要求未运行。用户可执行`python source/tacex_tasks/test/test_paper_cabinet_offline.py`，通过标准为全部用例OK，覆盖v1无接触向外奖励、静止/向内为0、v0门控、未夹持不成功及旧协议拒绝；实际物理行为与学习效果仍待用户验证。

### 21. Paper 训练性能诊断（代码已提供，尚未运行）

- `tools/profile_paper_training.py`复用Paper原配置、模型、训练器和严格checkpoint加载；运行时包装位于`tools/paper_training_timing.py`，均在原Paper源码身份哈希范围之外，不改正在运行的进程或实验源文件。只做诊断学习，不生成可续训checkpoint；禁用磁盘checkpoint/TensorBoard和奖励控制台写入，其余训练循环及原日志标量读取保留。默认预热256步、测量512步，均须为配置rollout的正整数倍。`--checkpoint`保留原seed/环境数；比较不同环境数须从头诊断并使用同一编码器/预测器来源。
- `--timing_mode sync`在阶段边界同步当前CUDA设备；分组exclusive耗时互斥、总和100%，明细inclusive允许嵌套重叠、不可相加。输出物理、渲染与相机读回、触觉/Taxim、编码器、PPO、策略推理、rollout记录、环境及other占比/次数/每次毫秒和按占比排序的优化方向；同步引入开销，other包含边界与调度开销，不能把该模式吞吐当正式速度。`--timing_mode wall`只同步测量起止、不包装阶段方法，用于端到端吞吐比较，不提供阶段占比。报告记录实际已启用优化；不会开启仅评估缓存，不承诺任何加速收益。
- 用户运行示例（当前训练完成后单独执行，不与其他GPU任务混跑）：`conda run --no-capture-output -n isaaclab_2.1.1 env TERM=xterm python tools/profile_paper_training.py --task TacEx-Paper-VTP-NoGRU-Downsample32-Drawer-Occlusion-Cuboid-v3 --checkpoint logs/paper_grasping/training/TacEx-Paper-VTP-NoGRU-Downsample32-Drawer-Occlusion-Cuboid-v3/2026-11-30_10-16-27_874622/checkpoints/agent_200000.pt --warmup_steps 256 --measure_steps 512 --timing_mode sync --headless`；该checkpoint须先实际生成。输出`logs/paper_grasping/profiling/<task>/<timestamp>/timing.json`及实际agent.yaml。通过标准为`complete=true`、测量512步、sync恰好4次PPO更新、分组占比和约100%；另以wall模式同配置比较吞吐。PyTorch显存峰值不包含RTX/PhysX，需同时观察nvidia-smi。
- 纯CPU计时器验证代码：`python -m unittest discover -s tools/tests -p test_paper_training_timing.py -v`，覆盖嵌套互斥、同组重入、预热排除、wall无额外阶段同步、异常/实例方法恢复及不完整窗口。代理只做语法与静态接口检查，按用户要求未执行单测或真实性能测量；实际耗时比例、最优环境数和优化收益均待确认。

## 第三部分 数据流

### 1. 总体数据流

```text
policy action
  -> OccludedGraspingVisionFourTactileBoxEnv._pre_physics_step
  -> OccludedGraspingVisionFourTactileBoxEnv._apply_action
  -> Isaac Sim physics/render/sensor update
  -> OccludedGraspingVisionFourTactileBoxEnv._get_observations
  -> skrl policy/value model
  -> OccludedGraspingVisionFourTactileBoxEnv._get_rewards
  -> OccludedGraspingVisionFourTactileBoxEnv._get_dones
```

训练入口：`scripts/reinforcement_learning/skrl/train.py:main`。

评估入口：`scripts/reinforcement_learning/skrl/play.py:main`、`scripts/reinforcement_learning/skrl/play_bucket.py:main`。

核心环境：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_box.py:OccludedGraspingVisionFourTactileBoxEnv`。

### 2. 原始环境观测

环境观测由 `vt_box.py:OccludedGraspingVisionFourTactileBoxEnv._get_observations` 构建，并以 `{"policy": obs}` 形式返回给 Isaac Lab / skrl wrapper。

配置定义位于 `vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.observation_space`。

主要观测组：

- policy 可用：`proprio_obs`、`third_resnet`、四路 tactile feature。
- critic privileged：object pose/vel、gripper pose/vel、target relative position/distance。
- 额外统计/aux 输出：随派生环境和策略变体变化，需逐个 YAML 与 env class 确认。

`TacEx-T-{Scene}-{Object}` 触觉 + 本体 baseline 由 `vt_tactile_box.py` 提供，actor policy observation 会移除 `third_resnet`，只保留 `proprio_obs` 和四路 tactile feature；critic privileged keys 不变。

### 3. 视觉数据流

现实参考对齐 Cube 分支使用相同的 frozen ResNet18 编码路径，但传感器和时间契约为：

```text
aligned simulation camera: direct 224x224 RGB @ 30 Hz
  -> centered 300 px-focal coverage render
  -> fixed GPU warp to calibrated K=[338.742544,0,123.748857;
                                     0,340.550811,120.393372;
                                     0,0,1]
  -> clean task: no image or scene appearance randomization
  -> DR task, episode-fixed per env:
       calibrated pose * delta XYZ/RPY
       -> GPU focal/principal-point affine warp
       -> brightness/contrast/saturation/gamma/hue/white balance/blur
       -> frame-wise Gaussian pixel noise
       -> per-env near-black plate/backdrop colors centered on Clean
       -> batch-global DomeLight only on full-batch reset
  -> DR range scale: 0.00 through step 100k (exact Clean visual path)
                     linear 0.00 -> 1.00 from 100k to 220k
                     full range from 220k to the 300k training end

Real-Alignment deployment camera: 640x480 RGB @ 30 Hz
  -> crop x=[100,500), y=[34,432) to 400x398
  -> bilinear resize to 224x224

both paths:
  -> ImageNet normalization
  -> frozen ResNet18 in eval mode (BatchNorm running statistics never update)
  -> wrist_resnet [N, 512]
```

Clean task 为 `TacEx-Sim2Real-Cube-Real-Alignment-v0`，DR task 为 `TacEx-Sim2Real-Cube-Real-Alignment-DR-v0`。两者的 `proprio_obs [N,15]`、`action_history [N,4]`、policy 输出 `[dx,dy,dz,gripper_total_width_delta]` 及全部控制/奖励语义一致，只有随机化 profile 和日志目录不同。DR 参数不进入 Actor/Critic observation，课程阶段是全局训练进度而不是特权状态。Cube Actor 在 policy model 内执行 `tanh`，因此 deterministic mean 在训练、play 和 export 中统一位于 `[-1,1]`。

Privileged reward/control diagnostic 使用另一条 Actor 数据流：

```text
cube root position world - env_origin       -> privileged_cube_pos [N,3]
left/right fingertip world midpoint
  - env_origin                              -> privileged_gripper_pos [N,3]
cube position - gripper midpoint            -> privileged_target_pos [N,3]

concat(proprio [N,15], history [N,4],
       cube/gripper/target positions [N,9])  -> MLP Actor [N,28]
                                             -> tanh action [N,4]
```

该路径不创建 RGB camera、不读取 pixel buffer、也不构造 ResNet18。后续 IK、奖励和 done 复用 Clean 实现，但显式保留旧的夹爪 `2 mm/step` 和物体 `x/y ±10 cm` reset 配置；位置真值不可在现实部署侧获得。

动作历史时序为：

```text
actor action a_t
  -> finite check / per-dimension scale / clamp
  -> xyz processed command [0.025*x, 0.025*y, 0.025*z]
  -> requested total-width delta 0.005*g
  -> cached desired_width = clamp(previous_desired_width + 0.005*g, 0, 0.08)
  -> observation history for transition: action_history_{t+1} = detach(p_t)
  -> IK plus symmetric finger targets desired_width/2 during transition t -> t+1
  -> observation o_{t+1}
```

当前 Clean/DR Real-Alignment v9 的 `action_history` 逐维 scale 为 `[0.025,0.025,0.025,0.005] m`；保留的 v8/v7 contract 分别为 `[0.025,0.025,0.025,0.002]` 与 `[0.010,0.010,0.010,0.002] m`。第四维记录请求的总宽度增量，即使缓存目标已在 0/80 mm 边界而被 clamp，也保留请求值。缓存宽度每个 policy step 只更新一次，后续 `_apply_action()` 只重发同一目标。Sim2real Cube 禁用 privileged `dz` gate，因此前三维 history 与送入 IK 的请求 XYZ 一致；随后仍可能受 IK、关节限位和工作空间约束。Cylinder 保留 legacy gate 和 uniform `0.05` processed history。

当前 `sim.dt=1/60 s`、`decimation=2`：physics 为 60 Hz，camera/render/policy/action/observation/reward/history 为 30 Hz。每个 policy step 内，`_apply_action()` 在两个 physics substep 重发同一缓存夹爪目标，但总宽度只在 `_pre_physics_step()` 累加一次。`episode_length_s=5.0`，所以 timeout horizon 为 150 个 policy steps。

批量 rollout 诊断的数据流为：

```text
saved env.pkl + exported Actor metadata/hash
  -> exact saved environment config
  -> uint8 RGB + action_history + proprio_obs
  -> CPU TorchScript Actor
  -> normalized action [N,4]
  -> environment processed action / IK / gripper target
  -> pre/post transition snapshots
  -> NPZ [T,N,...]
  -> offline CSV + episode-step action/state plots
```

DirectRLEnv 在 `env.step()` 内自动 reset 已完成环境，因此 collector 的 `next_*` 对 done transition 表示 reset 后的新 episode 状态；离线 state plot 会排除这些 done transition，CSV 保留原始值并同时提供 `done` 字段。

Real-Alignment 抓取中心数据流为：

```text
panda_leftfinger pose  + local [0,0,0.045] -> left fingertip world position
panda_rightfinger pose + local [0,0,0.045] -> right fingertip world position
                                                |
                                                v
                                    midpoint of both fingertips
                                      -> reach reward distance
                                      -> critic_gripper_pos
                                      -> critic_target_pos/distance

panda_hand pose + local [0,0,0.1034] -> fixed IK/Jacobian TCP
```

Actor 仍只读取 `wrist_resnet [N,512]`、`proprio_obs [N,15]` 和 `action_history [N,4]`，没有增加 privileged center 输入；critic 继续使用 privileged state，但 Actor 输出后的控制链不再读取方块真值。

1. `vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.third_person_camera` 创建第三视角 `TiledCameraCfg`。
2. `_get_observations` 读取 `self.third_person_camera.data.output["rgb"]`。
3. RGB 被转为 float 并归一化到 `[0, 1]`。
4. `_degrade_third_person_rgb` 可进行 downsample 或 gaussian blur。
5. `self._resnet18` 将视觉输入编码为 `third_resnet`。
6. 若 torchvision 或 encoder 不可用，代码路径会使用零向量，具体运行风险见 `docs/DECISIONS.md` 的 ISSUE-007。

关键路径：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_box.py:OccludedGraspingVisionFourTactileBoxEnv._get_observations`。

### 4. 四路触觉数据流

四路触觉传感器配置：

- `vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.gsmini_left`
- `vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.gsmini_right`
- `vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.gsmini_left_down`
- `vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.gsmini_right_down`

触觉仿真实现：`source/tacex/tacex/gelsight_sensor.py:GelSightSensor._update_buffers_impl`。

数据流：

1. GelSight sensor 输出 `data.output["tactile_rgb"]`。
2. `_get_observations` 将 tactile RGB 转为 NCHW float。
3. 根据 `tactile_encoder_type` 选择 encoder：
   - `resnet`：ResNet18 feature 到 256 维。
   - `cnn`：轻量 ConvNet 到 256 维。
   - `dino`：`SparshFrozenEncoder` 对相邻帧 pair 编码，再经 `project_sparsh_features` 投影；若拼接多个时间 pair，维度会随配置变化。
4. 输出第二部分第 8 节列出的四路 tactile keys。
5. GelFusion 分支 `vt_gelfusion_box.py:OccludedGraspingVTGelFusionBoxEnv` 额外读取当前四路 tactile RGB，与上一帧做绝对差分、阈值二值化，并输出 `tactile_dynamic_stats`。维度为 8，顺序为 left/right/left_down/right_down 每路 `[mean, variance]`。
6. 触觉 + 本体 baseline `vt_tactile_box.py:OccludedGraspingTactileProprioBoxEnv` 沿用同样四路 tactile feature，但 actor 不读取 `third_resnet`。

### 5. 本体状态数据流

本体观测 key：`proprio_obs`。

默认维度：18。依据：`vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.observation_space`。

生成位置：`vt_box.py:OccludedGraspingVisionFourTactileBoxEnv._get_observations`。

组成：robot joint position 与 joint velocity 的拼接。具体 joint 顺序由 `self._robot` 的 articulation data 决定，当前文档不额外推断。

### 6. 跨模态融合

代表 Alpha-GRU 配置：`source/tacex_tasks/tacex_tasks/occluded_grasping/agents/ppo_vt_alpha_gru.yaml`。

已确认输入：

- `vision_key: third_resnet`
- 四路 tactile keys
- `proprio_key: proprio_obs`
- `tactile_time_window: 10`
- `tactile_gru_hidden_dim: 64`
- `tactile_latent_dim: 128`
- `fused_dim: 256`

代表实现：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_alpha_gru_policy.py:OccludedGraspingVTAlphaGRUPolicy.compute`。

其他融合策略：

- Cross attention：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_cross_policy.py:OccludedGraspingVisionTactileCrossAttentionPolicy.compute`。
- Aux heads：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_tactile_cross_alpha_aux_policy.py:OccludedGraspingVTTactileCrossAlphaAuxPolicy.compute`。
- GelFusion-style：`source/tacex_tasks/tacex_tasks/occluded_grasping/vt_gelfusion_policy.py:OccludedGraspingVTGelFusionPolicy.compute`，使用视觉 query 对视觉+触觉静态特征做 cross attention，再拼接原始视觉特征、`tactile_dynamic_stats` 和 `proprio_obs`。

### 7. Actor 数据流

Actor 输入来自环境 observation dict 中的 policy keys。以 `ppo_vt_alpha_gru.yaml` 为例：

```text
third_resnet
四路 tactile feature
proprio_obs
  -> OccludedGraspingVTAlphaGRUPolicy.compute
  -> skrl Gaussian policy distribution
  -> 5D action
```

Actor 输出维度由环境 `action_space = 5` 决定。依据：`vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.action_space`。

### 8. Critic 数据流

Critic 使用 privileged keys。以 `ppo_vt_alpha_gru.yaml` 为例，value network input 包含第二部分第 12 节列出的全部 `critic_*` keys，各自维度见下方第 13 节张量表。

生成位置：`vt_box.py:OccludedGraspingVisionFourTactileBoxEnv._get_observations`。

### 9. 动作到环境

动作定义：`[dx, dy, dz, dyaw, gripper]`。

路径：

1. skrl policy 产生 5D action。
2. `vt_box.py:OccludedGraspingVisionFourTactileBoxEnv._pre_physics_step` 清理 NaN/Inf、缩放动作、加入 action noise，并构造 IK command `[dx, dy, dz, 0, 0, dyaw]`。
3. `vt_box.py:OccludedGraspingVisionFourTactileBoxEnv._apply_action` 调用 differential IK 得到 arm joint target。
4. `_apply_action` 使用第 5 维 action 按 `gripper_step_size` 增量更新夹爪。
5. `_robot.set_joint_position_target(joint_pos_des)` 写入关节目标。

### 10. 奖励计算

奖励函数：`vt_box.py:OccludedGraspingVisionFourTactileBoxEnv._get_rewards`。

已确认奖励项：

- `reach_reward = 1 - tanh(distance / sigma)`
- `lift_reward` 根据物体高度从 `lift_reward_start_height` 到 `success_height` 的进度计算
- `success_reward` 在物体高度达到 `success_height` 后触发
- `drop_after_success` 在已成功后掉落时惩罚
- inner/down tactile contact reward 由触觉 RGB 差分 contact bits 给出

触觉 contact 计算：`vt_box.py:OccludedGraspingVisionFourTactileBoxEnv._compute_tactile_contact_rewards` 使用 reset-time tactile RGB baseline 与当前 tactile RGB 的像素差分。

Real-Alignment 使用 settled-center-relative Cube lift，并额外计算桌面碰撞：

```text
settled_center = reset_center_z + cube_rest_offset + plate_rest_offset
lift_delta = current_center_z - settled_center
lift_progress = clamp((lift_delta - lift_start_delta) / (success_delta - lift_start_delta), 0, 1)
lift_reward = lift_progress
success = lift_delta >= success_delta
table_collision = max(filtered table/robot normal force over 2 physics substeps) > 1 N
reward = 5*reach + 15*lift + 100*success - 10*table_collision
```

RMA-style Student 的每步数据流为：

```text
calibrated wrist_rgb uint8 [N,224,224,3]
  -> frozen ImageNet ResNet18 layer4 [N,512,7,7]
  -> trainable 1x1 conv + 32-channel spatial softmax [N,64]
  -> trainable shared MLP
     -> normalized predicted cube XYZ [N,3]
     -> predicted left/right contact logits [N,2] -> sigmoid probabilities
  -> denormalized predicted cube XYZ in robot-root frame
proprio joint positions [N,7] -> embedded Panda FK -> fingertip midpoint XYZ [N,3]
predicted cube XYZ - fingertip XYZ -> relative target XYZ [N,3]
  -> frozen shared RMAActorCore 30-D features including predicted contact[2]
  -> student tanh action [N,4] -> env.step

sim cube XYZ -> normalized target -> SmoothL1 position loss
sim cube-finger filtered force >= 0.2 N -> contact target[2] -> BCE contact loss
sim cube XYZ + true contact -> same frozen RMAActorCore -> teacher action -> action MSE
```

RMA reward 中的接触项使用同一个 ContactSensor。`rma_contact` 基于左右
finger/gelpad 总力模长是否超过 0.2 N 给奖励。当前 RMA reward 不再包含
cube-finger 世界 XY 切向力惩罚。

该项只作用于 RMA Teacher/Student reward，不进入 Student 部署输入。

Heatmap-supervised Student task 在不改变部署 `forward()` 的前提下，从同一冻结
ResNet18 额外读取 layer3 特征：

```text
calibrated wrist_rgb uint8 [N,224,224,3]
  -> frozen ResNet18 layer3 [N,256,14,14]
  -> trainable 3x3 Conv + ReLU + 1x1 Conv
  -> predicted cube-center heatmap [N,1,14,14]

cube_position_root [N,3]
  -> root_T_camera optical pose + effective Student K
  -> projected uv [N,2] in 224x224 pixels + valid mask [N]
  -> Gaussian GT heatmap [N,1,14,14], sigma default 1.5 heatmap px
```

投影坐标约定为 robot-root/base 坐标中的 cube center 和 camera optical origin；
相机四元数为 `wxyz` 且表示 `R_root_camera`，投影时使用
`R_root_camera.T @ (p_root - t_root)` 得到 ROS optical camera 坐标
`x-right, y-down, z-forward`。位于相机后方或 224x224 图像范围外的样本通过
valid mask 排除 heatmap MSE。DR Student Heatmap task 会读取每环境随机化后的相机
pose、焦距 scale 和主点 shift 来生成对应 GT heatmap。predicted heatmap 的归一化
期望坐标只用于日志和 debug overlay，不进入 Actor 或部署接口。

默认 Student 训练仍冻结整个 ResNet18。若训练脚本启用
`--train_backbone_after_layer2`，则只允许 ResNet18 layer3/layer4 更新，conv1、bn1、
layer1、layer2 及 Actor Core 保持冻结；ResNet BatchNorm 仍保持 eval 模式，避免
训练过程改写 running statistics。

RMA Student DR task 在上述 `calibrated wrist_rgb` 与 Student adaptation head
之间插入全强度视觉扰动；每个 episode 为每环境采样相机 `delta XYZ/RPY`、焦距/主点
warp、brightness/contrast/saturation/gamma/hue/white-balance 和 blur 参数，pixel
Gaussian noise 每帧重采样。板/背景颜色也按 episode 重采样，DomeLight 仅在全环境
batch reset 时更新，因为它属于共享 USD stage。该 task 的 `dr_curriculum_enabled=false`，
所以全部范围从第 1 个 policy update 起生效；RGB shape/dtype 仍为
`uint8 [N,224,224,3]`，本体/history、特权 loss label、动作、奖励与 done 均不变。

Actor Core 在两个动作分支中是同一份冻结参数；动作 loss 仍通过 Actor 对 cube
位置、相对位置与连续接触概率的 Jacobian 回传到 adaptation head。末端 XYZ 由
`proprio_obs[:7]` 在模型内计算，不读取仿真 link 真值；特权 cube XYZ 不进入
Student `forward()`，真实接触标签也不进入部署前向。当前 Actor 不使用 cube
quaternion 或 end-effector quaternion。Teacher/Student 使用相同的 RMA 接触
reward contract：权重3.0、single-contact fraction 1.0；Clean/DR仍使用原公式。

RMA 的策略动作尺度仍与 Clean 相同：第四维为 `0.010*g m` 的总夹爪宽度增量。
只有 RMA copied robot cfg 的 finger actuator 被降低为 `effort_limit_sim=40`、
`stiffness=400`、`damping=40`，用于减少强位置伺服导致的 cube/finger 嵌入。

GelSight RMA task family 复用上述 Actor 数据流，但 Student adaptation 改为视觉/触觉分工：
第三视角 `wrist_rgb` 预测 cube XYZ，`gsmini_left/right` 的 tactile RGB 预测左右接触概率。
RMA contact label/reward 来自 cube ContactSensor 对 `gelpad_left/right` 的两路 filter，
而不是旧 Panda finger body。Teacher 默认不创建 tactile-rendering sensors；GelSight Student
默认创建 tactile sensors 作为部署输入：

```text
gsmini_left.data.output["tactile_rgb"]  -> left tactile preview, 128x96 RGB
gsmini_right.data.output["tactile_rgb"] -> right tactile preview, 128x96 RGB
```

这些 buffer 只用于只读调试脚本 `save_rma_gelsight_preview.py` 或后续扩展；训练默认
不保存 PNG。Teacher/Student Actor observation key、Student
TorchScript 输入输出和 4维 action 均保持与普通 RMA 相同。

方块静止在台面时 lift reward 为 0；现实对齐 5 cm Cube 使用 `lift_start_delta=0 mm`、`success_delta=35 mm`，因此 17.5 mm 对应 lift 0.5。倾角仍计算并写日志，但不作用于 lift、success 或 done。RMA Teacher/Student 中 success 只用于奖励和 episode 统计，不触发 done；episode 仅因 timeout 或严重机器人穿地碰撞结束。木板 ContactSensor 是每环境单一 sensor body，过滤 `panda_link1–7`、`panda_hand` 和两侧 finger，因此方块落桌或 finger 接触方块不会单独触发撞桌惩罚。

基础任务的奖励控制台每 `reward_print_interval=200` 个 policy steps 打印一次。RMA Teacher/Student 单独使用精简行：`reach/lift/success/contact/table` 均为打印时刻跨环境平均后的加权奖励贡献，`total` 为当前平均总奖励，`avg_reward_200` 为最近200步的平均总奖励，`success_window_200` 为该窗口内已终止 episode 中曾达到 success 的比例，`avg_lift` 为当前跨环境平均的质心抬升高度（mm）。TensorBoard `extras["log"]` 仍保留原有完整诊断字段。

### 11. 终止与成功判定

终止函数：`vt_box.py:OccludedGraspingVisionFourTactileBoxEnv._get_dones`。

Done 条件：

- episode timeout
- robot body 低于 `ground_height`

成功判定：

- 成功由物体高度超过 `success_height` 触发。
- success 会 latch 并用于 reward/统计。
- success 当前不直接终止 episode。

### 12. 训练和评估差异

训练：`scripts/reinforcement_learning/skrl/train.py:main`。

- 创建 trainer 并更新 PPO。
- 使用 agent YAML 中的 `timesteps`、`rollouts`、`learning_epochs`、`mini_batches` 等训练参数。

普通评估：`scripts/reinforcement_learning/skrl/play.py:main`。

- 加载 checkpoint。
- 可从 run 目录恢复 `params/env.yaml` 和 `params/agent.yaml`。
- 执行策略并写 play metrics。

Bucket 评估：`scripts/reinforcement_learning/skrl/play_bucket.py:main`。

- 固定物体位置网格。
- 写 trial CSV 和 summary CSV。
- 当前默认 bbox occlusion 关闭时，已确认既有 summary 中 `occlusion_ratio_mean` 可为 `nan`。

### 13. 关键张量表

| 名称 | 默认维度/形状 | 生产者 | 消费者 | 备注 |
| --- | --- | --- | --- | --- |
| action | 5 | policy | `_pre_physics_step` | `[dx, dy, dz, dyaw, gripper]` |
| IK command | 6 | `_pre_physics_step` | `_apply_action` | `[dx, dy, dz, 0, 0, dyaw]` |
| `proprio_obs` | 18 | `_get_observations` | policy | joint position + joint velocity |
| `third_resnet` | 256 | `_get_observations` | policy | torchvision 不可用时可能为零向量 |
| `tactile_left_depth_resnet` | 256 默认；DINO 时间拼接时可变 | `_get_observations` | policy | 左内侧触觉 |
| `tactile_right_depth_resnet` | 256 默认；DINO 时间拼接时可变 | `_get_observations` | policy | 右内侧触觉 |
| `tactile_left_down_depth_resnet` | 256 默认；DINO 时间拼接时可变 | `_get_observations` | policy | 左下侧触觉 |
| `tactile_right_down_depth_resnet` | 256 默认；DINO 时间拼接时可变 | `_get_observations` | policy | 右下侧触觉 |
| `critic_can_position` | 3 | `_get_observations` | value network | privileged |
| `critic_can_quat` | 4 | `_get_observations` | value network | privileged |
| `critic_can_lin_vel` | 3 | `_get_observations` | value network | privileged |
| `critic_can_ang_vel` | 3 | `_get_observations` | value network | privileged |
| `critic_gripper_position` | 3 | `_get_observations` | value network | privileged |
| `critic_gripper_quat` | 4 | `_get_observations` | value network | privileged |
| `critic_gripper_lin_vel` | 3 | `_get_observations` | value network | privileged |
| `critic_gripper_ang_vel` | 3 | `_get_observations` | value network | privileged |
| `critic_target_relative_position` | 3 | `_get_observations` | value network | privileged |
| `critic_target_distance` | 1 | `_get_observations` | value network | privileged |
