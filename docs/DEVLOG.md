# Development Log and Experiments

本文件第一部分记录工程、代码、配置和文档维护变更，第二部分记录已确认与计划中的实验。设计取舍与问题风险见 `DECISIONS.md`，系统说明见 `ARCHITECTURE.md`。

## 第一部分 变更日志

### 2026-12-16 CST — 训练面板默认策略种子

- 新增实验的表单与默认参数接口统一使用 seed 42，可手动指定其他种子。已入队任务、触觉编码器初始化和旧权重保持不变。
- 默认及自定义种子命令测试、6 项面板交互测试通过。重载后核对了网页表单与 9 个任务的默认值，训练进程及队列顺序保持不变。

### 2026-12-15 CST — A2 触觉预训练后冻结 1×1 CNN

- 注册三物体 VTP-DualPretrained、独立 YAML 与面板入口，采集与 B2 共用，训练和短测传 `--pool 1x1`，导出与权重恢复区分池化尺寸。命令见架构 18.31。
- 原有观测10549、动作5、Actor输入274、Critic输入30及物理奖励、成功和终止规则保持。A2 独立训练 PPO，保留 A1、B1、B2 旧产物。
- 97项 CPU 测试和43项 Node 测试通过，另用合成触觉样本和已有三物体视觉资产验证 A2 导出及冻结。GPU 正在训练 Cylinder，未启动 Isaac 短测或正式训练。

### 2026-12-14 CST — VTP 空间触觉 B1/B2 与四目标预训练

- 新增三物体6个任务和面板入口（当前129、含历史183），采集 Taxim 同帧接触标签，支持四目标训练、续训、共享 CNN 导出及隔离短测。用法见架构18.30。
- 保持10549维观测、5维动作、274维动作头输入、30维Critic、物理奖励和终止不变。B1/B2 分别重训 PPO，旧任务以精确源码迁移保留。
- 123项 CPU 检查与43项 Node 测试通过，1项 GPU 对照跳过。9个历史策略 CPU 加载推理和83份训练来源检查通过。唯一 GPU 正在执行 Cylinder 训练，Isaac 短测与正式训练、网格评测未运行。
- 重载后原训练进程的启动时间报告偏差1秒，面板误判失败。核对进程组、原日志、命令行和运行目录后恢复原任务及自动接续，保留原排队顺序，备份见 logs/paper_grasping/diagnostics/spatial_queue_backup_75_niuig。

### 2026-12-12 CST — Cylinder独占调度与GPU故障进程回收

- 停止两项启动第3步即报PhysX GPU 700的Cylinder任务并暂停队列；面板按注册物体信息让Cylinder训练/评测独占，同卡其他面板任务等待，其他物体保留原并行上限。
- 显式GPU内核启动失败/非法访问/OOM触发队列暂停；仅面板持有且PID/创建时间/进程组身份匹配的任务发送TERM，5秒未退出升级KILL，退出后记失败且不验收权重。用户停止30秒未退出升级KILL，强制终止直接KILL；外部训练仍只监控。
- CPU进程/队列回归与6项Node交互检查通过；两项原配置分别单独运行128环境/128步、各64次Adam更新并严格校验checkpoint通过，源码身份不变，无需重训。完整200k/长期并行未运行；700底层触发原因未唯一定位，见ISSUE-022及诊断validation.json。

### 2026-12-09 CST — 离线XY/遮挡ResNet预训练与冻结视觉PPO

- 新增静态随机位置RGB32采集与独立PyTorch预训练入口：先保存原TiledCamera画面/姿态，再无物理步回放标注几何bbox遮挡；标注相机默认每批8个并销毁释放，数据按5mm空间单元分组70/15/15。ImageNet ResNet18双头监督XY及遮挡，固定BN、头部热身/微调、验证选模与续训/冻结资产导出。
- 新增`VTP-VisualPretrained`与`VTP-WeightedConcat-VisualPretrained`三物体6个task（当前123/含历史177），仅迁移冻结ResNet，原PPO/运行标准化/遮挡头保持；观测10549/动作5/动作头274或530/Critic30及物理奖励终止不变，新方法需独立训练。资产记录物体/场景/双目标/权重摘要与来源，面板缺失时不回退ImageNet。
- 64项CPU检查（新增11、相关回归47、面板6）及69份旧来源判定通过；真实2环境采集16点/分批标注12点、两轮小数据预训练、两套128步PPO保存/严格加载和WeightedConcat155步评测态smoke通过。面板6项可选，重载后保留训练PID2636738及原自动接续/并行设置；正式20000点/50轮与抓取成功率未运行，见架构18.29。

### 2026-12-08 CST — VTP / WeightedConcat 视觉仅位置监督与缓存特征PPO

- 新增`VTP-VisualPosSup`和`VTP-WeightedConcat-VisualPosSup`三物体共6个task（当前117/含历史171）；独立`methods/visual_pos_supervised/`、两份YAML和面板标签，现有训练/续训/网格评测/轨迹与α入口复用。
- 采集固定CNN并缓存同一次动作前向的256维特征；PPO保持4轮，仅更新融合/动作/原遮挡头/Critic；随后CNN与位置头仅按当前局部XY MSE训练1轮，独立Adam2.5e-5/128图梯度累积，两个优化器随checkpoint保存。FP32、无EMA，监督更新导致的特征漂移单独记录。
- 观测13367/动作5/动作头274或530/Critic30、触觉历史与物理/奖励/成功终止保持；新方法需独立训练，旧产物保留、跨方法加载仍拒绝。47项CPU检查及65份旧来源判定通过；VTP128环境测量轮43.455秒/128步（2.946步/秒），WeightedConcat两环境训练128步保存/加载双优化器与155步场景smoke通过，完整评测/长期成功率未运行，见架构18.28。

### 2026-12-08 CST — VisualPosAux 用显存提高PPO吞吐

- 两种VisualPosAux新增独立throughput YAML并用于新训练：关闭CNN梯度检查点、128图分块；每个原1024样本minibatch按128分块反向，归一化/梯度裁剪/Adam仍各一次，rollout128/epochs4/minibatches16及两组学习率保留。
- 原checkpointed YAML与旧run配置保留，续训默认按保存配置，可显式`--visual_memory_profile throughput`；manifest记录执行配置。观测13367/动作5/奖励/成功终止/模型参数形状不变，已有VisualPosAux权重无需重训，但浮点归约及随机数消耗顺序可能影响具体轨迹。
- 3项累积梯度/实际PPO更新对比与13项视觉辅助CPU检查通过；64份旧来源判定不变，已停VisualPosAux来源兼容。128环境两轮GPU诊断完成，测量轮79.756秒/128步（1.605步/秒），nvidia-smi峰值15413MiB；WeightedConcat两环境155步相机/超时/成功重置smoke通过。日志在`logs/paper_grasping/diagnostics/visual_memory_throughput_20261208/`，长期速度与成功率未验证。

### 2026-12-08 CST — VTP / WeightedConcat 可训练视觉与位置监督

- 新增`VTP-VisualPosAux`与`VTP-WeightedConcat-VisualPosAux`三物体共6个task，当前111/保留后165个；Actor内训练ResNet，加入当前env-local XY MSE，触觉CNN/十帧GRU和两种原融合保留，接入训练/续训/评测/轨迹/α及面板目录。
- 新任务观测13367维，图像float32 RGB32由Actor上采样224；动作头274/530、动作5维、Critic30维、物理/奖励/150步/成功规则不变。视觉特征用原融合LayerNorm，不沿用冻结特征running scaler；CNN独立学习率/固定BN统计/分块检查点，训练权重随agent保存。新task需重训，旧task/产物不覆盖。
- 45项CPU检查通过（新增13、协议7、物体矩阵5、两个原方法各7、原模型/PPO6）；64份旧训练manifest来源判定不变，真实旧权重/scaler和视觉初始化核对通过。面板在空闲暂停状态重载，API确认6项可选且仍暂停；Isaac/GPU smoke、显存与成功率未运行，验收见架构18.27。

### 2026-12-08 CST — 回放器按策略、评测记录和位置浏览

- 扩展原`view_paper_failure_cases.py`，新增离线目录模块`paper_replay_catalog.py`：扫描完整轨迹，支持批次/方法/训练seed筛选、指定run、初始点及GUI策略/评测/点号切换；成功和失败均可查看，原`--analysis`与附加102记录保留。
- NPZ按选择加载、LRU最多4条；跨policy必须共享scene/camera/关节/动作尺度/dt/成功协议，并保留来源与NPZ哈希、执行前后动作对齐、2mm FK检查、第三视角、暂停/逐帧/慢放。仅显示记录，不改训练/评测、观测/动作/奖励/checkpoint，无需重训。
- 21项CPU检查、35次评测/45500条目录索引、60条选定真实轨迹及旧9条回放记录校验通过；GUI本次未启动，用户按架构18.11命令验收策略/评测切换保留点号、第三视角同步与短成功记录的进度条。

### 2026-12-08 CST — 训练队列网页开机启动

- 本机安装并启用用户级`~/.config/systemd/user/tacex-training-dashboard.service`，开启用户linger，使8787网页在开机后无需登录即可启动；使用既有Isaac Lab解释器、仓库和SQLite数据，异常退出后自动重启。
- 服务使用`KillMode=process`，保留面板退出不终止训练/评测子进程的约定；训练队列沿用启动默认暂停，不改训练/评测参数、观测、奖励或checkpoint。
- 单元配置校验通过，服务`enabled/active`、`Linger=yes`，首页与状态接口HTTP 200、37条训练记录保留、调度无异常；未重启整机，重启后访问8787应正常显示原队列。

### 2026-12-07 CST — 原回放列表追加 VTPConcat grid102 成功记录

- 按用户要求保留原界面/命令和8条VTP失败记录，仅通过`paper_replay_extra_recordings.json`追加已存VTPConcat的grid102/73步成功轨迹，默认9条；`--grid_indices 102`列出两条VTP失败与一条Concat成功，无新增对比模式或按钮。
- 附加记录独立核对来源/NPZ身份，不改12次VTP统计；跨task仅复用匹配场景、关节、动作尺度、dt及奖励协议的显示场景，不加载或混用策略；切换到73步记录时调整既有进度条范围，训练/checkpoint不变。
- 14项离线检查通过，真实3条102记录和默认9条来源/轨迹校验通过；语法/静态检查通过，新增记录的GUI切换本次未运行。

### 2026-12-07 CST — 修复离线回放器第三视角导入与退出阻塞

- 实际Isaac Lab2.1.1启动定位到第三视角转换函数导入路径错误，改为`isaaclab.utils.math`；新增初始化进度与Kit关闭前异常输出。另在退出前清理SimulationContext停止回调，避免该版本STOP后等待PLAY造成黑屏挂起。
- 新增可选`--render_frames`限次渲染验收，默认0保持交互；不改历史记录、相机参数、训练/评测观测/5维动作/奖励或checkpoint，无需重训。
- 12项离线检查及语法通过；首次有界GUI复现导入错误与关闭阻塞，修复后单记录CPU显示场景/第三视角/3次渲染/FK检查通过且正常退出（约21.4秒、采样总显存峰值3659MiB）；另已打开8条记录并暂停首帧，截图确认主视口/第三视角/动作面板可见，证据在`paper_failure_viewer_startup_20261207_h8a1mx_q/`。

### 2026-12-07 CST — VTP 共同失败位置的双记录/第三视角离线回放

- 新增独立 `view_paper_failure_cases.py`，按来源哈希重算12次评测的失败交集45/48/49/102，并读取E01/E02两次已存记录，共8条150步超时轨迹；不改旧单轨迹播放器或历史产物。
- 单显示场景支持记录切换/逐步/慢放/执行前后姿态及原始均值与执行命令，另建使用原相机内外参的224×224固定USD视口；明确标为重渲染，未保存历史RGB。无Actor、传感器或物理step，训练观测/5维动作/奖励/终止/checkpoint不变，无需重训。
- 11项新增离线检查、8项原播放器检查、8条真实记录来源/NPZ哈希及语法检查通过；GUI/第三视角渲染与运行时FK验收未运行，按架构18.11命令由用户验证。

### 2026-12-07 CST — VTP 128 环境跨进程渲染与直接光照降噪可逆对照

- 新增独立 `probe_paper_render_repeatability.py`，沿用真实 checkpoint/128 环境原调度，直接读取既有 RGB annotator，记录相机矩阵、Kit/渲染帧号及实际设置；8份完整静态采集覆盖68阶段/4500次render，物理步与状态变化均0，证据见 `logs/paper_grasping/diagnostics/vtp_render_repeat_20261207_a9hq_et2/findings.json`。
- 两进程在无AA/RR及相关缓存/降噪的控制条件下，对应帧RGB可逐像素一致；只切直接光照 `denoisingTechnique` 0→5→0→5，跨进程差异随之出现/消失/再现。原AA/RR组合只关该项仍有残差，内部kernel/历史初始化尚未唯一分离；不作为单环境等价或闭环成败结论。
- 7轮正常退出；1轮完整保存后监控会话143退出、子进程退出码未知，单列；另1轮Carb事件字典适配错误修正后排除。语法与离线设置/图像/状态校验通过，GPU恢复空闲；正式观测/5维动作/奖励/成功标准/旧checkpoint不改，无需重训，诊断图像不能混入原协议成功率。

### 2026-12-07 CST — VTP 视觉渲染分叉的静止场景定位

- 新增实验产物中的静态双RenderProduct探针，同一场景/位姿比较1视图与128视图，采集实际Carb设置、RGB/深度与HDR/法线/底色；捕获期间0物理步、物理状态差0，深度平均差约2.16e-7m。证据在`logs/paper_grasping/diagnostics/vtp_render_cause_20261207_z_ty1cmw/findings.json`。
- 有效关闭DLSS/RR后RGB仍不同；同一拼图的相邻相同视图也有HDR差异，最早定位到直接光照着色链路，尚未唯一隔离内部采样/复用机制。AA关闭须先解除limitedOps；被覆盖的AA/采样式光照关闭请求不计有效消融，不能宣称DLSS跨图污染或关灯是修复。
- 5个探针进程完整结束，1个AOV试验切回RR后捕获失败，仅保留前4条件并由后续完整native探针复核；语法检查通过。正式观测/5维动作/奖励/渲染配置/checkpoint均未改，无需重训；临时诊断渲染不作为原协议评测，GPU已恢复空闲。

### 2026-12-07 CST — VTP grid49 单环境/128环境授权运行对照

- 用户授权后完成6个headless实时闭环回合：128环境两轮均150步超时；普通单环境90步成功、仅对齐原点79步成功、增加静态可视邻居83步成功；单物理环境保留128路实时视觉拼图后150步超时。产物与完整命令在`logs/paper_grasping/diagnostics/vtp_single_compare_20261207_6w3ybbkn/`。
- 同一GPU上仅交换两轮128运行的首步视觉特征，精确恢复对方均值动作；真实同输入policy批次1/128误差至多约1.49e-4。拼图对照仍有128路视觉渲染、单路策略/四路触觉，且不是轨迹等价；每个单环境条件仅一轮，GUI/其他位置未验证，不改变训练/奖励/checkpoint或要求重训。
- 2次拼图适配器初始化失败单列为无效尝试；修正试验适配器Torch/Warp类型后完成回合。诊断比较显式报告`diagnostic_overrides`，位置脚本在Kit关闭前打印异常；19项CPU检查、语法检查通过，结束后GPU恢复空闲。

### 2026-12-07 CST — VTP 单环境复现对照记录

- 位置观察脚本新增可选`--audit_output`：只保存目标回合已有原始/标准化观测、图像、均值动作、α与自动reset前物理状态；新增离线比较入口，按观测key报告首次分叉并区分Actor读取字段。
- 修正观察脚本用schedule seed覆盖已恢复环境seed的问题，使其与正式评测一致；seed43观察行为可能改变。10549维VTP观测、5维动作、奖励/成功/物理及checkpoint结构不变，无需重训；记录有CPU拷贝同步开销，不保证历史成败。
- 5项新增CPU记录/比较/seed契约检查、14项原位置脚本检查、真实旧agent/scaler的CPU记录集成、语法/来源校验通过。合成输入CPU批次对照最大均值差约1.4e-5、该样本裁剪命令相同；初次交付时Isaac闭环对照未运行，后续验证见同日授权运行记录。

### 2026-12-03 CST — 三物体 VTP-VisionConcat

- 新增独立Downsample32三物体task/Actor/YAML，在原VTP的`F=αT+(1−α)Tcross`之后额外拼接已有视觉投影，融合`[F;V;P]`；保留全部GRU/触觉/交叉分支/门控和辅助损失，接入公共训练/续训/评测/轨迹/α记录与面板目录。
- 完整观测10549/动作5维、Critic与物理/奖励/成功/done不变；动作头由原VTP的274变530维（+65536参数）。新任务从头训练，旧产物来源判定保留；与WeightedConcat同参数形状但融合语义不同，仍按task/method/manifest拒绝跨方法加载，α只控制原混合部分。
- 25项CPU检查及语法/静态契约通过，156个旧task/153个受保护运行文件/49份manifest判定保留，两个真实旧VTP/WeightedConcat权重及scaler加载并拒绝新task冒用；未启动Isaac/训练/GPU评测或重启服务，三物体命令与运行时验收见架构18.26。

### 2026-12-03 CST — 三物体 VTP-VisualWeightedConcat

- 新增独立Downsample32三物体task/Actor/YAML，将原加权拼接纯触觉分支换为投影视觉，融合`[αV;(1−α)Tcross;P]`；保留GRU/交叉注意力/门控/辅助损失，接入公共训练/续训/评测/轨迹/α记录与面板目录，α schema注明纯视觉系数。
- 观测10549/动作头530/动作5维、Critic与物理/奖励/成功/done不变；新Actor删除不用的纯触觉投影（−132352参数），旧方法不改，新task需从头训练。精确源码迁移保留旧产物，不升全局版本；未重启服务或启动任务。
- 18项CPU检查及语法/静态契约通过（旧来源回归改用本次扩展前基线后复验），153个旧task/147个运行文件/49份manifest判定保留，两个真实旧权重及scaler加载通过；Isaac/训练效果/实际评测未运行，三物体命令与判据见架构18.25。

### 2026-12-03 CST — 实时策略观察支持暂停与单步

- 原`play_paper_positions.py`实时闭环入口新增`--interactive/--start_paused`，提供Run/Pause、单控制步、墙钟间隔、三种视角，以及当前决策grid/步数/物体位置/裁剪动作显示；默认非交互循环和原调度模式保留。
- 交互门控只控制何时执行既有一次Actor前向及物理步；暂停时不前向、不编码、不推进episode，GUI继续render。保留1298维Actor输入、5维动作、相机/触觉、奖励、success/done和自动reset，旧权重无需重训；额外渲染可能影响感知状态，不保证单环境或交互观察复现128环境评测成败。
- 14项CPU检查及语法/空白检查通过，覆盖暂停、单步、排队许可、延时与恢复，并回归来源/队列/权重身份逻辑；未启动Isaac，GUI与显存待用户按架构18.11单环境命令验证，暂停时控制步不增、单步只增一次且继续运行每局≤150步。

### 2026-12-03 CST — 单场景无传感器轨迹姿态查看

- 用户原调度GUI确认grid199在150步超时、最大中心Z=0.06260m，但128环境卡顿；新增独立`scripts/diagnostics/view_paper_trajectory.py`，读取已保存轨迹，在单场景中按关节名及env-local XYZ/wxyz回放初帧和终止前姿态，提供暂停/逐帧/拖动/慢放及三种视角。
- 默认CPU状态写入，仅调用运动学forward和视口render，不运行Actor、编码器、图像传感器或物理step；轨迹/场景/资产来源校验保留，运行时核对TCP与记录误差≤2mm。原观测/动作/奖励/终止/物理和checkpoint不变，无需重训；现有grid199记录来自11月16日另一轮，不能冒充用户刚结束的一局。
- 8项CPU轨迹完整性/终止帧/关节映射/无物理step检查、语法和真实150步失败记录哈希核对通过；未启动Isaac，GUI、CPU运动学显示和显存待用户按架构18.11命令验证，视口仍有显存开销且不产出新的成功率。

### 2026-12-03 CST — 指定位置观察保留原评测调度

- 用户提供grid199单环境GUI三局成功日志（117/102/98步）；旧五次失败只适用于原128环境完整调度，不能据此认定该位置必失败，环境数/lane/前序感知与GUI差异的具体因果待确认。
- 播放脚本新增`--source_schedule`：核对原summary/schedule哈希和身份，保留全部队列及原环境数，视口跟随目标lane并在目标完成后退出；grid199保留env71的前序grid71。旧循环模式保留，观测/5维动作/奖励/成功/物理及checkpoint加载不变，无需重训。
- 10项CPU调度/选择/哈希检查、语法和真实来源/旧权重CPU校验通过；源码身份范围不变。未启动Isaac，新模式GUI及历史成败复现待用户按架构18.11命令验证，不保证消除ISSUE-020或GUI/headless差异。

### 2026-12-03 CST — VTPConcat 重复失败点清单与指定位置观察

- 核对Cuboid Downsample32同一200k权重的`repeat5_20261126_114851_r1…r5`完整6500条记录，导出五次均超时的48个grid位置及来源哈希到`logs/paper_grasping/diagnostics/vtpconcat_cuboid_seed42_fail5_20261203/cases.{csv,json}`。
- 新增独立`scripts/diagnostics/play_paper_positions.py`，支持按grid筛选、逐点循环、每点重复和墙钟减速；沿用原加载/源码/场景校验、确定性均值动作和评测无噪声配置，不改观测1298维Actor输入/5维动作/奖励/成功/物理，无需重训；单环境可视观察不保证复现128环境历史成败。
- 6项CPU小检查、改动Python语法、48点网格/五轮来源与checkpoint哈希及真实旧权重CPU来源校验通过；未启动Isaac/GPU，GUI待用户按架构18.11命令验证位置、循环和终止输出，行为与历史一致性待确认。

### 2026-12-03 CST — 失败评测组支持删除记录

- 评测中心为整组均已失败的批次增加“删除失败记录”，一次从列表移除该组各次记录；单次历史记录同样支持，已有成功/排队/运行/取消项的组不可删除，后端额外核对进程已退出。
- 带令牌的POST删除接口在共享锁与SQLite事务下写入`deleted_at`，重启后继续隐藏，底层记录、错误、模型权重、日志及结果目录留存；重复删除幂等，不改变训练/评测协议、调度、checkpoint，无需重训，不代替用户删除现有记录。
- 29项CPU队列/HTTP检查、19项Node交互及语法检查通过，覆盖鉴权、整组原子删除、状态/活进程拒绝、重复请求、重启、文件保留及界面错误恢复；未启动Isaac或新任务，浏览器视觉点击未验证。用户刷新评测中心，删除全失败卡片后刷新应不再显示。

### 2026-12-03 CST — NoGRU中间源码版本兼容与评测错误溯源

- 从历史补丁恢复NoGRU训练manifest中的4个差异源文件并逐一匹配SHA256，登记评测优化中间版本的精确迁移，同时保留修改前完整三物体版本；不修改checkpoint/manifest、观测1333/动作5维、Actor/PPO、物理、奖励或终止，无需重训，未知源码漂移仍拒绝。
- 待评测扫描与启动重查增加源码来源校验；进程退出后优先显示traceback真实原因，历史缺summary失败通过只读字段补充原因，原失败记录保留。服务重载后确认NoGRU候选就绪、10条历史失败显示真实原因，当前训练PID/自动接续保留；不自动重试、不改变五次评测/并行调度。
- 19项CPU来源/数值/真实权重及32项面板后端检查、16项Node交互和语法检查通过；1项GPU对照按默认边界跳过。293份来源记录中292份原接受均保留，仅已核实NoGRU由拒绝改为接受；Isaac/正式评测未运行，用户重评应完成每次1300点并生成完整summary。

### 2026-12-03 CST — 五次评测合并展示与训练并行

- 评测中心按同一模型的评测批次合并卡片，汇总五次点数进度、完整结果成功率及整组ETA；展开保留每次结果、错误、进度、日志与取消入口，刷新保持展开状态，旧记录不迁移或删除。
- 有排队/运行评测或外部评测时，为评测预留一个名额，最多1训练＋1评测；现有双训练不停止，降至1项后启动评测，评测清空后恢复原训练上限。五次独立启动、评测参数、观测/动作/奖励/网络与checkpoint不变，无需重训。
- 44项CPU后端/HTTP/短模拟进程、20项Node交互及语法检查通过；重载后只读校验30次记录渲染为6卡、30个日志入口仍保留，原训练PID/自动接续未变。未启动真实Isaac/GPU任务，浏览器视觉、实际显存和并行吞吐待验证。

### 2026-12-03 CST — Paper 全部方法覆盖三种物体

- 为 WeightedConcat、NoAlpha、NoGRU、PrivilegedState、GroupedTactileGate、PerSensor3Frame、VTT-QKNorm、VTT-QKNorm-Dim256、VisuotactileRL-NoGate 各补 Cube/Cylinder，共18项；全部Paper方法覆盖Cube/Cuboid/Cylinder，当前99项、含历史153项，保留原视觉档位。
- 仅扩展任务与独立配置类注册；观测key/输入维度、五维动作、奖励、成功/done、物理及PPO不变。135个旧任务身份不变，精确源码迁移保留55个原可接受产物及1个原拒绝产物的校验结论，两个真实旧权重通过离线加载；新增物体任务需独立训练，禁止跨物体加载。
- 8项矩阵/公共契约pytest、9项方法注册离线检查及语法检查通过，46个受保护源文件哈希未变；面板重载后HTTP确认99项任务、全部22组方法覆盖三物体及Cube/Cylinder预测器就绪，保留队列暂停/双开设置。Isaac/训练/评测未启动，仿真适配待用户按架构18.24的smoke命令验证。

### 2026-12-03 CST — 评测进度条与预计时间

- 每次评测增加完成点数/百分比进度条、已用时间、预计剩余和北京时间预计结束时间；完成点数来自既有评测日志，成功项以已校验结果计数为准。
- ETA按累计完成点数/实际已用时间估算，至少两个增长采样且跨度10秒；重复刷新不增加采样、不推迟预计结束时间，初始化/排队/采样不足显示待估计或等待启动，长期无进展暂停估计。仅面板展示，不改评测协议/5次重复/调度/权重，无需重训。
- 15项定向CPU进程/HTTP检查、9项Node交互和语法检查通过，覆盖采样/停滞/重启/完成状态及进度条；未新启动Isaac或评测，浏览器视觉实测未运行。

### 2026-12-02 CST — 默认每个模型独立重复评测5次

- 单项/批量请求对每个所选模型原子生成5次独立进程任务，4模型共20次；各次使用单轮网格、128环境、seed42及独立结果/日志目录，页面显示第几次/5和批量总次数，复制命令同步循环启动5次。
- 后续轮次允许首轮已有完整结果但仍核对完成步数、manifest和checkpoint哈希，避免首轮后误取消；重复提交复用同组任务，重启保留各轮进度，旧单次队列记录不扩充。观测/五维动作/奖励/成功/网络和checkpoint兼容性不变，无需重训。
- 56项CPU后端/HTTP与23项Node交互检查及语法检查通过，包含4模型20次、首轮后继续、去重/重启和复制命令真实启动5个CPU模拟进程；未启动Isaac或真实评测。用户提交4模型应见20条任务、每模型第1–5次，各次完整1300点（当前v3）且输出目录不同。

### 2026-12-02 CST — 评测中心支持单项启动和批量串行评测

- 新增“开始评测”、勾选/全选与批量提交，评测任务持久化到面板SQLite；显示等待原因、逐点进度、日志、成功率/失败信息，等待项可取消。按任务及权重身份去重，提交和启动前校验资格，仅接受至少200000步的已完成模型。
- 复用原网格入口、128环境/seed42/单轮和独立输出目录；已有训练结束后串行执行，预约评测时训练队列不补新任务，批次结束恢复原自动接续规则；服务重启按PID/创建时间接入，关闭网页/服务不发终止信号。观测/动作/奖励/网络、评测协议和旧checkpoint不变，无需重训。
- 52项CPU后端/HTTP和22项Node交互检查、语法检查通过，覆盖批次原子提交、鉴权、去重、资源互斥、失败继续、重启接入及结果身份；未启动Isaac/真实评测，浏览器视觉实测未运行。用户点击单项或批量后应出现等待/运行状态、完整点数与通过校验的成功率。

### 2026-12-02 CST — 评测中心仅展示至少200000步的已完成模型

- 待评测页面增加200000步下限，低于阈值的模型及命令从列表隐藏，数量同步过滤，200000步及以上保留。
- 仅页面筛选，不修改训练/评测记录、接口、参数或checkpoint；静态文件刷新即生效。
- 4项Node定向交互检查和JavaScript语法检查通过，覆盖199999/200000/300000步边界；未启动Isaac或评测。

### 2026-12-02 CST — 评测中心与运行记录拆为独立页面

- 新增`/evaluations`评测中心和`/history`运行记录；侧边栏及手机顶部入口互通，训练首页仅保留当前任务/等待队列，旧history锚点跳转新页。
- 待评测列表/命令复制沿用现有只读接口；历史详情、日志、复制训练命令及确认后重新排队保留。只改变页面组织，不改训练/评测参数、权重或队列语义，无需重训。
- 43项CPU后端/HTTP、19项Node交互检查及语法检查通过；未启动Isaac或评测，浏览器视觉实测未运行。

### 2026-12-02 CST — 训练队列展示已训练待评测模型与命令

- 新增只读待评测列表：扫描当前Paper训练run，以最终权重内嵌完成步数/manifest身份确认完成，按任务＋checkpoint哈希匹配排行榜已校验的完整网格结果；最近产物优先，旧模型评测不隐藏新run。
- 展示训练seed、完成/保存时间、权重路径及可复制的单轮评测命令，按物体/场景匹配遮挡网格；缺少标签时仍提供总体评测命令。每30秒刷新，不启动评测，不改训练/评测语义或checkpoint，无需重训。
- 43项CPU后端/HTTP与16项Node交互回归、语法检查通过；真实扫描6个待评测权重且无读取错误。未启动Isaac/训练/评测，浏览器视觉实测未运行。

### 2026-11-30 CST — GPU状态收进顶部摘要卡片

- 顶部原“已完成”卡片改为GPU显存GiB摘要及利用率/温度，详情按钮打开完整GPU弹窗；主页面不再显示大块监控区，已完成任务仍保留在运行记录。
- 原多卡指标、功耗/风扇/驱动、计算进程和错误/过期提示保留在详情；周期刷新保留进程展开状态。仅修改页面与交互，不改采样接口、调度、训练或checkpoint，无需重启服务。
- 13项Node交互/回归及JavaScript语法检查通过；未做浏览器视觉实测。用户刷新后应保持四张摘要卡，点击GPU详情可查看完整指标，主页面不增加GPU区块高度。

### 2026-11-30 CST — 训练面板 NVIDIA GPU 实时状态

- 新增独立后台`nvidia-smi`采样与只读缓存接口，队列页展示多卡显存占用/驱动报告可用量、GPU/显存读写利用率、温度、功耗/上限、风扇、驱动及计算进程PID/显存，活跃训练按PID关联名称。
- 每3秒采样、每条查询2秒超时；HTTP仅读缓存，不占队列锁。未知字段显示空值、整卡失败保留上次读数并标时、进程查询失败独立提示；不改训练/并行调度、源码产物身份或checkpoint，无需重训。
- 11项定向CPU/HTTP检查、10项Node交互/回归与语法检查通过；已读取本机3090真实指标及两条计算进程。未启动Isaac或新训练，浏览器视觉实测未运行；刷新页面核对`nvidia-smi`与采样时间即可验收。

### 2026-11-30 CST — 训练面板支持单开 / 双开

- 等待队列增加并行数量选择及持久化接口，默认单开、可选双开；外部训练与待校验任务计入名额，发现与队列按进程身份去重，每个调度周期最多启动一项。
- 切回单开不停止已运行任务；暂停、失败暂停、权重校验及服务退出保留训练的规则继续适用。仅面板调度/展示变化，训练参数、观测/动作/奖励/网络、checkpoint及源码身份不变，无需重训。
- 14项定向CPU调度/HTTP回归及4项Node交互检查通过，覆盖双开校验占位；语法/静态检查通过。未启动Isaac或真实双训练，显存与吞吐待用户实际训练确认。

### 2026-11-30 CST — 原VTP加权分支拼接消融

- 新增Cuboid Downsample32 `VTP-WeightedConcat`独立任务/Actor/YAML，以`[αT;(1−α)Tcross;P]`替代原VTP的分支相加，保留10帧GRU、单全局视觉token注意力、门控和遮挡辅助损失；训练面板新增对应名称。
- 观测10549/动作5维、奖励/成功/done/物理/PPO不变；动作头274→530维，增加65536个参数，新策略必须从头训练，旧策略不得跨加载；精确源码迁移保留原任务及编码器/预测器使用约束。
- 5项CPU离线检查通过（精确拼接/梯度/注册/真实PPO更新及保存恢复/来源兼容）；41个原可接受run来源继续可接受，1个原已拒绝来源仍拒绝。Isaac、训练、评测未运行，效果待验证；命令与判据见架构18.23。

### 2026-11-30 CST — 柜内取出 v1 移除 outward 双侧接触门控

- 新增 `TacEx-Paper-Cabinet-VTPConcat-Full-Cuboid-v1`：outward仅由物体相对初始位置的归一化向外进度计算，权重仍2.5；保留v0门控奖励注册，预览/smoke默认v1。
- 观测/Actor1298/总1328/动作5维、物理、成功夹持与15步保持、300步超时不变；允许推动获得向外奖励但不算成功。旧checkpoint/日志保留，v1拒绝跨任务/协议续训，未放宽源码校验，新协议从头训练。
- 已做改动文件compileall、diff及静态契约检查；更新无接触进度/空手后退/旧协议/最终成功/跨协议拒绝用例。按用户要求未运行单测、Isaac或训练，收益待验证。

### 2026-11-30 CST — Paper 训练最小性能诊断代码（未运行）

- 新增tools独立入口及可恢复的实例计时包装，区分物理、渲染/相机、触觉、编码器、PPO等互斥墙钟耗时；提供普通吞吐/同步诊断两模式、JSON报告和优化方向。
- 复用原训练器/PPO/严格checkpoint恢复；默认预热256、测量512向量步且要求整rollout。诊断禁用checkpoint/TensorBoard/奖励控制台写入，不改实验源码/观测/动作/奖励/超参或旧产物来源身份，无需重训。
- 已做语法、diff和静态接口检查；按用户要求未运行Isaac、性能基准或新增单测。提供7项纯CPU计时器用例，运行命令及验收条件见架构第21节；加速收益待测量。

### 2026-11-30 CST — 柜内环境 GUI 预览启动修复

- 修正Isaac UI相机窗口像素接口：传入扁平整数序列，补充Kit关闭前异常打印。
- 仅预览显示/错误输出变化，观测、动作、奖励、成功及checkpoint契约不变，无需重训。
- Python语法和diff检查通过；用户授权启动单环境GUI，场景与四路GelSight初始化完成，实际抓取/完整smoke未执行。

### 2026-11-30 CST — 独立两层柜内抓取与取出任务

- 新增 `paper_cabinet_grasping` 两层柜、水平初始关节解与五维水平姿态控制，提供 VTPConcat Full 训练、预览、回放和273点评估。
- Actor1298/总观测1328维；仅靠近/目标向外位移/成功三项奖励；角点整体出柜5cm、离架1cm、双侧目标接触及低速连续15步成功，300步超时。新任务需训练，旧抽屉源码和产物校验未修改。
- 11项CPU检查通过，含URDF回代、成功/超时边界及真实PPO更新/保存恢复；语法与静态检查通过。Isaac/USD初姿、接触过滤、碰撞余量、相机遮挡及实际抓取未运行，验收命令见架构第20节。

### 2026-11-30 CST — 训练面板按物体自动匹配预测器

- 新任务隐藏编码器/预测器路径，按物体与协议元数据优先查找遮挡目录、回退到已有run；缺失时阻止提交，支持即时重新匹配，新生成文件无需重启即可发现。
- 编码器采用原固定初始化（视觉ImageNet、触觉seed43），同模态跨物体/策略种子一致；旧排队任务的显式路径保留，入队后路径固定。观测/动作/奖励/成功/网络维度和旧checkpoint契约不变，无需重训。
- 8项定向CPU检查、Python/JavaScript语法检查与桌面/手机隔离浏览器新增/编辑通过；未启动Isaac或训练。新任务实际训练由用户运行，资源来源可在弹窗展开查看。

### 2026-11-30 CST — Paper 评测复用触觉不变量与批量终止快照

- 仅网格评测启用Taxim卷积核/FFT及reset零高度图像缓存，跳过同尺寸RGB复制缩放，终止帧字段合并取回CPU；新增参考执行开关、普通墙钟统计及可选同步分段计时。
- 测试点/lane、物理与渲染时序、传感器频率、观测/动作/奖励/成功与维度保持原协议；登记精确源码迁移并纳入触觉后端哈希，旧checkpoint无需重训，训练不启用缓存。
- CPU数值/实际标定图像/reset/终止语义与来源兼容检查通过；Isaac/GPU等价性及整轮加速比未运行，用户验证命令与判据见架构18.4。

### 2026-11-30 CST — 排行榜按环境聚合训练种子

- `/leaderboard`按环境ID及相同评测协议/训练预算/环境数分组，各seed权重相邻并可展开；环境均值按种子等权，同种子多权重先平均，种子间与重复评测样本标准差分开标注。
- 5/10/全部限制环境组数量，筛选后重算；CSV按组导出全部权重并附组均值/种子数/种子间标准差。仅前端展示变化，评测原始统计、训练/模型/队列及旧checkpoint均不变，无需重训或重启服务。
- 6项Node分组检查、JavaScript语法与桌面/手机浏览器交互通过，覆盖折叠/筛选/数量持久化/明细/CSV；未运行Isaac或训练。

### 2026-11-27 CST — 添加任务按融合方式/物体/视觉选择

- `catalog.py`从当前注册表导出选择元数据，弹窗联动选择融合方式、物体与Full/Downsample32，显示实际环境ID；无视觉任务单列说明，未注册组合不提供，完整ID搜索和快捷项保留。
- 切换方案自动匹配产物路径，保留自填种子/环境数/预算/名称；编辑任务恢复当前选择，滚动区域内固定提交按钮。训练任务、默认训练配置、队列和产物契约不变。
- 24项CPU离线检查、语法与桌面/手机浏览器检查通过；模拟提交核对新增/编辑payload和限制组合，未更改实际队列，未启动Isaac/训练，原训练PID及自动接续状态保留。

### 2026-11-27 CST — 独立排行榜页面与显示数量

- 排行榜移至`/leaderboard`，队列页保留入口，旧`/#leaderboard`自动跳转；两个页面共用`shared.js`，保留筛选、明细与导出。
- 新增5/10/全部显示选项，默认10条，浏览器记住选择；先筛选再取前N条，标明显示/匹配数量，CSV继续导出全部筛选结果。仅页面与静态路由变化，训练/评测统计和队列调度不变。
- 22项CPU离线检查、语法与桌面/手机浏览器检查通过，覆盖页面跳转、数量切换/持久化、先筛选后截取和CSV范围；未运行Isaac或新训练，现有训练PID和自动接续状态保留。

### 2026-11-27 CST — 训练面板成功率排行榜

- 新增`leaderboard.py`和只读接口/页面：按环境、checkpoint与评测协议合并全部完整评测，显示训练种子/预算/时间/耗时、平均成功率、评测标准差和来源明细；支持筛选、手动刷新与CSV导出。
- 校验逐回合记录及调度后收录，排除未完成/回放；不同并行环境数和轮数分组。时间优先队列记录，旧实验标注TensorBoard窗口近似值，未知不猜测；训练/模型/原产物格式不变。
- 22项CPU离线检查、语法、真实日志及桌面/手机浏览器交互/CSV导出通过；未启动训练或Isaac。面板已更新，现有训练PID与自动接续状态保留。

### 2026-11-26 CST — 训练面板预计结束时间

- 当前任务新增独立“预计结束时间”，按最近实际进度日志时间＋剩余时长计算，以北京时间显示月日和时分；桌面五列、窄屏两列。
- 数据不足显示待估计，预测时间已过但没有新进度时显示待更新，校验/停止阶段显示对应状态；仅修改前端展示，不改变训练与队列调度。
- JavaScript语法、跨天/时区/刷新稳定性检查及1440/390宽度浏览器显示通过；未运行Isaac或训练测试，本次不涉及训练逻辑。

### 2026-11-26 CST — 独立本地训练队列面板

- 根目录新增`training_dashboard/`：本机网页、SQLite持久化队列、当前Paper训练只读接入、进度/耗时估计、增删改排序及串行接续；提供原VTP/NoAlpha/NoGRU快捷配置，服务启动默认暂停。
- 复用原训练入口与独立run；退出后用CPU严格校验最终checkpoint和实际步数，失败暂停；只允许停止面板启动且进程身份匹配的任务。观测/动作/奖励/维度/源码来源契约不变，旧权重无需重训。
- 11项模拟进程/HTTP离线检查、语法与浏览器桌面/移动端检查通过；已有VTP 200k最终权重CPU校验通过。未启动Isaac或新训练；真实训练自动接续待用户验证，启动与判据见架构第19节。

### 2026-11-26 CST — 原VTP无α求和与无GRU消融

- 新增Cuboid Downsample32 `VTP-NoAlpha`（T＋Tcross，权重1/1）和`VTP-NoGRU`（当前帧独立Linear256→64＋ELU替代GRU），保留原后续投影/交叉注意力/274维动作头及遮挡MSE。
- 观测分别10549/1333维，NoGRU同时取消循环结构与触觉历史；五维动作/物理/奖励/Critic/PPO及150步/1300点不变。新策略需重训，旧产物精确来源迁移保留；当前v3共80、总134任务。
- 6项新方法CPU检查＋4项注册/物理奖励回归、语法/静态与35个旧run来源校验通过；Isaac/训练/评测未运行。训练命令和smoke判据见架构18.22。

### 2026-11-26 CST — Paper 特权状态控制参考

- 新增独立Cuboid v3 `PrivilegedState`任务：Actor读本体18＋物体相对TCP位置/姿态/速度＋机械手姿态/速度共41维，跳过图像管线；旧P仍仅用本体觉。
- 复用48维观测、30维Critic、五维动作及原物理/奖励/150步/1300点；PPO参数不变，无辅助损失，新策略需从头训练，旧checkpoint由精确来源迁移保留。当前v3共78、全注册132任务。
- 4项新方法CPU检查＋4项注册/奖励回归通过；语法/静态契约、旧产物兼容检查见架构18.21。Isaac/训练/正式评测未运行；结果仅为经验控制参考，不是已证明上限。

### 2026-11-26 CST — 并行随机位置策略可视化

- 新增`play_random.py`，从训练范围连续均匀采样XY，多环境各自自动重置；默认持续运行，支持`--steps`限制和控制台回合计数。
- 复用严格checkpoint加载、均值动作、冻结标准化和零额外噪声；仅关闭网格lane调度，观测/五维动作/奖励/成功/终止沿用旧配置，无需重训；精确来源迁移保留旧产物。
- 语法/静态契约与两个目标旧权重兼容检查通过；Isaac未运行，用户按架构18.7命令确认并行位置分散、回合结束重置；随机观察计数不作为1300点正式结果。

### 2026-11-25 CST — 下侧/内侧分组触觉自注意力与互补门控

- 新增独立Cuboid Downsample32 `GroupedTactileGate`任务；单帧四触觉按下侧/内侧各做独立4头自注意力＋残差，保留各组512维；遮挡预测/本体/接触面积产生α，权重为c下×α与c内×(1−α)，不重新分配。
- 观测1333维、动作输入1298维，融合无LayerNorm/FFN/额外压缩，新增遮挡MSE监督；五维动作、物理/奖励/成功/150步协议沿用。新策略需重训，可复用基线编码器/遮挡代理，旧checkpoint由精确来源迁移保留。
- 12项新方法＋7项CPU回归、语法/静态契约与空白检查通过；34个旧训练run来源校验、旧VTPConcat/四路三帧权重与冻结遮挡预测器加载通过。Isaac smoke、显存和训练效果未运行，命令/标准见架构18.20。

### 2026-11-25 CST — 四路触觉独立三帧投影拼接实验

- 新增独立Cuboid Downsample32 `VTPPerSensor3Frame`任务与方法目录；沿用NoGate三帧视觉768→256，四路触觉各用独立LayerNorm＋768→256＋ELU，拼本体18后以1298维输入动作MLP。
- 复用NoGate的3889维观测/三帧缓存和冻结编码器；Actor1366026参数，五维动作、Critic/PPO、物理/奖励/成功及150步协议不变。新策略需重训，旧策略通过精确来源迁移保留；无门控/注意力/辅助损失。
- 8项新方法＋8项相关CPU回归、语法/静态契约和空白检查通过；33个已有训练run来源身份校验及VTPConcat/NoGate两个旧200k checkpoint权重加载通过。Isaac smoke、显存与训练效果未运行，用户命令及通过标准见架构18.19。

### 2026-11-23 CST — ReTac-ACT 独立融合环境

- 新增`methods/retac/`及三物体×Full/Downsample32六任务，复现论文III-C公式(1)–(3)：双向残差交叉注意力、本体三层门控、温度下限0.1和互补融合；512维/8头，分别池化后拼本体形成1042维动作头输入。
- 冻结编码器、49视觉空间token/四当前触觉token形成13616维观测；沿用五维动作、Critic/PPO、物理/奖励/成功与150步协议。范围为融合适配，不含ACT/CVAE/TacRecon/InfoNCE；新策略需重训，旧方法及来源兼容保留。
- 9项新方法CPU检查＋5项注册/物理回归通过，含真实PPO更新与保存恢复；31个已有训练run的来源身份校验通过，语法/空白检查通过。Isaac smoke、128环境显存和训练效果未运行，待用户按架构18.18验证。

### 2026-11-23 CST — VisuotactileRL 无接触门控消融

- 新增独立 Cuboid Downsample32 的 `VisuotactileRL-NoGate` 任务、Actor 和 YAML，触觉投影后使用常开通路；实测接触开关保留为观测中的诊断字段。
- 三帧历史、3889 维观测、530 维动作头输入、五维动作、奖励和终止协议沿用原实现；新任务从头训练，旧任务 checkpoint 经精确来源迁移继续加载。
- CPU 定向检查覆盖无接触时触觉依赖与梯度、同权重等价、注册、真实 PPO 更新和保存恢复；87 项通过，实际旧 200k checkpoint 来源／权重加载通过。Isaac smoke 和正式训练待用户运行。

### 2026-11-23 CST — ReliabilityCross 冻结策略诊断

- 同一批 12 个初始位置完成两轮 228 trial／31498 帧；原 Cross 两轮均 0/12，Gate 为 7/12，VTLegacy 为 9/12 和 7/12。
- Cross 强制接触门控 0.5 仍为 0/12；替换夹爪和 Z 后 4/12，参考策略单换 Cross 的夹爪或 Z 均降到 0/12。同帧离线检查观察到注意力饱和、触觉表征变化与门控接近零。
- 诊断代码、checkpoint 哈希和逐轨迹验证在 `logs/paper_grasping/diagnostics/reliability_cross_20261123_lMmOFe/`；首次采集主动中止后，两轮均退出 0，228 条轨迹与终止状态校验通过。
- 本次为小样本冻结权重干预，观测、动作、奖励、正式网络和旧 checkpoint 契约均无变更；Q/K 归一化的重新训练收益及完整 1300 点效果待确认。

### 2026-11-20 CST — 注册 Cuboid Downsample32 VTT-QKNorm-Dim256

- 49 个视觉、4 个触觉及 2 个辅助 token 均以 256 维融合，复用六层八头 QKNorm。冻结编码器输出直接进入 Transformer。
- 保留 13618 维观测、306 维动作 MLP 输入、五维动作、原 PPO、奖励和终止条件；新任务从头训练，旧任务可继续加载旧 checkpoint。
- 训练入口在 Kit 关停前记录异常；CPU 通过注册、PPO 更新和保存恢复。正式训练以 64 环境启动并采样显存。

### 2026-11-19 CST — 注册 Cuboid Downsample32 VTT-QKNorm

- 新增独立任务和 YAML，六层每头对投影后的 Q/K 做 L2 归一化，固定 `score=2*cos(Q,K)`。末层抽样记录注意力诊断。
- 沿用原 VTT 观测、动作、辅助损失、奖励、PPO、150 步/1300 点；新增精确源码迁移保留旧 checkpoint，新组从头训练。
- CPU 验证覆盖权重上界、注册、PPO 更新、保存恢复和真实旧 VTT/GelFusion-QKNorm Actor 加载；Isaac、128 环境显存和正式训练待验证。

### 2026-11-17 CST — 独立GelFusion-QKNorm固定尺度对照

- 新增`methods/gelfusion_qknorm/`及三物体×Full/Downsample32六个任务；复用原GelFusion两帧观测与网络参数初始化，只将各头实际Q/K投影结果L2归一化，固定`score=2*cos(Q,K)`、epsilon=1e-6，V/输出投影沿用原计算。
- 观测2616维、Actor输入538维、五维动作、冻结编码器、物理/三项奖励/Critic/PPO/150步均沿用原协议；新任务从头训练，可复用编码器，旧策略禁止跨方法加载。新增无需辅助损失的可选注意力诊断，精确源码迁移保留已有产物。
- 27项CPU检查通过（新方法10、原GelFusion11、注册/共享配置回归6），覆盖放大不变性、逐头分数/权重边界、零向量、梯度、真实PPO更新/末次指标写盘和保存恢复；11个已有run的manifest与Actor权重加载通过。Isaac/正式训练未运行，命令与通过标准见架构18.15。

### 2026-11-17 CST — 独立可靠性门控与空间交叉注意力实验

- 新增`methods/reliability_gate/`与`methods/reliability_cross/`，分别注册三物体×Full/Downsample32共12个v3任务；沿用四路10帧/两层64维GRU，动作输入均为加权拼接530维，后接256→128→64→5。
- 两组共享遮挡MSE监督、深度接触约束和`α=c_t×sigmoid(b+softplus(k)×预测遮挡率)`；Cross以4触觉Q查询49视觉KV，视觉注入亦乘1−α。深度只产生接触面积；遮挡标签仅监督，不进入动作计算，α不解释成实际模态贡献率。
- 观测分别10549/23093维，共享物理、三项奖励、Critic/PPO、150步和1300点；新策略从头训练，遮挡预测器/编码器沿用已有契约。可选`--record_alpha`按方法记录正确系数/深度语义，精确源码迁移保留旧产物并拒绝未知漂移与跨方法加载。
- 已通过60项CPU检查（新方法13、相关回归38、协议/奖励/配置9），含真实PPO更新/恢复、白名单、深度边界、历史/预热/局部reset、49KV非退化注意力；真实旧VTP/Concat/VTLegacy checkpoint、Cuboid预测器和1300点标签兼容校验通过。未启动Isaac或训练；用户命令、阈值有效性与显存检查标准见架构18.14。

### 2026-11-16 CST — 当前协议下的旧普通VT网络基线

- 新增`methods/vt_legacy/`及三物体×Full/Downsample32六个`VTLegacy`v3任务，单帧四路触觉1024→256/ELU，再拼视觉256和本体18为530维，动作MLP为512→256→128→64→5；无LayerNorm/GRU/注意力/α/辅助监督。
- 复用当前冻结编码器和权重恢复、共享场景/动作/Critic/PPO及150步/1300点协议，奖励仍仅接近2.5、抬升2.5、成功一次性1000，无接触奖励；新方法从头训练、无需遮挡预测器，不加载历史旧VT策略。
- 仅新增方法查找项和精确来源迁移，保留已有方法/checkpoint/标签；24项相关CPU检查通过（新方法8、拼接9、协议/α迁移5、VTT/深度门控配置2），含实际PPO更新、保存恢复和三方案物理/奖励对齐；旧VTP/Concat/VP真实checkpoint与预测器恢复校验通过。未启动Isaac或训练，命令与通过标准见架构18.13。

### 2026-11-16 CST — 原VTP逐步α诊断记录

- 公共网格评测新增`--record_alpha`，直接读取产生本步均值动作的同一次Actor输出，保存逐环境/逐控制步α、1−α、视觉遮挡预测、四路图像接触比例和决策前高度；终止快照关联位置、成败及初始遮挡率。
- 输出`alpha_steps.csv`、`alpha_trials.csv`、`alpha_summary.json`及定义文件；区分按帧和按trial平均，尾批与reset按trial ID隔离，缺失/非有限诊断明确报错。无α的比较方法拒绝该参数，不伪造数值。
- 不改网络、观测、动作、物理、奖励或PPO；精确源码迁移保留旧checkpoint和预测器，无需重训。6项α检查＋12项轨迹回归、语法与空白检查通过，旧VTP/Concat实际checkpoint恢复校验通过。
- 用户要求的Downsample32仿真已执行：`2026-11-16_13-19-02_796042`记录1300个trial/104303帧，α帧均值0.863602，全部与NPZ/终止快照对齐。本轮1125成功、此前同权重1097成功；首步原始动作即不同，重复运行感知可复现性待核查（ISSUE-020），不视为记录功能带来的提升。

### 2026-11-12 CST — VTP当前帧直接拼接基线

- 新增`methods/vtp_concat/`，三物体×Full/Downsample32共6个`VTPConcat`v3任务；同一冻结编码器输出视觉256＋四触觉各256＋本体18，1298维直接输入256→128→64 MLP，五维高斯动作，无支路投影/GRU/注意力/门控/辅助损失。
- 加共享特权Critic30共1328维观测，仅缓存当前帧且按控制步更新，局部reset/预热隔离；物理、奖励、动作、150步/1300点评测、PPO及默认128环境/200000步/seed42不变，不需要遮挡预测器，新策略从头训练。
- 方法配置/注册/Actor/YAML/测试独立保存，公共运行代码仅扩展方法查找和精确来源迁移；原VTP及其他方法/旧产物保留，禁止跨方法加载。104项CPU检查（原95＋新9）、语法/空白检查通过，真实旧P/VP/TP checkpoint与1300点标签来源校验通过；未启动Isaac或训练，命令与标准见架构18.11。

### 2026-11-11 CST — 独立VTT-style PPO空间融合方法

- 新增`methods/vtt/`管理49视觉空间token＋四触觉token＋alignment/contact token，官方规模6层/384维/8头及压缩头，新增三物体×Full/Downsample32共6个v3任务；观测13618维，动作MLP输入306维。
- 沿用冻结编码器权重，新增空间输出且保留原全局接口；接触深度仅监督、不做硬门控，错时负例只更新融合骨干/alignment head。接触/时间标识不标准化，原始触觉用于1e-6配对过滤，公共PPO增加可选辅助指标。
- 物理、奖励、动作、Critic、150步/1300点和训练预算不变；新方法从头训练、无预测器依赖，精确来源迁移保留旧策略及标签，禁止跨方法加载。记录官方提交、token/配对规则、阈值和损失配置。
- 95项CPU检查（原79＋VTT16）、语法/空白检查通过，含实际PPO更新、恢复及短训练末次指标写盘；真实旧P/VP checkpoint与1300点标签来源校验通过。未启动Isaac/相机/训练，命令与标准见架构18.10；此适配不等同原文腕部F/T、图像patch学习和SLAC联合训练。

### 2026-11-11 CST — 独立Visuotactile-RL-style PPO方法目录

- 新增`methods/visuotactile_rl/`，集中实现三帧冻结特征、深度接触硬门控、Actor/配置/YAML/延迟注册和CPU测试；三物体×Full/Downsample32共6个v3任务。
- 复用原冻结RGB编码器、PPO/Critic和物理/奖励/150步/1300点协议；3889维观测，视觉256＋门控触觉256＋本体18输入动作MLP，无预测器依赖，新策略须从头训练。
- 从已有毫米height_map计算压入量，>0.05 mm像素且面积≥1%的任一路接触打开总门；投影后乘门防止偏置泄漏，门控不标准化。阈值是适配默认，不以评测结果调参。
- 79项CPU检查（原53＋GelFusion11＋新方法15）、语法/空白检查通过；实际旧P/VP checkpoint与1300点标签来源校验通过，精确迁移保留旧产物。未启动Isaac/训练，命令与通过标准见架构18.9；此为冻结特征PPO适配，不等同原文DrQ-v2或其编码器梯度阻断训练。

### 2026-11-11 CST — 独立GelFusion-style PPO方法目录

- 新增`paper_grasping/methods/gelfusion/`集中管理Actor、两帧视觉/触觉历史、四路二值帧差统计、配置、注册与CPU测试；新增三物体×Full/Downsample32共6个v3任务。
- 复用冻结编码器、公共PPO/Critic、物理、奖励和150步/1300点协议；新Actor为2616维观测、视觉Query/五模态KV及视觉直连，无GRU/α/遮挡辅助头，训练/续跑不依赖预测器，新策略从头训练。
- 公共入口按方法选择Actor与YAML，来源哈希覆盖嵌套YAML并排除测试，精确迁移保留旧产物；标签可选，新增五档/10%遮挡统计，原始记录不覆盖。
- 原53项＋新增11项CPU检查、语法/空白检查通过；真实旧P/VP checkpoint与1300点标签来源校验通过。未启动Isaac/训练/评测，用户命令与通过标准见架构18.8，该适配不等同原版端到端Diffusion Policy。

### 2026-11-10 CST — 论文训练默认预算改为200000步

- 训练CLI和P/VP/TP/VTP四份PPO YAML默认预算统一为200000向量控制步，仍允许`--timesteps`显式覆盖；当前文档示例同步使用`agent_200000.pt`。
- 仅调整默认总预算，不改变episode上限、观测/动作/奖励、网络或PPO更新；精确来源迁移保留已有checkpoint/预测器的加载能力，无需因此重训。续跑目标仍须大于已完成步数。
- CPU检查通过：实际CLI默认/覆盖值、四份YAML、旧来源及真实checkpoint恢复、未知源码漂移拒绝；语法与空白检查通过，未启动Isaac或训练。

### 2026-11-10 CST — 论文v3扩大X范围并统一150步

- 新增18个v3任务：三种物体、四种模态统一X=[0.515,0.640] m、Y=[−0.1192,0.1326] m、最多150控制步；奖励/动作/网络/PPO/物理参数保持v2设置，保留54个旧任务及200步语义。
- 新协议manifest版本4，固定评测扩为26×50=1300点；标签采集、分桶、终止帧轨迹与回放按版本校验，新VTP须重新采集扩大范围的标签并训练预测器，旧checkpoint不能跨版本续训。
- 53项CPU离线检查、语法与空白检查通过，覆盖150步边界、终止快照、1300点多轮/尾批、版本与标签隔离；未启动Isaac、训练或1300点评测，运行命令与通过标准见架构18.7。

### 2026-11-10 CST — 论文800点逐步轨迹与重复动作诊断

- 新增可选pre/post物理轨迹记录、计划/实际初始位置索引、标准化本体输入及原始/裁剪命令、离线相似性/饱和/指关节敏感性和固定序列配对比较；遮挡标签改为可选，缺失不伪造0。
- 仅增加诊断，观测/动作/奖励/终止/物理不变，不添加接触传感器；精确源码迁移保留旧checkpoint/标签可用，无需重训。旧汇总不能还原轨迹，必须新跑记录评测。
- 实际200000步P权重的CPU名义reset检查输出约[10.44,-46.48,-37.06,-27.27,35.22]，五路均被裁剪到±1；已存带哈希的diagnostics JSON，此为构造初态，不是在线轨迹，整局原因待记录验证。
- 原38项及新增11项CPU检查、语法/空白检查通过，合成数据绘图验证通过；未启动Isaac或执行800点轨迹/序列对照，完整命令与限制见架构18.6。

### 2026-11-10 CST — 修复论文GUI评测启动即退出

- 定位GUI自动开启scene query引起的契约误判：场景哈希只规范化 `enable_scene_query_support`，保留旧headless哈希及全部物理/资产校验，实际GUI配置保持开启。
- 评测异常在Kit关闭前打印，并写入失败summary的error_type/error/traceback；源码迁移仅登记本次已知版本，已有checkpoint、编码器和800点标签可用，奖励/动作/观测/成功条件不变，无需重训。
- 38项CPU离线检查及语法/空白检查通过；已实际读取校验现有200000步checkpoint和800点标签。未启动Isaac/GPU，用户重跑原单环境 `--gui` 命令确认窗口进入评测。

### 2026-11-10 CST — 论文v2采用sim2real三项奖励与成功终止

- 新增18个v2任务，四组统一接近2.5/sigma0.1、相对稳态参考抬升35 mm的归一化奖励2.5、保持5步一次+1000并成功终止；最长200步，不要求直立，关闭旧掉落项且不增加接触/其他惩罚。
- manifest版本3，保留36个v0/v1任务和旧语义；动作/观测/物理/随机化/PPO不变，旧checkpoint不能跨协议续训，新四组必须重训。几何标签经来源/场景校验后可复用，评测记录参考高度及success终止原因。
- 36项CPU离线检查及语法/空白检查通过；涵盖实际配置、稳态参考、一次奖励/幂等计数、终止帧及版本隔离。Isaac/GPU未运行，用户执行smoke验证200步上限和注入高度后的第5步成功终止。

### 2026-11-10 CST — 论文终端成功率改为打印窗口统计

- 按用户要求将终端 `success_rate` 改为当前打印窗口（默认200向量步）成功结束episode数/全部结束episode数，打印分子分母；无结束episode显示N/A，打印后清空，成功条件保持原定义。
- 环境在自动reset前发布该步结束/成功计数，累计TensorBoard字段改名为 `success_rate_cumulative`；不改变Actor输入、奖励、PPO或800点评测，精确来源迁移保留旧checkpoint可用，无需重训。
- 31项CPU离线检查及语法/空白检查通过，覆盖终止帧、空窗口、episode加权、窗口清空和已知来源兼容；未启动Isaac，用户可运行2环境205步训练检查窗口计数。

### 2026-11-10 CST — 论文训练每200步打印奖励

- 训练入口默认每200个向量控制步打印窗口平均原始总奖励、各加权贡献及累计episode成功率，支持 `--reward_log_interval` 调整或0关闭，尾窗口补打。
- 仅增加日志，奖励、动作、观测和PPO更新不变；参数随run记录，精确源码迁移保留已有v1 checkpoint续训/评测能力，当前进程不热更新，无需重训。
- 30项CPU离线检查覆盖打印间隔、均值、续训边界、尾窗口、PPO处理前取值及源码隔离；语法/空白检查通过。未启动Isaac，用户可用2环境205步训练验证step=200/205输出。

### 2026-11-10 CST — 四组统一无接触奖励，P关闭全部渲染

- 按用户确认新增18个 v1 任务：四组只保留接近、抬升、高度成功和掉落奖励；物理夹爪不变，P无相机/编码器/历史，VP仅RGB，TP仅触觉，VTP使用两者，默认无界面。
- manifest奖励版本2；P/VP观测压缩为48/304维，Critic仍统一30维；保留18个v0旧任务，禁止旧checkpoint跨协议加载，四组需从头训练，标签schema保持独立。
- 28项CPU离线检查覆盖奖励一致、零图像调用、紧凑PPO和checkpoint隔离；语法/空白检查通过。未启动Isaac/GPU，实际速度与短训练待用户验证，命令见架构18节。

### 2026-11-10 CST — P基线跳过无用第三视角与图像编码

- P训练/评测不创建第三视角相机，不加载/运行ResNet和触觉CNN；四GelSight图像继续计算原接触奖励，标签采集单独开启第三视角。
- Actor/Critic输入维度、动作、奖励、success/done不变；无用特征槽置零，P编码器文件为显式占位；精确登记本次源码等价迁移，已有论文run可续用且其他源码漂移仍拒绝。
- 21项CPU离线测试、语法检查通过；已核对现有run来源与参数哈希。未运行Isaac/GPU或测量提速，正在运行的旧进程不会自动切换，最小验证可用smoke的`--steps 5`。

### 2026-11-10 CST — 新增独立论文抓取实验与固定800点评测

- 新增 `paper_grasping`：三种刚体的 P/VP/TP/VTP 共18任务；共享场景、四触觉接触奖励和 Critic，TP/VTP 统一10帧GRU，视觉分 Full/Downsample32。
- 新契约固定200步、成功非终止、穿地 terminated/超时 truncated；训练、编码器、遮挡监督和 checkpoint 独立保存并校验，新任务均需从头训练，旧任务不变。
- 新增严格 bbox 标签采集、70/15/15预测器训练及逐 trial/网格/遮挡桶/Wilson评测；16项 CPU 离线测试通过，Isaac 相机/接触、训练和完整800点评测未运行，命令见架构第18节。

### 2026-09-17 CST — 新增 Large Cylinder 六种视触融合 Student 消融

- 在同一 Large-Pulled-Drawer Cylinder 四触觉 Downsample 物理配置上注册 Vision-Only、VT、Cross、Cross-Alpha、Cross-Alpha-Aux、Cross-Alpha-Aux-GRU 六个 Student task，统一复用现有标准 Large Cylinder Teacher；动作、奖励、success/done 和 RGB/触觉 shape 不变。
- 新增三帧视觉 token cross-attention、可部署 alpha/遮挡率 gate、显式九步四路触觉 GRU 状态、XY 遮挡预测器及 geometry-seed 分组扫描/训练链路；artifact 按融合 variant 隔离，现有 Downsample Student 升版并须分别重新蒸馏，标准 Teacher 无需重训。
- 新增共享 schedule 六 checkpoint 评测、遮挡分桶/Wilson 区间、接触率/参数量/延迟与柱状图输出；已通过改动文件语法检查和不依赖 Isaac 的定向测试，Isaac 相机、蒸馏及 TorchScript smoke 待用户验证。

### 2026-09-17 CST — 新增大抽屉圆柱四触觉 Downsample RMA 配对任务

- 新增独立 Large-Pulled-Drawer Cylinder 四触觉 Downsample Teacher/Student task；Student 每个 224×224 RGB policy frame 在颜色/内参 DR 后固定经 `224→32→224` bilinear 退化，关闭随机 Gaussian blur，三帧 history、触觉、动作、奖励和 done 不变。
- 该独立 Downsample Teacher task/profile 继续保留；后续六策略公平对比改为统一复用标准 Large-Cylinder Teacher，因此标准 Teacher 无需重训，原 Downsample Teacher 不作为本组 Student 的蒸馏配对。
- 已补充离线视觉退化、task 配对与 contract 隔离测试；快速语法/离线 pytest 结果见本次交付，Isaac 8-env 相机 smoke 待用户验证。

### 2026-09-17 CST — 新增四触觉 Student rollout 收集与 episode 分析

- 新增独立四触觉 Pulled-Drawer Student 评估入口，按 checkpoint 自动选择 Cube/Cylinder/Large-Cylinder task，并收集四路物理接触真值、Student 接触预测及成功 episode 指标。
- 评估产物写入逐 episode CSV 与汇总 JSON；success 非终止时同时统计全 episode 和首次成功前的接触占空比。训练、环境观测/奖励/done、artifact 与 checkpoint 契约均未改变。
- 已增加无需 Isaac Sim 的 episode 分母/终止帧回归测试；Python 语法检查和定向离线 pytest 结果见本次交付，Isaac 8-env 相机 smoke 待用户验证。

### 2026-09-16 CST — 新增高圆柱大抽屉 Teacher–Student 环境

- 新增独立 Large-Pulled-Drawer 圆柱四触觉 Teacher/Student task：柜体标称外尺寸 `400×350×180 mm`，托盘标称外尺寸 `250×320×150 mm`，继续按共享 `0.9–1.1×` 尺寸因子做每 env 固定随机化。
- 保持托盘标称中心和圆柱尺寸不变；大抽屉圆柱每 episode 的 X/Y reset 扩大为各 `±50 mm`，观测 key/shape、4维动作、奖励与 done 不变。使用独立 v2 environment profile、Teacher manifest 和 Student checkpoint，旧 task/checkpoint 不受影响，新路线需重新训练与蒸馏。
- 共享抽屉采样器已参数化且默认参数保持旧几何；已执行改动 Python 的 `compileall`，离线定向 pytest 与 Isaac 8-env smoke 待用户验证。

### 2026-09-14 CST — 高圆柱改用有界绝对四触觉奖励

- 仅 Cylinder Teacher/Student 将接触变化量替换为每步绝对状态奖励 `0.2 × [1.5,1.5,1.0,1.0]`，稳定四路接触最高 `+1.0`；Cube 路线和15 N二次过力惩罚不变。
- 观测、4维动作及模型维度不变；Cylinder environment profile、Teacher manifest 与 Student checkpoint 升至 v2，现有 Cylinder Teacher 需从头训练，Student 需重新蒸馏。
- 已增加绝对奖励边界与 artifact 契约测试；快速静态验证结果见本次交付，Isaac/GPU 训练 smoke 待用户运行。

### 2026-09-14 CST — 新增四触觉抽屉高圆柱 Teacher–Student 路线

- 新增独立高圆柱 Teacher/三帧二值四触觉 Student task：标称高 `100 mm`、半径 `25 mm`、密度 `1000 kg/m³`，8档 isotropic scale `0.90–1.10` 在每组8个 env 内按 seed 均衡固定分配。
- 保持现有抽屉、V8 四触觉、Progress 奖励、4维动作和碰撞语义；成功为相对初始质心抬升 `35 mm` 并保持5步，不限制倾角。圆柱最低点按轴向与径向投影精确计算，新增 scale/高/半径/质量日志。
- 观测 key/shape 与网络维度不变，但圆柱使用独立 environment profile v1、Teacher manifest/Student checkpoint kind，拒绝 Cube artifact；补齐替换形状的 `activate_contact_sensors=True`，避免四触觉 ContactSensor 初始化失败。需从头训练 Teacher 并重新蒸馏 Student；`compileall`/`diff --check` 已通过，Isaac 8-env smoke 待用户复验。

### 2026-09-14 CST — 整体旋转四触觉下向 GelSight

- V8 从干净 V7/下向 donor 重建；左右下向 case、其 Camera/plate 子树及 GelPad 弹性体绕各自 case 原点同向旋转90度，并重定向连接未旋转内侧 GelPad 的 FixedJoint。
- 下向 GelPad 的 hand-frame clearance 八点同步更新；观测/4维动作、奖励和 done 不变，几何/碰撞/触觉图像改变，四触觉环境/Teacher manifest/Student checkpoint 契约升至 v6，旧 checkpoint 需重训/重新蒸馏。
- 生成器、USD 根节点/编辑器污染、刚体变换、四个关节锚点及包围盒已静态验证；Isaac reset/step、接触力和四路相机 smoke 待用户验证。

### 2026-09-14 CST — 关闭四触觉抽屉强碰撞提前终止

- 四触觉 Pulled-Drawer 将通用非法碰撞 done 关闭；超过 `20→5 N` 阈值的每步 `-10` 及四路 15 N 二次力惩罚保持不变，超时、成功和机器人低于地面的终止保持不变。
- 观测、4维动作、奖励权重和模型维度不变；四触觉环境 profile、Teacher manifest 和 Student checkpoint 契约升至 v5。v4 权重结构可复用，但建议新开 run 重训/重新蒸馏。
- 已执行 Python 语法检查和静态 reward/done/artifact 契约检查；Isaac reset/step 与训练 smoke 待用户验证。

### 2026-09-14 CST — 取消四触觉下向专用碰撞课程

- 四触觉 Pulled-Drawer 移除下向 GelPad `50→10 N` 阈值课程、超限事件和独立每步 `-10`；保留各路原始力/下向最大力诊断、四路 15 N 最大超额二次力惩罚及其他非法碰撞惩罚/强终止。
- 观测、4维动作和模型输入维度不变；四触觉环境 profile、Teacher manifest 和 Student checkpoint 契约升至 v4。旧权重结构可复用，但不按当前 fail-closed 契约直接续训，建议新开 run 重训/重新蒸馏。
- 已执行 Python 语法检查和静态契约检查；Isaac reset/step 与训练 smoke 待用户验证。

### 2026-09-14 CST — 新增四触觉 Pulled-Drawer Progress 路线

- 新增 V8 四触觉 Franka、四接触 32 维 Teacher 和 11 输入 Binary Student；接触顺序固定为内左、内右、下左、下右，方向内共享触觉编码器。
- 抽屉/Cube/4维动作/成功语义保持不变；接触进展权重为 `1.5/1.5/1.0/1.0`，四路最大力使用 15 N 二次惩罚；下向 GelPad 的 `-10` 惩罚阈值按全局 policy step `0→100k` 从 `50→10 N` 线性收紧且不 done，并保留其他非法碰撞的 `200→20 N` 强终止。clearance 对 V8 下向 GelPad 底面8点取最低 world-Z（最大 hand-Z `0.18331 m`）。
- 新路线使用独立 task、artifact 与日志；阈值课程将四触觉环境/Teacher manifest/Student checkpoint 升为 v2，模型结构版本不变，旧 v1 权重需新开 run 迁移或重训。V8 生成、语法和 TorchScript 静态验证已执行，Isaac reset/step 待验证。

### 2026-09-13 CST — 对齐 GelSight Progress 成功奖励与终止帧

- 修复共享 Progress reward mixin：Isaac `DirectRLEnv` 先执行 done 再计算 reward，因此 success reward 改为直接使用已提交的 hold counter，仅在达到保持步数并 terminated 的同一 transition 发放。
- 影响 Size-Buckets/X040/Pulled-Drawer 三类 Progress task；观测、4维动作、奖励权重和模型维度不变。非 Progress task 和其 checkpoint 保持原契约。
- Progress 环境 profile/Teacher manifest/Student checkpoint 单独升版，拒绝旧错位奖励 artifact；Teacher 需从头重训并重新蒸馏 Student。边界测试与快速静态验证见本次交付。

### 2026-09-13 CST — 新增 Pulled-Drawer Progress Binary-Tactile Teacher–Student

- 新增独立 Progress Teacher/Binary-Tactile Student task：沿用 Pulled-Drawer 的柜体、抽屉、4–6 cm 八档 Cube 与外观 DR，组合 X040 Progress 奖励和成功终止，同时保留抽屉 `200→20 N` 强非法碰撞终止。
- Student 保持三帧视觉、七路原始输入/三路输出和抽屉 XYZ normalizer；触觉在模型内以 `max(abs(current-reference), RGB) > 5` 转成单通道 0/1 mask。
- 兼容性：新路线使用独立 profile/kind/version 和日志目录，旧抽屉/X040 task 及 checkpoint 不变；新 Teacher 需重训，Student 需从其重新蒸馏。快速静态验证见本次交付，Isaac 定向测试和 smoke 待用户运行。

### 2026-09-12 CST — 新增 X040 Progress 单通道二值触觉 Student

- 新增独立 Binary-Tactile Student task；物理场景、三帧视觉、full-strength DR、奖励、终止和四维动作完全继承现有 X040 Progress Student，并复用同一 Progress Teacher。
- 触觉分支在模型内对 current/reference RGB 做逐像素 `max(abs(delta_rgb)) > 5`，生成 `[N,1,96,128]` float32 0/1 mask；部署仍保持七个原始输入和三个输出。
- 兼容性：原 signed-delta task/model/checkpoint 行为不变；binary task 使用独立 model/input contract，必须重新蒸馏 Student。验证情况见本次交付，Isaac 相机 smoke 待用户运行。

### 2026-09-11 CST — 新增 X040 三帧 Progress Teacher–Student 对照任务

- 新增独立 X040 Progress Teacher/三帧 Student：复用 x=0.40、XY ±0.08/±0.10 m、关节 reset 噪声、全场景和 full-strength 0823 DR，同时固定使用 v7 21 mm GelSight USD。
- 契约：reach 每步使用权重2.5的绝对 proximity，lift 每步使用权重2.5的 reset-relative 归一化绝对高度，contact 保持 signed progress，terminal success 为一次性 `+1000`；其余采用 0911 的20→5 N碰撞和动作平滑。观测保持七路三帧输入、动作保持4维，旧 X040/Size-Buckets task 行为不变。
- 兼容性：artifact 强制新 Teacher–Student 配对，旧 checkpoint 不能用于新任务，需重新训练 Teacher 并蒸馏 Student。验证情况见本次交付，Isaac 8-env 相机 smoke 待用户运行。

### 2026-09-10 CST — 新增 GelSight Size-Buckets 进展奖励与终止成功环境

- 新增独立 Progress Teacher/Student task：reach、lift 与 contact 改为有符号进展奖励，保持状态不再重复得分；成功高度稳定 5 步后仅奖励一次并立即 terminated/reset。
- 奖励新增归一化动作幅值 `-0.05 mean(a²)`，并以 15 N 为阈值使用连续二次过力惩罚；观测 key/shape、4维动作和 v7 USD 不变，旧 Size-Buckets task 完全保留。
- 契约：新旧 Teacher/Student task 强制配对，旧 checkpoint 张量可加载但 MDP 语义不兼容；新 Teacher 需从头训练，Student 随后重新蒸馏。验证：快速静态检查见本次交付，Isaac/GPU 训练与 reset/step 待用户运行。

### 2026-08-23 CST — 全部 GelSight task 增加柔顺抓取与掉落惩罚

- 奖励：左右 GelPad 严格 `>2 N` 生成接触标签并保留单侧/双侧 `+1.5/+3`；任一侧严格 `>15 N` 每步 `-5`。Cube 曾抬升 `>=20 mm` 后回落到 `<5 mm` 时，每 episode 首次事件 `-10`，不终止。
- 契约：全部 11 个 GelSight Teacher/Student 共用，观测/动作 shape 与 success/done 不变；Size-Buckets、X040、Pulled artifact/profile 升版，旧 Teacher 需重训，Student 需重新蒸馏。非 GelSight RMA 不变。
- 验证：新增边界 pytest 通过；全部 11 个 GelSight task 配置解析为同一组 `2/15 N、-5/-10` 参数，2-env Teacher reset/step smoke 通过。未运行长时训练或人为制造真实掉落的轨迹测试。

### 2026-08-23 CST — 全局 GelSight 夹爪组件向上回移 5 mm

- 资产：从零偏移 v5 基准重新生成持久 v7 USD；`panda_hand/link8` 不动，左右 finger、case、GelPad 和中心参考的净延长由 26 mm 改为 21 mm，并同步三个 hand-level joint 锚点，全部 11 个 GelSight task 共用。
- 契约：hand→GelPad 中心/最低点改为 `0.1392/0.1563 m`，IK/reward/safety/Teacher FK 同步；观测/动作 shape、奖励权重和 done 不变。Size-Buckets、X040、Pulled artifact/profile 均升版，旧 Teacher 需重训、Student 需重新蒸馏。
- 验证：生成器已核对 hand/link8 零位移、7 个下游刚体统一 21 mm 位移及 3 个 hand-level joint 锚点；改动文件 `compileall`、`diff --check` 和全部 11 个 GelSight task 配置解析通过。未运行 reset/step 或相机渲染 smoke，交由用户做画面确认。

### 2026-08-23 CST — 取消 X040 强碰撞终止

- 修改：X040 Size-Buckets Teacher/三帧 Student 保留 `20→5 N` 非法碰撞阈值、每步 `-10` 惩罚与 force 日志，但删除 `200→20 N` 强碰撞终止；机器人刚体原点穿过 ground 的终止与 timeout-only truncated 保持不变。
- 契约：观测/动作 shape、奖励权重和 success 不变，terminated 语义改变；环境 profile/Teacher manifest/Student checkpoint 升至 v5/v5/v8，旧 X040 Teacher 需重训且 Student 需重新蒸馏。
- 验证：改动 Python `compileall`、残留引用检查与 `git diff --check` 通过；X040 定向 pytest 因当前执行环境无可用 CUDA，在完成用例前 35 s 超时，Isaac reset/step 与重新训练曲线交由用户运行。

### 2026-08-23 CST — 统一全部 GelSight RMA 的基座高度与偏移资产

- 修改：`sim2real_gelsight_rma` 的 11 个注册 task 统一使用 `franka_gsmini_standard_arm_visuals_v6.usd`，Franka 根 Z 从 `20 mm` 改为 `15 mm`；外部相机随基座下降 5 mm，以保持 base_T_camera 不变，并修复相机基座位姿从 `configclass` 类对象读取导致的 task 注册失败。
- 契约：全局 hand→GelPad 中心/最低点改为 `0.1442/0.1613 m`，IK/reward/safety/Teacher FK 同步；观测/动作维度、奖励权重和 done 不变。Size-Buckets artifact 为 v4/v5、X040 为 v4/v7、Pulled 为 v9，所有旧 GelSight Teacher 需重训且 Student 需重新蒸馏。
- 验证：改动 Python `compileall`、共享资产离线关节检查及 Isaac task 导入/8-env 配置解析通过；当前执行环境无可用 CUDA，reset/step、相机和碰撞 smoke 交由用户运行。非 GelSight 与 `occluded_grasping` 未修改。

### 2026-08-23 CST — Pulled-Drawer GelSight 指组件下移 26 mm

- 资产：新增 Pulled-Drawer 专用 v8 Franka USD；保持 `panda_link8`、`panda_hand` 与两者固定关节原点不变，只将左右 finger、GelSight case/GelPad 和中心指尖参考沿 hand 局部 `+Z` 延长 26 mm，并同步关节锚点。
- 契约：IK/reward/safety 的 hand→GelPad 中心与最低点偏移改为 `0.1442/0.1613 m`，Teacher FK 同步；观测/动作维度、奖励和 done 不变。geometry/manifest/Student artifact 升至 v8、Teacher model 升至 v4，旧 Pulled Teacher 需重训且 Student 需重新蒸馏，X040 不受影响。
- 验证：Pulled USD 离线确认 hand/link8 位姿零变化、7个下游刚体 Z 均为 `-0.026 m`、finger joint 锚点为 `0.0844 m`，16个双刚体关节最大世界锚点误差 `3.12e-8 m`；Python 静态检查见本次交付，Isaac reset/render smoke 交由用户运行。

### 2026-08-23 CST — 固化双 GelSight 标准 Franka 组合资产

- 资产：将现有运行时组合层展开为仓库内持久 USD `franka_gsmini_standard_arm_visuals_v5.usd`，机器人配置直接加载该文件，不再写入 `/tmp/tacex_usd_cache`；原路径函数保留为兼容接口。
- 契约：GelSight 物理/碰撞、标准 arm visual、绿色底座灯及视觉 profile v5 内容不变；观测、动作、奖励、done 和 checkpoint 契约不变，现有 Teacher/Student 无需因此重训。
- 验证：持久 USD 可离线打开，默认 `/panda`、11个关键 prim、17个关节、17组 rigid/collision API 与绿色灯材质绑定均存在；改动 Python `compileall`、无运行时缓存引用检查及 `git diff --check` 通过。Isaac reset/render smoke 交由用户运行。

### 2026-08-22 CST — Pulled-Drawer 接触阈值改为 1 N

- 修改：仅在 Pulled-Drawer Teacher/Student 配置中将 `rma_contact_force_threshold_n` 从继承的 `0.2 N` 覆盖为 `1.0 N`；通用 RMA、X040、loss、网络与其余参数不变。
- 契约：Teacher 接触输入/接触奖励及 Student 接触标签同步改变；现有 Teacher checkpoint 语义不再等价，需重新训练后蒸馏 Student。
- 验证：改动环境文件快速 `compileall`、静态值检查及 `git diff --check` 通过；Isaac 接触行为交由用户运行。

### 2026-08-22 CST — 统一 Pulled-Drawer 内外缩放比例

- 修改：每个 env 从 `[0.9,1.1]` 只采样一个 isotropic scale，同时应用到外柜和内抽屉 XYZ；保留独立位置扰动、侧向间隙拒绝和 X 向零接缝约束。
- 契约：观测、动作、奖励与碰撞规则不变；几何采样和实例 hash 改变，Pulled-Drawer geometry/manifest/Student artifact 升至 v7，旧 v6 Teacher 不可迁移且需重训，Student 需重新蒸馏。
- 验证：改动文件快速 `compileall`、64-env 共享缩放/零接缝离线检查及 `git diff --check` 通过；Isaac/相机画面检查交由用户运行。

### 2026-08-22 CST — 支持保存 Student 初始相机图像

- 新增：GelSight 三帧 Student 训练入口增加可选 `--save_initial_images`，首次 reset 后为每个 env 保存一张策略相机 PNG 和一份 shape/source metadata，默认输出到本次 run 的 `initial_images/`。
- 契约：默认关闭且只进行一次观测副本写盘；不修改训练输入、模型、loss、动作、环境 reset 或 checkpoint 兼容性。
- 验证：改动脚本快速 `compileall`、参数/调用顺序静态检查及 `git diff --check` 通过；带相机实际保存交由用户运行。

### 2026-08-22 CST — 收窄 Pulled-Drawer 内抽屉颜色 DR

- 修改：内抽屉标称 RGB 改为真机近似的冷灰蓝 `(0.34,0.40,0.43)`、roughness `0.18`；Student HSV 收窄为 `H 0.52–0.62/S 0.08–0.20/V 0.30–0.55`，opacity 继续固定 `1.0`。
- 契约：外柜、Cube、物理、观测/动作、奖励和 done 不变；当前无 v6 Student 训练或 checkpoint，故保留 v6，并同步已迁移 10k Teacher manifest 的无相机外观元数据，Teacher 权重无需更改。
- 验证：改动文件快速 `compileall`、源码—manifest 静态契约检查及 `git diff --check` 通过；Isaac/相机画面对齐交由用户运行。

### 2026-08-22 CST — 迁移最新 Pulled-Drawer Teacher manifest 到 v6

- 产物：将 `20-53-02` run 的 `agent_10000.pt` 配套 manifest 从 v5 显式迁移为固定 opacity 的 v6，并在原目录保留 `.v5.backup.json`；policy 权重未修改。
- 兼容性：仅因 v5→v6 是 Teacher 不可见的材质变化而允许该次人工迁移；checkpoint 只有 10k steps，可用于启动蒸馏但不等价于完成 200k Teacher 训练。
- 验证：迁移前后 diff 仅含版本、profile、抽屉外观契约及审计字段；目标/临时文件 SHA-256 一致，原 run config hash 全部仍匹配。未启动 Isaac/Student。

### 2026-08-22 CST — 固定 Pulled-Drawer 抽屉透明度

- 修改：Teacher/Student 抽屉材质统一固定为 `opacity=1.0`；Student reset 继续随机柜体与抽屉颜色，但不再采样或写入 opacity。
- 契约：观测、动作、奖励、done 与物理碰撞不变；Pulled-Drawer geometry/manifest/Student artifact 升至 v6，旧完整 checkpoint 拒绝 resume，Teacher 需重训且 Student 需重新蒸馏。
- 验证：改动文件快速 `compileall` 与 `git diff --check` 通过；Isaac/相机画面检查交由用户运行。

### 2026-08-22 CST — 缩短默认验证流程

- 维护：只读问答不再启动测试；代理默认只执行预计 30 秒内的最小静态检查，Isaac/GPU/相机、长 pytest 与全仓测试默认提供命令交由用户运行。
- 边界：用户明确授权或无法执行必要测试时，代理再代跑最小定向集合；代码、实验契约与 checkpoint 兼容性不变。
- 验证：纯文档规则调整，仅完成内容复核与 diff 检查，未运行代码测试。

### 2026-08-22 CST — 收紧 Pulled-Drawer Cube reset 范围

- 修改：Teacher/Student 的 Cube episode reset 从相对各自抽屉中心 XY `±0.06 m` 收紧为 `±0.03 m`；八档固定尺寸与底板顶面 Z 生成规则不变。
- 契约：观测/动作、normalizer、奖励与 done 不变；初始状态分布改变，geometry/artifact 升至 v5，旧 Pulled-Drawer 完整 checkpoint 需重训/重新蒸馏。
- 验证：全仓 `compileall`、`git diff --check` 与 Pulled-Drawer 6项定向 pytest 通过；8-env GPU 连续64次全量 reset 实测最大绝对 XY 偏移为 `(0.029972,0.029838) m`，Z 生成误差为0。

### 2026-08-22 CST — 隔离 Pulled-Drawer 物理与碰撞参数

- 修改：Pulled-Drawer Teacher/Student 显式声明独立的碰撞课程、板件 contact/rest offset 与机器人 articulation solver；机器人由继承的 `8/0` 提升为本 profile 的 `32/4`，X040 与其他 GelSight task 保持原值。
- 契约：观测、4维动作、奖励权重与 done 阈值数值不变；geometry/artifact 升至 v4 并记录 solver/offset，旧 Pulled-Drawer 完整 checkpoint 拒绝加载且需重训/重新蒸馏，model/normalizer 仍为 v3。
- 验证：全仓 `compileall`、`git diff --check`、Pulled-Drawer 6项定向 pytest 与8-env GPU runtime/contact smoke 通过；运行时 solver 为 `32/4`，下压在约29.6 N首次报告接触并于220.1 N触发200 N终止。完整及两项 X040 pytest 均在无输出下超时，未计为通过；Pulled 定向测试已断言 X040 配置仍为 `8/0`。

### 2026-08-22 CST — 建立双 GelSight 开口 Pulled-Drawer Teacher–Student 契约

- 新增：按 `occluded_grasping` 拓扑建立白色四板外柜与透明五板开口抽屉、启动前固定几何 DR、八档均衡 Cube，以及独立 Teacher/三帧 Student 训练链路；Cube 位于抽屉内部底板，抽屉后沿与柜体前沿零缝连接。
- 契约：九块板均为带摩擦、接触报告和启动校验的 kinematic rigid collider；七路 Student 输入、三路输出、4维动作、奖励及 success/done 不变。位置归一化改为 `[0.5275,0,0.033]/[0.11,0.08,0.10]`，geometry/model/artifact 升至 v3，旧完整 checkpoint 拒绝加载并需重训/重新蒸馏。
- 验证：全仓 `compileall`、Pulled-Drawer 6项定向 pytest、4096-env采样检查及 GPU Teacher 8-env reset/step 通过；九块板各创建8个 PhysX刚体、接缝误差约`0.00006 mm`，机械臂下探测得最大抽屉接触力`171.6 N`。带相机 Student smoke 未运行。

### 2026-08-22 CST — 修复抽屉 Student 回放模块导入

- 修复：抽屉回放脚本与定向测试改为导入实际的完整环境模块名，避免启动时报 `ModuleNotFoundError`。
- 契约：仅修复 Python 导入路径；task、观测、动作、奖励、done 和 checkpoint 格式均不变，旧 checkpoint 无需重训。
- 验证：改动文件 `compileall`、`git diff --check` 与静态引用检查均已通过；Isaac/GPU 回放未运行。

### 2026-08-18 CST — 新增 GelSight X040 抽屉零样本 demo task

- 新增：在 X040 三帧 Student 场景内加入固定抽屉底板、侧壁、后壁和前板，并注册独立 task 与跨场景回放脚本。
- 契约：Student 七路 runtime 输入、4 维动作、原奖励/成功保持不变；抽屉尺寸为待真机标定的近似，旧 checkpoint 仅作显式零样本评估，不能视为已训练抽屉策略。
- 验证：新增文件 `compileall` 通过；IsaacLab 定向 pytest 因当前容器缺少 `omni.log` 未完成，需在 Isaac Lab 运行时复验 reset/step 与成功率。

### 2026-08-18 CST — 新增 GelSight X040 抽屉 Teacher 训练 task

- 新增：注册抽屉 privileged Teacher、独立 PPO YAML，并让 X040 manifest 记录抽屉 task 与几何契约。
- 契约：Teacher 仍为 30 维 privileged actor、4 维动作和原成功语义；抽屉 Teacher checkpoint 与平面 Teacher checkpoint 互不兼容，Student 蒸馏需使用配套抽屉 task。
- 验证：改动文件 `compileall` 与 `git diff --check` 通过；Isaac reset/step smoke 因当前容器无 CUDA 未完成。

### 2026-08-19 CST — 新增抽屉 Teacher→Student 串行训练脚本

- 新增：自动以 Teacher `1024` env 完成训练，定位成功生成的 checkpoint 后再以 Student `128` env 启动蒸馏；Teacher 失败时 Student 不启动。
- 契约：训练 task、Teacher manifest、Student encoder 初始化 checkpoint 均显式传递，默认不覆盖已有日志；可选 `--start-at HH:MM` 延迟启动。
- 验证：脚本 `bash -n`、帮助输出、非法 env 数量拒绝、全仓 `compileall` 和 `git diff --check` 已运行；实际 GPU 训练未运行。

### 日志记录规则

每条 3–5 行，写清「改了什么 / 契约与兼容性影响 / 验证情况」。不得把未运行的训练或评估写成结果；
不确定的作者、commit、seed、checkpoint 或数值写「待确认」。涉及观测、动作、奖励、done 或 checkpoint
兼容性的改动必须显式说明。更早的记录见 `archive/DEVLOG-2026H1.md`。

### 2026-08-15 CST — 新增 GelSight 接触/未接触 RGB rollout 诊断

- 新增：X040 三帧 Student 可直接加载 checkpoint 跑 rollout，按物理左右接触标签及 Taxim `shifted_height_map < 0` 像素覆盖率分组，输出逐侧 NPZ、汇总 JSON 和 reference/current/delta 代表帧。
- 契约：仅新增只读诊断入口；观测、动作、奖励、done、训练与 checkpoint 格式均不变，旧 checkpoint 可直接测试且无需重训。
- 验证：改动文件 `compileall`、diff check 与离线汇总定向 pytest（2项）通过；当前 Codex 容器未挂载 NVIDIA 设备，完整带相机 rollout 待在 GPU 终端运行。

### 2026-08-15 CST — 导出 GelSight X040 Student 30000步 TorchScript

- 产物：将 `2026-08-15_14-38-57_distillation/checkpoints/student_0030000.pt`（v6/model-v3，`global_step=30000`）导出为 TorchScript 与契约 JSON；因沙箱将日志实际根 `/data2/skrl` 挂载为只读，暂存于 `exports/0815_gelsight_30000/`，待移入原 checkpoint 目录。
- 契约：七路输入及 `action[4]/contact[2]/cube_position_root_m[3]` 输出不变；仅生成部署产物，不修改训练、环境、奖励或 done，也不需要重训。
- 验证：CPU batch 1/8 eager—TorchScript 三输出最大绝对误差均为0，落盘重载 batch-8 shape/finite 检查通过；当前沙箱未暴露 CUDA，JSON 中 `cuda_validation=false`。

### 2026-08-15 CST — 导出最新 GelSight X040 Student 10000步 TorchScript

- 产物：将 `2026-08-15_14-38-57_distillation/checkpoints/student_0010000.pt`（v6/model-v3，`global_step=10000`）导出到仓库 `exports/`，并生成含输入输出契约与 SHA-256 的同名 JSON。
- 契约：七路输入及 `action[4]/contact[2]/cube_position_root_m[3]` 输出不变；仅生成部署产物，不修改训练、环境、奖励或 done，也不需要重训。
- 验证：相关脚本 `compileall`/diff check、CPU batch 1/8 eager—TorchScript（误差均0）及落盘重载通过；沙箱未暴露 CUDA，定向 Isaac pytest 静默超2分钟后中止，JSON 记 `cuda_validation=false`，待目标部署机复验。

### 2026-08-15 CST — GelSight X040 底座状态灯改为绿色

- 修改：组合 USD 仅将 `panda_link0` 标准 visual 设为可覆盖，并把底座 `subset_5` 绑定为固定纯绿色 UsdPreviewSurface 自发光材质；link1–7 继续实例化，腕部蓝灯及 GelSight 外观不变。
- 契约：只改变相机 RGB 像素；观测 key/shape、4维动作、奖励、done、坐标系和物理参数不变。Student checkpoint 升至v6；旧v5可play/export但不可resume，正式对齐实验需重新蒸馏；Teacher 无视觉输入，无需重训。
- 验证：改动文件 `compileall` 与 `git diff --check`、12项X040定向pytest及8-env带相机 reset/step smoke 通过；确认底座材质的 diffuse/emissive 均为 `(0,1,0)`、腕部仍绑定 `EmissiveBlue`。

### 2026-08-15 CST — 对齐 GelSight X040 与 0812 视觉场景

- 修改：X040 Teacher/Student 恢复可见黑色共享 GroundPlane，并把 floor/backdrop 扩到完整3.5 m env cell；新增缓存组合 USD，停用旧 arm link0–7 visual 并独立引用标准 Panda visual，hand/finger/GelSight 保持原资产。
- 契约：RGB 像素分布改变，Student artifact 新增视觉 profile；观测 key/shape、4维动作、奖励、done、坐标系、GelSight 额外 prim 和机器人自碰撞均不变。旧 v5 Student 可回放但正式实验应重新蒸馏，Teacher 无视觉输入且物理未变。
- 验证：相关模块 `compileall`、`git diff --check`、12项X040定向pytest与8-env Student reset/step及RGB抓帧通过；组合USD确认每个arm link仅一套标准mesh、材质有效，原hand/finger和GelSight prim存在且自碰撞仍开启。

### 2026-08-14 CST — 修复 GelSight Student 重复渲染与相机位姿回读

- 修改：三个 GelSight config mixin 显式转发 `__post_init__`，恢复 `render_interval=decimation=2`；RMA 的无 marker depth camera 关闭 latest-pose 回读，并以固定 `[0,1]→uint8` scale 移除每步两次 GPU 同步。
- 契约：观测 key/shape、4维动作、奖励、done、触觉像素换算与机器人自碰撞均不变；X040 Student artifact 新增渲染节奏、pose 开关和转换尺度，旧权重可评估但不建议跨修复 resume。
- 验证：全仓 `compileall`/diff check、通用与X040配置契约 pytest、三个配置族实例化检查、X040最小合法8-env相机 reset/step 和触觉 uint8 范围 smoke 通过；Size-Buckets用例仍被既存10/10000 N断言阻断，未修改 Taxim 早退。

### 2026-08-14 CST — GelSight X040 Student 对齐位置归一化与视觉初始化

- 修改：三帧 Student 的 Cube XYZ 改为 X040-Wide 中心/尺度 `[0.40,0,0.026]/[0.08,0.10,0.10]`，训练必须显式传入经校验的 RMA XY Heatmap-DR checkpoint 初始化 ResNet18。
- 契约：七路输入、三路输出、4维动作、Teacher、奖励与 success/done 不变；Student model/checkpoint 升至 v3/v5（v4 已撤回，不复用），新实验必须重新蒸馏，旧 v3 checkpoint 仅保留回放/导出兼容且禁止 resume。
- 验证：待完成全仓 `compileall`、GelSight X040 定向 pytest、旧 checkpoint 回放兼容检查及带相机最小训练 smoke。

### 2026-08-14 CST — 撤回 X040 GelSight Student 底座 LED 外观 DR

- 修改：移除会在场景创建时对 GelSight robot instance 执行 `make_uninstanceable` 和 stage-local 材质绑定的 LED DR；该路径使 Student 在训练日志创建前直接退出。
- 契约：Student 恢复静态底座视觉，runtime 输入 key/shape、4维动作、奖励、done 和 Teacher manifest 均不变；Student checkpoint 回到 v3，未完成的 v4 产物不得恢复或部署。
- 验证：使用 Teacher `agent_60000.pt` 的带相机 Student 8-env/1-step smoke 与配置契约 pytest 已通过；完整带相机场景 pytest 待 Teacher 训练结束后运行，避免争用 GPU。

### 2026-08-14 CST — X040 GelSight 改为逐 env 固定单 Cube

- 修改：Teacher/三帧 Student 每个 env 仅创建一个 Cube，启动前按 `env_id % 8` 等量绑定 4–6 cm 尺寸，reset 不换尺寸；恢复 GPU dynamics，并以 3.5 m spacing、隐藏共享 GroundPlane 和显式碰撞过滤隔离 3 m 木板。
- 契约：物体数从8降为1、尺寸时序从逐回合随机改为逐 env 固定；观测/动作、奖励、碰撞阈值课程、success/done 和关节 reset 噪声不变。Teacher manifest/Student checkpoint 升至v3，旧错误分布 checkpoint 拒绝加载，必须重训/重新蒸馏。
- 验证：全仓 `compileall`/diff check、配置/artifact 定向 pytest、Teacher+Student 8-env reset/step 与局部 reset 固定尺寸 smoke、Teacher 8-env/256-step PPO 通过；1024-env 吞吐 benchmark 未运行。

### 2026-08-14 CST — 修复 X040 GelSight RMA 第 200 步奖励汇总崩溃

- 修改：X040 unified collision profile 增加专用 RMA 汇总格式，读取实际存在的 illegal-collision reward、惩罚/终止阈值和最大力，不再读取已被该 profile 替换的 `reward/table_collision`。
- 契约：仅修复控制台日志；观测、4维动作、奖励值/权重、success/done、阈值课程和 manifest/checkpoint 均不变，旧 checkpoint 可加载且无需重训。
- 验证：全仓 `compileall`、`git diff --check`、定向 pytest，以及 X040 GelSight Teacher 8-env/256-step PPO smoke 均通过；step 200 正常打印并继续至结束。

### 2026-08-14 CST — 修复 privileged/RMA root-frame 观测设备不一致

- 修改：privileged 基类在 world→robot-root 平移前，将 `scene.env_origins[N,3]` 对齐到 Cube state 的 device/dtype，修复 CPU PhysX origins 与 CUDA asset state 相减导致的首次 reset 失败。
- 契约：观测 key、维度、数值与坐标系不变；动作、奖励、success/done、manifest/checkpoint 均不受影响，旧 checkpoint 可继续加载且无需因此重训。
- 验证：全仓 `compileall`、`git diff --check`、privileged 定向 pytest，以及 GelSight Teacher 1-env/128-step PPO smoke 均通过。

### 2026-08-14 CST — GelSight 夹爪中心、最低端与桌面安全契约

- 修改：所有已注册 GelSight RMA task 统一以 `panda_hand +Z 0.1182 m` 作为左右 GelPad 中心，以 `+Z 0.1353 m` 作为 `panda_fingertip_centered` 近似最低端；IK、reach、critic 和 Teacher FK 同步切换。
- 安全：最低端距板面严格小于 `0.010 m` 时每个 policy step 额外 `-10`；仅增加奖励，不截断动作，既有非法接触惩罚和 done 保持独立。
- 兼容：GelSight Teacher manifest、Size-Buckets/X040 Student artifact 与三条 Teacher YAML 升为新几何契约；旧 GelSight Teacher/Student checkpoint 拒绝加载，必须重训和重新蒸馏，非 GelSight task 不受影响。
- 验证：全仓 `compileall`、diff 检查、GelSight 配置/FK/阈值定向 pytest、单环境 Teacher 接触与几何 smoke 已运行；共享的 CPU origins/CUDA state reset 问题已修复，普通 GelSight Teacher 与 X040 Teacher 短 PPO 均通过。

### 2026-08-14 CST — 新增 GelSight X040-DR 三帧 Teacher/Student 实验族

- 修改：新增配套 Teacher 与三帧 Student task；复用 X040 的 4–6 cm 八 Cube reset 选桶、`x=[0.32,0.48] m/y=[-0.10,0.10] m`、相机 DR 与停车策略，并叠加 GelSight reference-delta 输入和左右接触头。
- 契约：Student runtime 输入为三帧 RGB、proprio/history、左右 current/reference tactile；输出 `action[4]`、左右接触概率 `[2]` 和 root 米制 Cube XYZ `[3]`。位置头以无界归一化 XYZ 表示 X040 的 `x=0.32 m` 下界；Student model v2，旧 checkpoint 不兼容且需重训。
- 安全：非法碰撞惩罚阈值在 0–100k policy step 从20 N线性收紧至5 N（每步-10）；终止阈值从200 N收紧至20 N，ground collision 仍终止、timeout 仅 truncated。
- 验证：相关模块 `compileall` 与 `git diff --check` 通过；Isaac 下 task 注册/配置契约与 TorchScript 三输出隔离 pytest、Teacher 8-env/256-step PPO smoke 通过。完整定向 pytest 曾在8分钟无输出后中止，Student 8-env smoke、训练、回放和导出仍待目标 GPU 主机复验。

### 2026-08-14 CST — 新增 GelSight Teacher 键盘几何检查脚本

- 修改：新增单环境 GUI 键盘遥操作脚本，沿用 Teacher 的 4 维 Cartesian action，并输出双指尖中点与由 PhysX body pose 变换的 GelSight case/gelpad 局部包围盒最低角点。
- 契约：不修改 task 注册、观测、动作维度、奖励、done、资产或 checkpoint；Teacher 默认不渲染 GelSight tactile RGB。
- 验证：脚本 `compileall` 与 `git diff --check` 通过；GUI Isaac smoke 待在带图形界面的 Isaac Lab 会话中人工运行。

### 2026-08-13 CST — GelSight Size-Buckets Student 改为视觉触觉连续融合

- 修改：腕部 ResNet18 GAP 保留512维，左右 reference-delta GelSight 共享 CNN 各输出256维，与15维 proprio/4维 history 拼成1043维直接动作输入；XYZ、14×14 heatmap、左右接触及 Teacher action 提供辅助/蒸馏监督。
- 契约：环境七输入 key/shape、4维动作、奖励/done 和 Teacher manifest 不变；Student checkpoint/model 升至v3/v2，旧 XYZ/硬接触瓶颈 Student 不兼容并需重新训练、重新导出。
- 验证：全仓 compileall/diff check、4项新架构 pytest、batch-2 eager/TorchScript、8-env 1-update训练、resume至step 2、1-step play及CPU/CUDA batch 1/8导出通过；完整测试在Teacher smoke后连续创建Student场景超过10分钟未返回而中止，另有既存10 N断言与当前10000 N配置不一致。

### 2026-08-13 CST — 新增 GelSight 固定尺寸与参考触觉 RMA 路线

- 修改：新增固定按 `env_id % 8` 分配 4–6 cm 单 Cube 的 GelSight Teacher/Student-DR task；正接触仅认左右 gelpad，`illegal_collision` 惩罚阈值在0–100k policy step从20 N线性降至5 N，触发仍单步 -10，`>10 N` terminated，5 s timeout 仅 truncated。
- 契约：Student 增加左右 current/reference 触觉输入，逐 env reset 后首帧独立锁存，模型使用 `(current-reference)/255` 和硬二值接触；动作 `[4]`、Teacher 30维 Actor 和惩罚权重不变。新 manifest/checkpoint 升至v2并与旧 GelSight checkpoint fail closed，Teacher/Student 均需重训。
- 验证：全仓 `compileall`/diff check、8项离线契约测试、Teacher/Student 各8-env reset/step 与局部 reference reset、旧 GelSight Student 回归测试通过；另以 v2 契约完成128步 Teacher、断点课程 offset 续训、2-update Student、2-step play 和 CPU/CUDA batch 1/8 TorchScript smoke。正式训练与策略性能评估未运行。

### 2026-08-13 CST — 导出三份 X040-Wide Student step 100000 TorchScript

- 产物：分别从三个 run 的不可变 `student_0100000.pt` 导出单帧、三帧 Appearance 和普通三帧 TorchScript/JSON 到各自 `checkpoints/exported/`；第三个实验族唯一 run 为 `2026-08-12_02-09-40_distillation`。
- 契约：单帧输入为 `RGB[224,224,3]+proprio[15]+history[4]`，两份三帧输入为 `RGB history[3,224,224,3]+proprio[15]+history[4]`，输出均为 `action[4]`；旧 Appearance v1 产物在 JSON 标记为仅评测兼容，无需重训但不可视为当前 v5 视觉分布的正式指标。
- 验证：三份源 checkpoint 与 `latest.pt` 模型哈希一致；script/reload 最大误差均为 0，JSON/source/artifact SHA-256 复核及 CPU batch 1/3 推理通过；全仓 `compileall` 与三帧 artifact/Appearance 兼容定向 pytest 2 项通过。

### 2026-08-13 CST — Appearance 改为逐环境固定单 Cube 分桶

- 修改：Appearance task 每个 env 只创建一个 Cube，按 `env_id % 8` 等量绑定 4–6 cm 尺寸且 reset 不换桶；环境数须为 8 的倍数，三帧 train/play 默认改为 8 env，跨 env 碰撞显式隔离，并恢复 PhysX GPU dynamics。
- 契约：动作/观测 key 与维度、奖励、success/done、坐标系不变；物体数量、尺寸时序分布和物理解算后端改变。旧 Appearance v1 Student 可仅用于 rollout，正式新分布评测/训练应生成新 checkpoint，resume 仍 fail closed。
- 验证：全仓 `compileall`、8-env 定向 pytest（USD/物理尺寸、GPU dynamics、局部 reset/材质隔离）及旧 checkpoint 的 16-env/170-step headless 审计通过（总墙钟 23.75 s，含 Kit/场景启动）；3000-step GUI 与真机评估未运行。

### 2026-08-13 CST — Appearance 木板与背景板空间隔离

- 修改：Appearance 专用 env spacing 从 1.5 m 增至 3.5 m，使 3×3 m 木板间保留至少 0.5 m 间隙；全局 GroundPlane 保留碰撞但强制不可见，消除相邻板重叠和共享网格背景。
- 契约：每 env 精确拥有一个 `floor_panel` 和一个 `real_alignment_backdrop`，启动时对尺寸/间距/全局地面可见性 fail closed；动作、观测维度、奖励、done/success、Cube 分桶和坐标系不变，Appearance profile 升至 v4。
- 验证：8-env 实际 USD 路径、origin 非重叠、GroundPlane visibility、材质/reset 隔离定向 pytest 通过；GUI 俯视人工检查和 3000-step 评测未运行。

### 2026-08-13 CST — 恢复 Appearance episode 最长时间

- 修改：恢复既有 `episode_length_s=5.0`（30 Hz 下 150 policy steps）上限；真实机器人碰地返回 `terminated`，达到上限独立返回 `truncated`，两者都会只 reset 对应 env，success 仍非终止。
- 契约：Appearance profile 升至 v5；观测、动作、奖励、Cube 分桶和坐标系不变，done/外观刷新分布改变。旧 v1 Student 仍仅允许 rollout，正式指标需重新测量。
- 验证：8-env 定向 pytest 强制仅 env 0 timeout，确认只重置其计时器/颜色；旧 checkpoint 的 16-env/170-step 审计在 step 149 达到现有 horizon 并重置全部同期 env。3000-step 与真机评估未运行。

### 2026-08-13 CST — 重建逐环境独立 Appearance task

- 修改：新增独立 PreviewSurface 实现，每个 env 只保留木板/背景/方块三个独立材质；移除 MDL、纹理流送、预热和共享光照随机化，局部 reset 不触碰其他 env。
- 契约：profile 升至 v3并禁用固定 150-step timeout，只保留逐 env 碰地 done；动作 `[4]`、三帧观测维度、奖励、success 和物理不变。旧 v1 Student 可显式 rollout，视觉/终止指标不可与旧实验直接横比，训练 resume 不兼容。
- 验证：全仓 `compileall`、Appearance 契约/实际 USD 绑定/局部 reset 隔离/RGB 变化定向 pytest 通过；16-env/170-step GUI 审计跨过原 step 149 边界，未发生 reset 或材质变化。3000-step 与真机评估未运行。

### 2026-08-13 CST — Size-Buckets 禁用 PhysX GPU dynamics 以兼容 reset

- 修改：在生成八个动态 Cube 前关闭本 task 的 PhysX GPU dynamics，消除 Direct GPU API 场景禁止的 `PxRigidDynamic::set*Velocity` reset 调用；Appearance-DR GUI 回放默认不再无限等待纹理流送，CUDA 策略推理和相机渲染保持启用。
- 契约：active/parked Cube、尺寸采样、观测、动作、奖励、success/done 与 checkpoint/manifest 格式不变；回放首帧可能尚未完成纹理流送，刚体求解后端改变，旧 checkpoint 可加载但正式评测指标需重新测量。
- 验证：全仓 `compileall`、静态建场景顺序检查、4-env Size-Buckets 定向 pytest 已运行；16-env/3000-step Student checkpoint 回放待在目标 GPU 主机复验无 Direct GPU 报错且出现 rollout 进度日志。

### 2026-08-12 CST — 新增 X040 三帧外观随机化环境

- 修改：新增独立 Appearance-DR task；木板、背景和当前活动方块在每个 env reset 时从受控 PreviewSurface/MDL 池独立采样并保持整回合，MDL 缺失时 fail closed；训练、回放与三帧 TorchScript 导出链路同步支持新 task。
- 契约：三帧 RGB、proprio 15 维、history/action 4 维、Teacher、奖励、success/done 与物理不变；旧三帧 checkpoint 继续只加载旧 task，禁止跨 task resume，新外观 Student 复用 Teacher/encoder 初始化但需重新训练。
- 验证：全仓 `compileall`、X040/Size-Buckets/三帧/DR 定向 pytest、全部材质实际 USD 绑定与 RGB 变化、4-env/2-step 训练、checkpoint reload、1-env/2-step 回放和 batch 1/2 TorchScript script/reload smoke 通过；正式训练与真机评估未运行。

### 2026-08-11 CST — 新增训练进程完成后串行启动器

- 修改：新增通用 `run_after_process.py`，绑定外部 PID/start-time 并轮询；仅在进程退出且指定最终文件存在时，以无 shell 的参数列表启动下一条命令。
- 契约：不停止或修改被等待进程，不改变训练 task/超参/checkpoint；缺少最终文件、PID 命令不匹配或调度器被中断时 fail closed，不启动后续训练。
- 验证：脚本 `compileall`、相关 diff 检查和离线成功/缺失完成文件路径 pytest 2 项通过；未运行实际长训练串联。

### 2026-08-11 CST — 新增 Size-Buckets 三帧视觉 Student

- 修改：新增独立三帧 Student task、reset-safe 30 Hz RGB history、共享 ResNet `3×512→512` 融合模型、fail-closed artifact 及训练/评测入口；单帧 task 保持不变。
- 契约：运行时视觉输入变为 `[3,224,224,3]` oldest→newest，动作头仍为 531 维且动作 `[4]`、Teacher、奖励与 done 不变；单帧 checkpoint 不兼容，新 Student 需重新蒸馏。
- 验证：相关 `compileall`/diff 检查、定向 pytest 3 项、2-env/2-update 蒸馏与保存后 2-step 回放、RTX 3090 的 32-env/1-update smoke 通过；正式训练、真机时序与 TorchScript 导出未运行。

### 2026-08-11 CST — X040-Wide Student 记录最近窗口成功率

- 修改：蒸馏训练每个日志周期将最近 200 个 policy step 内已完成 episode 的成功率写入 TensorBoard `Performance/recent_success_rate`。
- 契约：仅增加训练指标，不改变成功判定、观测、动作、奖励、done、张量维度或 checkpoint 格式；旧 checkpoint 兼容且无需重训。
- 验证：改动脚本 `compileall` 与相关文件 `git diff --check` 通过；仅增加标量日志，未运行 Isaac 训练 smoke。

### 2026-08-11 CST — 新增 Size-Buckets Teacher→Student 自动训练流水线

- 修改：新增独立串联脚本；Teacher 入口按需显式保存 `agent_<trainer_timesteps>.pt`，流水线确认进程成功、唯一新 run、manifest 和最终文件后，才选择 `best/final` checkpoint 启动 Student；视觉 encoder checkpoint 必须显式传入。
- 契约：复用现有 Size-Buckets task、训练器和 artifact 校验，不改观测、动作、奖励、done、张量维度或 checkpoint 格式；旧 checkpoint 兼容且不要求重训。
- 验证：全仓 `compileall`、`git diff --check`、离线流水线 pytest 4 项通过；2-env Teacher 1 次 PPO（128 步）→2-env Student 2 update 端到端 smoke 自动切换并生成两个最终 checkpoint。正式训练未运行。

### 2026-08-11 CST — 将 Size-Buckets 停车位移到所有腕部相机后方

- 修改：停车区局部 X 根据 env-origin 的 X 跨度、腕部相机 X 上界和 `0.5 m` 安全裕量动态计算，使所有非选中 bucket 位于全体相机后方；不修改 USD visibility 或 PhysX 属性。
- 契约：仅修正 Student `wrist_rgb` 分布，动作、观测 shape、选中方块物理、奖励与 done 不变；Teacher checkpoint 兼容，旧 Size-Buckets Student smoke 缺少安全停车契约，需重新蒸馏。
- 验证：全仓 `compileall`、`git diff --check`、artifact/config 定向 pytest、4-env Student parking/reset/step pytest 与 RGB 前后对比、2-env Teacher parking/reset/step smoke 已通过；正式 Student 训练和真机评估未运行。

### 2026-08-11 CST — Size-Buckets reset 加入 Franka 初始关节角噪声

- 修改：仅 Size-Buckets Teacher/Student 在每次 reset 为 7 个臂关节采样 `N(0, 0.01²) rad` 并截断至 `±0.03 rad`；夹爪角与全部关节速度仍按标定默认值/零值重置。
- 契约：动作、观测 key/shape、奖励、success/done 不变，但初始物理状态与 `proprio_obs` 分布改变；Size-Buckets contract 升为 v2，旧 smoke Teacher/Student checkpoint 不兼容并需重训/重新蒸馏，原 X040-Wide task 不受影响。
- 验证：全仓 `compileall`、`git diff --check`、Size-Buckets contract 定向 pytest、4-env Student reset/step pytest 与 2-env Teacher reset/step smoke 已通过；正式训练和真机评估未运行。

### 2026-08-10 CST — 新增 X040-Wide 4–6 cm 八尺寸桶 Teacher/Student

- 修改：新增独立 Teacher 与 Student-DR task；每个环境预生成 8 个等间隔 `4–6 cm` 物理方块，reset 均匀选择一个目标，其余方块停放在相机后方；8 个 one-cube/two-finger sensor 只汇总当前桶接触力。
- 契约：动作 `[4]`、Teacher 28 维输入、Student 三运行时输入、奖励权重和 done/success 不变；cube XYZ 的 Z 随尺寸为 `0.021–0.031 m`。新 task/manifest 与旧 checkpoint fail-closed 隔离，Teacher 需重训，Student 需从新 Teacher 重新蒸馏。
- 验证：全仓 Python `compileall`、`git diff --check`、4-env Student 定向 pytest、2-env Teacher reset/step、64-env/1-iteration Teacher PPO+manifest，以及 4-env/2-update Student 蒸馏与 TorchScript 导出 smoke 已通过；正式 100k Teacher/Student 训练和真机评估未运行。

### 2026-08-09 CST — 重新导出 X040-Wide Student step 30000 TorchScript

- 产物：从不可变 `student_0030000.pt` 导出 `checkpoints/exported/rma_x040_wide_student_0030000.pt`（47,301,257 bytes）及同名 JSON；训练仍在继续，未以可变 `latest.pt` 作为最终 provenance。
- 契约：部署输入仍为 `wrist_rgb[224,224,3] + proprio[15] + history[4]`，输出 `action[4]`；观测、动作、奖励、done 及 Student v3 契约不变。
- 验证：script/reload 与 eager 最大误差均为 0；CPU batch 1/3 推理通过，TorchScript SHA-256=`79aea3ec...b23538`，源 checkpoint 与产物 hash 均匹配 JSON。

### 2026-08-09 CST — 导出 X040-Wide Student step 10000 TorchScript

- 产物：从 `2026-08-09_20-37-53_distillation/checkpoints/latest.pt` 导出 `checkpoints/exported/rma_x040_wide_student_latest.pt`（47,301,020 bytes）及同名 JSON provenance。
- 契约：部署输入严格为 `wrist_rgb[224,224,3] + proprio[15] + history[4]`，输出 `action[4]`；训练期 cube XYZ/位置头不进入 runtime，源 checkpoint 与 artifact 契约不变。
- 验证：script/reload 与 eager 最大误差均为 0；CPU batch 1/3 推理输出有限且位于 `[-1,1]`，TorchScript 与源 checkpoint SHA-256 均匹配元数据。

### 2026-08-09 CST — X040-Wide Student 底座 LED HSV 随机化

- 修改：底座 LED 改为每 env 独立材质，并在每个 episode 按 H=`105°–135°`、S=`0.75–1.0`、V=`0.35–1.0` 采样；episode 内稳定，腕部蓝灯不变。
- 契约：仅改变 `wrist_rgb` 像素分布，不改 key/shape、动作、奖励或 done；Student artifact 升至 v3，v2 及更早 Student 拒绝加载并需重新蒸馏，Teacher/encoder checkpoint 不受影响。
- 验证：全仓 `compileall` 与 X040-Wide 定向 pytest 已通过；真实 Teacher/encoder checkpoint 的 4-env、2-update smoke 成功，并确认产物为 v3 且记录完整 HSV 契约。

### 2026-08-09 CST — 新增 X040-Wide XYZ/no-contact RMA profile

- 类型：RMA task / Teacher-Student 蒸馏 / 安全奖励 / artifact 契约。
- 修改：新增独立 X040-Wide Teacher 与 direct-action Student-DR：cube 标称 `(0.40,0,0.026)`、reset `x±8 cm/y±10 cm`、无位置 curriculum；视觉 DR 相机平移 `±1 cm`、旋转 `±2°`。Teacher 输入改为 proprio、历史动作、cube XYZ，不再输入接触力；Student 从 RGB ResNet GAP 特征预测 cube XYZ 并加入归一化 MSE。
- 奖励/兼容性：TCP 低于 world z=`0.011 m` 每步额外 `-10`，不改 done 或动作尺度；接触仅保留为仿真奖励内部信号。profile 使用独立 task、manifest、checkpoint kind/version，旧 XY/force Teacher 与 Student 均拒绝加载，必须重训。
- 验证：已运行全仓 `compileall`、diff 检查及 X040-Wide 定向 pytest；正式 100k Teacher/Student 训练与真机部署未运行。

### 2026-08-09 CST — X040-Wide Student 底座状态条改为绿色

- 修改：修正 Panda instanceable USD 层级，Student-DR 仅将底座 visual 分支去实例化，再把 `panda_link0/visuals/panda_link0/subset_5` 绑定为绿色自发光材质；腕部 LED、Teacher 与官方 USD 不变。
- 契约：Student artifact 升至 v2，并记录该视觉覆写；旧 v1 Student 因 RGB 域变化被 fail-closed 拒绝，必须用绿色图像重新蒸馏。Teacher checkpoint 不受影响。
- 验证：已运行全仓 `compileall`、X040-Wide 定向 pytest；带相机的 1-env reset/step 确认底座绿色且腕部仍蓝色，并以真实 Teacher/encoder checkpoint 完成 4-env、2-update 蒸馏 smoke。

### 2026-08-09 CST — Direct-Action Student 回放支持 MP4

- 类型：回放工具
- 修改：`rma_direct_action_student/play.py` 新增单环境 `--video --video_length`，通过 Gym `RecordVideo` 写入第三视角 MP4；`--input_video` 则逐帧写出 Student 真正消费的 `wrist_rgb[224,224,3]`。
- 验证情况：见本次任务汇报；不影响 Student 输入、动作、奖励、done 或 checkpoint 契约。

### 2026-08-09 CST — 新增 PandaHand RMA Direct-Action Visual Student

- 类型：RMA Student 模型 / 蒸馏 / 评估 / 导出 / rollout / task 注册
- 修改：新增独立 direct-action Student，以现有 Heatmap-DR Student 的 ResNet18 encoder warm start；部署只接收 RGB、本体15维和历史动作4维，经 512+15+4 特征直接输出4维动作，不预测位置或接触。
- 兼容性：Teacher 仍在仿真中用 cube XY 与双侧接触力生成动作标签，但这两个输入不进入 Student/runtime rollout；新增专用 artifact kind/version，旧 XY/force Student 不能 resume/export，Direct-Action Student 必须重新训练。奖励、done、物理和动作尺度不变。
- 验证情况：见本次任务汇报；未把 smoke、正式训练、评估或真机部署结果写为已完成实验。

### 2026-08-08 CST — PandaHand RMA 改为 XY 视觉定位与 1 N 双侧力抓取

- 类型：RMA Teacher/Student 观测、奖励、蒸馏与部署契约
- 修改：PandaHand task 改用独立 XY/force 实现：Actor 为26维，Student 仅从 RGB 预测 cube XY；每策略步读取左右方块接触力最大值，双侧均 `>=1 N` 才生成单一 `grasped` 特征并获得接触奖励。
- 兼容性：Teacher manifest/Student checkpoint、训练/回放/评估/导出接口仍接收 `contact_force_n[2]`，但模型版本升级为 bilateral grasped[1]；此前 PandaHand XY RMA artifact 同样必须重训。GelSight task 配置与旧 artifact 契约未改。
- 修改：新增仅回放的 Legacy Heatmap-DR task 与采集器 v5 分支，用于归档的 RGB/XYZ/视觉接触 30 维 PandaHand Student；新旧 artifact 在 kind、版本、输入与 task ID 上 fail-closed 隔离。
- 验证：待本次定向 RMA pytest 与 legacy checkpoint smoke；当前 XY/force v2、训练入口及 GelSight 配置不改变。
- 验证情况：见本次任务汇报；未将未执行的训练或真机结果记为实验结论。

### 2026-08-08 CST — 新增 D435 标定四 GelSight 抽屉 task

- 类型：抽屉视触环境 / 相机标定 / task 注册
- 修改：新增 `TacEx-Drawer-GelSight-Four-Tactile-D435-v0`，继承原四 GelSight 抽屉场景并保留其几何、5维动作、奖励和 done；第三视角改为 Real-Alignment D435 的 224×224 内外参与 GPU 内参补偿。
- 兼容性：观测 key 和特征维度保持 `third_resnet[512]` 加四路 tactile 各 `[256]`，但 RGB 几何/分布改变；旧抽屉 checkpoint 不作为新 task 的兼容模型，需重新训练。验证情况见本次任务汇报。

### 2026-08-08 CST — 新增 RMA Student rollout 数据采集器

- 类型：RMA Student 分析工具 / 数据产物 / 测试
- 修改：新增 `collect_rma_student_rollouts.py`，以 `--run TASK_ID=CHECKPOINT` 批量回放匹配的 Student artifact；每条 episode 写入压缩 NPZ、`episodes.csv` 和 manifest，包含第三视角/可用 GelSight 图像、真值标签、Student 预测与动作、oracle Actor action、奖励、接触/碰撞诊断及 DR episode 参数；输出 checkpoint 校验、episode 开始/保存和任务完成 INFO 进度。
- 兼容性：脚本严格校验 task、Student checkpoint 与 Teacher manifest live environment contract；不改 observation、4维动作、奖励、done 或 task 注册，跨 PandaHand/GelSight、Clean/DR artifact 仍 fail closed，旧兼容 checkpoint 无需重训。
- 验证情况：已执行脚本/测试 `compileall`、collector 参数与 NPZ 对齐定向 pytest，以及 1-env GelSight Heatmap-DR Student 真实采集 smoke；未执行正式训练或真机部署。

### 2026-08-08 CST — 新增 RMA rollout 图像/视频导出器

- 类型：RMA Student 分析工具 / 数据产物
- 修改：新增 `export_rma_student_rollout_media.py`，从单条 rollout NPZ 只导出一个同步诊断 MP4：第三视角与可用左右 GelSight 拼接在上半部，接触力、合并的 XYZ 真值/Student 预测位置及预测/真实左右接触状态曲线在下半部；不写静态图片或三路独立视频。
- 兼容性：只读取既有 `uint8` RGB frame streams 和 manifest 频率，不改变 rollout、observation、动作、奖励或 checkpoint 契约。
- 验证情况：已执行改造后脚本 `compileall` 与已有 GelSight Heatmap-DR rollout 离线导出 smoke，确认只写出 149 帧的 `rollout_diagnostics.mp4`，其中含相机拼接与接触力/位置诊断曲线。

### 2026-08-07 CST — docs 正文由 7 个文档合并为 3 个

- 类型：文档组织
- 修改：`PROJECT_OVERVIEW.md` + `ARCHITECTURE.md` + `DATA_FLOW.md` 合并为 `ARCHITECTURE.md`（三部分：项目概览 / 模块架构 / 数据流）；`DEVLOG.md` + `EXPERIMENTS.md` 合并为 `DEVLOG.md`（变更日志 / 实验记录）；`DECISIONS.md` + `KNOWN_ISSUES.md` 合并为 `DECISIONS.md`（`DEC-xxx` / `ISSUE-xxx`）。原文逐字保留，仅原标题降一级并加部分标题；正文合计 2018 行降为 2011 行（含新增的部分标题与本条记录）。
- 精简：只合并 5 处重复表述（`proprio_obs` 模块说明、`critic_*` key 列表、四路 tactile key 列表、done/success 条件、两处记录规则前言）改为交叉引用，并按 `git show HEAD` 刷新过期的「当前项目状态」；全部 EXP/DEC/ISSUE 条目、命令和数值一条未删。
- 影响：不涉及代码、观测、动作、奖励、done、checkpoint 或 task 注册；无需重新训练。同步更新 `AGENTS.md` 第 1/3/6 节与 `README.md` 的文档索引；`docs/archive/DEVLOG-2026H1.md` 中指向旧文件名的历史记录按原样保留。
- 遗留：实验编号 `EXP-003` 在合并前就被 GelFusion 对比计划和 Real-Alignment v3 rollout 诊断两个条目重复使用，本次未改动编号。
- 验证情况：已核对三份合并文档的标题层级与重复标题（仅上述 `EXP-003` 一处），并确认仓库内除归档历史记录外无残留旧文件名引用。本次未改 `.py`，未运行训练、评估或 Isaac 测试。

### 2026-08-07 CST — 精简 AGENTS.md 与文档维护机制

- 类型：协作约束 / 文档组织
- 修改：`AGENTS.md` 由 139 行重写为 88 行，主线更正为 `sim2real_grasp` / `sim2real_gelsight_rma` 的 Real-Alignment RMA（原第 1、3 节仍停留在 `occluded_grasping`），26 行项目地图改为 11 行目录级索引并指向 `ARCHITECTURE.md` 第 17 节；验证命令改为已确认可用的定向 pytest，并标注 `run_all_tests.py --discover_only` 受 ISSUE-015 阻断。T0/T1/T2 分级与全部代码修改硬规则保留。
- 修改：`DEVLOG.md` 由 1031 行降为约 200 行，只保留 2026-08-01 起的 23 条；2026-07 及更早的 38 条与「历史状态恢复说明」原文归档至 `archive/DEVLOG-2026H1.md`。记录规则收紧为每条 3–5 行，`EXPERIMENTS.md` 的 18 字段实验模板压缩为 8 字段。
- 影响：不涉及代码、观测、动作、奖励、done、checkpoint 或 task 注册，仅改变协作流程与文档组织；无需重新训练。
- 验证情况：已按 heading 与正文逐条对账，归档前后 61 条记录一一对应且正文字节一致，两文件无重叠；已确认新索引中 20 个路径全部存在。本次未改 `.py`，未运行训练、评估或 Isaac 测试。

### 2026-08-07 CST — 新增 Real-Alignment RMA GelSight 子包

- 类型：RMA task profile / robot asset / manifest contract / 调试脚本 / 测试 / 文档
- 修改：新增 `source/tacex_tasks/tacex_tasks/sim2real_gelsight_rma`，以薄封装继承现有 Real-Alignment RMA Teacher/Student/Heatmap/DR 环境；robot cfg 切换为 `FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_RIGID_CFG`。新增五个 task id：GelSight Teacher、Student、Student-Heatmap、Student-DR、Student-Heatmap-DR。
- 修正：GelSight RMA 的 cube ContactSensor filter 改为 `gelpad_left/right`，不再沿用旧 PandaHand 的 `panda_leftfinger/rightfinger`，避免独立 gelpad rigid body 接触被漏掉。GelSight Teacher 默认不创建 `gsmini_left/right` tactile-rendering sensors；GelSight Student 默认创建左右 tactile sensors 作为接触预测输入。预览脚本仍可保存 PNG。
- 策略接口：GelSight `tactile_rgb` 不进入 Teacher Actor observation。Teacher Actor 输入仍是 `proprio_obs[15] + action_history[4] + rma_cube_pos[3] + rma_contact_state[2]`。GelSight Student TorchScript 调用顺序变为 `RGB[224,224,3] + proprio[15] + history[4] + gsmini_left_rgb[96,128,3] + gsmini_right_rgb[96,128,3]`，action 仍是 `[dx,dy,dz,dgripper]` 4维；PandaHand Student 仍是 RGB-only。
- 兼容性：`RMA_TEACHER_TASKS` 与 `RMA_STUDENT_TASKS` 扩展到 GelSight task；Teacher manifest environment contract 新增 robot/GelSight profile 和 contact filter 字段。RMA Teacher manifest 升至 v10；v9 及更早版本会以 unsupported manifest version 清晰拒绝。GelSight Teacher 不能蒸馏到旧 PandaHand Student，旧 PandaHand Teacher 也不能蒸馏到 GelSight Student。
- 调试：新增 `scripts/reinforcement_learning/skrl/save_rma_gelsight_preview.py`，只读保存左右 `tactile_rgb` PNG；默认训练不保存触觉图，避免 I/O 开销。
- 验证情况：已执行针对新增/修改 RMA 文件的 `python -m compileall ...`、GelSight config contract 定向 pytest、1-env GelSight Teacher Isaac smoke、GelSight tactile preview 保存 smoke；最终完整 `compileall` 与 `git diff --check` 见本次任务汇报。未执行正式 Teacher/Student 训练、评估或真机部署。

### 2026-08-07 CST — RMA reward 移除 cube-finger 切向力惩罚

- 类型：RMA reward / Teacher manifest contract / 测试 / 文档
- 修改：从 RMA Teacher/Student 共用 reward 中移除 `reward/rma_tangential_contact`，不再计算 cube ContactSensor 的世界 XY 切向力代理，也不再输出对应 `info/rma_tangential_contact_*` 日志。
- 奖励：当前 RMA 额外项只保留 `reward/rma_contact` 和 `reward/rma_action_rate`。
- 兼容性：Teacher environment contract 删除切向力惩罚字段；RMA Teacher manifest 升至 v10，v9 及更早 Teacher checkpoint 不应继续用于当前 Student 蒸馏。观测 key/shape、Actor feature 维度、Student TorchScript 部署输入输出不变。
- 验证情况：见本次任务汇报；未执行重新训练、正式评估或真机闭环。

### 2026-08-03 CST — RMA reward 曾新增 cube-finger 切向力惩罚

- 类型：RMA reward / Teacher manifest contract / 测试 / 文档
- 修改：在 RMA Teacher/Student 共用 `_RMATerminalMixin._compute_additional_reward()` 中新增 `reward/rma_tangential_contact`。该项从 cube ContactSensor 的 `force_matrix_w_history [N,2,1,2,3]` 取世界 XY 分量 `sqrt(Fx^2+Fy^2)`，在最近两个 physics substeps 和 cube body 维度取最大，得到左右 finger 切向力 `[N,2]`。
- 奖励：默认 `rma_tangential_contact_penalty_weight=0.2`、`rma_tangential_contact_deadband_n=5.0`，每环境惩罚为 `-0.2 * mean(clamp(tangent_force_lr - 5.0N, min=0))`。无接触或小切向力时 penalty 为 0；不额外判断抓住状态。
- 日志：新增 `reward/rma_tangential_contact`、`info/rma_tangential_contact_force_n`、`info/rma_tangential_contact_excess_n`、`info/rma_tangential_contact_force_max_n`，RMA 控制台摘要新增 `tangent=...`。
- 兼容性：Teacher environment contract 新增切向力惩罚参数；旧 Teacher manifest 与当前 RMA 环境不再匹配，使用新奖励需要重新训练 Teacher 后再蒸馏 Student。观测 key/shape、Actor feature 维度、Student TorchScript 部署输入输出不变。Clean/DR/旧 Privileged reward 不变。
- 验证情况：已执行针对修改文件的 `python -m compileall ...` 和 `git diff --check`，通过；已执行 RMA config/environment contract 定向 pytest，返回码 0；另以 2-env Student 直接 smoke 确认新增四个 tangential log key 存在且 penalty 有限、非正。未执行重新训练、正式评估或真机闭环。

### 2026-08-03 CST — 新增 RMA Student cube-center heatmap 辅助监督

- 类型：RMA Student 模型 / 训练脚本 / task 注册 / checkpoint 兼容 / 测试 / 文档
- 修改：保留现有 `SpatialSoftmaxAdaptationHead` 和 Student `forward(RGB, proprio, history)->action` 接口；从 ResNet18 layer3 `[N,256,14,14]` 新增 `Conv3x3+ReLU+Conv1x1` heatmap head，输出 `[N,1,14,14]`。新增 Clean/DR heatmap Student task：`TacEx-Sim2Real-Cube-Real-Alignment-RMA-Student-Heatmap-v0`、`TacEx-Sim2Real-Cube-Real-Alignment-RMA-Student-Heatmap-DR-v0`。
- 监督：用 `cube_position_root`、当前 Student 有效内参和相机 optical pose 投影 cube center，生成14x14 Gaussian GT heatmap；默认 `sigma=1.5` heatmap px。相机后方或224x224图像外样本通过 valid mask 排除 heatmap MSE。DR heatmap task 使用每环境随机化后的相机 pose、focal scale 和 principal shift。
- Backbone 微调：默认仍冻结全部 ResNet18；新增 `--train_backbone_after_layer2` 后只解冻 ResNet18 layer3/layer4，conv1、bn1、layer1、layer2 及 Actor Core 仍冻结。ResNet BatchNorm 保持 eval；backbone 使用独立 `--backbone_learning_rate`，默认 `3e-5`。
- 日志：训练脚本新增 `Loss/heatmap`、`Heatmap/center_error_px`、`Heatmap/valid_fraction`、`Position/mae_x/y/z_m`，终端进度行同步打印 heatmap loss、uv误差和xyz MAE。`--heatmap_debug_interval > 0` 时在 `heatmap_debug/` 保存少量 RGB overlay；默认关闭，不影响正常训练速度。
- 兼容性：旧 Student task 默认 heatmap supervision 关闭；新增 heatmap task 默认权重1.0。同版本内 Student checkpoint 可通过允许 missing optional heads 加载；RMA Student artifact 后续升至 v6 后，v5 及更早 checkpoint 不应继续 resume/export。若 resume 时 optimizer/backbone 训练配置不同，则只加载模型权重并重新初始化 optimizer。TorchScript 仍只导出4维 action，不输出 heatmap。
- 验证情况：已执行针对修改文件的 `python -m compileall ...`，通过；已用直接文件导入的纯 PyTorch smoke 检查 Student forward、heatmap head 输出、投影/GT heatmap/soft-argmax 和 `torch.jit.script`，通过。系统 Python 直接导入 `tacex_tasks` 因未启动 Isaac/缺少 `omni` 失败，未执行完整 Isaac pytest、训练或评估。

### 2026-08-03 — RMA Teacher/Student 增加动作平滑项

- 类型：RMA reward / Student distillation loss / checkpoint contract / 测试 / 文档
- 修改内容：RMA Teacher、Clean Student 和 DR Student 环境共用 `rma_action_rate_penalty_weight=0.05`，按当前实际下发物理增量 `action_history` 与上一拍的差计算动作变化惩罚，差值除以环境动作尺度 `[0.05,0.05,0.05,0.01]` 后取均方。`train_rma_student.py` 新增 `--action_smoothness_loss_weight`，默认0.05，约束 Student action 接近上一拍环境 action，并将 smooth loss 写入 TensorBoard、控制台和 Student checkpoint loss contract。
- 影响的观测：不改变 `proprio_obs[15]`、`action_history[4]`、`wrist_rgb[224,224,3]`、`rma_cube_pos[3]` 或 `rma_contact_state[2]` 的 key/shape。
- 影响的动作：不改变4维 tanh action 或环境动作尺度；只改变训练目标，使策略倾向减少相邻 policy step 的命令跳变。
- 影响的奖励：RMA reward 新增负项 `reward/rma_action_rate`，Clean/DR/旧 Privileged reward 不变。
- 影响的 done/success：不改变；RMA success 仍只统计不终止。
- checkpoint 兼容性：Teacher manifest 升至 v7，并把 action-rate reward 写入 environment contract；v6 及更早 Teacher 不应继续用于新 Student 蒸馏，需从头训练 Teacher/Student。Student 模型和 TorchScript 输入输出维度不变。
- 验证情况：`python -m py_compile` 通过；`git diff --check` 通过；RMA 配置与 legacy artifact 拒绝定向测试通过；Student 梯度/TorchScript 定向测试通过；独立 Isaac Teacher smoke 确认零动作 `reward/rma_action_rate=0.0`，从0跳到满幅 x action 时 `reward/rma_action_rate=-0.0125`、`info/rma_action_rate_norm_sq_mean=0.25`。完整 Teacher pytest 在旧 FK 对比段输出异常，仅得到 `F` 且无 traceback，本次未作为通过项。
### 2026-08-02 — 统一 RMA Student 蒸馏进度日志

- 类型：训练脚本 / 训练监控 / 文档
- 修改内容：Student 启动时明确打印总 update、并行环境数、剩余 simulator transition、日志和 checkpoint 间隔；每个日志间隔输出进度、累计 transition、实时 update/sample 吞吐、已耗时、ETA、分项 loss、位置 RMSE、接触 accuracy 和环境发布的累计/最近成功率。checkpoint 输出也改为统一前缀并强制 flush。
- 影响：只改变控制台和 TensorBoard 监控，不改变环境、观测、loss、优化器、动作、奖励、done 或 checkpoint 格式。`timesteps` 仍表示外层 update，单轮采样 transition 数为 `timesteps * num_envs`。
- 验证情况：待本次语法与最小 Student 蒸馏验证。

### 2026-08-02 — RMA Student 增加无课程全强度视觉域随机化

- 类型：RMA 环境 / 训练脚本 / checkpoint 路由 / 测试 / 文档
- 修改内容：新增 `TacEx-Sim2Real-Cube-Real-Alignment-RMA-Student-DR-v0`。该 Student 复用 Real-Alignment DR 实现，并显式关闭 `dr_curriculum_enabled`，因此首个 update 即按 full scale 采样相机外参、焦距/主点 GPU warp、图像颜色/模糊/噪声、板/背景和共享 DomeLight 扰动。
- 影响的观测：部署和模型输入仍为 `wrist_rgb uint8[N,224,224,3]`、`proprio_obs[N,15]`、`action_history[N,4]`；仅 RGB 分布改变。`rma_cube_pos[N,3]` 与 `rma_contact_state[N,2]` 仍只作训练标签。
- 影响的物理/奖励/done：不改变 Teacher 或 Student 的机器人、cube、接触阈值/奖励、动作尺度、success 与 done 语义；现有 Teacher manifest 继续校验通过。
- checkpoint 兼容性：Student payload 记录 Clean 或 DR task。旧 Clean Student v5 artifact 仍可导出；resume 会拒绝跨 Clean/DR profile。DR Student 应从头蒸馏，不应把既有 Clean Student checkpoint 作为 resume 输入。
- 验证情况：待本次语法、RMA 定向测试和最小 DR Student 蒸馏 smoke。

### 2026-08-02 — 新增蒸馏 RMA Student 专用回放脚本

- 类型：评估脚本 / 文档
- 修改内容：新增 `play_rma_student.py`，直接加载 RMA Student artifact 的模型 state_dict，不走 skrl PPO `agent.load()`。脚本从 checkpoint 读取 Clean 或 DR task，校验 Teacher manifest 的环境 contract 及 Student encoder/Actor hash，以全随机 XY 范围运行固定步数，并写周期 CSV 与最终 JSON。
- 影响：不修改训练、Teacher、Student 网络、观测、动作、奖励、done 或 checkpoint 格式；通用 `play.py` 保持只服务 skrl checkpoint。
- 验证情况：待本次 Student checkpoint 回放 smoke。

### 2026-08-02 — RMA Student TorchScript 支持 CUDA 加载

- 类型：部署导出 / 模型兼容性 / 测试 / 文档
- 修改内容：RMA Student 导出由 `torch.jit.trace` 改为 `torch.jit.script`，避免 trace 将 Panda FK 中静态索引的 buffer 内联为 CPU 常量；RMA Student 导出脚本在 CUDA 可用时自动加载新文件到 `cuda:0` 并与 CPU eager 输出比较，CUDA 的 `1e-3` 动作容差单独记录以允许 CPU/GPU 卷积浮点差异。
- 影响：Teacher/Student 数值、state_dict 键名、观测、动作、训练和现有 checkpoint 加载语义不变；旧 TorchScript 文件仍可能含 CPU 内联常量，应重新导出后再部署 GPU。
- 验证情况：已以 Clean、DR 两个现有 Student checkpoint 直接 script 并在 `cuda:0` reload/forward；两者均成功。导出的 CPU/CUDA 动作最大绝对误差分别为 `1.328e-4`、`3.963e-4`，低于 `1e-3` 容差。
### 2026-08-02 — 更新 Real-Alignment 标定相机外参

- 类型：环境配置 / sim-to-real 视觉 contract / 测试 / 文档
- 修改内容：`Sim2RealCubeRealAlignmentEnvCfg.wrist_camera` 的 nominal `base_T_camera_color_optical` 更新为平移 `(1.166091088407, 0.035901608197, 0.514200335898) m`，以及 ROS optical Isaac `wxyz=(0.378248136306, -0.604227000834, -0.586824979121, 0.384024117374)`；该四元数由提供的 ROS `xyzw` 重排而来，重建旋转矩阵与提供的 `T_base_color` 一致。
- 影响：Clean、DR 和两个 RMA Student 的相机图像分布改变，现有 Student checkpoint 和 TorchScript 不应继续用于新外参；Teacher 是无相机特权策略，外参本身不改变其观测或动作语义。内参、动作、物理、奖励、done 和网络维度不变。
- 验证情况：`python -m py_compile` 通过；`git diff --check` 通过；在 Isaac Lab `isaaclab_2.1.1` 中运行 `pytest -q -k clean_and_dr_randomization_profiles_are_separated` 通过，确认 Clean/DR 均解析为该平移、四元数和 `convention=ros`。

### 2026-08-02 — 对齐真机 Franka 20 mm 基座垫高

- 类型：环境几何 / sim-to-real frame contract / 测试 / 文档
- 修改内容：Real-Alignment Clean 配置将 Panda root world position 设为 `(0,0,0.02) m`；桌面与方块不移动。相机标定仍以提供的 `base_T_camera_color_optical` 保存，独立 TiledCamera 的 world position 同步变为 `(1.166091088407,0.035901608197,0.534200335898)`，故 Panda base 到 camera 的相对变换不变。RMA Teacher manifest 升级至 v6，并把 robot base、camera base/world pose 写入 Teacher–Student environment contract。
- 影响：机器人相对于桌面/物体的初始几何、IK 可达性、碰撞和图像视角均改变；Clean、DR、RMA Teacher 和两个 RMA Student 都必须从头训练，现有 checkpoint/TorchScript 不可继续使用或 resume。观测/动作张量维度、内参、奖励公式与 done 语义不变。
- 验证情况：`python -m py_compile` 和 `git diff --check` 通过；在 Isaac Lab `isaaclab_2.1.1` 中运行 Clean/DR 配置定向测试与 4-env reset/table-collision smoke 均通过；RMA Clean/DR/Teacher/Student 配置契约测试通过。

### 2026-08-02 — 保存 RMA Student 的训练输入帧

- 类型：训练可观测性 / 视觉 DR 诊断 / 文档
- 修改内容：`train_rma_student.py` 新增 `--save_start_frame` 与 `--start_frame_count`。启用后，首次 reset 的不同环境 `wrist_rgb` 以 PNG 写入本次 run 的 `camera_frames/`；保存的是经过当前 Student observation path（含 DR 与 nominal intrinsic warp）的 224×224 uint8 图像，不执行额外环境动作。
- 影响：默认关闭，训练、随机化、损失、checkpoint 和 Student 部署输入不变；启用后仅在训练开始增加有限的图像 I/O。
- 验证情况：`python -m py_compile scripts/reinforcement_learning/skrl/train_rma_student.py` 和 `git diff --check` 通过。以新的 Teacher checkpoint、`RMA-Student-DR-v0`、2 env、1 update 运行保存 smoke，成功写出 `start_wrist_rgb_env000_224x224.png` 与 `start_wrist_rgb_env001_224x224.png`，并完成 checkpoint 保存。

### 2026-08-02 — 以真机裁剪帧重设 Real-Alignment visual nominal 与 DR

- 类型：视觉 sim-to-real / 相机 DR / 场景外观 / 实验配置
- 修改内容：检查了提供的 `224x224` 真机裁剪帧与新外参、20 mm base elevation 下的 Clean/DR Student 输入帧。保留给定标定相机的 nominal 外参和内参；将 Clean 桌面/背景/DomeLight 调为更暗中性的值，并将 DR 收紧为 camera XYZ ±1.5 mm、RPY ±0.5°、focal ±1%、principal ±1 px，brightness/contrast ±10%、gamma ±8%、saturation -10%/+5%、hue ±2°、white balance ±4%、blur 8%、noise std 0–0.006、光照 1300–1900 与 4800–6200 K，以及近黑板/背景材质范围。
- 影响：Clean 与 DR Student 的 RGB 分布改变，所有现有 Student checkpoint/TorchScript 均不可继续训练或部署，须按新 nominal 从头训练。Teacher 没有视觉输入，动作/物理/奖励/张量维度不变；但新 Teacher run 仍应作为新实验的配套 artifact。真实图中的导轨未建模，是当前未覆盖的 visual gap。
- 验证情况：`python -m py_compile` 和 `git diff --check` 通过；Isaac Lab 定向 Clean/DR 配置测试通过。分别以 Clean 1 env 和 DR 4 env、各 1 update 运行保存帧 smoke；Clean/DR 均成功产生 224×224 Student 输入 PNG，新的 DR 样本未再出现旧范围下的明显绿色桌面。

### 2026-08-01 CST — DR 延后到 100k 并训练 300k

- 类型：DR 环境配置 / Agent 配置 / 训练监控 / 测试 / 文档
- 修改：仅将 Real-Alignment DR 的零扰动阶段延长到 100k，100k–220k 线性扩大到 full range，220k–300k 保持 full range；DR Agent trainer 从 200k 延长到 300k。Clean 环境、Clean Agent 及其 200k trainer 不变。
- 日志：DR 的 `_compute_additional_reward()` 保留继承的撞桌 penalty，并新增 `info/dr_curriculum_scale`，不改变 reward 数值。
- 依据：旧 200k DR run 的 TensorBoard 曲线在课程后段出现 reach/lift 回退，累计成功接近 0；新时间表先让继承的物体位置课程在 100k 完成，再启动视觉随机化。
- 影响：不修改物理、Actor/Critic observation key/shape、4-D action、reward、success、done 或 Clean task；DR env config hash 和训练时长改变，旧 DR checkpoint 不能作为当前 profile 的续训起点，需要从头训练。
- 验证情况：`git diff --check`、完整 `python -m compileall -q source scripts tools`、Clean/DR Agent YAML 解析和 4-env Real-Alignment Isaac 定向 pytest 12 项通过；其中 Clean trainer 明确保持 200k，DR trainer 为 300k，DR 课程边界和 `info/dr_curriculum_scale` 断言通过。未执行 300k 训练、正式评估或真机闭环。

### 2026-08-01 CST — DR 改为严格基于 Clean 的视觉课程

- 类型：环境配置 / GPU 视觉随机化 / 光照 / 测试 / 文档
- 修改：Real-Alignment DR 的课程初值从 `0.10` 改为 `0`，前 20k policy steps 与 Clean 视觉路径完全一致，20k–120k 再线性扩大到 full range。Plate/backdrop 的中心改为 Clean 的近黑材质，分别在 full scale 的每通道 `[0.01,0.05]` 和 `[0.005,0.03]` 内变化。
- 光照：DomeLight 以 Clean 的 intensity `2000`、color `(0.75,0.75,0.75)` 为中心；随机色温使用相对 5500 K 的 RGB tint 且关闭 renderer 二次色温处理，使 scale=0 精确恢复 Clean。
- 影响：不修改物理、4-D action、`action_history/proprio/wrist_resnet` shape、奖励、success 或 done；DR 视觉分布和 env config hash 改变，旧 DR checkpoint 不作为新课程的续训起点。Clean checkpoint 的网络 shape 和控制语义保持兼容。
- 验证情况：`git diff --check`、完整 `python -m compileall -q source scripts tools` 和 4-env Real-Alignment Isaac 定向 pytest 12 项通过；其中显式验证 scale=0 的相机/内参/后处理缓存、材质、光照及像素输出与 Clean 一致。标准 discovery 的 base Python 缺少 `isaacsim`；改用 `isaaclab_2.1.1` 后 warm start 成功，但仍被既有 ISSUE-015（缺失 `test_argparser_launch.py` skip target）阻断。未重新训练或执行真机闭环。

### 2026-08-01 — 新增 Real-Alignment RMA 教师学生蒸馏路线

- 类型：代码 / 配置 / 训练脚本 / 评估脚本 / 导出 / 文档
- 修改内容：新增 Clean v9 RMA Teacher/Student task、共享归一化 Actor Core、单帧 spatial-softmax 定位头、在线双损失蒸馏、固定网格评估和端到端 TorchScript 导出。
- 影响的观测：仅新增 task；Teacher Actor 为22维，Student 训练环境增加 raw RGB 与 cube XYZ label，部署接口不含 label。
- 影响的动作：新增路线继续使用4维 tanh action 和 `[0.025,0.025,0.025,0.005]` 尺度；现有 task 不变。
- 影响的奖励和 done：继承当前 Clean；新增只读 per-env success terminal 缓存供评估。
- checkpoint 兼容性：RMA 使用独立 manifest/checkpoint，旧 Privileged 及 Clean/DR checkpoint 不兼容也不被修改。
- 验证情况：`git diff --check` 和完整 `compileall` 通过；RMA Teacher 定向测试1项、Student/模型/TorchScript定向测试4项通过。Teacher 以4 env完成128步和一次PPO更新并写 manifest；Student 以2个相机环境完成2步双损失更新并保存 checkpoint；导出模型 eager/trace/reload 最大误差均为0。仓库 wrapper 使用 base Python，缺少 `isaacsim`；正确 conda 环境的 discover warm start 成功，但被既有缺失 `test_argparser_launch.py` skip target 阻断。
- 待确认：实际200k Teacher、100k Student 的成功率和位置 RMSE。

### 2026-08-01 — RMA Actor 加入可部署末端位置与相对目标位置

- 类型：代码 / 模型契约 / 测试 / 文档
- 修改内容：共享 Actor 从 `proprio_obs[:7]` 内嵌 Panda FK，计算机器人根坐标系指尖中点 XYZ，并与 cube XYZ 形成相对目标 XYZ；网络特征由22维增至28维。物体与末端 quaternion 不加入。
- 依据：Real-Alignment 使用 `panda_hand + [0,0,0.1034] m` 作为 IK TCP，且该点与左右 finger 各自 `[0,0,0.045] m` 指尖中心的中点一致；Panda 固定关节变换来自任务使用的 URDF。
- 影响的观测：Teacher/Student 环境 key 与 shape 不变；末端 XYZ 在模型内部从7维关节角派生，不引入仿真 privileged link input。
- 影响的动作、奖励和 done：无；保持4维 tanh action、Clean 控制/奖励/success/done。
- 影响的网络输入维度：`RMAActorCore` 第一层由22改为28；Student TorchScript 外部三输入签名不变。
- checkpoint 兼容性：RMA model/manifest/student artifact 升级至 v2，旧22维 RMA checkpoint 拒绝加载并需要重新训练；Clean、DR 和旧 Privileged checkpoint 不受影响。
- 验证情况：纯 Torch 检查确认初始 FK 输出约 `[0.499844,0.000043,0.299519] m`、仅定位头有梯度且 TorchScript 动态 batch 误差为0；Teacher 定向测试1项和 Student/模型/契约/TorchScript定向测试5项通过，其中 FK 与 Isaac 指尖中点按0.2 mm容差比较；4 env Teacher 完成128步和一次 PPO 更新并写 v2 manifest；2 env Student 完成2步双损失更新；导出 eager/trace/reload 最大误差为0。以上均为链路 smoke，不是策略效果。
- 待确认：当前28维方案实际200k Teacher、100k Student 的成功率和位置 RMSE。

### 2026-08-01 — RMA 增加特权接触奖励与视觉接触蒸馏

- 类型：RMA 环境 / 模型 / 训练 / 评估 / 导出 / 测试 / 文档
- 修改内容：仅为 RMA Teacher/Student 新增 cube-to-left/right-finger ContactSensor；0.5 N阈值生成两路二值接触，单侧/双侧接触每步奖励0.1/2.0。Teacher Actor 使用真实接触，Student adaptation head 从RGB联合预测XYZ与接触 logits，并加入接触 BCE。
- 影响的观测：两个 RMA task 新增 `rma_contact_state[N,2]`；Student 中该键只用于训练标签，不进入部署接口。Clean、DR、旧 Privileged 不变。
- 影响的网络输入维度：共享 Actor feature 从28维增至30维；视觉头输出由3维位置扩为3维位置加2维接触 logits。
- checkpoint 兼容性：RMA model/manifest/student artifact 升至v3，v2文件拒绝加载，Teacher和Student均需重新训练；Student TorchScript仍为RGB/本体/history三输入与4维动作输出。
- 验证情况：完整 `compileall`、Teacher YAML解析和 `git diff --check` 通过；Teacher定向测试1项（含实际双指接触力与2.0奖励）及Student/模型/契约/TorchScript定向测试5项通过。4 env Teacher完成128步与一次PPO更新并写v3 manifest；2 env Student完成2步三损失更新并保存v3 checkpoint；TorchScript导出 eager/trace/reload最大误差均为0。标准 discovery 用base Python时缺少`isaacsim`；正确conda环境warm start成功后被既有`ISSUE-015`缺失skip target阻断。
- 待确认：200k Teacher/100k Student正式效果、视觉接触 precision/recall/F1 和真实硬件接触泛化。

### 2026-08-01 — 精简 RMA 奖励控制台输出

- 类型：RMA 日志 / 文档
- 修改内容：只覆盖 RMA Teacher/Student 的控制台奖励摘要，保留加权 reach、lift、success、contact、table、当前 total、最近200步平均奖励、窗口成功率和平均抬升高度；完整诊断量继续写入 TensorBoard log。
- 影响：不改变奖励数值、观测、动作、done/success、网络输入或 checkpoint；Clean、DR、旧 Privileged 的控制台输出不变。
- 验证情况：`py_compile`、完整`compileall`和`git diff --check`通过；4 env Teacher完成256策略步与两次PPO更新，step 200仅打印精简摘要且窗口数值正确；RMA Teacher接触/奖励定向测试通过。

### 2026-08-01 — RMA success 改为非终止统计条件

- 类型：RMA 环境 / checkpoint contract / 测试 / 文档
- 修改内容：只覆盖 RMA Teacher/Student 的 `_get_dones()`；success 继续给奖励并更新 hold counter，但不再触发 done。Episode 只因 timeout 或严重机器人穿地碰撞终止；窗口成功率按 episode 内是否曾达到 success 统计。
- 影响：Clean、DR 和旧 Privileged 的 done/success 语义不变。RMA manifest、Student checkpoint 和导出 metadata 升至v4，v3及更早 RMA artifact fail closed，需要重新训练 Teacher/Student。
- 验证情况：`python -m compileall -q source scripts tools`、`git diff --check` 通过；RMA 配置隔离/旧v3 artifact拒绝/Teacher success非终止定向测试通过。

### 2026-08-01 — RMA 单独降低 finger actuator

- 类型：RMA 环境 / checkpoint contract / 测试 / 文档
- 修改内容：只在 RMA Teacher/Student 的 copied robot cfg 中覆盖 `panda_hand` actuator：`effort_limit_sim=40`、`stiffness=400`、`damping=40`。按用户要求，`gripper_width_delta_scale` 保持 Clean v9 的 `0.005 m/policy step`。
- 影响：Clean、DR、旧 Privileged 和 TacEx GelSight asset 不变。RMA 物理/控制 contract 改变，manifest、Student checkpoint 和导出 metadata 升至v5，v4及更早 RMA artifact fail closed，需要重新训练 Teacher/Student。
- 验证情况：`py_compile`、`git diff --check` 通过；RMA 配置隔离/旧v4 artifact拒绝/Teacher success非终止定向测试通过。2-env RMA Teacher 1-iteration smoke 成功写出 v5 manifest，记录 `velocity_limit_sim=null`、5mm/step 动作尺度和 40/400/40 hand actuator。

### 2026-08-01 — RMA Student 允许直接蒸馏

- 类型：训练脚本 / 文档
- 修改内容：移除 `train_rma_student.py` 的 `--teacher_eval` 与 `--allow_unqualified_teacher` 参数及其固定网格验收门槛。Student 现在只要求兼容的 Teacher checkpoint 及其同一 run 中的 manifest，随后直接开始在线视觉位置、接触和动作蒸馏；`evaluate_rma.py` 保留为可选的后验比较工具。
- 影响：不改变 Student 环境、观测、损失、网络输入、动作或 checkpoint 格式；无需重新训练已存在的 Teacher。未验证 Teacher 成功率的 checkpoint 也可作为蒸馏源，质量由用户自行负责。
- 验证情况：`python -m py_compile scripts/reinforcement_learning/skrl/train_rma_student.py source/tacex_tasks/tacex_tasks/sim2real_grasp/rma_artifacts.py` 与 `git diff --check` 通过。

### 2026-08-01 — 对齐 RMA Student 与 Teacher 的接触 contract

- 类型：RMA 环境配置 / 蒸馏启动修复 / 文档
- 修改内容：Student 原本从 Clean 继承 `0.5 N / 2.0 / 0.1` 的接触阈值、奖励权重和单侧系数，但指定 Teacher manifest 记录的是 `0.2 N / 3.0 / 1.0`。Student 现在显式使用 Teacher 数值，使环境 contract 校验通过，并保证 Student rollout 的接触标签和奖励分布与教师一致。
- 影响：修改 RMA Student 的接触标签阈值与 reward；不改变 Teacher checkpoint、Actor/Student 网络输入维度、loss 形式或 checkpoint 格式。此前尚未完成的 Student run 不应继续使用。
- 验证情况：待本次 Student 一步启动验证。

## 第二部分 实验记录

### 实验记录规则

本部分记录已确认的训练、评估和计划实验。任何结果必须来自实际日志、CSV、checkpoint、配置文件或明确人工记录；无法确认的信息写「待确认」。每个实验有唯一 ID，并按本部分末尾模板记录可复现所需的最小信息。不得根据目录名臆造成功率、训练轮数、最佳 checkpoint 来源或结论；只确认 artifact 存在而未算汇总指标时，写「汇总结果待确认」。

### EXP-004 — Real-reference-aligned vision-only Cube PPO

- 状态：历史 200000-step checkpoint artifact 和 TorchScript export 已存在，但它们来自 2026-07-12 strict sim2real contract 修复之前，仅保留作历史记录；修复后策略待重新训练
- 实验类型：Franka + D435 vision-only Cube sim2real
- Task id：`TacEx-Sim2Real-Cube-Real-Alignment-v0`
- 现实依据：`20260711_214450_real_alignment_reference/alignment_reference.json` 和同目录 RGB reference images
- 环境：`source/tacex_tasks/tacex_tasks/sim2real_grasp/sim2real_cube_real_alignment_env.py`
- 当前 Agent：`source/tacex_tasks/tacex_tasks/sim2real_grasp/agents/skrl_ppo_cube_real_alignment_cfg_resnet18.yaml`，Actor mean 已改为 `tanh(ACTIONS)`
- 随机化 profile：Clean；只随机 cube XY reset，关闭图像、光照、地面和台面颜色随机化
- Seed：42
- Actor observation：`wrist_resnet:512`、`proprio_obs:15`、`action_history:4`
- Action：4 维 `[dx, dy, dz, gripper_total_width_delta]`；当前环境逐维物理 command scale 为 `[0.05,0.05,0.05,0.01] m/policy step`。RMA checkpoint 内 action-history normalizer 仍为 `[0.025,0.025,0.025,0.005]`，必须存储实际下发的物理增量后再由模型按其训练尺度归一化；历史 v8/v7 分别为 25/2 mm 与 10/2 mm。
- Object：实测尺寸 `0.05x0.05x0.05 m`
- Object reset：Franka base/world 对齐坐标以 `(0.50,0.00,0.026) m` 为中心；前 20k policy steps 使用 `x=[0.48,0.52], y=[-0.02,0.02] m`，20k–100k 线性扩展，之后为完整 `x=[0.45,0.55], y=[-0.05,0.05] m`。play、bucket 和 rollout 强制完整范围
- Geometry：台面厚度 `1 mm`、顶面 `z=0.001 m`，5 cm 方块初始质心 `z=0.026 m`
- Reward：`5*reach + 15*lift + 100*success + table_collision_penalty`；质心抬升 0–35 mm 线性映射到 lift `[0,1]`，35 mm 连续保持 5 个 policy steps 触发 success；倾角只用于诊断，不参与 reward、success 或 done。目标机械臂 link 对台面最大接触力 `>1 N` 时该 step 加 `-10`
- Frequency：physics 60 Hz；camera/render/policy/action/observation/reward/history 30 Hz（`sim.dt=1/60, decimation=2`）
- Episode：5 秒，150 个 policy steps
- 当前策略 camera resolution/intrinsics：`224x224`，有效 `K=[338.742544,0,123.748857; 0,340.550811,120.393372; 0,0,1]`。它对应现实 `640x480` 裁剪 `x=[100,500), y=[34,432)` 后将 400x398 双线性缩放到 224x224；仿真用 centered 300 px-focal coverage render 加固定 GPU warp 实现该有效 K
- 当前 Panda base world pose：`pos=(0,0,0.02) m`，以匹配真机 20 mm 垫高；桌面/方块仍在 world `z=0` 参考下。`base_T_camera_color_optical` 的 `pos=(1.166091088407,0.035901608197,0.514200335898)`、Isaac `rot(wxyz)=(0.378248136306,-0.604227000834,-0.586824979121,0.384024117374)`、`convention=ros`；相机作为独立 world prim 的实际 position 为 `(1.166091088407,0.035901608197,0.534200335898)`，以保持该 base 外参。部署相机序列号锁定为 `215322076207`。
- Num envs：256，依据 `training_summary.txt`
- 日志目录：`logs/skrl/sim2real_cube_real_alignment/2026-07-11_23-15-23_ppo_torch_vision_only_resnet18/`
- Checkpoint：`checkpoints/best_agent.pt`；同目录存在 `agent_200000.pt`
- 历史部署 export：`checkpoints/exported/policy_actor_e2e_best_agent.pt` 和同名 JSON metadata；不能作为修复后 contract 的部署文件
- 历史 Export contract：raw uint8 RGB `[N,224,224,3]`、`proprio_obs [N,15]`、`action_history [N,4]` -> unbounded raw mean action `[N,4]`，nominal frequency 30 Hz
- Export validation：trace max abs error 0；synthetic/sim start/real median RGB 均输出 finite `(1,4)`，同输入重复误差 0；本机 CPU 平均推理约 8.4-9.3 ms
- 普通 play metrics：`metrics/play/play_metrics_20260712_120929.csv` 当前记录的 success rate 为 `nan`，不能据此报告成功率
- Gate-removal 前最后一轮训练：`logs/skrl/sim2real_cube_real_alignment/2026-07-25_22-01-32_ppo_torch_vision_only_resnet18/` 完成 200k steps，manifest 为 contract v3、40°→10° success curriculum，但仍声明 `privileged_dz_gate=applied_after_action_history_and_not_available_on_the_real_robot`；其 `best_agent.pt`、`agent_200000.pt` 不兼容当前 v9，无论训练标量如何都不得续训、导出或部署。对应 play CSV 的 success rate仍为 `nan`。
- 已确认 smoke：环境可创建、reset、执行零动作；观测 shape 和动作空间正确。
- 旧奖励 smoke（已被当前质心语义替代）：reset 后最低角点日志曾为 `lift_delta≈0.001 m`。当前边界测试要求质心 delta `[0,0.0175,0.035] m` 得到 lift `[0,0.5,1]` 和 success `[False,False,True]`。
- 物理可抓取证据（不是当前 v9 策略效果）：`logs/skrl/sim2real_cube_real_alignment/2026-07-25_20-43-05_ppo_torch_vision_only_resnet18/` 的 512-env 旧奖励训练日志在 step 4000 记录 `Instantaneous reward (max)=119.78437`，并在 step 4500 记录非零 `reward/success=0.000148437495`。这确认旧场景至少出现过完整 lift+success 的物理轨迹，但不能据此给出当前策略成功率。
- Reach 几何隔离测试（2026-07-30，4-env Isaac）：reset 时左右指尖中心分别约为 `(0.4999,-0.0200,0.2995)` 与 `(0.4998,0.0200,0.2995) m`，中点约为 `(0.49984,0.000043,0.29952) m`；该中点与 `panda_hand+0.1034 m` IK TCP 的误差最大约 `1.37e-7 m`。使用生产 `_get_rewards()` 且隔离其他奖励后，方块质心位于中点、偏移 25 mm、偏移 50 mm、位于 `panda_hand` origin 时，reach 分别为 `1.0000/0.7551/0.5379/0.2245`，确认峰值位于实际指尖中点而非 hand origin。当前 reset 距离约 `0.274 m`，在 `reach_sigma=0.1 m` 下 raw reach 仅约 `0.0083`，因此早期 reach 数值小主要来自长距离 tanh 饱和，不是中心坐标错误。
- 当前训练监控：`episode_success_rate_window` 是最近 200 个 policy steps 内成功结束 episode 数 / 所有结束 episode 数；一个并行 step 可贡献多个完成 episode，无完成 episode 的 step 仍推进窗口。日志同时记录窗口成功/完成数、累计成功/完成数和累计成功率；它与单步 `reward/success` 分开，后者仍是当前达到 35 mm 的环境比例。
- 历史图像对齐 smoke：旧相机 world `pos=(1.90,0.0,0.468)`、向下约 15° 时，seed 42 仿真帧 RGB mean `[70.6,113.0,70.1]`，现实 model median 为 `[80.1,113.0,81.9]`；方块中心分别为 `(86.6,128.6)` 和 `(85.6,128.5)` pixel。这是旧位姿下的单帧外观检查，不适用于当前相机位姿，也不是策略结果。
- 当前训练 contract v9：ResNet18 始终 `eval()` 且参数冻结；Clean/DR `action_history` 为上一拍逐维 scaled/clipped requested physical command `[0.05*u_x,0.05*u_y,0.05*u_z,0.01*g]`。RMA Student 训练/部署模型对该 history 使用 checkpoint 固有 `[0.025,0.025,0.025,0.005]` normalizer，二者不能只改其一。夹爪目标宽度每个 policy step 只累加一次，physics application 只重发缓存目标；IK TCP 为固定 `panda_hand+0.1034 m`，reach/critic 使用左右指尖世界坐标中点；Actor 后控制链不读取 ground-truth object XY；Actor deterministic mean 为 `tanh(raw_mean)`。Contract 同时记录新 crop/有效 K/GPU 补偿、相机序列号、`x/y ±5 cm` 物体课程、台面、无倾角 success 和碰撞奖励语义。
- Checkpoint 兼容性：上述历史 checkpoint 虽然张量 shape 不变，但已经适应旧 BatchNorm、两拍延迟 history、unbounded mean、per-finger/substep 夹爪语义、旧抓取中心或不同 policy frequency，不能在当前环境中 resume 后继续训练；旧 artifact 只能按其保存的环境配置复现，需要按当前 30 Hz/5 秒配置从头重新训练。
- 当前短训练 run：`logs/skrl/sim2real_cube_real_alignment/2026-07-26_20-51-57_ppo_torch_vision_only_resnet18/`；`best_agent.pt` SHA-256 为 `92c930d2605b8abf58466cbb4717f2004bd92a96629937f62c05efae7fc341d3`。截至约 11.5k steps，TensorBoard 的 reach reward 从约 `0.023` 上升、最好约 `0.331`，reach distance 从约 `0.234 m` 降至约 `0.120 m`；lift 仅短暂约 `0.014`，success 近似为 0。因此它只能用于受控真机链路诊断，不能视为已学会抓取。
- 当前 v8 export：`checkpoints/exported/policy_actor_e2e_best_agent.pt`，SHA-256 `b888e7321c0481f80623ffa84837f32bc8f426eefbd1af33937764d787744c24`；复制到 `franka/checkpoint/real_alignment_v8_25mm/exported/`，独立 JIT 测试确认输出 finite、bounded、repeat diff 为 0。真机成功率：待确认。
- 修复后链路 smoke：`logs/skrl/sim2real_cube_real_alignment/2026-07-12_14-29-22_ppo_torch_vision_only_resnet18/` 以 1 env 完成 128 steps/一次 PPO update，并用测试 `agent_128.pt` 跑通 RGB/feature export、独立 JIT tester 和 2-step deterministic play。该 checkpoint 只验证代码链路，不计作策略效果实验。
- 待确认：新 D435 外参的标定误差、新 crop 下当前 `x=[0.45,0.55] m` 全范围方块的完整可见性、真实方块质量/摩擦、真机实际 30 Hz 抖动和成功率。当前 v9 尚无新训练 checkpoint 或真机 bundle；历史 v8 仿真与独立真机配置仍声明 25/2 mm，不得用于 v9 环境。

#### EXP-004 推荐训练命令

```bash
python scripts/reinforcement_learning/skrl/train.py \
  --task TacEx-Sim2Real-Cube-Real-Alignment-v0 \
  --num_envs 256 \
  --enable_cameras \
  --start_frame_count 5 \
  --headless
```

训练完成后在完整位置范围评估至少 100 个完整 episode；当前接受标准为 success rate
`>=80%` 且机械臂撞桌 transition 比例 `<1%`。达到标准前不导出真机 bundle。

### EXP-004-DR — Real-reference-aligned broad domain-randomized Cube PPO

- 状态：延后 DR 的 300k curriculum 环境和训练配置已实现，待从头训练；旧 200k DR run 不等价于当前 profile
- Task id：`TacEx-Sim2Real-Cube-Real-Alignment-DR-v0`
- 继承：与 EXP-004 Clean 使用相同机器人、相机、方块、动作、观测、奖励和 done
- 课程：0–100k outer policy step 使用 `scale=0` 的精确 Clean 视觉场景，并先完成 20k–100k 物体位置课程；100k–220k 从 0 线性增至 100%；220k–300k 保持 full range。`common_step_counter` 与 `num_envs` 无关，当前 scale 记录为 `info/dr_curriculum_scale`，resume offset 当前需手动设置。
- 相机 DR：以标定位姿为中心，full range 为 XYZ 各 `±3 mm`、RPY 各 `±1°`；GPU 等效 focal scale `[0.985,1.015]`、principal point shift 各 `±2 px`
- 图像 DR：brightness/contrast/saturation/gamma 均 `[0.85,1.15]`、hue `±5°`、white-balance red/blue shift `±0.08`、Gaussian blur probability `0.15` / kernel `3`、Gaussian noise std `[0,0.01]`
- 场景 DR：plate 以 Clean `(0.02,0.02,0.02)` 为中心并在 full scale 取 `[0.01,0.05]`，backdrop 以 Clean `(0.01,0.01,0.01)` 为中心并取 `[0.005,0.03]`；batch-global DomeLight 以 Clean intensity/color 为中心，full range intensity `[1000,3000]`、relative color-temperature tint `[3800,7200] K`；global ground 固定
- 未包含：质量、摩擦和机器人动力学随机化
- Agent：`source/tacex_tasks/tacex_tasks/sim2real_grasp/agents/skrl_ppo_cube_real_alignment_dr_cfg_resnet18.yaml`
- 日志目录：`logs/skrl/sim2real_cube_real_alignment_dr/`
- Trainer：300000 outer policy steps
- checkpoint、训练成功率和真机成功率：待确认

```bash
python scripts/reinforcement_learning/skrl/train.py \
  --task TacEx-Sim2Real-Cube-Real-Alignment-DR-v0 \
  --num_envs 4 \
  --enable_cameras \
  --headless
```

### EXP-004-P — Real-Alignment privileged-position reward/control upper bound

- 状态：环境和 Agent 配置已实现；训练与成功率待确认
- 目标：去除视觉定位变量，判断当前动作、物理和 reach/lift/success 奖励能否学会稳定抓取
- Task id：`TacEx-Sim2Real-Cube-Real-Alignment-Privileged-v0`
- Environment：`source/tacex_tasks/tacex_tasks/sim2real_grasp/sim2real_cube_real_alignment_privileged_env.py`
- Agent：`source/tacex_tasks/tacex_tasks/sim2real_grasp/agents/skrl_ppo_cube_real_alignment_privileged_cfg.yaml`
- Actor observation：28-D，`proprio_obs:15 + action_history:4 + privileged_cube_pos:3 + privileged_gripper_pos:3 + privileged_target_pos:3`
- Position frame：去除 `scene.env_origins` 的 robot-root-aligned per-env frame
- Camera/encoder：均不创建；无需 `--enable_cameras`
- Action/reward/done：继承 EXP-004 Clean，保持 4-D total-width action、质心 0–35 mm lift、无倾角 gate、5-step hold、撞桌 `-10` 和 150-step horizon
- PPO：与 Clean baseline 保持 rollouts 128、4 epochs、16 minibatches、learning rate `3e-4`，用于尽量只比较观测差异
- 日志目录：`logs/skrl/sim2real_cube_real_alignment_privileged/`
- Checkpoint、训练成功率、确定性 play 成功率：待确认
- 训练链路 smoke：`logs/skrl/sim2real_cube_real_alignment_privileged/2026-07-26_16-18-10_ppo_torch_privileged_position/` 使用 4 env 完成 128 steps/一次 PPO update；只证明环境、28-D Actor、49-D Critic 和 Runner 接通，不计作抓取效果。
- 部署：不允许；Actor 依赖 simulator ground truth

```bash
python scripts/reinforcement_learning/skrl/train.py \
  --task TacEx-Sim2Real-Cube-Real-Alignment-Privileged-v0 \
  --num_envs 256 \
  --headless
```

### EXP-003 — GelFusion-style RL comparison plan

- 状态：计划中；代码和配置已新增，训练/评估结果待确认
- 实验类型：视触融合方法对比
- 论文参考：Jiang et al. 2025 GelFusion 思路；当前实现是 PPO/RL 特征级复现，不是 Diffusion Policy 原版。
- Task id：`TacEx-GelFusion-Downsample-Drawer-Occlusion-Cube`
- Scene：`Drawer-Occlusion`
- Object：`Cube`
- Policy / method：GelFusion-style vision-led cross attention + tactile dynamic stats
- Agent 配置：`source/tacex_tasks/tacex_tasks/occluded_grasping/agents/ppo_vt_gelfusion.yaml`
- Env / actor 代码：
  - `source/tacex_tasks/tacex_tasks/occluded_grasping/vt_gelfusion_box.py`
  - `source/tacex_tasks/tacex_tasks/occluded_grasping/vt_gelfusion_policy.py`
- Seed：42，依据 `ppo_vt_gelfusion.yaml`
- Observation：
  - `third_resnet: 256`
  - 四路 `tactile_*_depth_resnet: 256`
  - `tactile_dynamic_stats: 8`
  - `proprio_obs: 18`
  - critic privileged keys 沿用 VT 环境
- Action space：5，沿用 `[dx, dy, dz, dyaw, gripper]`
- Checkpoint：待训练产生
- 日志目录：待训练产生

#### EXP-003 推荐训练命令

```bash
python scripts/reinforcement_learning/skrl/train.py \
  --task TacEx-GelFusion-Downsample-Drawer-Occlusion-Cube \
  --num_envs 4 \
  --enable_cameras
```

#### EXP-003 推荐对比对象

- 视觉退化 baseline：`TacEx-V-Downsample-Drawer-Occlusion-Cube`
- 普通 VT baseline：`TacEx-VT-Downsample-Drawer-Occlusion-Cube`
- 现有 cross/aux 分支：`TacEx-Tactile-Cross-Downsample-Drawer-Occlusion-Cube` 或 `TacEx-Tactile-Cross-Alpha-Aux-Downsample-Drawer-Occlusion-Cube`

#### EXP-003 推荐评估命令

```bash
python scripts/reinforcement_learning/skrl/play_bucket.py \
  --task TacEx-GelFusion-Downsample-Drawer-Occlusion-Cube \
  --checkpoint <gelfusion_run>/checkpoints/best_agent.pt \
  --num_envs 16 \
  --enable_cameras \
  --bucket_rounds 1 \
  --headless
```

#### EXP-003 结果

| 指标 | 值 | 状态 |
| --- | --- | --- |
| 普通评估 recent success rate | 待确认 | 未训练 |
| Bucket 总成功率 | 待确认 | 未训练 |
| 按遮挡程度分组成功率 | 待确认 | 未训练 |
| 与 VT-Downsample 差异 | 待确认 | 未训练 |

### EXP-001 — VT Downsample Drawer-Occlusion Cube artifact

- 状态：已完成 artifact 存在确认；实验结论待确认
- 实验类型：训练后普通评估与 bucket 评估 artifact 记录
- 日志目录：`logs/skrl/occluded_grasping/downsample/cube/2026-05-30_21-33-24_ppo_torch_vt_downsample_box/`
- 日志目录名时间：`2026-05-30_21-33-24`；实际训练开始/结束时间待确认
- Git commit：待确认
- Git branch：待确认
- Task id：`TacEx-VT-Downsample-Drawer-Occlusion-Cube`，已在当前文档评估命令中使用；具体训练 task id 是否完全相同待确认
- Scene：`Drawer-Occlusion`
- Object：`Cube`
- Policy / method：VT Downsample，具体 class 从该 run 的 `params/agent.yaml` 确认
- Agent 配置 artifact：`logs/skrl/occluded_grasping/downsample/cube/2026-05-30_21-33-24_ppo_torch_vt_downsample_box/params/agent.yaml`
- Env 配置 artifact：`logs/skrl/occluded_grasping/downsample/cube/2026-05-30_21-33-24_ppo_torch_vt_downsample_box/params/env.yaml`
- Checkpoint：`logs/skrl/occluded_grasping/downsample/cube/2026-05-30_21-33-24_ppo_torch_vt_downsample_box/checkpoints/best_agent.pt`
- Seed：42，依据该 run 的 `params/agent.yaml`
- Num envs：128，依据该 run 的 `params/env.yaml`

#### EXP-001 观测与网络

- Action space：5，依据该 run 的 `params/env.yaml` 和 `vt_box.py:OccludedGraspingVisionFourTactileBoxCfg.action_space`
- 视觉 key：`third_resnet`
- 触觉 keys：
  - `tactile_left_depth_resnet`
  - `tactile_right_depth_resnet`
  - `tactile_left_down_depth_resnet`
  - `tactile_right_down_depth_resnet`
- Critic 输入：privileged state，依据该 run 的 `params/agent.yaml`
- 网络层：`[512, 256, 128, 64]`，依据该 run 的 `params/agent.yaml`

#### EXP-001 PPO 超参数

| 字段 | 值 | 来源 |
| --- | --- | --- |
| seed | 42 | `params/agent.yaml` |
| rollouts | 128 | `params/agent.yaml` |
| learning_epochs | 4 | `params/agent.yaml` |
| mini_batches | 16 | `params/agent.yaml` |
| discount_factor | 0.99 | `params/agent.yaml` |
| lambda | 0.95 | `params/agent.yaml` |
| learning_rate | 5e-4 | `params/agent.yaml` |
| entropy_loss_scale | 0.05 | `params/agent.yaml` |
| value_loss_scale | 1.0 | `params/agent.yaml` |
| timesteps | 500000 | `params/agent.yaml` |

#### EXP-001 评估 artifact

普通评估 metrics：

```text
logs/skrl/occluded_grasping/downsample/cube/2026-05-30_21-33-24_ppo_torch_vt_downsample_box/metrics/play/play_metrics_20260531_131229.csv
```

已确认前几行包含字段：

```text
step,recent_success_rate,window_success_rate
200,0.625,0.625
400,0.59375,0.5625
600,0.6354166865348816,0.71875
```

Bucket trial metrics：

```text
logs/skrl/occluded_grasping/downsample/cube/2026-05-30_21-33-24_ppo_torch_vt_downsample_box/metrics/play_bucket/play_bucket_20260531_152044.csv
```

Bucket summary metrics：

```text
logs/skrl/occluded_grasping/downsample/cube/2026-05-30_21-33-24_ppo_torch_vt_downsample_box/metrics/play_bucket/play_bucket_20260531_152044_summary.csv
```

已确认 summary 字段：

```text
grid_index,x,y,trials,successes,success_rate,occlusion_ratio_mean
```

已确认现象：该 summary 中存在 `occlusion_ratio_mean` 为 `nan` 的记录；原因与 bbox/occlusion 设置的关系待确认，代码层风险见 `docs/DECISIONS.md` 的 ISSUE-008。

#### EXP-001 评估命令

普通评估命令：

```bash
python scripts/reinforcement_learning/skrl/play.py --task TacEx-VT-Downsample-Drawer-Occlusion-Cube --checkpoint logs/skrl/occluded_grasping/downsample/cube/2026-05-30_21-33-24_ppo_torch_vt_downsample_box/checkpoints/best_agent.pt --num_envs 16 --enable_cameras
```

Bucket 评估命令：

```bash
python scripts/reinforcement_learning/skrl/play_bucket.py --task TacEx-VT-Downsample-Drawer-Occlusion-Cube --checkpoint logs/skrl/occluded_grasping/downsample/cube/2026-05-30_21-33-24_ppo_torch_vt_downsample_box/checkpoints/best_agent.pt --num_envs 16 --enable_cameras
```

#### EXP-001 结果

| 指标 | 值 | 状态 |
| --- | --- | --- |
| 普通评估 recent success rate | 见 `play_metrics_20260531_131229.csv` | 已有 CSV，未在本文档汇总最终值 |
| 普通评估 window success rate | 见 `play_metrics_20260531_131229.csv` | 已有 CSV，未在本文档汇总最终值 |
| Bucket 总成功率 | 待确认 | 需要从 trial 或 summary CSV 计算 |
| 按遮挡程度分组成功率 | 待确认 | 当前已确认 summary 中 `occlusion_ratio_mean` 可为 `nan` |
| 平均回报 | 待确认 | 当前未确认对应日志字段 |

### EXP-002 — UR10 Robotiq 2F85 pick-place skrl checkpoint artifact

- 状态：已完成 artifact 迁移；训练效果待确认
- 实验类型：本机 IsaacLab skrl 训练 artifact 迁移记录
- 原始来源：`/home/tinydog/IsaacLab/logs/skrl/ur10_robotiq_pick_place_direct/2026-04-08_15-44-54_ppo_torch/`
- 迁移后日志目录：`logs/skrl/ur10_robotiq_pick_place_direct/2026-04-08_15-44-54_ppo_torch/`
- Task id：大概率为 `Isaac-UR10-Robotiq-2F85-Pick-Place-Direct-v0`，依据 `params/env.yaml` 中 2F85 USD 和环境配置；原始 run 未直接记录 task id，待确认。
- Agent 配置 artifact：`logs/skrl/ur10_robotiq_pick_place_direct/2026-04-08_15-44-54_ppo_torch/params/agent.yaml`
- Env 配置 artifact：`logs/skrl/ur10_robotiq_pick_place_direct/2026-04-08_15-44-54_ppo_torch/params/env.yaml`
- Checkpoint：
  - `logs/skrl/ur10_robotiq_pick_place_direct/2026-04-08_15-44-54_ppo_torch/checkpoints/best_agent.pt`
  - `logs/skrl/ur10_robotiq_pick_place_direct/2026-04-08_15-44-54_ppo_torch/checkpoints/agent_20000.pt`
- Seed：42，依据 `params/agent.yaml`
- Num envs：1024，依据 `params/env.yaml`
- Observation space：27，依据 `params/env.yaml`
- Action space：4，依据 `params/env.yaml`
- Robot USD：`source/tacex_assets/tacex_assets/data/Robots/URRobotiq/ur10_robotiq_2f85.usda`

#### EXP-002 评估命令

```bash
python scripts/reinforcement_learning/skrl/play.py --task Isaac-UR10-Robotiq-2F85-Pick-Place-Direct-v0 --checkpoint logs/skrl/ur10_robotiq_pick_place_direct/2026-04-08_15-44-54_ppo_torch/checkpoints/best_agent.pt --num_envs 16
```

#### EXP-002 结果

| 指标 | 值 | 状态 |
| --- | --- | --- |
| Isaac Sim 回放 | 待确认 | 本次只迁移 artifact，未运行 play |
| 抓取/放置成功率 | 待确认 | 未找到评估 CSV |
| 平均回报 | 待确认 | 未汇总 TensorBoard event |

### EXP-003 — Real-Alignment v3 exported Actor 批量 rollout 诊断

- 状态：已完成诊断采集；该 checkpoint 不满足当前 v9 部署 contract
- Task id：`TacEx-Sim2Real-Cube-Real-Alignment-v0`
- Policy / method：PPO vision-only ResNet18 exported deterministic Actor
- Seed：42
- Num envs：32
- Policy steps：450（每个 episode 最多 150）
- Checkpoint：`logs/skrl/sim2real_cube_real_alignment/2026-07-25_22-01-32_ppo_torch_vision_only_resnet18/checkpoints/best_agent.pt`
- Exported Actor：`logs/skrl/sim2real_cube_real_alignment/2026-07-25_22-01-32_ppo_torch_vision_only_resnet18/checkpoints/exported/policy_actor_e2e_best_agent.pt`
- Contract：v3；显式 legacy diagnostic，仅复现保存的 `env.pkl`，不表示当前 v9/真机兼容
- 结果来源：
  - `metrics/sim2real_rollouts/rollout_v3_32env_450steps.npz`
  - `metrics/sim2real_rollouts/rollout_v3_32env_450steps.summary.json`
  - `metrics/sim2real_rollouts/rollout_v3_32env_450steps.analysis.json`
  - `metrics/sim2real_rollouts/rollout_v3_32env_450steps.actions.csv`

#### EXP-003 结果

| 指标 | 值 |
| --- | ---: |
| Transition 数 | 14,400 |
| 完成 episode | 98 |
| Success terminal | 7 |
| 完成 episode 成功率 | 7.14% |
| episode 第一步 mean action `[x,y,z,g]` | `[0.583,-0.307,-0.960,0.765]` |
| episode 第一步 Z 近饱和比例 | 93.08% |
| episode 第一步 gripper 近饱和比例 | 89.23% |
| 全部 transition gripper 近饱和比例 | 51.36% |
| 夹爪目标位于 80 mm 上限比例 | 76.51% |
| legacy privileged dz gate 触发比例 | 0.00% |
| 最大质心相对抬升 | 59.10 mm |

结论：该策略在仿真中已经不是可靠抓取策略。前 30 步主要输出接近最大幅度的 XYZ 运动，并持续给出正夹爪增量（张开），绝大部分时间把夹爪目标推到 80 mm；因此真机表现差不能只归因于视觉 sim-to-real gap。真机 0712 配置的 XYZ/夹爪 scale、history scale/delay 又与 v3 metadata 不一致，会进一步改变闭环行为。

### Planned Experiments

### EXP-005 — Real-Alignment RMA 教师学生蒸馏

- 状态：计划；代码路径已实现，训练未执行
- Task id：`TacEx-Sim2Real-Cube-Real-Alignment-RMA-Teacher-v0` / `...-Student-v0` / `...-Student-DR-v0` / `...-Student-Heatmap-v0` / `...-Student-Heatmap-DR-v0`
- GelSight task id：`TacEx-Sim2Real-Cube-Real-Alignment-RMA-GelSight-Teacher-v0` / `...-GelSight-Student-v0` / `...-GelSight-Student-DR-v0` / `...-GelSight-Student-Heatmap-v0` / `...-GelSight-Student-Heatmap-DR-v0`
- Scene：Real-Alignment Clean v9
- Policy / method：200k privileged PPO Teacher + 100k single-frame visual position/contact/action/action-rate distillation
- Teacher Actor external input：`proprio[15] + history[4] + cube_xyz_root[3] + left_right_contact[2]`
- Teacher Actor network feature：上述24维 + `gripper_xyz_root_from_fk[3] + (cube-gripper)_xyz[3]` = 30维；不使用物体/末端 quaternion
- PandaHand Student deployment input：`RGB[224,224,3] + proprio[15] + history[4]`
- GelSight Student TorchScript input order：`RGB[224,224,3] + proprio[15] + history[4] + gsmini_left_rgb[96,128,3] + gsmini_right_rgb[96,128,3]`
- GelSight profile：机器人使用 Franka + 左右 GelSight Mini；RMA 接触 filter 使用 `gelpad_left/right`。Teacher 默认不渲染 `tactile_rgb`；GelSight Student 默认创建 `gsmini_left/right` 并用 tactile RGB 预测左右接触概率。Teacher manifest 记录 robot/GelSight profile 和 contact filter，禁止 GelSight 与旧 PandaHand profile 交叉蒸馏。
- Heatmap Student：保留原 ResNet18 layer4 spatial-softmax XYZ 分支；新增 ResNet18 layer3 `[N,256,14,14] -> Conv3x3+ReLU+Conv1x1 -> predicted_heatmap [N,1,14,14]`。GT 来自 `cube_position_root` 通过当前 Student 有效内参和相机 optical pose 投影到224x224像素后生成14x14 Gaussian，默认 `sigma=1.5` heatmap px；相机后方或图像外样本不计 heatmap MSE。该分支只影响训练 loss、日志和 debug overlay。GelSight Student 的 contact BCE 来自 tactile contact head。
- 评估：固定10x10 XY 网格，共100 episodes
- RMA-only reward：0.2 N接触阈值；单侧接触奖励1.5/step、双侧接触奖励3.0/step；动作变化惩罚 `-0.05 * mean(((a_t-a_{t-1}) / action_scale)^2)`；当前不包含 cube-finger 切向力惩罚。
- RMA-only gripper actuator：XYZ动作尺度为50 mm/step，夹爪总宽度动作尺度为10 mm/step；finger `effort_limit_sim=40`、`stiffness=400`、`damping=40`
- Done：RMA success 不终止 episode；仅 timeout 或严重机器人穿地碰撞终止，episode 成功统计按曾经达到 success 计算
- 验收：Teacher success >=80%；Student success >=0.9 Teacher；Student 3D RMSE <=15 mm
- checkpoint：RMA Teacher manifest v9 及更早 artifact 已失效；当前 v10 需从头训练 Teacher 后再蒸馏 Student。RMA Student artifact 当前为 v6，记录 Student 输入契约；v5 及更早 Student checkpoint 不应继续 resume/export。新增 optional head 只允许同版本内 missing keys 兼容。
- 结果：待训练与评估，当前不得写为已达标

Heatmap DR Student 推荐训练命令：

```bash
python scripts/reinforcement_learning/skrl/train_rma_student.py \
  --task TacEx-Sim2Real-Cube-Real-Alignment-RMA-Student-Heatmap-DR-v0 \
  --teacher_checkpoint <teacher.pt> \
  --num_envs 128 \
  --timesteps 100000 \
  --train_backbone_after_layer2 \
  --backbone_learning_rate 3e-5 \
  --headless
```

GelSight Heatmap DR Student 推荐训练命令：

```bash
python scripts/reinforcement_learning/skrl/train_rma_student.py \
  --task TacEx-Sim2Real-Cube-Real-Alignment-RMA-GelSight-Student-Heatmap-DR-v0 \
  --teacher_checkpoint <gelsight-teacher.pt> \
  --num_envs 128 \
  --timesteps 100000 \
  --train_backbone_after_layer2 \
  --backbone_learning_rate 3e-5 \
  --headless
```

GelSight Teacher 默认不渲染 tactile RGB，因此不需要启用 camera pipeline：

```bash
python scripts/reinforcement_learning/skrl/train.py \
  --task TacEx-Sim2Real-Cube-Real-Alignment-RMA-GelSight-Teacher-v0 \
  --num_envs 256 \
  --headless
```

调试 overlay 默认关闭；需要保存少量 GT/pred center 对比图时追加：

```bash
  --heatmap_debug_interval 1000 \
  --heatmap_debug_count 4
```

新增计划实验时使用以下模板。字段不适用时写「不适用」，未确认时写「待确认」，不要删行。

```text
### EXP-XXX — 标题

- 状态：计划 / 进行中 / 已完成 / 已废弃
- 目标与对比对象：
- Task id / agent config / env config：
- 配置：seed、num envs、关键超参
- 日志目录与 checkpoint：
- 训练与评估命令：
- 结果（含来源：日志 / CSV / checkpoint / 人工记录）：
- 结论与待确认：
```
