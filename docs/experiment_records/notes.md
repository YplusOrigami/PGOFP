# 人工研究备注

- β=1 原始运行及同 seed 重跑均出现 critic loss 非有限值，停止步数分别为 13632、10490、7345；不构成 300k 性能比较。
- β=0.25/0.5 六组由 250k 检查点以 episode_restart 恢复，原始日志中途进度与恢复后曲线需要区分。

## InvertedPendulum PID β 扫描（2026-11-04）

- 新实验：β=0/0.5/1，seed=0/1/2，每 run 300k，标准 Critic 熵项开启；sigma_prior=0.3，sigma_base=1。
- β=0 保留相同 PID context，但源采样和密度严格退化为基础高斯；各组 condition=public_state，不额外加入控制器特征。
- 使用原有密钥进行在线预检返回 AuthenticationError，未修改或复制密钥。实验实际采用 WandB offline＋本地 JSONL/TensorBoard，未声称已在线同步。
- 并发上限 3，先覆盖三个 β 的 seed0，其余 seed 排队；数值失败保留记录，不自动重跑。结束后自动聚合并更新总记录。
- 倒立摆回报上限为 1000，除最终回报外，应比较学习曲线、达到稳定回报所需步数、失败率和动作饱和率。

## 倒立摆 PID 扫描重跑（retry1）

上一轮 seed0 三组在 10k/20k/30k 保存检查点时出现 ENOSPC；旧进程已退出，未完成其余六组。本轮从头运行、保留所有旧记录，超参数与 seed/预算不变，WandB 仍为 offline。新输出目录通过 8 MiB 写入、fsync、原子重命名、读回校验；该检查仅说明当前可写，未确定之前写入失败根因。

## 倒立摆 PID 扫描最终分析（2026-11-10）

retry1 九组结束，7 完成、2 数值失败。β=0 最终随机评估 814.2±16.4，β=0.5 为 968.6±54.4（seed 间样本标准差）。末段250k–300k均值808.8 vs905.4，全程10k–300k归一化AUC830.1 vs870.1。β=1 seed0/2在165348/50968步Critic loss非有限值退出，seed1完成但最终随机回报3.3、代表动作3.8。β=0/0.5各seed代表动作评估均1000，提示随机执行鲁棒性差异，尚未证明机制。失败seed不填零、不作为300k结果，未做显著性检验。图和完整分析见项目根目录实验总结.md第三节。

## Reacher 控制器候选任务筛查（2026-11-11）

无RL训练、无调参，校准seed50000–50019，共20回合。PID return−5.73±2.15、MPC−6.26±2.20；随机−45.04、零动作−8.88。MPC回退率0，模型rollout步数2560000；环境交互四种各1000步。PID末端已很接近目标，收益需看轨迹和控制成本；MPC现有目标与环境奖励权重不完全一致。详情见项目根目录Reacher先验评估.md。

## 倒立双摆 MPC 独立评估（2026-11-11）

固定 CEM H10/P64/I4，20个校准回合。return 779.24±406.60，平均存活84.65步，跌倒率100%，规划回退率0.00%。未训练Flow、未实现PID；源码新增task/公开状态重建/规划代价且通过3个集成测试。详细协议和源码哈希保存在outputs/controller_screening/inverted_double_pendulum_20261111，报告为根目录倒立双摆先验评估.md。

## EXP-010 · 服务器 MuJoCo 30k 扫描（2026-11-18 补记）

- 原始批次 `outputs/experiments/mujoco_30k_a100_v1`，Flow 矩阵从北京时间 2026-11-13 12:14:13 到 2026-11-17 11:00:55。结果数据提交为 `e8f7036`；本次仅离线整理，不启动、续训或重试实验。
- PPO 六任务、PID 倒立摆/Reacher、CEM-MPC Reacher/双摆，β=0/0.25/0.5/0.75/1，seeds=0/1/2，各 30k，共 150 run。129 完成；21 个均在 β=1 时 Critic loss 非有限值退出。未完成分数不能当成 30k 终点；数值失败不是环境 terminated 指标。
- PPO 先验每任务 seed100、实际 1,001,472 步；HalfCheetah 复用历史，其余五个新制备，三训练 seed 共享。六套内容 hash 已复算核对。直接先验每 run 评估十回合，但同组合的十五次使用固定相同种子，不是十五个独立样本。
- Reacher/PPO、HalfCheetah/PPO、Hopper/PPO、Reacher/MPC 的 β=.75 在三个配对 seed 上均优于各自 β0；Reacher/MPC 的最终 −7.31±0.67 也在三个 seed 上超过直接 MPC（−8.29）。六个 PPO 任务的最优组均值全部低于直接 PPO；两个 PID 任务非零 β 没有平均优势。
- 双摆 MPC β1 的三个终点为 9352.69/4855.40/297.06，均值 4835.05±4527.85；只能作为高方差探索结果。倒立摆 PPO β1 虽完成但均值仅 77.5；“没数值退出”不等于控制表现稳定。
- 本轮最优 β 为事后选择，仅三个训练 seed；不做显著性、跨任务通用最优或总样本效率优势结论。AUC 只覆盖 10k–30k；30k 周期/最终重复取最后一条。主分数随机评估十回合，代表动作五回合单独解释。
- Reacher/PID 与 MPC 的 β0 曲线相同，不能当六个独立 seed。PPO 包装器构造消耗全局 Torch RNG，跨先验组同 seed 不保证初始网络相同；先按组内 β 配对比较。147 个 run 来源 `4e154ad` 且 dirty，3 个无 Git 信息，没有完整运行时源码 diff。
- WandB disabled，150 个 run 均有本地 JSONL、TensorBoard、先验基线；129 个成功终点与原始 JSONL/逐回合 CSV/服务器汇总核对。Flow checkpoint/replay 未同步，策略录像或重评需另取服务器文件。
- 接续记录见 [EXP-010/实验记录.md](EXP-010/实验记录.md)，含 150 份完整配置、run_index.json 和 10 张逐 seed 曲线；人读报告及五图集中在 [实验总结](../experiment_reports/mujoco_30k_a100_v1/实验总结.md)。后续刷新用 `scripts/update_experiment_records.py`，本批专项生成逻辑会自动保留索引；人读报告用 `scripts/summarize_mujoco_30k.py` 复算。

### EXP-010 运行效率排查（2026-11-18）

只读复算确认 150 个 Flow run 最大实际并发=1，子进程总时间 94.7547h、整体跨度 94.7781h；每 run num_envs=1、torch_threads=1。PPO prepare_priors 也串行，不受 Flow 的 --max-parallel 控制。进度阶段时间：热身+训练 84.80h、Flow 评估 8.51h、先验评估 0.57h、保存约 2 分钟。不要把 sync_device_timing=false 的未完整 flush 阶段计时当成纯 GPU 时间，或把 Runner.summary 计时当完整子进程计时。两组 MPC 共 36.16h，β0 仍查询控制器；MPC 0.5s 墙钟超时使过度并发可能改变回退率。下一步先测独立 run 1/2/3 并发与 CPU/CUDA profile，再优化标量同步、规划线程及重复评估；不能由平台 20% 利用率承诺 5 倍加速。本次未改算法、并发默认值或启动训练。详见[性能排查](../experiment_reports/mujoco_30k_a100_v1/性能排查.md)及 outputs/analysis/mujoco_30k_a100_v1/performance_audit.json。

## 倒立双摆 300k 新批次计划（2026-11-18；正式训练未启动）

用户最终指定仅 MPC/PPO，不包含 PID。新矩阵 `double_pendulum_prior_beta_300k_v1`：InvertedDoublePendulum-v5，β0/.5/1，seeds0/1/2，共18 run，每run300k、默认CUDA、并发3；其余学习/评估/保存协议沿用30k批次，WandB disabled。优先复用上一轮seed100冻结PPO，缺失时在新目录独立制备。入口为根目录 launch_double_pendulum_300k.sh（**无参数启动正式训练**，--plan仅计划，--validate是隔离短验证）。正式计划存于 outputs/experiments/double_pendulum_prior_beta_300k_v1，仅有计划和解析配置，不应记为已启动或已完成实验。详情见[运行说明](double_pendulum_300k/运行说明.md)。

本地隔离 CPU 短验证6/6完成、数值失败0、实际最大并发3，记录核验通过；目录 outputs/validation/double_pendulum_prior_beta_300k_v1_20261118_012350_dbb4ae。正式目录 validation_receipt.json 记录验证结果，不是训练 manifest。正式 PPO hash 仍为5e9e89068316fda9691be6aecb056bc006055d01dfba76af5c184016b227014b；300k正式训练未启动。

### 300k服务器运行反馈与诊断工具（2026-11-18）

以上“未启动”是本地准备时状态；用户随后在服务器启动。用户反馈计数为completed3/running3/planned12/failed0，当前PPO β=.5三seed约145k–155k、各9.74steps/s；update约89.8秒/1000步、collect约12.6秒。服务器CPU配额4核，affinity128；各进程约99%CPU。HAMI SM_LIMIT=0、显存限制20480m，实际约1.7GB使用，不能由面板GPU45%或瞬时GPU100%推断SM效率。当前服务器实时日志未同步到本地，以上为用户提供的观测，不是本地manifest状态。

新增 scripts/profile_flow_update.py：暂停launcher后，从现有last+replay复制验证过的输入，在独立进程中比较1/2/3并发的固定更新吞吐，并单独导出CPU/CUDA trace；不做环境采样、不写正式checkpoint。只修改内存副本。原始权重/优化器/RNG/replay前后hash一致性及CPU真运行已测试。工具不自动终止/恢复服务器训练、不自动改变并发。步骤见[性能短测步骤](double_pendulum_300k/性能短测步骤.md)。

### 倒立双摆 300k：PPO 子集返回与分析（2026-11-19）

用户同步的数据提交为89fb80d；本地manifest更新时间2026-11-19T10:46:38Z，全矩阵completed6/failed3/running3/planned6，MPC尚未完成，仅分析PPO九个run。β0和β.5各三seed完成300k，β1三个在14403/14628/9930步Critic loss非有限退出，与30k同seed失败记录逐字段一致，不算额外独立seed。

主评估十回合，seed间样本SD：β0最终1312.88±1508.11、250k–300k六点末段2017.35±2050.96、10k–300k归一化AUC1548.28±864.37；β.5分别2989.28±3165.54、3042.92±1786.00、2511.90±543.38。冻结PPO原生随机基线8433.07（十回合SD2780.49），三训练seed共享seed100的同一百万步先验，不是三份独立PPO baseline。

β.5在30k均值487.10，100k升至7910.06，但110k已大幅回落；其三个seed的AUC均高于配对β0，终点仅两个优于β0。结论是先验混合有帮助迹象但当前实现长期不稳定，单纯加步数不能解释/解决全部问题，100k事后峰值不能当作稳定收敛或独立验证后的best成绩。代表动作与随机执行差距大，但前者仅五回合、最高权重源分量均值经Flow；β.5等权时选基础高斯latent0，不是PPO确定动作或策略均值。

β.5每seed有两次episode_restart：s0/s1在150000/150001，s2在140000/140001；β0无恢复。早期回落发生在恢复前，但长程组间比较仍有恢复混杂。没有同步本批Flow checkpoint/replay，未重评策略；没有最终整批verification.json。本地仅交叉审计JSONL、manifest、eval summary、逐回合CSV和服务器tail/AUC汇总，未启动/续训/重试实验，未使用性能短测结果解释性能。

人读报告及三图：[实验总结](../experiment_reports/double_pendulum_300k_ppo/实验总结.md)；agent接续：[PPO结果分析](double_pendulum_300k/PPO结果分析.md)。复算`scripts/summarize_double_pendulum_300k_ppo.py`，数据`outputs/analysis/double_pendulum_300k_ppo`。主曲线另存根目录`实验结果图/InvertedDoublePendulum-v5_PPO_300k.png`，不覆盖旧30k图。总实验目录尚属部分完成，未运行通用记录聚合器，避免把MPC多次运行目录误合并为完成样本。

## 倒立双摆 MPC 200k 五β扫描（2026-11-23分析）

数据提交8535a44，正式批次`double_pendulum_mpc_beta_sweep_200k_v1`，北京时间11-19 21:16:15至11-20 20:18:02，15run中14完成/1数值失败；每run200k、β0/.25/.5/.75/1、seeds0/1/2，实际最大并发3，平均2.887个活跃进程，整批23.03h。另一个`double_pendulum_prior_beta_200k_v1`为0完成/3中断/15计划，不混入统计。旧300k中的MPC仍非完成组。本地只离线分析，没有启动/续训/改训练配置。

主随机评估十回合，组间±为seed样本SD。β0/.25/.5/.75的200k终点分别832.93±827.91、2171.85±1863.27、1097.24±1020.56、3393.32±4430.89；β1仅两个完成者4517.14±2919.82，seed2在144830步Critic loss非有限退出，不能把幸存者均值当完整三seed成绩。直接MPC619.24（回合SD299.59）；旧冻结PPO参考8433.07。

共同区间10k–140k包含全部三seed，β1 AUC6255.88±1087.22，对β0的1588.32±461.03，三配对seed全部提高；纯MPC源有明显中前期学习收益，但未稳定保持。β.75终点均值较高主要由seed2拉高，仅1/3配对终点胜β0；β.25终点较好但三个fullAUC都低于β0。所有run无resume，公共高斯链路也反复高分后回落。

β1/seed2在25k已出现熵proxy约1.43e12，26k loss约1.05e22，曾恢复后多次eval近9360；141k–144k再次出现密度/target/loss巨大增长后退出。熵/密度代理与soft target耦合为优先排查方向，但未确认因果触发点。只检查finite不足以判定训练健康。本次没有直接修改奖励或数值算法。

本地审计十四个成功终点JSONL/manifest/eval summary/CSV一致、tail及AUC与服务器汇总一致；服务器verification仅数值失败run不通过。tail是170/180/190/200k四点，不是PPO300k报告的六点。训练collect/update记录约52.3/47.7%，与旧PPO窗口比例不同，非纯GPU时间。无Flow checkpoint/replay，未重评权重；运行89fb80d dirty，无完整源码差异。

人读[实验总结](../experiment_reports/double_pendulum_mpc_200k/实验总结.md)，agent[实验记录](double_pendulum_mpc_200k/实验记录.md)。脚本`scripts/summarize_double_pendulum_mpc_200k.py`，派生数据`outputs/analysis/double_pendulum_mpc_200k`，三图在报告figures，主曲线另存根目录`实验结果图/InvertedDoublePendulum-v5_MPC_200k.png`。保留旧产物与此前未提交修改，未运行会混合历史尝试的通用总记录聚合器。
