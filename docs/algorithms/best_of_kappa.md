# Best-of-κ 条件 Flow Policy

实现依据：[用户提供的设计文档](best_of_kappa_design.md)。文档是算法规格；其中的研究主张与诊断阈值需要独立实验验证。当前实现注册为 `algorithm=best_of_kappa`，沿用当前仓库的环境、日志、检查点与统一评估入口。

## 实现范围

- 整数 κ：共享同状态候选池，前 n 个 IID 候选取最大评分，随机键打破并列；κ=1 保留第一个参考样本。
- 实数 κ：按评分及随机并列键排序，用 `ceil(M*V**(1/κ))` 选经验分位，属于有限池近似；整数也可通过 `sampler=empirical` 显式运行近似对照。
- 每个状态同时构造所有训练档位，使用 `log(κ)/log(κ_max)` 条件。标签与评分器梯度完全断开。
- `method=flow_matching`：noise→data FM，Heun 多步积分；`method=meanflow`：data→noise 平均速度，路径 JVP `(e,0,1)`、停止梯度目标、一次网络求值生成。
- 参考为动作空间均匀分布、冻结的已部署 Actor 快照，或 `reference_ppo_artifact` 指定的原生随机 PPO。快照包含原归一化统计、模型配置与探索规则；PPO 参考也支持自包含恢复。
- 离线 FQE：下一状态采样当前固定参考的多个动作，平均目标 Q，不做 max 或熵修正。两个 Q 的最小值作为保守评分器。真正终止禁止 bootstrap，时间截断用真实终止前观测 bootstrap。
- 在线阶段严格顺序为：旧参考采集 → FQE → 冻结评分器多档蒸馏 → 部署。候选不会从尚在更新的当前 Actor 抽取。
- 固定部署 κ 默认 2；自适应使用新初始状态的配对回报、bootstrap 单侧置信下界，证据不足保留原参考；近似同收益时优先小 κ。可用理想目标 KL 预算限制允许档位。
- 参考探索规则 `(1-ε)*actor + ε*uniform` 在采样、FQE、数据采集和部署中一致。默认 ε=0.05，可设为 0 做纯参考对照。

本版暂限制 `train.num_envs=1`，不使用控制器特征先验接口。参考检查点可来自本算法，也可通过原生 PPO artifact 适配器接入；其他外部策略或行为克隆参考需另加适配器。条件高斯混合表达能力对照尚未实现。

## 快速运行

直接使用现有 `.venv/bin/python`，无需安装新依赖。

```bash
# 两轮在线冒烟：两个阶段各做实际优化更新
.venv/bin/python -m rlharness train algorithm=best_of_kappa env=toy smoke=true \
  train.total_env_steps=64 train.batch_size=16 \
  algorithm.params.collection_steps=32 \
  algorithm.params.critic_steps=16 algorithm.params.actor_steps=16 \
  'algorithm.params.hidden=[32,32]' 'algorithm.params.critic_hidden=[32,32]' \
  eval.episodes=2 eval.max_steps=8

# 使用原 MuJoCo 环境；普通 FM 基线
.venv/bin/python -m rlharness train algorithm=best_of_kappa env=inverted_pendulum \
  algorithm.params.method=flow_matching train.total_env_steps=10000

# 评估实际部署的完整策略（含已保存的探索规则）
.venv/bin/python -m rlharness evaluate checkpoint=/abs/run/checkpoints/final.pt episodes=20

# 单独评估最近一次蒸馏 Actor 的 κ 条件（不含探索混合）
.venv/bin/python -m rlharness evaluate checkpoint=/abs/run/checkpoints/final.pt kappa=3.5 episodes=20

# 同一个冻结教师：直接 Best-of-4，使用蒸馏时的旧参考和评分器
.venv/bin/python -m rlharness evaluate checkpoint=/abs/run/checkpoints/final.pt teacher_kappa=4 episodes=20
```

`teacher_kappa` 对整数使用精确前缀选择，实数使用有限候选池近似；它会查询参考和 Critic，用作直接筛选基线。`kappa` 则只调用生成器，二者不能同时指定。

`κ` 与原框架的 `K_eval` 不同：这里是网络输入，部署不临时抽 K 个候选或调用 Critic。`K_eval` 仅允许 1。

若自适应选档拒绝最近 Actor，默认评估的是保留的旧参考；`kappa=...` 则显式评估最近 Actor，所以两者可以不同。

## 配对与端点训练变体

默认仍是设计中的独立噪声配对。新增 `coupling=scalar_ot` 在**同一原始状态、同一 κ** 内，给多份目标动作与高斯噪声做单维排序配对。每组目标样本集合与噪声集合都不变；改变的是训练联合配对，属于明确标记的算法变体。它借鉴 [minibatch OT-CFM](https://arxiv.org/abs/2302.00482)，没有把不同状态的标签混在一起。

当前只支持 action_dim=1，且需要 `labels_per_state>=2`；每个状态先独立抽多份教师标签。多维动作会明确拒绝，不做按坐标排序或跨状态配对。此变体的解析单状态结果不能直接推出连续状态控制性能。

```bash
.venv/bin/python -m rlharness train algorithm=best_of_kappa env=inverted_pendulum \
  algorithm.params.coupling=scalar_ot algorithm.params.labels_per_state=16 \
  algorithm.params.loss_power=1
```

每次 Actor 更新的训练对数是 `batch_size × labels_per_state × 强度档数`，候选计算量也随之增加。日志记录 `actor/pairs`、`teacher/candidate_samples` 和配对前后代价；比较算法时需要同时对齐梯度样本数与交互预算。

FM 增加 `fm_time_sampling=endpoint_mixture`：默认一半 uniform、一半 `U**(1/8)`，重点覆盖接近数据端点的时间。独立／OT 配对与时间采样可单独控制，默认不会开启。

```bash
.venv/bin/python scripts/probe_kappa_transport.py --phase all
```

相关配方与验证记录见 [训练配方试验](kappa_improvement.md)、[条件配对进展](kappa_transport.md) 和 [多状态解析验证](kappa_contextual.md)。训练变体不改变部署的 κ 条件接口、动作缩放或生成网络 NFE。

多状态续验见 [固定经验分位数配对](kappa_contextual_coupling.md)：教师已通过新状态验收，三个单步学生仍未通过，不能将其速度记录解读为同等质量加速。

最新结果见 [学生条件表达与导数监督](kappa_student_conditioning.md)：在同一冻结教师上，三个学生均通过新状态验收；该监督目标与原始时间 JVP 目标分别记录。

真实动态环境开发结果见 [第二阶段 MuJoCo 验证](kappa_mujoco_phase2.md)：5k接口链路已跑通，双摆固定数据的四组 FQE 仍未达到排序门槛，尚未进行正式教师/学生对照。

## 固定数据集离线提取

```bash
# 固定 uniform 参考采集数据；collect 模式不训练
.venv/bin/python -m rlharness train algorithm=best_of_kappa env=inverted_pendulum \
  algorithm.params.mode=collect train.total_env_steps=10000 \
  algorithm.params.dataset_path=/abs/data/inverted_pendulum.npz

# 预先固定部署档位，FQE + 条件生成；拟合过程不调用环境 step
.venv/bin/python -m rlharness train algorithm=best_of_kappa env=inverted_pendulum \
  algorithm.params.mode=offline \
  algorithm.params.dataset_path=/abs/data/inverted_pendulum.npz \
  algorithm.params.deploy_kappa=2 algorithm.params.selection=fixed
```

文件为不含 pickle 的 NPZ：`obs[N,O]`、`action[N,A]`、`reward[N]`、`next_obs[N,O]`、`terminated[N]`、`truncated[N]`、整数 `trajectory_id[N]`、整数 `policy_version[N]`，以及标量字符串 `env_id`、`action_coordinates="normalized"`。动作必须是环境线性归一化后的 `[-1,1]`，不能直接存物理动作。

按 trajectory ID 固定划分训练/验证，至少两个轨迹；离线归一化统计只使用训练部分。数据集可由其他行为策略生成，但本版被评估的参考明确为 uniform，或用 `reference_checkpoint=/abs/reference.pt` 指定的本算法已部署策略，需要数据覆盖其动作支持；不会把数据集自动当作可查询的参考分布。

离线模型拟合和部署 κ 预先确定后，才做最终冻结环境评测，单独记录 `test_eval_steps`。保存的训练检查点内含恢复所需数据、Actor 归一化及已部署参考，推理不依赖原 NPZ 仍在原位置。

原生 PPO 参考可通过 `algorithm.params.reference_ppo_artifact=/abs/artifact` 指定，并用 `algorithm.params.exploration_fraction=0` 保持原分布。它与 `reference_checkpoint` 互斥；旧 `pgofp.prior_artifact.v1` 的内容哈希继续验证，不改写原文件。固定数据实验的排序门禁由第二阶段实验入口执行，通用 runner 的短训练冒烟不代表该科学验收已通过。

## 在线预算、选择与恢复

`train.total_env_steps` 是**采集 + 自适应选档评估**的总预算；最终固定测试评估另计 `test_eval_steps`。选择评估会按剩余预算公平地限制所有候选和旧参考的单回合步数；不足以覆盖一组配对评估时保留旧参考。报告会保存评估 cap 与实际步数，短 cap 结果不能视为完整回报结论。

```bash
# 自适应选档与理想偏移预算；同一组 seeds 对照旧策略
.venv/bin/python -m rlharness train algorithm=best_of_kappa env=toy \
  train.total_env_steps=10000 algorithm.params.selection=adaptive \
  algorithm.params.selection_episodes=10 algorithm.params.kl_budget=0.7
```

`d(κ)=log κ-1+1/κ` 是理想连续评分目标的 KL（并列时为动作 KL 上界），不是生成模型真实 KL，也不是回报提升保证。

梯度预算由 `algorithm.params.critic_steps` / `actor_steps` 指定，按 `collection_steps` 分轮；本 runner 不使用 off-policy 的 `learning_starts` / `utd_ratio` 调度。每轮保存检查点和部署参考，最终做固定测试评估，不使用通用的 `eval.interval` / `checkpoint.interval`。

恢复使用相同配置加 `resume=/abs/run resume_mode=episode_restart`，可增加 `train.total_env_steps`。保留数据版本、参考、优化器、归一化与 RNG；未完成的拟合轮会在保存的参考下继续重做阶段。`weights_only` 重置预算与更新计数，保留策略权重和参考。`exact_resume` 明确不支持。

## 产物与验证

- 通用：resolved config、manifest、metrics/events JSONL、最终评估 CSV、带 SHA256 的 last/final/best 检查点。
- `rounds/round_XXXX.json`：参考版本及 κ、样本池、数据版本、FQE holdout MSE、并列比例、候选分散度、评分跨度、边界裁剪、每档评分 CDF 误差、动作边缘 W1、生成动作分散度、NFE、配对选档证据。
- `rounds/round_XXXX/checkpoints/policy.pt`：该轮实际部署参考的轻量快照，可作为后续 `reference_checkpoint`。
- 在线分布诊断使用独立参考池估计 CDF；样本较少，是诊断指标，不应用解析任务 0.05 阈值判定。

```bash
# 解析任务：默认训练档 1/2/4/8/16，未见档 3.5/6/12，每档 4096 样本
.venv/bin/python scripts/validate_best_of_kappa.py --steps 6000
# --require-fit 会在模型未达 0.05 诊断线时返回失败，不把未达标记为通过

# toy + MuJoCo，collect / offline / online / adaptive / 跨进程条件评估
.venv/bin/python scripts/verify_best_of_kappa.py --include-mujoco
.venv/bin/python -m pytest tests/unit/test_best_of_kappa.py tests/integration/test_best_of_kappa_workflow.py
```

解析工具同时测评分 KS、动作 KS、两侧模式质量、均分及理论值，并报告 batch=1 推理 p50/p95 和 Critic 误差压力测试。训练 loss 和平均评分都不能替代动作分布验收。实际结果及尚未达标的部分见 [验证记录](best_of_kappa_validation.md)。
