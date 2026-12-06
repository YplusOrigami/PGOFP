# 第二阶段：固定 PPO 参考的离线 MuJoCo 开发验证

已完成接口实现、5k 数据冒烟、双摆单开发种子的首轮四组 FQE 试验，以及后续状态裁剪单变量对照。**当前评分器未达到预先设定的排序门槛，未启动双摆正式 FM/学生训练，也未运行三个独立完整管线。** 第一阶段的解析蒸馏通过结论保持原样；它不能替代这里的动态价值学习验证。

## 实现与兼容

- 旧 `pgofp.prior_artifact.v1` 与新格式均可加载，继续检查原文件内容哈希、环境与维度。没有重写源 artifact 或替换其原生 log-std。
- 新增 `PPOReference`：原生 tanh-Gaussian 采样，保留 PPO 自己的观测归一化，支持独立随机数流。参考快照包含网络、归一化和配置；原 artifact 不在原位置时仍可恢复推理。
- Best-of-κ runner 支持 `algorithm.params.reference_ppo_artifact=/abs/artifact`，与 `reference_checkpoint` 互斥。采集、FQE 下一动作、直接教师与恢复使用同一个冻结参考。
- 标量动作的教师导数扩展到高维观测。噪声、状态、logκ 三组损失等权，状态组内部平均，避免状态维数稀释其他监督。多维动作仍明确拒绝，尚未把 Reacher 当作已支持的正式实验。
- 数据按完整轨迹分成训练/验证/封存测试三部分；Q/FM 使用训练部分拟合的归一化，PPO 继续用自身统计。完整 MuJoCo integration state 与环境 RNG 另存于固定 NPZ，MC 不从经过裁剪的观测反推物理状态。

## 本轮固定配置和数据

主任务为 `InvertedDoublePendulum-v5`，9 维观测、1 维动作，开发 seed=17。参考是现有 seed100 PPO 的 `stage_500000`，不额外添加均匀探索。它仅是一个冻结参考，不代表本轮新训练了三个 PPO。

新校准使用独立的30个环境初始种子：开发参考平均回报 8168.26，强参考 `stage_250000` 为 8466.80，随机策略为 55.05。历史 artifact 校准与这批新种子不同，不混合求均值。

固定数据实际 **50,343 条转移、60 条完整轨迹**，48/6/6 条轨迹用于训练/验证/封存测试，训练部分 41,230 条转移。动作以归一化 `[-1,1]` 存储。未用封存测试轨迹做训练、归一化或参数选择。

FQE 评估固定参考 μ：γ=0.99、目标更新 τ=0.005、下一动作样本数8、batch=256、双 Q 各两层256，原奖励不变。下一状态按 μ 求平均，不取最优动作。当前沿用仓库的双 Q 最小值保守目标和评分，属于需要实测校准的变体。

## FQE 门槛与结果

门槛提前固定为：可靠动作对排序准确率至少70%，可判定动作对覆盖至少10%。可靠性用同状态、同后续随机数的配对 MC 差值及95% Student-t区间判断；同时报告覆盖，避免只保留容易区分的动作。

验证探针包含16个验证状态，其中一半来自临近实际终止的状态，一半为均匀状态；每状态8个 PPO 候选，每动作8次分支 rollout。第一动作固定，其后始终执行原参考 μ。基础时域500步，前四个临终探针另延长到1000；真实 terminated 停止，TimeLimit不作为物理终止。共实际推进模拟器 **258,856 步**。四组复用相同探针，没有针对某组重新抽取。

| 试验 | 实际梯度更新 | 按验证 Bellman 残差选择的步数 | 可靠排序准确率 | MC价值RMSE |
|---|---:|---:|---:|---:|
| 原始动作输入，LR=3e-4 | 50,000 | 10,000 | 41.88% | 405.81 |
| 原始动作输入，LR=1e-4 | 50,000 | 15,000 | 38.75% | 327.49 |
| PPO latent残差输入，LR=1e-4 | 50,000 | 15,000 | 63.75% | 329.90 |
| 残差输入 + LayerNorm，LR=1e-4 | 50,000 | 35,000 | **64.69%** | **125.11** |

四组均有320/448个可靠动作对（71.43%覆盖），均未达到准确率门槛。没有生成 `qualified.pt`；正式 Actor 入口会拒绝继续训练。

原始动作输入长训后验证残差发散。标准化 PPO latent 残差 `(atanh(a)-μ_PPO(s))/σ_PPO(s)` 改善了动作差异的可学习性；LayerNorm显著改善了稳定性，但没有解决排序准确率。各修改只改变网络输入/结构，没有改变奖励、参考、固定数据或 Bellman 目标。残差输入裁剪到±10，actor和动作执行坐标不变。

固定50k终点也作诊断，没有事后用终点替代失败的最小残差检查点。LayerNorm组50k的价值RMSE降到57.87，但排序仍为62.81%，说明较好的值回归不等于更可靠的动作排序。

## 后续对照：仅取消 critic 状态裁剪

本轮在训练前另存协议 `observation_clip_ablation/preregistered.json`，仅训练一个新配置 `fqe_residual_ln_unclipped`。保留原 LayerNorm＋PPO动作残差网络、LR=1e-4、50,000次更新、初始化/批次/参考采样随机种子、训练集均值与标准差；仅把 critic 标准化后的裁剪从±10改为不裁剪。**PPO自己的归一化与裁剪仍然冻结不变**，奖励、Bellman算子、参考分布和缓存MC探针不变。原模型、数据和报告副本均保留，并按哈希核对。

训练状态中63/41,230条触及原裁剪边界，下一状态中70条；对应最大标准化分量分别为104.16和159.45。这里只读取训练/验证部分作诊断，没有打开封存测试作评估或选择。

| 指标 | 原裁剪±10 | 取消critic裁剪 |
|---|---:|---:|
| 实际更新数 | 50,000 | 50,000 |
| Bellman残差选择的检查点 | 35,000 | 35,000 |
| 最小验证Bellman MSE | 18.7258 | 18.0621 |
| 可靠动作对排序准确率 | 64.6875% | **55.6250%** |
| 可靠动作对覆盖 | 71.4286% | 71.4286% |
| MC价值RMSE | 125.1099 | 123.8810 |
| 最大已选动作MC遗憾 | 13.8770 | 13.8770 |
| 是否通过70%排序门槛 | 否 | 否 |

排序下降9.0625个百分点。距实际跌倒6步的探针39336仍然16个可靠动作对全部排反，动作MC遗憾仍为13.8770。固定50k终点的排序仅44.6875%，也没有事后替换检查点。

**单独取消裁剪未解决问题，保留原裁剪配置。** 这只是一个开发种子上的受控负结果，不能据此证明裁剪在所有设置下都无影响，或证明失败状态覆盖不足是唯一根因。本轮没有新增采集、MC分支或闭环回合，新增模拟器交互为0；未放行正式FM/学生训练。

比较脚本会复核预登记输入与源码哈希、训练集归一化统计、PPO归一化、验证探针所属划分，并重新计算两组排序。结果见 [comparison.json](../../outputs/validation/kappa_mujoco_phase2/pilot17/observation_clip_ablation/comparison.json)。新增检查覆盖裁剪导致的状态区分丢失、PPO采样不变、不裁剪检查点恢复、恢复时拒绝更改裁剪模式，以及断点训练与连续训练逐参数一致。最新非slow回归 **308项通过、2项排除**；日志保存在该对照目录的 `checks/regression.log`。

## 闭环诊断与局限

对未合格评分器也单独做了直接 Best-of-4 **诊断评估**，不因此放行训练。20个配对验证环境种子上的原参考回报为7109.85：

| 评分器 | 直接教师回报 | 相对参考的配对增益 | 回合 bootstrap 95%区间 |
|---|---:|---:|---:|
| 原始动作，3e-4 | 8459.02 | +1349.17 | [12.48,2705.07] |
| 原始动作，1e-4 | 8012.21 | +902.36 | [5.12,2236.33] |
| 残差输入 | 8008.50 | +898.65 | [2.36,2232.62] |
| 残差 + LayerNorm | 8006.37 | +896.52 | [3.10,2230.40] |

这里有正向回报迹象，但只有一个开发管线和同一批20个验证种子，不能当作三个独立实验或最终测试结论。回合CI不能替代跨训练种子的不确定性。探针特意包含更多临近失败状态，其排序准确率也不是按原策略访问频率加权的全局指标。

![排序门槛与闭环验证增益](../../outputs/validation/kappa_mujoco_phase2/pilot17/development_summary.png)

训练数据只有 **7 条真实终止转移**，而验证探针约 **14.58% 的观测分量触及归一化裁剪边界**，普通验证转移只有约0.087%。这提示稀少失败状态的覆盖与状态表示需要对照；尚未证明它们是唯一根因。一个距实际跌倒6步的验证状态上，LayerNorm评分器选中了 MC 较差动作，估计遗憾约13.88，因此问题不全是微小近似并列。

额外对两个健康探针做1000步重放：前500步的全部回报与原缓存逐值一致；延长部分平均增加约6.109折扣回报，但候选间尾部差异小于2e-9，56个动作对均未改变排序。该复核支持这两个探针的长时域稳定性，不代表全部16个状态都重做了更长时域。

固定数据下取消 critic 状态裁剪的对照已完成，结果如上。下一轮应单独增加临近失败状态的数据覆盖，并保持被评估参考 μ 不变，检验覆盖不足这一尚未证实的解释。新的采集和参数修改应另建数据版本与协议，当前封存测试仍保持未使用。不会把门槛降到64.7%来宣称通过。

## 冒烟与预算

`InvertedPendulum-v5` 冒烟实际采集5000条转移、25条分段轨迹（每段上限200，按truncated处理）；FQE500次更新、FM500次更新，两个学生各50次预训练加200次更新。已实际保存/加载并评估 FM、端点学生和导数学生。评估每策略仅2回合、最多50步，因此只验证接口、有限梯度与恢复，不作性能结论。

主开发阶段环境步数分开记账：数据50,343，参考校准53,633，基础MC诊断258,856，额外尾部诊断128,000，直接策略验证84,644。所有离线梯度训练的环境步数为0；上述诊断仍然消耗模拟器交互，所以这是**离线训练＋仿真辅助验证**，不是只花50k总交互的纯离线实验。已有 PPO 预训练预算在 reference manifest 中单列，不作为本轮新采集；同训练轨迹的不同阶段检查点不累加成独立预训练。

正式双摆 FM、学生及时间JVP目标对照未启动；正式独立三种子实验与封存测试尚未运行。

## 复现与产物

主目录为 `outputs/validation/kappa_mujoco_phase2/`，`smoke/` 与 `pilot17/` 各有 protocol、参考快照、数据、检查点、进度与 results。后者的 `development_amendments.json` 记录逐项对照；各个失败配置保持原样。

```bash
# 在新目录重做5k接口冒烟；现有目录会复用已冻结的输入与已完成结果
.venv/bin/python scripts/run_kappa_mujoco_phase2.py \
  --root outputs/validation/kappa_mujoco_phase2/smoke --smoke --stage all

# 双摆开发数据及校准
.venv/bin/python scripts/run_kappa_mujoco_phase2.py --stage prepare
# 原始配置，固定数据训练至50k；已有last检查点会继续恢复
.venv/bin/python scripts/run_kappa_mujoco_phase2.py --stage fqe --steps 50000
.venv/bin/python scripts/run_kappa_mujoco_phase2.py --stage qualify
# 降学习率对照
.venv/bin/python scripts/run_kappa_mujoco_phase2.py --stage fqe --trial fqe_lr1e4 --lr .0001 --steps 50000
.venv/bin/python scripts/run_kappa_mujoco_phase2.py --stage qualify --trial fqe_lr1e4
# 残差表示 + LayerNorm；不加 --layer-norm 即为残差表示对照
.venv/bin/python scripts/run_kappa_mujoco_phase2.py --stage fqe --trial fqe_residual_ln \
  --lr .0001 --action-features ppo_residual --layer-norm --steps 50000
.venv/bin/python scripts/run_kappa_mujoco_phase2.py --stage qualify --trial fqe_residual_ln
# 后续单变量对照：只取消critic观测裁剪，PPO与训练集统计不变
.venv/bin/python scripts/run_kappa_mujoco_phase2.py --stage fqe \
  --trial fqe_residual_ln_unclipped --lr .0001 --action-features ppo_residual \
  --layer-norm --critic-observation-clip none --steps 50000
.venv/bin/python scripts/run_kappa_mujoco_phase2.py --stage qualify --trial fqe_residual_ln_unclipped
.venv/bin/python scripts/check_kappa_fqe_clipping.py
# 直接教师仅作诊断；未合格评分器需要显式 --diagnostic
.venv/bin/python scripts/run_kappa_mujoco_phase2.py --stage direct --trial fqe_residual_ln --diagnostic
# 当前预期拒绝正式训练并返回2，不创建双摆FM或学生检查点
.venv/bin/python scripts/run_kappa_mujoco_phase2.py --stage actors
.venv/bin/python scripts/run_kappa_mujoco_phase2.py --stage report
.venv/bin/python scripts/plot_kappa_mujoco_phase2.py
```

原始结果见 [pilot17/results.json](../../outputs/validation/kappa_mujoco_phase2/pilot17/results.json)、[覆盖诊断](../../outputs/validation/kappa_mujoco_phase2/pilot17/coverage_diagnostics.json)、[smoke/results.json](../../outputs/validation/kappa_mujoco_phase2/smoke/results.json)。逐配置汇总另存 `fqe_trials.csv`。代码检查：非slow回归306项通过、2项排除；最终定向18项通过，日志在 `checks/`，包括旧格式兼容、PPO采样一致性、源文件缺失后的在线/离线检查点恢复、真实模拟器重放、高维导数与未合格教师守卫。模型/数据哈希、代码快照及拒绝绕过门槛的复核同目录保存。
