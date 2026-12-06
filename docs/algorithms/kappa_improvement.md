# MeanFlow 配方改进与定位实验（2026-12-02）

> 后续条件配对及单步蒸馏结果见 [条件配对进展](kappa_transport.md)。本页保留对应阶段的原始记录。

已落实训练开关、独立验证选择、单档定位和配对复核。当前结果没有确认一套稳定优于原配方的配置，默认配置保持不变，0.05 验收线保持不变。

## 改动

- 可配置逐样本自适应损失 `loss_power/loss_epsilon`，分母停止梯度，同时记录原始 MSE。
- 可配置 uniform/logit-normal 时间采样、对角比例、`(r,t)` / `(t,t-r)` 时间编码，以及直接时间坐标诊断。JVP 始终保持 r 固定。
- 可配置 EMA；部署、条件评估和归一化快照使用相同的选定权重，检查点保留在线权重、EMA 和优化器。旧检查点缺少这些字段时按原行为恢复。
- 实验中 raw/EMA、检查点只按验证集选择；最终测试噪声独立，训练标签与模型噪声使用分开的 RNG。
- 新增两个配置：`experiment=kappa_adaptive_loss` 是初筛候选；`experiment=kappa_paper_recipe` 是官方训练细节对照。它们都不等同于已验证的推荐默认。

官方实现参考：[MeanFlow meanflow.py](https://github.com/Gsunshine/meanflow/blob/main/meanflow.py)、[default.py](https://github.com/Gsunshine/meanflow/blob/main/configs/default.py)。75% 对角比例对应官方的 25% 非对角样本；图像实验配方不自动适用于动作任务。

## 第一阶段：8 组受控筛选

`loss_power∈{0,1}` × 时间采样 `{uniform,logit_normal}` × 对角比例 `{0.5,0.75}`。每组 seed=11、10,000 次更新、每步 320 个训练对；各组教师标签流相同。每 2,000 步评估 raw/EMA，按验证误差选择。
每档验证及最终测试均 4,096 样本；验证/测试 RNG 独立。误差为所有评估档位中评分 KS、动作 KS、模式概率误差的最大值。

| 配方 | 验证误差 | 独立测试误差 |
|---|---:|---:|
| p1_uniform_diag0.5 | 0.218 | 0.224 |
| p1_uniform_diag0.75 | 0.322 | 0.307 |
| p0_uniform_diag0.75 | 0.436 | 0.432 |
| p0_uniform_diag0.5 | 0.551 | 0.565 |
| p1_logit_normal_diag0.5 | 0.595 | 0.584 |
| p1_logit_normal_diag0.75 | 0.629 | 0.632 |
| p0_logit_normal_diag0.5 | 0.664 | 0.654 |
| p0_logit_normal_diag0.75 | 0.714 | 0.712 |

原始配方的测试误差为 0.565，初筛最优为 0.224。这个单 seed、10k 结果没有被直接推广为默认。

## 第二阶段：同预算、3 seed 配对复核

对初筛前两名及原始 MSE 基线，均使用 20,000 次更新、每步 320 对、相同初始化 seed 和标签流，比较独立测试结果。

| Seed | 原始 MSE | 自适应损失、对角 0.5 | 自适应损失、对角 0.75 |
|---:|---:|---:|---:|
| 17 | 0.182 | 0.278 | 0.308 |
| 29 | 0.177 | 0.196 | 0.245 |
| 43 | 0.339 | 0.228 | 0.228 |
| 均值 | 0.233 | 0.234 | 0.260 |

自适应损失在一个 seed 更好、两个 seed 更差，平均误差基本相同。当前证据不足以替换原配方；3 个 seed 也不足以宣称某种配方普遍无效。

## 第三阶段：定位单档与共享条件

使用初筛最优配方，每种 20k 更新，匹配每步训练对数。单档只评估本档，共享模型评估训练及未见档，故不能把单档和共享的最大值直接当作相同指标排名。

| 实验 | 独立测试误差 |
|---|---:|
| single2 | 0.100 |
| single16 | 0.199 |
| shared | 0.192 |
| time_interval | 0.353 |
| 时间区间编码 + 原始时间坐标（10k） | 0.312 |

两个单档均未达到 0.05。当前证据不支持把主要瓶颈归因于共享 κ 编码，因此没有增加未经定位支持的 κ MLP/FiLM。优先关注时间场拟合及 MeanFlow 自举优化。

## 多步教师前置检查

相同网络的 FM 教师训练 20k，按验证选择后，验证最大误差 0.113、独立测试最大误差 0.133，仍未通过 0.05。

按照先让教师达标再做单步蒸馏的顺序，没有启动生产算法的教师蒸馏替换，也没有扩大 RL 预算。当前不能声称真实控制性能改善。

## 软件检查与复现

非 slow 回归：240 passed、2 deselected、无失败；定向复核 29 passed。新增配方覆盖梯度权重、时间比例、时间编码 JVP、EMA 恢复和验证/测试隔离；另用新配置执行 toy 与 MuJoCo 的新进程训练/恢复/评估。
旧版检查点已手动加载并评估。源码通过 Ruff F/E9、编译和 `git diff --check`。

```bash
.venv/bin/python scripts/improve_best_of_kappa.py --phase all
# 也可依次运行 screen / diagnose / confirm / baseline / endpoint / teacher

# 使用初筛候选作新实验；不代表已验证优于原始配方
.venv/bin/python -m rlharness train algorithm=best_of_kappa env=toy experiment=kappa_adaptive_loss
```

全部数值：[results.json](../../outputs/validation/kappa_improvement/results.json)；逐试验目录包含 best.pt、summary.json、验证曲线和独立测试指标。采样器没有修改。
