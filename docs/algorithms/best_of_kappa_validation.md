# Best-of-κ 实现验证（2026-12-02）

> 后续条件配对及单步蒸馏结果见 [条件配对进展](kappa_transport.md)。本页保留对应阶段的原始记录。

当前状态：采样器和软件流程通过验证；条件生成器尚未全面达到设计文档建议的 0.05 解析分布误差线。单步 MeanFlow 的高 κ 误差仍然明显。

## 实现与回归

- 使用当前 `.venv`，没有新增依赖。算法、配置与统一 train/evaluate 已接入。
- 非 slow 主回归：**229 passed，2 deselected，0 failed**；最后增加直接教师评估和快照元数据后，**22 项定向复核全部通过**。
- 日志：[主回归](../../outputs/validation/best_of_kappa_implementation/regression.log)、[最终复核](../../outputs/validation/best_of_kappa_implementation/final_focused.log)。
- 定向测试覆盖：精确整数前缀、实数经验分位、并列不偏置、解析 CDF、梯度隔离、真实终止/截断 FQE、实际部署快照、配对选择、预算计数、数据轨迹划分、两种生成器、离线数据文件移走后的检查点推理、恢复及直接教师。
- Ruff F/E9、Python 编译（排除 macOS `._*` 文件）、`git diff --check` 检查。

## 跨进程 RL 流程

执行 `scripts/verify_best_of_kappa.py --include-mujoco`：toy 与真实 InvertedPendulum-v5，各运行 collect、离线 FM、在线 FM、离线 MeanFlow、在线 MeanFlow，另有 toy 自适应选择，共 11 组。
每个学习模型均完成实际更新、检查点保存、新进程恢复、实际部署策略评估、未见 κ=3.5 生成评估及直接 Best-of-4 教师评估。
离线拟合的训练环境步数为 0，最终固定环境测试单独计数；在线每组总预算为 64 步；toy 自适应组包含 32 采集步和 32 选档评估步。
完整路径、日志及计数见 [workflow summary](../../outputs/validation/best_of_kappa_workflow_final/summary.json)。这些短预算只验证流程。

## 解析分布验收

单状态动作 [-2,2]，uniform 参考，真实评分 `1-abs(abs(a)-1)`。训练档 1/2/4/8/16，未见档 3.5/6/12。当前公平对照每个模型 6,000 次更新、每档 4,096 个独立生成样本；使用相同候选/标签 RNG，另设模型噪声 RNG，保证两种模型共享每步教师标签。

教师采样器所有档位的评分 KS、动作 KS 和右侧概率质量误差均通过 0.05 诊断线；生成器的逐档结果如下。

| κ | 训练档 | FM 评分 KS | FM 动作 KS | MeanFlow 评分 KS | MeanFlow 动作 KS |
|---:|:---:|---:|---:|---:|---:|
| 1 | 是 | 0.046 | 0.038 | 0.060 | 0.065 |
| 2 | 是 | 0.030 | 0.034 | 0.170 | 0.049 |
| 3.5 | 否 | 0.031 | 0.035 | 0.326 | 0.123 |
| 4 | 是 | 0.025 | 0.039 | 0.362 | 0.150 |
| 6 | 否 | 0.054 | 0.032 | 0.483 | 0.203 |
| 8 | 是 | 0.063 | 0.042 | 0.552 | 0.240 |
| 12 | 否 | 0.143 | 0.064 | 0.669 | 0.298 |
| 16 | 是 | 0.201 | 0.077 | 0.727 | 0.344 |

![分布误差](../../outputs/validation/best_of_kappa_analytic_shared/distribution_errors.png)

原始结果、模式质量、推理 NFE、batch=1 时延与 Critic 局部偏差压力测试见 [analytic summary](../../outputs/validation/best_of_kappa_analytic_shared/summary.json)。

两个模型在本次全档判定中均为 `fit_passed=false`。没有放宽 0.05 阈值；`--require-fit` 会在这些结果下返回非零。

## 进一步诊断

保留了早期 6k 对照、FM 追加 24k/40k、MeanFlow 追加 24k/60k，以及对角监督比例 0.25 的 40k 诊断。早期试验共用模型噪声与标签 RNG，跨模型标签仅同分布，不能当作严格共享标签对照；重放这些早期配置需使用 `--legacy-shared-rng`。
这些工程试验仍没有全面通过分布误差线。较长训练下 MeanFlow 的高档误差虽有下降，仍不能据此认定单步模型已复现理想目标。增加训练次数没有稳定解决尾部分布误差。
试验分别位于 `outputs/validation/best_of_kappa_{analytic,mf_refinement,mf_long,mf_diag25,fm_refinement,fm_final}/`。

## 边界

实现中的理想 KL 只约束理论筛选目标，不是实际生成器 KL。FQE 排序和生成分布失配必须分别验证。当前状态不支持收敛、回报提升、跨任务优势或单步分布准确性的结论。
后续应围绕高 κ 时间端点拟合、JVP 训练方差和条件响应排查；保留直接教师对照，先确认目标拟合，再做正式控制性能比较。
