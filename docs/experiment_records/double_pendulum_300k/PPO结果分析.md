# PPO 300k 子集：agent 接续记录

2026-11-19 离线审计。用户已从服务器同步，当前 Git HEAD=89fb80d，原始运行 provenance=87804eb、dirty=true。本地没有启动训练。此前性能短测相关未提交文件与本次分析独立，未修改它们。

## 范围与入口

- 原始目录：`outputs/experiments/double_pendulum_prior_beta_300k_v1`。
- manifest snapshot：`2026-11-19T10:46:38Z`，whole suite counts=completed6/failed3/running3/planned6。
- PPO矩阵九个run已全部结束；MPC未完成，且存在多个尝试目录，禁止仅glob全部run后当独立seed聚合。应按manifest.run_key与实际run_dir映射。
- 人读报告：[实验总结](../../experiment_reports/double_pendulum_300k_ppo/实验总结.md)，含三图。
- 复算脚本：[summarize_double_pendulum_300k_ppo.py](../../../scripts/summarize_double_pendulum_300k_ppo.py)，只读原始数据，不加载checkpoint、不训练、不联网。
- 导出：`outputs/analysis/double_pendulum_300k_ppo/{analysis.json,per_run.csv,groups.csv,evaluation_points.csv,nonoverlapping_windows.csv}`。

## 核心读数

主分数为随机执行十回合；下表±为训练seed样本SD（n=3）。

| β | 300k终点 | 250k–300k六点末段 | 10k–300k归一化AUC |
|---|---:|---:|---:|
| 0 | 1312.8811±1508.1059 | 2017.3522±2050.9636 | 1548.2750±864.3663 |
| 0.5 | 2989.2762±3165.5412 | 3042.9161±1785.9991 | 2511.9015±543.3773 |
| 1 | 无，3/3数值失败 | 无 | 无 |

冻结PPO原生随机基线8433.0727、十回合SD2780.4945；确定性8433.1239。十回合中seed10003约91.6/11步，其余约9360/1000步。相同环境seed反复评估不构成独立实验。所有Flow seed共用prior seed100，实际1001472步，完整hash仍为5e9e89068316fda9691be6aecb056bc006055d01dfba76af5c184016b227014b。

| β | seed0终点 | seed1终点 | seed2终点 |
|---|---:|---:|---:|
| 0 | 476.7698 | 3053.8395 | 408.0339 |
| .5 | 1428.9874 | 906.7687 | 6632.0724 |

β.5三seed AUC全部优于β0，终点仅2/3胜出。β.5在30k/100k/300k的组均值为487.10/7910.06/2989.28，非单调改善、非稳定平台；β0也波动显著。不能再用“300k一定是更好的最终性能”或“30k不足是唯一原因”描述本任务。100k峰值为事后观察，不当作预先确定停止点或held-out best性能。

## 失败与恢复

- β1 s0/s1/s2分别14403/14628/9930步失败，numerical_failure.error均为`non-finite values in critic loss`；前两者10k评估21.8915/56.5008，第三个未达第一次评估。
- 三个numerical_failure JSON与旧30k对应seed逐字段相同，已有eval点相同；不能视为新增三独立seed。
- β0三seed无resume；β.5各有两次episode_restart，s0/s1为150000与150001，s2为140000与140001，原事件保存在analysis.json。
- 日志恢复时的丢弃副本保留在原run目录，不混入当前metrics主序列。parent_run_id=None不等于从未中断。
- β.5 s0/s1的100k→110k回落早于resume；仍要注明后段比较有恢复混杂。Runner wall_time不作为完整run耗时。

## 聚合与审计约束

1. 从manifest选axes.prior=ppo，要求九个唯一(beta,seed)。用run_dir basename定位本地路径，不直接打开服务器绝对路径。
2. JSONL同step eval取最后一条，完成run应有30个唯一评估点；300k周期+最终额外评估不可重复计权。先seed内汇总，再seed间样本SD；不混用episode SD、SEM或CI。
3. 六个成功run：final JSONL = manifest.summary.final_eval = evaluation/summary.json = episodes.csv最后十个300k回合均值。各tail/AUC与服务器summary_seed_level.csv一致。
4. tail为250k–300k含端点六点，与服务器final_tail_return一致；不是300k终点。报告另用非重叠窗口(lo,hi]，不要混淆。
5. β1终点/tail/AUC用null，不能用10k最后评估替代或补零；组表明确0完成/3失败。
6. 每run记录PPO controller版本一致，registry完整hash与实际步数一致。没有重新逐事件解析TensorBoard，只确认原始文件随记录存在。
7. 代表动作五回合与随机十回合分开。GaussianMixtureSource.representative取最高权分量均值；β.5平权选前置高斯，latent=0，不能解释成PPO确定动作或混合分布期望动作。
8. 与旧30k的配对seed首次周期评估完全相同；旧30k额外final评估有不同随机采样，因此旧报告最后30k与新周期30k可不同。配置flatten逐字段差异仅budget、output/run_name/tags、logging项目/组和resume路径；具体差异导出在analysis.json各run内。不能把额外final差异当成前缀训练不复现。

## 下一步与边界

当前优先验证随机执行鲁棒性、Critic target/熵密度近似、权重集中以及β1首个非有限值来源；诊断图ESS接近2、Critic loss数千只是线索，不是因果定位。本结果没有直接要求改奖励，也没有评估并发优化的效果。

本地无本批Flow checkpoint/replay，不能声称重评策略/录像/权重审计。整套MPC/PPO矩阵未结束，无最终整批verification.json。未调用总记录生成器、未给部分批次强行分配完成编号；等MPC全部结束，再增加专门去重/分状态的总记录导出逻辑，避免通用扫描重复尝试目录。

主曲线另复制为`实验结果图/InvertedDoublePendulum-v5_PPO_300k.png`，旧30k图不变。全程只添加分析产物和文档，未修改训练超参数、原始实验输出或冻结先验。
