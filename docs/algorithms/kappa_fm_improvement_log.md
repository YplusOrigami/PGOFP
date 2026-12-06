# FM自主逐步改进记录

更新：2026-12-04T12:27:36.038779+08:00

目标：先让FM正确拟合已验证的直接Best-of-κ教师，再验证学生。封存测试保持未使用，验收阈值不变。

基线：原128³、logκ条件，20k更新，独立最坏KS=0.7425537；κ8训练状态KS中位数0.3716。

数值参考诊断：最坏KS=0.026489，说明标量目标可表示；它不代替FM验收。

标签语义核查：32个训练状态×4档κ，与独立网格教师对照最坏KS=0.031982；未发现标签定义错误。

网格分辨率核查：[{"points": 129, "worst_ks": 0.18505859375}, {"points": 513, "worst_ks": 0.08544921875}]；这是数值精度诊断，不是FM通过证据。

积分收敛核查：同一检查点与同一噪声，最差3个开发条件，32步对照128/512步；最大两样本KS=0.002441。完整结果保留在solver_convergence_diagnostic.json。

评分精度核查：同一候选、同一权重的float32/float64评分，最大动作/原评分CDF差=0.005981，未发现足以解释当前拟合误差的精度差异。

单条件过拟合核查：仅第一个训练状态、κ8，5k更新；独立同状态动作KS=0.017578、评分KS=0.024414。说明基本FM目标可学，不代表多条件教师合格。

## 本轮结果一览

| 步骤 | 改动 | 最坏KS | 通过 |
|---|---|---:|:---:|
| 基线 | 原状态条件FM | 0.742554 | 否 |
| step01_rich | 增加κ尺度和κ×状态条件项 | 0.787231 | 否 |
| step02_anchor | 加入κ=1恒等的结构约束 | 0.726685 | 否 |
| step03_endpoint | 增加同一经验量化标签的端点监督 | 0.822144 | 否 |
| step04_qcurve | 用冻结Q的动作评分形状作为教师条件 | 0.462769 | 否 |
| step05_soft_rank | 把Q曲线改为高斯概率加权软排名 | 0.227661 | 否 |
| step06_rank_resolution | 加密软排名积分并减小平滑温度 | 0.213989 | 否 |
| step07_density_fm | 用冻结标签密度加权FM速度场损失 | 0.248779 | 否 |
| step08_affine | 用Q排名估计的均值尺度预处理FM速度场 | 0.228027 | 否 |
| step09_capacity | 增加多条件FM网络容量 | 0.174927 | 否 |
| step10_capacity_longer | 延续256³模型，增加40k更新至累计60k | 0.222656 | 否 |
| step11_film | 分离条件编码与噪声时间主干 | 0.196533 | 否 |
| step13_rank_debias | 降低Q软排名的平滑偏差 | 0.302612 | 否 |

![开发分布误差](../../outputs/validation/kappa_mujoco_phase2/fm_improvements17/fm_improvements.png)

## step01_rich：增加κ尺度和κ×状态条件项

- 动机：原模型高κ训练状态也拟合不佳；先降低条件交互的学习负担。
- 固定条件：同一512状态/4096标签库、PPO、均值评分器、归一化、批次/噪声种子、LR与20k更新预算
- 配置：`{"name": "step01_rich", "obs_dim": 9, "hidden": [128, 128, 128], "feature_mode": "state", "kappa_features": "log_scale", "anchor": false, "steps": 20000, "lr": 0.0003, "check_every": 5000, "initialization_seed": 17017, "endpoint_weight": 0}`
- 选择与验收：8状态/1024样本选检查点；16状态/8192样本审计，全部动作/评分KS<0.05。
- 已完成更新：20000；最佳代理误差：0.689453。
- 独立审计最坏KS：**0.787231**；通过：**False**。
- 选择：10000步 ema；新增环境步：0。
- 结论：未通过，保留负结果，继续定位拟合问题。
- 协议/原始结果：`outputs/validation/kappa_mujoco_phase2/fm_improvements17/step01_rich`。

## step02_anchor：加入κ=1恒等的结构约束

- 动机：Best-of-1就是原PPO；在速度场上乘1-1/κ，严格保留该已知边界并避免不同κ互相干扰。
- 固定条件：同一512状态/4096标签库、PPO、均值评分器、归一化、批次/噪声种子、LR与20k更新预算
- 配置：`{"name": "step02_anchor", "obs_dim": 9, "hidden": [128, 128, 128], "feature_mode": "state", "kappa_features": "log_scale", "anchor": true, "steps": 20000, "lr": 0.0003, "check_every": 5000, "initialization_seed": 17017, "endpoint_weight": 0}`
- 选择与验收：8状态/1024样本选检查点；16状态/8192样本审计，全部动作/评分KS<0.05。
- 已完成更新：20000；最佳代理误差：0.728516。
- 独立审计最坏KS：**0.726685**；通过：**False**。
- 选择：5000步 raw；新增环境步：0。
- 结论：未通过，保留负结果，继续定位拟合问题。
- 协议/原始结果：`outputs/validation/kappa_mujoco_phase2/fm_improvements17/step02_anchor`。

## step03_endpoint：增加同一经验量化标签的端点监督

- 动机：速度场MSE下降没有转为CDF准确度；直接约束32步积分终点，使用训练标签密度权重对齐CDF误差。
- 固定条件：同一512状态/4096标签库、PPO、均值评分器、归一化、批次/噪声种子、LR与20k更新预算
- 配置：`{"name": "step03_endpoint", "obs_dim": 9, "hidden": [128, 128, 128], "feature_mode": "state", "kappa_features": "log_scale", "anchor": true, "steps": 20000, "lr": 0.0003, "check_every": 5000, "initialization_seed": 17017, "endpoint_weight": 1.0}`
- 选择与验收：8状态/1024样本选检查点；16状态/8192样本审计，全部动作/评分KS<0.05。
- 已完成更新：20000；最佳代理误差：0.723633。
- 独立审计最坏KS：**0.822144**；通过：**False**。
- 选择：15000步 raw；新增环境步：0。
- 结论：未通过，保留负结果，继续定位拟合问题。
- 协议/原始结果：`outputs/validation/kappa_mujoco_phase2/fm_improvements17/step03_endpoint`。

## step04_qcurve：用冻结Q的动作评分形状作为教师条件

- 动机：原始状态到动作排名变化复杂；让教师直接看到标准化残差网格上的评分曲线，免去重新学习评分器几何。
- 固定条件：同一512状态/4096标签库、PPO、均值评分器、归一化、批次/噪声种子、LR与20k更新预算
- 配置：`{"name": "step04_qcurve", "obs_dim": 9, "hidden": [128, 128, 128], "feature_mode": "q_curve", "kappa_features": "log_scale", "anchor": true, "steps": 20000, "lr": 0.0003, "check_every": 5000, "initialization_seed": 17017, "endpoint_weight": 1.0, "curve_points": 129}`
- 选择与验收：8状态/1024样本选检查点；16状态/8192样本审计，全部动作/评分KS<0.05。
- 已完成更新：20000；最佳代理误差：0.429688。
- 独立审计最坏KS：**0.462769**；通过：**False**。
- 选择：10000步 raw；新增环境步：0。
- 结论：未通过，保留负结果，继续定位拟合问题。
- 协议/原始结果：`outputs/validation/kappa_mujoco_phase2/fm_improvements17/step04_qcurve`。

## step05_soft_rank：把Q曲线改为高斯概率加权软排名

- 动机：Q的数值尾部范围可能掩盖高概率区域的细小顺序；软排名强调决定Best-of-κ的相对顺序，同时保留连续状态导数。
- 固定条件：同一512状态/4096标签库、PPO、均值评分器、归一化、批次/噪声种子、LR与20k更新预算
- 配置：`{"name": "step05_soft_rank", "obs_dim": 9, "hidden": [128, 128, 128], "feature_mode": "q_curve", "kappa_features": "log_scale", "anchor": true, "steps": 20000, "lr": 0.0003, "check_every": 5000, "initialization_seed": 17017, "endpoint_weight": 1.0, "curve_points": 129, "curve_transform": "soft_rank", "rank_temperature": 0.03}`
- 选择与验收：8状态/1024样本选检查点；16状态/8192样本审计，全部动作/评分KS<0.05。
- 已完成更新：20000；最佳代理误差：0.424805。
- 独立审计最坏KS：**0.227661**；通过：**False**。
- 选择：20000步 raw；新增环境步：0。
- 结论：未通过，保留负结果，继续定位拟合问题。
- 协议/原始结果：`outputs/validation/kappa_mujoco_phase2/fm_improvements17/step05_soft_rank`。

## step06_rank_resolution：加密软排名积分并减小平滑温度

- 动机：独立诊断发现129/513网格数值教师的最坏KS仍为0.185/0.085；改用2049个积分节点和0.003相对温度，129维查询特征与网络大小不变。
- 固定条件：同一512状态/4096标签库、PPO、均值评分器、归一化、批次/噪声种子、LR与20k更新预算
- 配置：`{"name": "step06_rank_resolution", "obs_dim": 9, "hidden": [128, 128, 128], "feature_mode": "q_curve", "kappa_features": "log_scale", "anchor": true, "steps": 20000, "lr": 0.0003, "check_every": 5000, "initialization_seed": 17017, "endpoint_weight": 1.0, "curve_points": 129, "curve_transform": "soft_rank", "rank_temperature": 0.003, "rank_points": 2049}`
- 选择与验收：8状态/1024样本选检查点；16状态/8192样本审计，全部动作/评分KS<0.05。
- 已完成更新：20000；最佳代理误差：0.399414。
- 独立审计最坏KS：**0.213989**；通过：**False**。
- 选择：20000步 raw；新增环境步：0。
- 结论：未通过，保留负结果，继续定位拟合问题。
- 协议/原始结果：`outputs/validation/kappa_mujoco_phase2/fm_improvements17/step06_rank_resolution`。

## step07_density_fm：用冻结标签密度加权FM速度场损失

- 动机：加密后最坏KS仅降到0.214；原速度场MSE与验收CDF不一致，把同一密度权重用于每个FM样本，集中学习高概率区域的细小位移。
- 固定条件：同一512状态/4096标签库、PPO、均值评分器、归一化、批次/噪声种子、LR与20k更新预算
- 配置：`{"name": "step07_density_fm", "obs_dim": 9, "hidden": [128, 128, 128], "feature_mode": "q_curve", "kappa_features": "log_scale", "anchor": true, "steps": 20000, "lr": 0.0003, "check_every": 5000, "initialization_seed": 17017, "endpoint_weight": 1.0, "curve_points": 129, "curve_transform": "soft_rank", "rank_temperature": 0.003, "rank_points": 2049, "density_weighted_fm": true}`
- 选择与验收：8状态/1024样本选检查点；16状态/8192样本审计，全部动作/评分KS<0.05。
- 已完成更新：20000；最佳代理误差：0.406250。
- 独立审计最坏KS：**0.248779**；通过：**False**。
- 选择：20000步 ema；新增环境步：0。
- 结论：未通过，保留负结果，继续定位拟合问题。
- 协议/原始结果：`outputs/validation/kappa_mujoco_phase2/fm_improvements17/step07_density_fm`。

## step08_affine：用Q排名估计的均值尺度预处理FM速度场

- 动机：密度加权未改善最坏KS（0.249）；回到step06目标，加入可微的Q排名矩估计与精确仿射位移场，让网络只学习标准化残差形状。原FM标签、积分和门槛不变。
- 固定条件：同一512状态/4096标签库、PPO、均值评分器、归一化、批次/噪声种子、LR与20k更新预算
- 配置：`{"name": "step08_affine", "obs_dim": 9, "hidden": [128, 128, 128], "feature_mode": "q_curve", "kappa_features": "log_scale", "anchor": true, "steps": 20000, "lr": 0.0003, "check_every": 5000, "initialization_seed": 17017, "endpoint_weight": 1.0, "curve_points": 129, "curve_transform": "soft_rank", "rank_temperature": 0.003, "rank_points": 2049, "affine_precondition": true, "comparison_parent": "step06_rank_resolution"}`
- 选择与验收：8状态/1024样本选检查点；16状态/8192样本审计，全部动作/评分KS<0.05。
- 已完成更新：20000；最佳代理误差：0.397461。
- 独立审计最坏KS：**0.228027**；通过：**False**。
- 选择：20000步 raw；新增环境步：0。
- 结论：未通过，保留负结果，继续定位拟合问题。
- 协议/原始结果：`outputs/validation/kappa_mujoco_phase2/fm_improvements17/step08_affine`。

## step09_capacity：增加多条件FM网络容量

- 动机：单一训练状态/κ8的新教师样本动作KS=0.0176、评分KS=0.0244，说明基本FM目标可学；step08仍为0.228，回到最佳step06，只把隐藏层128³增至256³，检查条件拟合容量。
- 固定条件：同一512状态/4096标签库、PPO、均值评分器、归一化、批次/噪声种子、LR与20k更新预算
- 配置：`{"name": "step09_capacity", "obs_dim": 9, "hidden": [256, 256, 256], "feature_mode": "q_curve", "kappa_features": "log_scale", "anchor": true, "steps": 20000, "lr": 0.0003, "check_every": 5000, "initialization_seed": 17017, "endpoint_weight": 1.0, "curve_points": 129, "curve_transform": "soft_rank", "rank_temperature": 0.003, "rank_points": 2049, "comparison_parent": "step06_rank_resolution"}`
- 选择与验收：8状态/1024样本选检查点；16状态/8192样本审计，全部动作/评分KS<0.05。
- 已完成更新：20000；最佳代理误差：0.390625。
- 独立审计最坏KS：**0.174927**；通过：**False**。
- 选择：20000步 raw；新增环境步：0。
- 结论：未通过，保留负结果，继续定位拟合问题。
- 协议/原始结果：`outputs/validation/kappa_mujoco_phase2/fm_improvements17/step09_capacity`。

## step10_capacity_longer：延续256³模型，增加40k更新至累计60k

- 动机：step09最坏KS降至0.1749，容量增加有收益；继续原模型以区分训练预算不足与表示限制，保留失败和最优历史检查点。
- 固定条件：step09相同标签、状态、评分器、网络、LR；完整继承模型/EMA/Adam/两路RNG；只增加40k更新
- 配置：`{"name": "step10_capacity_longer", "obs_dim": 9, "hidden": [256, 256, 256], "feature_mode": "q_curve", "kappa_features": "log_scale", "anchor": true, "steps": 60000, "lr": 0.0003, "check_every": 5000, "initialization_seed": 17017, "endpoint_weight": 1.0, "curve_points": 129, "curve_transform": "soft_rank", "rank_temperature": 0.003, "rank_points": 2049, "comparison_parent": "step09_capacity", "starting_step": 20000}`
- 选择与验收：8状态/1024样本选检查点；16状态/8192样本审计，全部动作/评分KS<0.05。
- 已完成更新：60000；最佳代理误差：0.366211。
- 独立审计最坏KS：**0.222656**；通过：**False**。
- 选择：25000步 raw；新增环境步：0。
- 结论：未通过，保留负结果，继续定位拟合问题。
- 协议/原始结果：`outputs/validation/kappa_mujoco_phase2/fm_improvements17/step10_capacity_longer`。

## step11_film：分离条件编码与噪声时间主干

- 动机：延长训练未优于step09；条件轴诊断更支持跨状态拟合问题。用FiLM调制128³噪声/时间主干，以164宽条件编码器匹配step09参数量至0.1%内，检查条件组织方式而不是继续增加容量。
- 固定条件：同一512状态/4096标签库、PPO、均值评分器、归一化、批次/噪声种子、LR与20k更新预算
- 配置：`{"name": "step11_film", "obs_dim": 9, "hidden": [128, 128, 128], "feature_mode": "q_curve", "kappa_features": "log_scale", "anchor": true, "steps": 20000, "lr": 0.0003, "check_every": 5000, "initialization_seed": 17017, "endpoint_weight": 1.0, "curve_points": 129, "curve_transform": "soft_rank", "rank_temperature": 0.003, "rank_points": 2049, "condition_arch": "film", "condition_hidden": 164, "comparison_parent": "step09_capacity", "parameter_matching_tolerance": 0.001}`
- 选择与验收：8状态/1024样本选检查点；16状态/8192样本审计，全部动作/评分KS<0.05。
- 已完成更新：20000；最佳代理误差：0.381836。
- 独立审计最坏KS：**0.196533**；通过：**False**。
- 选择：20000步 raw；新增环境步：0。
- 结论：未通过，保留负结果，继续定位拟合问题。
- 协议/原始结果：`outputs/validation/kappa_mujoco_phase2/fm_improvements17/step11_film`。

## step13_rank_debias：降低Q软排名的平滑偏差

- 动机：无训练网络的数值解码诊断中，129查询点的最坏KS从0.0527降至0.0322；回到最佳step09，仅把相对温度.003降至.0003，检验更准确的条件信息能否改善神经FM。
- 固定条件：同一512状态/4096标签库、PPO、均值评分器、归一化、批次/噪声种子、LR与20k更新预算
- 配置：`{"name": "step13_rank_debias", "obs_dim": 9, "hidden": [256, 256, 256], "feature_mode": "q_curve", "kappa_features": "log_scale", "anchor": true, "steps": 20000, "lr": 0.0003, "check_every": 5000, "initialization_seed": 17017, "endpoint_weight": 1.0, "curve_points": 129, "curve_transform": "soft_rank", "rank_temperature": 0.0003, "rank_points": 2049, "comparison_parent": "step09_capacity"}`
- 选择与验收：8状态/1024样本选检查点；16状态/8192样本审计，全部动作/评分KS<0.05。
- 已完成更新：20000；最佳代理误差：0.406250。
- 独立审计最坏KS：**0.302612**；通过：**False**。
- 选择：15000步 ema；新增环境步：0。
- 结论：未通过，保留负结果，继续定位拟合问题。
- 协议/原始结果：`outputs/validation/kappa_mujoco_phase2/fm_improvements17/step13_rank_debias`。


## 条件轴分拆诊断

每组固定5k更新、batch2048、128³与同一Q软排名特征，纯FM损失；复用训练标签。1状态组检查该训练状态，32状态组仅检查固定4个训练状态；均用新抽取的8192直接教师动作作比较。所有结果均为训练诊断，不替代正式门槛。

| 训练状态数 | 训练κ档数 | 已见κ最坏KS | 含未见κ最坏KS |
|---:|---:|---:|---:|
| 1 | 1 | 0.061768 | 0.061768 |
| 1 | 4 | 0.037109 | 0.037109 |
| 32 | 1 | 0.129395 | 0.129395 |
| 32 | 4 | 0.151001 | 0.151001 |

动机：在单条件可学后，分拆状态与κ变化，避免把所有失败都归因于κ输入。一个状态配四档κ可达0.0371，32状态组仍有明显误差，支持优先定位跨状态拟合；固定总预算也降低了每条件曝光，不能据此单独证明容量不足。

## 完整策略时延诊断

CPU单线程、单状态、κ4，15次预热后150次计时，包含PPO、Q条件编码、64次速度场求值和解码；有并发训练负载，因此只能作成本诊断。模型尚未合格，不能用下表声称部署收益。

| 策略 | 中位数(ms) | P95(ms) |
|---|---:|---:|
| native_ppo | 0.0398 | 0.0427 |
| direct_best4_mean | 0.2124 | 0.2408 |
| initial_fm_unqualified | 2.5894 | 2.7322 |
| capacity_fm_unqualified | 10.3018 | 12.1764 |

Q曲线条件改善了分布拟合，但增加了推理成本；只有后续学生去掉该评分编码成本并通过分布与闭环验证后，才能评价单步部署收益。

## 归档来源复核

原网格诊断记录了代码格式化前的源哈希；旧结果保存在diagnostic_archive，当前代码重跑后96个分布条件逐项完全一致。原临时标签核查缺少随机数配方，因此保留原记录，并用显式seed=48017在相同32个训练位置重新核查128个条件；最坏KS=0.033691，完整协议及源码在label_semantics_recheck。上述复核均未改动任何训练输入或历史模型。

## 工程修改及动机

- 新增独立实验驱动、输入与源代码快照、事件日志和统一汇总，保证每步原因与失败可追溯；保留历史基线。
- Q特征在训练时分块缓存以控制内存，输入求导时保留真实计算图；冻结编码器不参与EMA平均，避免评分器漂移。
- 完整保存模型、EMA、Adam与两路RNG，并用模拟中断测试逐项比较；增加训练预算时从新目录延续，避免重新初始化造成不公平比较。
- 统一报告分布门槛与真实推理成本，明确开发验证复用和未运行的学生/封存测试，防止把诊断误写成算法通过。

## 本轮继续：11—14步与方法边界

11：FiLM分离条件与噪声/时间，207,193参数对照207,361，相差0.08%；最坏KS=0.196533，未改善原最佳。

12：单步单调量化流，参数近似匹配但改为密度加权端点训练；最坏KS=0.298340。这是独立生成模型对照，不是FM或时间JVP MeanFlow；详见[量化流报告](kappa_quantile_control.md)。

量化流训练状态的CDF重建诊断：

| κ | 中位KS | P95 | 最坏KS |
|---:|---:|---:|---:|
| 1 | 0.013173 | 0.021234 | 0.029935 |
| 2 | 0.027584 | 0.052868 | 0.096251 |
| 4 | 0.037096 | 0.061039 | 0.099972 |
| 8 | 0.049885 | 0.078813 | 0.113194 |

这同时显示训练拟合误差与验证泛化差距；不支持仅把失败归因于未见状态。

无训练生成网络的数值解码，分拆特征分辨率和软排名偏差：

| 相对温度 | 查询点 | 最坏KS |
|---:|---:|---:|
| 0.003 | 129 | 0.052734 |
| 0.003 | 513 | 0.052246 |
| 0.0003 | 129 | 0.032227 |
| 0.0003 | 513 | 0.024658 |

动机：129→513查询点几乎不改变原偏差，降低温度才使数值解码低于门槛；原始目标仍是冻结PPO/均值Q的直接Best-of-κ。13：仅把原最佳256³ FM温度.003降至.0003，其余条件保持不变；完整KS=0.302612，未改善。上述数值解码通过不计为神经FM通过。

14：新增可微数值传输教师与解析输入Jacobian，训练参数为0。分布最坏KS=0.032227，独立教师开发门槛通过=True；原FM学生入口仍拒绝该不同类型。详见[数值教师报告](kappa_rank_transport_teacher.md)。

此数值教师限定当前标量动作与原生未混合tanh-Gaussian PPO；参考潜变量坐标中κ1状态Jacobian为0，物理动作仍随冻结PPO均值/尺度变化。不声称高维动作结果已验证。

固定100验证种子的回报=8635.7514，直接教师=8636.6411，容许差=405.6606。这是预先固定的开发回报容差检查，不能声称优于直接教师；新增模拟器交互=92,286。

数值教师减直接教师的配对平均回报差=-0.8896，描述性95% bootstrap区间=[-3.1382, 0.8261]。这是事后诊断，不参与门槛；验证种子被复用，不能解释为独立训练或最终测试推断。

原神经FM、时间JVP MeanFlow、正式学生及三独立训练管线均未因此获得通过结论。下一项问题是使用单独合格教师和匹配数据对照端点/导数学生，同时移除学生的Q网格推理成本。

合格数值教师快照：`outputs/validation/kappa_mujoco_phase2/fm_improvements17/rank_transport14/qualified_teacher.pt`，SHA256=`f73e3695a18e47b0722e2973562f26eb465f04510278faedc97c8213c707fabf`；包含资格记录及原始教师校验信息。

## 适用范围与验证

本轮反复使用同一开发验证集选方案，16状态检查是开发门槛，不能解释为未参与调参的最终测试。封存测试与三个独立完整训练管线仍未运行。

step04起加入冻结Q条件编码器；step06起每个新状态评估129个查询动作和2049个积分动作，再执行64次速度网络求值。训练时编码器特征已缓存。这里没有获得部署提速结论，完整推理成本须连同PPO、Q编码器一起计量。

本轮完成12步多条件对照，共新增260,000次梯度更新（续训不重复计算父实验）；另有单条件5k及条件轴诊断。每步均独立保存登记、输入哈希、源代码快照、最佳/最后检查点与审计。最优为step09_capacity，最坏KS=0.174927；门槛仍为0.05。

软件回归351项通过、2项slow排除；定向静态检查通过。另验证了带端点监督的中断恢复：模型、优化器、EMA及两路RNG逐项完全一致。输入/快照/检查点哈希、冻结Q、训练/验证划分和κ1恒等边界已核对，结果保存在checks/verification.json。

本目录累计新增环境步数92,286；双摆开发交互累计1,014,098。梯度训练不访问模拟器；数值教师的100回合资格验证单独计费。尚未合格的多条件FM不会启动原正式学生入口。

复现：`.venv/bin/python scripts/improve_kappa_fm.py --stage auto`；随后`.venv/bin/python scripts/continue_kappa_fm_capacity.py`复现续训；已完成实验核对历史快照后复用结果，不覆盖既有失败。条件轴诊断：`.venv/bin/python scripts/diagnose_kappa_condition_axes.py`。完整报告：`.venv/bin/python scripts/report_kappa_fm_improvements.py --tests-log <完整回归日志> --lint-log <静态检查日志>`。

## 数值教师分支学生：第15—18步

独立教师已合格后，启动同一缓存/初始化的端点、导数与原时间JVP三项对照。详见[学生蒸馏报告](kappa_rank_student_distillation.md)。本分支完成=True，最终测试未使用。

## 第15—20步完成汇总

更新：2026-12-04T13:57:06.994054+08:00。五组各20,000次更新，共100,000次；同一教师与源监督，所有门槛保持0.05。

| 学生 | 生成参数 | 直接KS | 教师一致性KS | 通过 |
|---|---:|---:|---:|:---:|
| endpoint | 270,465 | 0.862183 | 0.858032 | False |
| sobolev | 270,465 | 0.657227 | 0.668335 | False |
| time_jvp | 270,465 | 0.778076 | 0.770630 | False |
| response_endpoint | 270,977 | 0.783447 | 0.782593 | False |
| response_sobolev | 270,977 | 0.623901 | 0.631104 | False |

教师在额外8个选模状态、每项8192样本的最坏KS=0.036499；没有据此改动教师。

第19步改动：增加Q在ε=-1,0,+1的两个相对响应特征；动机是原Q内部特征可能缺少直接动作偏好。旧特征统计与教师标签完全固定，新增512参数的条件列零初始化，初始函数不变。

第20步改动：在第19步固定表示上加入原λ=.05、2k渐入的导数项；动机是验证表示与导数监督是否互补。第19/20步共用同一缓存与初始化，仅目标不同。

完整结果表明，代理选模误差的改善仍不足以通过开发分布门槛；端点/导数目标与原时间JVP目标分别报告。没有合格学生时不启动100回合回报验收。

### 训练拟合与泛化诊断

在固定32个训练状态和原16个验证状态上，用同样2048个新噪声比较教师残差潜变量；另查256个缓存噪声。下表排除κ1恒等条件。此为事后诊断，不替代物理动作/评分门槛，也没有重新选模型。

| 学生 | 缓存噪声KS中位数 | 训练状态新噪声KS中位数 | 验证状态新噪声KS中位数 |
|---|---:|---:|---:|
| endpoint | 0.089844 | 0.076660 | 0.215576 |
| sobolev | 0.078125 | 0.066895 | 0.162109 |
| time_jvp | 0.082031 | 0.069824 | 0.192627 |
| response_endpoint | 0.074219 | 0.067383 | 0.157471 |
| response_sobolev | 0.101562 | 0.085205 | 0.118408 |

解释：新噪声误差未明显高于缓存噪声，未见仅记忆256个噪声的明显迹象；两者样本量不同，这只是描述性诊断。验证误差通常更高，同时训练状态最坏KS仍有约0.23—0.51，说明条件拟合与泛化都未解决，不能只归因于状态覆盖。


### 完整推理成本

本机CPU单线程、batch1，20次暖身、7组各50次，报告组平均耗时的中位数；包括采样、归一化、PPO解码、Q特征/探针和生成。固定Q仍是策略依赖，不以单次生成网络冒充总成本。

| 策略 | 毫秒/动作 |
|---|---:|
| ppo | 0.0375 |
| direct_best4 | 0.1356 |
| numerical_teacher | 6.6609 |
| endpoint | 0.2092 |
| sobolev | 0.2062 |
| time_jvp | 0.2051 |
| response_endpoint | 0.2984 |
| response_sobolev | 0.2961 |

响应Sobolev学生约为直接Best-of-4耗时的2.18倍；当前学生既未达到分布精度门槛，也未获得相对直接筛选的推理速度收益。数值教师更慢，仅适合作为本地监督源。

这是本机Python推理测量，不包含环境step，也不外推GPU或编译部署性能。

### 本轮保留与后续判断

保留直接Best-of-4作为可用的回报/时延基线，保留已合格数值教师作为监督源；新增响应特征和导数组合只计作描述性改善。后续优先用同标签的条件密度基线区分生成参数化问题，再单独改变训练状态覆盖，避免同时改目标、数据和表示。新方案应同时审计CDF与完整策略成本，不继续只凭loss下降或代理误差挑选。

![匹配学生开发结果与诊断](../../outputs/validation/kappa_mujoco_phase2/fm_improvements17/rank_students15/round_audit/student_round.png)

### 复现与完整性

`.venv/bin/python scripts/run_kappa_response_student.py`；`.venv/bin/python scripts/run_kappa_response_sobolev.py`；`.venv/bin/python scripts/audit_kappa_rank_student_round.py`；`.venv/bin/python scripts/report_kappa_student_round.py --tests-log <回归日志> --lint-log <静态日志>`。

已核对所有输入/源码快照、教师与缓存绑定、冻结Q、归一化、κ1恒等、目标名称、20k终点以及五组完全一致的source RNG。完整回归361项通过，2项slow排除；新增诊断脚本已实际跑通。

本轮新增模拟器步数=0；封存测试未使用，正式独立完整管线仍为0。原神经FM失败记录保留。

## 第21步：条件高斯混合密度对照

改动：将条件单步噪声传输换成四分量高斯混合密度，以普通最大似然拟合已有教师潜变量。动机：五组传输学生均未通过CDF，训练状态也存在残差；先做原设计的条件密度表达能力对照，再单独考虑增加状态覆盖。

完整直接KS=0.755859，教师一致性KS=0.755615，通过=False。

架构与普通NLL同时改变，不作单因素因果推断，也不是原时间JVP通过。完整协议与结果见[混合密度对照报告](kappa_mixture_student.md)。

## 第22步：训练状态覆盖对照

改动：仅把混合密度学生的训练状态库512扩至4096，使用现有Dtrain中的3584个新状态。动机：第21步混合模型直接KS=.75586仍失败，且既有诊断显示未见状态误差更大；检验固定更新预算下增加状态覆盖能否改善泛化。

完整直接KS=0.387207，教师一致性KS=0.356323，通过=False。

对第21步仅改变训练状态覆盖；未改变模型、优化器和验收，不是原时间JVP通过。完整协议与结果见[混合密度对照报告](kappa_mixture_coverage.md)。

## 第21—22步完成汇总

四分量密度基线512状态：直接KS=0.755859；只扩至4096训练状态后=0.387207，教师一致性=0.356323。两个模型各20k，原归一化和门槛不变，均未通过；新增环境交互0。完整动机、失败修复、拟合与成本见[密度与覆盖对照报告](kappa_mixture_comparison.md)。

## 第23—24步：训练预算与CDF对齐

23：保留4096状态与NLL，完整续训20k→60k，新增40k；24：保持20k预算，仅增加经验CDF辅助目标。两项分开对照，教师、白化和门槛不变。

budget：直接KS=0.387207，一致性KS=0.356323，通过=False。

cdf：直接KS=0.397583，一致性KS=0.388428，通过=False。

动机、配置及负结果见[训练预算/CDF对照报告](kappa_density_refinement.md)。

## 第25步：源Gaussian CDF监督

改动：仅把经验mid-CDF概率标签替换为同批源噪声的Gaussian CDF，阈值、掩码、模型与训练完全固定。动机：续训60k与经验CDF辅助均未改善；数值教师是源Gaussian的单调逆CDF，现有噪声可给出连续数值教师的CDF概率，避免256标签经验排名的估计误差。其余保持24步配置。

直接KS=0.408447，一致性KS=0.395264，通过=False。

完整登记、边界与结果见[训练预算/CDF报告](kappa_density_refinement.md)。

## 第23—25步完成汇总

固定4096状态与原教师，23步续训20k→60k，24步增加经验CDF辅助，25步仅将辅助概率换为源Gaussian CDF。

budget：完整直接KS=0.387207，一致性KS=0.356323，通过=False；选中15000步ema。

cdf：完整直接KS=0.397583，一致性KS=0.388428，通过=False；选中10000步ema。

source_cdf：完整直接KS=0.408447，一致性KS=0.395264，通过=False；选中10000步ema。

新增80,000次梯度更新、0模拟器步；回归375项通过。详见[预算与CDF对照](kappa_density_refinement.md)。
