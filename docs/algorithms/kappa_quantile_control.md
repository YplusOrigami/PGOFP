# 单步单调量化流对照

更新：2026-12-04T11:58:19.163279+08:00

改动：单步单调量化流对照：直接预测129个有序端点，用正增量保证噪声映射单调。

动机：前十轮FM未通过门槛；独立端点对照直接学习经验OT映射，检查时间速度场学习负担与条件表示限制；不依据尚未完成的FiLM完整审计选配置。

这是独立生成模型对照，不是原FM或时间JVP MeanFlow。原FM失败和学生门槛保持原样。

- 固定：原512状态/4096标签、PPO、均值评分器、Q软排名特征、LR、20k更新和原开发审计门槛。
- 差别：密度加权端点损失；每步32状态×4κ×129固定分位点，非FM随机16噪声；参数近似匹配，监督点数及算力不匹配。
- 参数：207491；对照：207361。
- 选择：原8状态/1024样本最坏KS，每5k更新，raw/EMA。
- 验收：原16验证状态×κ[1,2,3,4,6,8]×8192；所有动作/评分KS<.05，之后100个验证种子闭环。
- 配置：`{"name": "alternative_quantile12", "obs_dim": 9, "hidden": [256, 256, 193], "feature_mode": "q_curve", "kappa_features": "log_scale", "anchor": true, "steps": 20000, "lr": 0.0003, "check_every": 5000, "initialization_seed": 17017, "endpoint_weight": 1.0, "curve_points": 129, "curve_transform": "soft_rank", "rank_temperature": 0.003, "rank_points": 2049, "points": 129}`。
- 完成更新：20000；代理最坏KS：0.349609。
- 完整检查最坏KS：**0.298340**；通过：**False**。
- 选中：10000 ema；新增环境步：0。

κ1恒等边界由结构保证；正增量保证潜变量映射单调。128个区间使用固定高斯分位点，尾部线性外推。所有Q编码成本仍需计入推理成本。

原始材料位于 `outputs/validation/kappa_mujoco_phase2/fm_improvements17/alternative_quantile12/`。
复现：`.venv/bin/python scripts/run_kappa_quantile_control.py --stage auto`。
