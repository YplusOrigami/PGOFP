# 多状态续验：固定经验分位数配对

本轮延续 [第一阶段记录](kappa_contextual.md)。任务、状态训练划分、κ 划分、逐组合 0.05 阈值均保持一致。改动只涉及一维训练标签与高斯噪声的耦合；没有改变解析验收真值，也没有改动 JVP MeanFlow 目标或多维动作的配对。

本页保留教师通过、学生失败的历史结果。后续学生改进已完成，见 [条件特征与导数监督续验](kappa_student_conditioning.md)。

## 结论

**教师通过，单步学生未通过，整个阶段仍未通过。** 教师在新状态验收中 64/64 组合达标，最坏误差 **0.03702**，发生于 `s=0.015625,κ=16`。三个学生均完成了预定的 20k 初训与 20k 细化，没有根据最终验收结果增加训练或调整检查点。

| 模型 | 验证最坏误差 | 开发测试通过数 | 新状态验收通过数 | 新状态最坏误差 |
|---|---:|---:|---:|---:|
| 条件 FM 教师 | 0.03888 | 104/104 | 64/64 | 0.03702 |
| 单步学生 seed=17 | 0.17130 | 63/104 | 38/64 | 0.17971 |
| 单步学生 seed=29 | 0.10544 | 63/104 | 37/64 | 0.15972 |
| 单步学生 seed=43 | 0.15714 | 45/104 | 31/64 | 0.21492 |

三个学生的细化轮均未改善最坏验证误差，因此选择器保留首轮检查点（细化结果中 `best_step=0`）。这是验证集决定的选择，最终验收只用于报告。

学生的大误差并非只出现在未见状态：训练状态与训练 κ 的组合仍只有 31/45、33/45、25/45 通过。未见 κ 的组合更差，开发测试最坏点均为 κ=12。训练过程中较小的平均端点回归损失不能代替逐条件分布验收。

## 学生诊断与后续方向

训练结束后，在训练/验证状态 `-.25,0,.125,.25`，κ=8/12/16，各使用 4,096 个固定高斯中点分位数进行诊断。教师的终点映射在这 12 个网格上未发现逆序，暂不支持把失败归因于已检查网格上的积分折叠。学生与教师的潜在终点 RMSE 在 κ=12 上最大为 0.10890、0.05876、0.07089，κ=8 则为 0.03126、0.03639、0.04700。这支持优先检查学生的 κ 插值与尖峰精度；它并不能证明某个网络或损失改动一定有效。

下一轮应以保留训练 κ 集合为前提，对学生条件特征、容量与按教师局部尺度归一化的回归做对照。当前新状态已被查看，今后不能再宣称它们是未触碰的最终验收。本轮不继续调参。

单线程 CPU、单动作调用的中位耗时约为教师 4.7ms、学生 0.055ms，网络调用次数为 128 和 1。学生未通过分布验收，这只是计算成本记录，不是同等质量的加速结论。每个模型预热 20 次、测量 100 次，耗时包含高斯采样与条件构造，不包含环境推进。完整计时和图形样本见 [inference_checks.json](../../outputs/validation/kappa_contextual_continuation/inference_checks.json)。

![分数分布：教师和三个学生在 κ=1、12、16 下的比较](../../outputs/validation/kappa_contextual_continuation/score_cdf.png)

## 诊断与改动

原流程在每个小批次内分别排序噪声和动作标签。标签边际仍正确，但固定噪声位置对应的标签会随小批次发生变化。以训练状态 `s=0,κ=16` 为例，在 256 个标签的小批次中，源分位数 0.49–0.51 附近的归一化目标标准差约为 0.42；这些噪声位置会在两种动作模态之间切换。峰附近的目标标准差约为 0.0056。这是有限样本配对波动的实测值，不代表无限容量 FM 的边际分布存在理论偏差。

新配对先为每个训练状态、训练 κ 存储 65,536 个标签，标签全部由参考策略采样和原有整数前缀 Best-of-κ 生成。对每个高斯噪声，用已知的标准高斯 CDF 定位目标经验分位数，在相邻中点分位数之间线性插值。无需知道目标解析 CDF，也不查询验证或验收状态的标签。

9 个状态 × 5 个 κ 共 45 行、2,949,120 个标签；每行独立排序，避免跨状态或跨 κ 混合。构建标签库使用 9,437,184 个参考候选动作。45 行标签的最坏分布误差为 **0.00589**，而旧教师在诊断用 `s=0,κ=16` 新噪声样本上的分数 KS 为 **0.06031**。标签库和生成噪声经过分位数耦合后的同组合分数 KS 为 **0.00733**。因此剩余大误差发生在学习到的生成映射中，标签本身不足以解释它。

这仍是一维标量 OT 的实验性改进，部署模型保持普通条件 FM/单步网络。分位数库只在训练期间使用，不成为部署时的解析分布查表策略。

## 对照设计与验收隔离

两组从上一轮同一个 `teacher_dense/best.pt` 开始，训练 seed=11、网络 128×3、每步 1,280 配对、10,000 步、学习率 0.0003，其余采样与检查点选择相同。一组保留小批次 OT，另一组使用固定经验分位数库。训练步数与模型结构相同，但参考采样预算不同：前者每步采新标签，后者重复使用固定库，不能称为相同数据消费量的比较。

| 第一轮续训配对 | 验证最坏误差 | 开发测试最坏误差 | 开发测试通过数 |
|---|---:|---:|---:|
| 小批次 OT | 0.05152 | 0.05844 | 103/104 |
| 固定经验分位数 | 0.04289 | 0.05133 | 103/104 |
| 固定经验分位数，再细化 10k | 0.03888 | 0.04642 | 104/104 |

表中均采用验证集选择的 Heun 64 步。固定分位数改善了验证和开发测试指标，但首轮仍未通过。随后仅对固定分位数方案追加 10,000 步、学习率 0.0002 的细化。追加训练在新验收结果揭晓前记入协议修订；所有教师仍仅按验证集最坏误差选择。

细化后的教师通过全部 32 个验证组合和 104 个开发测试组合。旧失败点 `s=0,κ=16` 的分数 KS 为 0.04642，动作 KS 为 0.02004，模态质量误差为 0.00537。与单独增加训练步数的对照结果区分开：表中前两行比较配对方式，第三行还包含额外训练，不能把第三行的全部增益归因于配对改动。

上一轮所有测试与最终验收状态已经暴露，本轮全部视作开发证据。新验收使用 `-.984375,-.734375,-.484375,-.234375,.015625,.265625,.515625,.765625` 八个状态，8 个 κ，每组合 16,384 个样本；教师噪声 seed=1910011。状态、噪声种子和阈值在本轮训练开始前记录，不再用新验收结果调参。

只有教师通过常规资格和本轮独立验收，才会生成 `audited_teacher.pt`。学生使用固定教师、训练 seed=17/29/43，每个均预设 20k 初训加 20k 细化，按验证集选择检查点，最后才评估同组新状态和各自新的噪声。学生目标为教师终点的监督传输回归，不是 JVP MeanFlow；固定一个教师的三个学生种子不代表三个独立完整训练管线。

## 复现与结果文件

结果根目录为 `outputs/validation/kappa_contextual_continuation/`，保留失败轮次、经验标签库和逐组合结果。协议及修订见 [protocol.json](../../outputs/validation/kappa_contextual_continuation/protocol.json)，诊断原始指标见 [diagnostics.json](../../outputs/validation/kappa_contextual_continuation/diagnostics.json)。

完整汇总见 [results.json](../../outputs/validation/kappa_contextual_continuation/results.json)，学生逐组合 JSON/CSV 在 `students/s17`、`students/s29`、`students/s43` 内；教师逐组合结果在各 `teacher_*` 目录内。单独的学生传输诊断见 [student_diagnostics.json](../../outputs/validation/kappa_contextual_continuation/student_diagnostics.json)。代码检查：非 slow 回归 **288 passed、2 deselected**；最终定向检查 **43 passed**；Ruff F/E9、编译与 `git diff --check` 通过。结果目录 `checks/` 保存日志。

```bash
# 与默认 minibatch_ot 对照，两个命令均从相同检查点开始
.venv/bin/python scripts/validate_kappa_contextual.py --stage teacher \
  --teacher-dir outputs/validation/kappa_contextual_continuation/teacher_quantile_bank \
  --initial-checkpoint outputs/validation/kappa_contextual_v2/teacher_dense/best.pt \
  --pairing quantile_bank --bank-per-case 65536 --steps 10000 --lr .0003 --check-every 2500

# 资格检查（不通过时 --require-fit 返回非零）
.venv/bin/python scripts/validate_kappa_contextual.py --stage qualify \
  --teacher-dir outputs/validation/kappa_contextual_continuation/teacher_quantile_refine --require-fit

# 使用已记录协议，新状态验收只运行一次
.venv/bin/python scripts/summarize_kappa_contextual.py \
  --output-dir outputs/validation/kappa_contextual_continuation --audit

# 每个学生均进行预定的两个训练轮次，再执行自己的新状态验收
.venv/bin/python scripts/run_kappa_contextual_students.py \
  outputs/validation/kappa_contextual_continuation/teacher_quantile_refine/audited_teacher.pt --seed 17
# 其余固定种子：29、43
```
