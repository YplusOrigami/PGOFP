# 条件配对与单步蒸馏改进（2026-12-02）

解析双峰任务中，固定一个已通过复核的 FM 教师后，三个学生训练 seed 的两阶段单步蒸馏均通过了 0.05 验收线。原 JVP MeanFlow 与新运输映射蒸馏分开报告；真实 RL 回报改善尚未验证。

## 一、改变配对，保留目标分布

候选及 Best-of-κ 标签采样器没有修改。在同一状态、同一 κ 内，把高斯噪声与目标动作分别排序后配对，保留每组两个样本集合。这样改变训练耦合，不改变目标边缘分布。
该变体借鉴 [minibatch OT-CFM](https://arxiv.org/abs/2302.00482)。当前实现只支持单维动作，禁止跨状态或跨 κ 混排，也没有用解析逆 CDF 替代模型生成。

相同初始化 seed、每步 320 个训练对、20k 更新的复核：

| Seed | 原始 MSE、独立配对 | 自适应损失、独立配对 | 自适应损失、同条件 OT |
|---:|---:|---:|---:|
| 17 | 0.182 | 0.278 | 0.050 |
| 29 | 0.177 | 0.196 | 0.072 |
| 43 | 0.339 | 0.228 | 0.077 |
| 均值 | 0.233 | 0.234 | 0.066 |

OT 三个 seed 都有改善，但原 JVP 训练的 OT 版本仍有两个 seed 未全面通过。因此没有把它写成已经稳定达标的 MeanFlow 训练配方。

## 二、FM 教师的端点与数值复核

FM 增加 uniform 与末端 Beta(8,1) 各一半的时间采样。OT + 端点采样的 10k 初筛最大测试误差约 0.074；增加到每步 1,280 个训练对、20k 更新后，4096 样本测试约 0.054，仍记录为未通过。
随后固定权重，仅用验证集在 ODE 64/128/256 步中选择精度接近时成本较低的解算器。最终选 ODE 64 步、128 NFE。
为减少临界线附近的 Monte Carlo 波动，按设计“每档至少4096”要求，把资格复核预先固定为每档 **16,384 样本 × 三组新噪声 seed**，仍使用 0.05 阈值。三批最大误差为：

- 噪声 seed 400011：0.0315。
- 噪声 seed 500011：0.0341。
- 噪声 seed 600011：0.0322。

原 4096 样本未通过的结果完整保留在 `qualification.json`；扩充复核记录位于 `robust_qualification.json`。合格快照为 `fm_ot_endpoint_pairs1280/qualified_teacher.pt`。

## 三、冻结教师的同噪声蒸馏

对相同 `(s,z,κ)`，冻结教师做多步 ODE，得到唯一终点；学生回归这个终点。学生使用一次网络求值生成动作，没有部署时筛选或 Critic 查询。
这是 **teacher_transport 目标**，不是原来的 JVP MeanFlow 自训练。解析测试的状态固定为 0，动作范围 [-2,2]；学生使用 1/2/4/8/16 训练，3.5/6/12 只做条件插值检验。
初始学生 seed=11 在三组噪声测试最大误差约 0.039/0.044/0.048。固定同一教师后，又用学生训练 seed 17/29/43 复核。首轮20k中两个通过，一个出现0.0523；没有抹去这个失败。
随后对三个学生都执行相同的额外20k、学习率3e-4细化，并使用新的预先固定测试噪声。验证仍单独用于选 raw/EMA 与检查点。

| 学生训练 seed | 验证最大误差 | 新测试批次1 | 批次2 | 批次3 | 全档通过 |
|---:|---:|---:|---:|---:|:---:|
| 17 | 0.0290 | 0.0325 | 0.0263 | 0.0284 | 是 |
| 29 | 0.0339 | 0.0359 | 0.0365 | 0.0375 | 是 |
| 43 | 0.0373 | 0.0430 | 0.0453 | 0.0489 | 是 |

每个表格误差都是该噪声批次中，**全部8档 κ 的评分 KS、动作 KS、左右模式概率误差的最大值**，不是均分。每档每批16,384样本，所有值严格低于0.05。
这是固定教师下三个学生训练 seed 的复核，不是三套独立训练的教师—学生全流水线。

## 四、推理成本与适用范围

首个学生的本机 CPU、batch=1 测量：FM 教师128 NFE，中位时延约5.04ms；单步学生1 NFE，约0.058ms。教师标签构造成本发生在训练阶段，不能从总计算账本中省略。
框架内已接入 `coupling=scalar_ot`、`labels_per_state` 与 FM 端点采样，用 toy-1D 和真实 InvertedPendulum-v5 跑通训练、检查点、新进程恢复、指定 κ 评估及直接教师对照。
当前单步蒸馏验收来自单状态解析试验，实验模型不作为任意 MuJoCo 状态策略直接部署；尚未证明真实 RL 收敛、回报提升或多维动作收益。

## 复现

```bash
# 同条件配对、端点采样、配对 seed 复核与教师训练
.venv/bin/python scripts/probe_kappa_transport.py --phase all

# 教师资格复核，失败时返回非零，不进入蒸馏
.venv/bin/python scripts/qualify_kappa_teacher.py \
  outputs/validation/kappa_transport/fm_ot_endpoint_pairs1280/best.pt

# 单个学生首轮；其他训练 seed 可用 --seed 17/29/43
.venv/bin/python scripts/distill_kappa_teacher.py \
  outputs/validation/kappa_transport/fm_ot_endpoint_pairs1280/qualified_teacher.pt \
  --seed 17 --output-dir outputs/validation/kappa_transport/distilled_confirm/s17

# 相同协议的细化；对17/29/43均运行，测试使用新的噪声区间
.venv/bin/python scripts/distill_kappa_teacher.py \
  outputs/validation/kappa_transport/fm_ot_endpoint_pairs1280/qualified_teacher.pt \
  --seed 17 --initial-checkpoint outputs/validation/kappa_transport/distilled_confirm/s17/best.pt \
  --lr .0003 --test-seed-base 1000000 \
  --output-dir outputs/validation/kappa_transport/distilled_refine/s17 --require-fit
```

检查：非 slow 主回归 **248 passed、2 deselected**；最终定向复核 **24 passed**；Ruff F/E9、编译和 `git diff --check`。教师资格守卫会拒绝未通过、采样不足或缺少独立测试批次的教师。JVP 时间坐标测试改用固定 RNG 和 float64 有限差分，以消除 float32 差分消减误差，误差容限反而更严格。

完整数值与源文件哈希：[results.json](../../outputs/validation/kappa_transport/results.json)。所有先前失败、首轮学生结果、数值精度复核、教师和学生模型均保留在同目录。
