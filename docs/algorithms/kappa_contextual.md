# 多状态解析验证：本地第一阶段

本阶段检验 Best-of-κ 分布在状态条件变化时是否仍正确，以及能否扩展到未见状态和 κ。使用仓库现有 `.venv`，本地 CPU、Torch 单线程；这里是可计算真值的合成动作分布实验，不是 MuJoCo 回报实验。

本页保留首轮未通过的历史结果；后续改动和重新验收见 [固定经验分位数配对续验](kappa_contextual_coupling.md)。

## 实测结果

严格验收尚未通过。三轮教师均完成训练、逐状态测试与数值积分复核，结果如下。每项误差是对应集合中三种分布指标的最大值，积分步数按验证集确定。

| 教师轮次 | Heun 步数 | 验证集最坏误差 | 开发测试通过组数 | 开发测试最坏误差 |
|---|---:|---:|---:|---:|
| 单状态初始化后训练 20k | 128 | 0.05555 | 102/104 | 0.06894 |
| 低学习率细化 20k | 64 | 0.05487 | 102/104 | 0.06223 |
| 每状态标签增加四倍、细化 10k | 64 | 0.05189 | 103/104 | 0.06144 |

第三轮按验证集选为最终教师。在常规测试中，全部未见状态组合（32/32）和全部未见 κ 组合（39/39）通过；这两类有交集，不可相加。κ=1 的最坏误差为 0.02232。唯一未通过的测试组合为训练状态 `s=0,κ=16`：分数 KS=0.06144、动作 KS=0.03386、模态质量误差=0.01001，平均分数 0.92684，理论值 0.94118。说明目前主要缺口是高 κ 下峰附近的分布精度，而不是没有学会状态条件。

第三轮将输入状态强制设为 0 的负对照，最坏误差为 0.69926（该对照沿用训练时 32 步积分，常规资格测试用验证选出的 64 步）。这里不将负对照与正常策略的差值解释为积分步数受控的因果效应；其大幅失配用于发现忽略状态的实现错误。

锁定的新状态验收完成 **63/64** 组通过。唯一失败为 `s=0.0625,κ=16`：分数 KS=**0.05532**、动作 KS=0.02999、模态质量误差=0.00608。全部未见 κ 组合 24/24 通过；κ=1 最坏误差为 0.01784。所有组合的动作 KS 与模态质量误差均低于 0.05。这组结果再次定位到高 κ 的分数峰形误差，没有将常规测试的部分通过升级成阶段通过。

因为验证集与常规测试仍有失败，资格文件不会生成，三个学生均未训练，也没有报告一步策略速度或 RL 收益。程序的 `--stage student --require-fit` 确认跳过并以非零状态退出，避免后续流程把部分通过当作合格。

## 任务与验收

状态 `s∈[-1,1]`，物理动作 `a∈[-2,2]`。参考策略以 `p_right=.5+.15s` 选择右半区，再在对应半区均匀采样。左右评分峰分别位于 `-1+.2s`、`1+.2sin(πs/2)`，峰底评分分别是 `-.1s`、`.1s`；每个半区内，评分从端点线性升至峰底加一。因此峰位置、参考模态权重与高分模态权重都随状态变化。`s=0` 严格退化为此前的单状态双峰任务。

参考分数 CDF 为：

`F(y|s)=(1-p_right)clip(y+.1s,0,1)+p_right·clip(y-.1s,0,1)`。

Best-of-κ 的目标分数 CDF 是 `F(y|s)^κ`。动作 CDF、右模态质量和平均分数均由分段积分直接计算，验收真值不来自神经网络。

- 训练状态 9 个：`-1,-.75,-.5,-.25,0,.25,.5,.75,1`。
- 验证状态 4 个：`-.875,-.375,.125,.625`。
- 开发测试状态 4 个：`-.625,-.125,.375,.875`。
- 训练 κ：`1,2,4,8,16`；测试另加 `3.5,6,12`。
- 每个状态与 κ 组合独立计算分数 KS、动作 KS、右模态质量绝对误差，三者均须严格小于 **0.05**；全部组合通过才算通过。κ=1 同样进入验收。
- 教师常规验收每组合 4,096 个样本，覆盖 9 个训练状态和 4 个开发测试状态，共 104 组；验证状态另计 32 组。
- 所有训练只使用训练状态和训练 κ。检查点按验证集最坏误差选择；积分步数从 32/64/128 中按验证集选取，在最优误差加 0.001 内选成本最低者。Heun 每步调用网络两次，128 步对应 256 次网络调用。
- 负对照保持目标状态不变，给策略的状态输入全部设为 0，检验条件是否被使用。

## 运行与证据边界

教师使用 128×3 网络、同状态同 κ 的标量 OT 配对、端点混合时间采样。首轮从此前已合格的单状态教师初始化，因此本实验检验条件迁移，不是从零训练对比。训练 seed=11，首轮 20,000 步、每状态 256 个参考池，每池 16 个动作，生成五个整数 κ 的精确前缀标签；共 2,560 万训练配对。随后低学习率细化 20,000 步，再将每状态参考池增至 1,024，细化 10,000 步。三轮累计 1.024 亿配对；这不包含此前单状态教师的训练成本。

首轮和细化轮的开发测试结果已被查看。因此这些状态不能被称为从未触碰的最终测试。在加密标签训练结束前另行锁定 8 个状态 `-.9375,-.6875,-.4375,-.1875,.0625,.3125,.5625,.8125`，每状态测试 8 个 κ、每组合 16,384 个样本，噪声 seed=910011。最终教师只按验证集选定；本阶段不再据这组最终验收结果追加调参。

学生计划使用 seed=17/29/43，将合格教师的同噪声终点蒸馏成一步策略。目标是监督传输回归，不等同于原始 JVP MeanFlow 目标。未合格教师不能进入蒸馏；只完成教师测试不能声称一步策略或整个第一阶段通过。

最初还运行了动作支持不连续的 `contextual_bimodal_v1` 压力任务，从零训练教师的最坏测试误差约 0.1513，63/104 组通过。该结果完整保留于 `outputs/validation/kappa_contextual/teacher/`。主任务在查看其训练结果前调整为当前连续支持版本，以保留 `s=0` 与原任务严格一致的锚点。任务和初始化不同，不能将两个版本当成公平的算法排名。

## 本地命令

```bash
# 首轮教师 + 资格检查；只有通过后才运行三个学生
.venv/bin/python scripts/validate_kappa_contextual.py \
  --initial-checkpoint outputs/validation/kappa_transport/fm_ot_endpoint_pairs1280/qualified_teacher.pt \
  --require-fit

# 第二轮：同一协议、较低学习率
.venv/bin/python scripts/validate_kappa_contextual.py --stage teacher \
  --teacher-dir outputs/validation/kappa_contextual_v2/teacher_refine \
  --initial-checkpoint outputs/validation/kappa_contextual_v2/teacher/best.pt --lr .0003
.venv/bin/python scripts/validate_kappa_contextual.py --stage qualify \
  --teacher-dir outputs/validation/kappa_contextual_v2/teacher_refine --require-fit

# 第三轮：增加每状态标签数量
.venv/bin/python scripts/validate_kappa_contextual.py --stage teacher --steps 10000 \
  --teacher-dir outputs/validation/kappa_contextual_v2/teacher_dense \
  --initial-checkpoint outputs/validation/kappa_contextual_v2/teacher_refine/best.pt \
  --labels-per-state 1024 --lr .0003 --check-every 2500
.venv/bin/python scripts/validate_kappa_contextual.py --stage qualify \
  --teacher-dir outputs/validation/kappa_contextual_v2/teacher_dense --require-fit

# 最终新状态验收只运行一次；已有结果时拒绝覆盖
.venv/bin/python scripts/summarize_kappa_contextual.py --audit
# 以后只更新汇总，不重复验收
.venv/bin/python scripts/summarize_kappa_contextual.py
```

冻结的最终验收状态、噪声种子、阈值和披露见 [protocol.json](../../outputs/validation/kappa_contextual_v2/protocol.json)。逐状态指标、检查点和源文件哈希见 [results.json](../../outputs/validation/kappa_contextual_v2/results.json)，每轮教师目录另存 `per_state_test.csv`。所有失败轮次保留，不以合并状态后的平均误差替代验收。

代码检查：非 slow 回归 270 项通过、2 项排除；最终多状态专用检查 28 项通过（包括解析公式与整数选择采样器的一致性、κ=1、状态划分、拒绝未合格教师）。Ruff F/E9、编译检查与 `git diff --check` 均通过。日志保存在结果目录的 `checks/`。

下一步应先诊断高 κ 在峰附近的传输近似，使用当前开发数据定位后，再安排新的独立验收。现阶段没有真实环境回报、训练稳定性或多维动作上的结论，也不能用单状态学生通过的结果替代这里未通过的条件分布验收。
