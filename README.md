# RL Harness

可扩展的强化学习训练与评估测试框架，由 PGOFP 仓库重构而来。复用现有 MuJoCo、toy、fusion mock 环境及控制器；SAC、PPO、Online-OFQL 和 PGOFP flow 方法通过统一生命周期运行。新增算法可注册为 agent，或提供自己的 runner，无需修改训练入口和算法白名单。

## 使用当前环境

```bash
source .venv/bin/activate
python -m rlharness validate_install

# 在 toy 上跑通采样、梯度更新、检查点、训练期评估
python -m rlharness train env=toy algorithm=sac experiment=smoke \
  train.total_env_steps=256 train.learning_starts=32 train.batch_size=32 \
  'algorithm.params.hidden=[32,32]' eval.interval=128 eval.episodes=2

# 复用真实 MuJoCo 环境
python -m rlharness train env=inverted_pendulum algorithm=ppo experiment=smoke \
  train.total_env_steps=256 algorithm.params.rollout_steps=64 \
  algorithm.params.epochs=2 eval.episodes=2

# 使用上一步打印的 run dir；SAC/PPO/flow 使用同一个评估命令
python -m rlharness evaluate checkpoint=/abs/run/checkpoints/final.pt episodes=5

# 恢复：保留算法、环境、网络、插件及其他兼容参数，增加训练总步数
python -m rlharness train env=toy algorithm=sac experiment=smoke \
  train.total_env_steps=512 train.learning_starts=32 train.batch_size=32 \
  'algorithm.params.hidden=[32,32]' eval.interval=128 eval.episodes=2 \
  resume=/abs/run resume_mode=episode_restart
```

zsh 中含 `[]` 的参数请加引号，例如 `'algorithm.params.hidden=[32,32]'`。也可始终直接使用 `.venv/bin/python`，无需激活环境。默认日志为本地 JSONL + TensorBoard，不需要联网或 WandB 账号。

项目保留 `.venv`，无需重建。首次克隆时使用 Python 3.10–3.12 安装：`uv pip install --python .venv/bin/python -e '.[mujoco,dev,analysis]'`。安装后也可使用 `rlharness train ...`；旧 `pgofp` 命令、Python 导入与 `scripts/train.py` 等入口仍兼容。

## 算法与环境

| 配置 | 实现 / 用途 |
|---|---|
| `algorithm=best_of_kappa` | 条件 MeanFlow / 多步 FM，Best-of-κ 蒸馏、FQE、离线/在线迭代；[使用说明](docs/algorithms/best_of_kappa.md)；[单步蒸馏进展](docs/algorithms/kappa_transport.md)；[多状态验证](docs/algorithms/kappa_contextual.md)；[学生导数蒸馏](docs/algorithms/kappa_student_conditioning.md)；[MuJoCo第二阶段](docs/algorithms/kappa_mujoco_phase2.md) |
| `algorithm=sac` | 默认；tanh Gaussian、双 Q、自动温度 |
| `algorithm=ppo` | on-policy PPO；训练、检查点、独立评估、恢复 |
| `algorithm=online_ofql` | FBC + 可微 Q 引导 |
| `algorithm=prior_flame_m prior=pid` | 原 PGOFP 方法；需要环境支持所选先验 |
| `algorithm=gaussian_flame_m` | 同实现 Gaussian flow 对照 |
| `algorithm=controller_only prior=pid` | 控制器基线，无梯度更新 |
| `algorithm=flame_reference` | 历史占位，明确拒绝启动 |

`env=` 支持 `toy`、`inverted_pendulum`、`inverted_double_pendulum`、`reacher`、`half_cheetah`、`hopper`、`walker2d`、`fusion_stub`。后者是 mock；真实 HFM 尚未接入。动作接口使用 `[-1,1]` 归一化坐标，由环境适配层转成物理动作。区分 `terminated` 与 `truncated`，超时使用终止前观测 bootstrap。

## 接入其他算法

```bash
python -m rlharness algorithms

# 仓库外部插件示例：只新增模块，通过配置显式加载；不需要新增 YAML
python -m rlharness train 'plugins=[examples.plugins.random_policy]' \
  algorithm=random_policy env=toy experiment=smoke
```

Python 公共 API 位于 `rlharness.api`：`register_algorithm`、`BaseAgent`、`UpdateContext`、`compose`、`build_runner`、`runner_from_checkpoint`。插件模块列表随检查点保存，评估进程会自动重新导入。插件需在当前 Python 路径可导入；只填写可信任的本地模块。

完整接口、最小学习算法骨架与自定义 runner 约定见 [算法接入](docs/extending_algorithms.md)。示例 `random_policy` 是无学习基线，用于展示扩展接口。

## 目录

```text
src/
  rlharness/
    api.py                  公共扩展 API
    algorithms/             注册表、算法工厂、内置算法与损失
    training/               统一 session、off-policy runner、PPO runner、采样与检查点
    evaluation/             独立评估、指标、分布与时延分析
    envs/                   复用的 toy / MuJoCo / fusion 适配器与环境池
    controllers/ priors/     可选控制先验及源分布
    config/ core/ data/     配置、类型契约、回放与 rollout buffer
    networks/ math/ density/ logging/ utils/
  pgofp/                    原包名兼容层（共享同一注册表和类型）
configs/                    环境、算法、先验、日志和实验矩阵
examples/plugins/           可直接加载的外部算法示例
scripts/                    兼容脚本、验证工具、历史实验分析工具
tests/                      单元、数值、端到端与插件测试
docs/                       框架与算法契约、历史实验记录和研究说明
outputs/                    训练、独立评估与验证产物
artifacts/                  冻结先验资产
```

[框架架构](docs/framework_architecture.md) · [算法接入](docs/extending_algorithms.md) · [原 PGOFP 研究说明](docs/pgofp_research.md) · [环境契约](docs/environment_contract.md) · [实验记录](docs/experiment_records/实验记录.md)

## 实验矩阵命名

`bash launch_double_pendulum_200k.sh --plan` 对应 MPC、15 × 200k；`bash launch_double_pendulum_300k.sh --plan` 对应 PPO/MPC、18 × 300k。此前 300k 文件内误放的 200k 配置已完整保留到 `configs/experiment/double_pendulum_mpc_beta_200k.yaml`。

在单张 A100 的服务器上，`bash launch_locomotion_replay_action_150k.sh` 启动 HalfCheetah-v5、Walker2d-v5 和 Hopper-v5 的 45 个 run。每组用 `replay_action`、β ∈ {0, 0.25, 0.5, 0.75, 1}、训练 seed 0/1/2，每个 run 150k 环境步。默认 8 路并行，每个 worker 的 CPU 算子线程数为 1。可加 `--run --max-parallel N` 调整并发，`--plan` 生成解析配置，`--status` 查询矩阵计数。结果默认保存在 `outputs/experiments/locomotion_replay_action_beta_150k_v1/`。如果默认目录已有旧的 30 项运行清单，启动 45 项扫描时用 `--run --output-dir` 指定新目录。部署时一并同步 YAML 中列出的三个冻结 PPO 资产目录，以复用本地试跑用过的先验。

本地 HalfCheetah 的 β=1 三种子预算对照使用 `.venv/bin/python scripts/run_halfcheetah_beta1_150k_local.py`，输出为 `outputs/experiments/halfcheetah_replay_action_beta1_150k_local_v1/`。训练期间可另起 `.venv/bin/python scripts/report_halfcheetah_beta1_150k_local.py`，它在固定的 20 个环境 seed 上评估 20k 和 150k 检查点，并汇总每个训练 seed 的回报。

## 验证

```bash
python -m pytest -m 'not slow'
# SAC、PPO、flow：实际训练 → 保存 → 新进程重建 → 固定 seed 独立评估
python scripts/verify_framework.py --include-mujoco
```

本次记录见 [重构验证报告](docs/framework_validation.md)。验证工具打印报告路径，并保存每次训练/评估日志和 `summary.json`。检查实际梯度更新、有限 loss、检查点校验和及评估 CSV。短验证证明流程可用，不代表算法收敛或性能比较结论。

训练产物：`config_resolved.yaml`、`manifest.json`、`metrics.jsonl`、`events.jsonl`、`evaluation/{episodes.csv,summary.json}`、`checkpoints/{last,best,final}.pt` 及校验和。独立评估写入新的 `outputs/evals/` 目录。

历史 flow 数值问题仍单独记录：Q 重加权双峰 slow 测试曾未达目标阈值，详见 [研究说明](docs/pgofp_research.md) 与 [复现偏离](docs/reproduction_notes.md)。`inspect`、`benchmark_latency`、`export` 是原有 flow 诊断工具，未定义为通用算法导出协议。
