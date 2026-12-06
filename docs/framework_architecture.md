# RL Harness 架构

## 分层与依赖

配置组合 `config.compose` → 显式加载插件 → `AlgorithmSpec` 注册信息 → `training.session.build_runner` → 算法对应 runner。

- `algorithms.registry` 是算法名称、默认参数、可选校验器、学习能力和构造器的唯一入口。配置组合、训练前校验、agent 构造、runner 分发和检查点重建均查询该注册信息。
- `training.runner.Runner` 实现通用 off-policy 生命周期。新 agent 仅实现动作、更新、状态保存和恢复，框架负责环境、控制器、归一化、回放、UTD 调度、日志与评估。
- `training.ppo_runner.PPORunner` 实现 on-policy 生命周期，复用 PPOTrainer 和独立 rollout buffer；同样输出检查点、manifest、指标与逐回合评估表。先验 PPO 制备继续支持独立 artifact 导出。
- 自带训练循环或来自其他库的算法可以注册 `runner_factory`，满足同一生命周期契约。
- `envs` 保留原环境实现，训练与评估使用不同实例。算法输出归一化动作，适配层负责物理动作映射。
- `controllers` / `priors` 是可选扩展，PGOFP 是框架内的算法之一。默认 SAC 与 PPO 不依赖控制先验。

## 持久化与可重复性

检查点包括 resolved config、算法状态、归一化状态、计数器与 RNG 状态，保存时写入 SHA256 sidecar。配置中的 `plugins` 一并保存；新评估进程先加载这些模块再构造原算法。改变插件实现之后应重新验证，模块路径本身不等同于代码版本锁定。

`runner_from_checkpoint` 使用检查点算法重建，独立评估冻结归一化与源参数，使用明确的环境 seed，输出单独评估目录。`max_steps` 可以限制评估回合，不计入训练预算。

恢复模式：`episode_restart` 保留学习器与计数器，重新开始环境回合；`weights_only` 开启新 run 和预算；`exact_resume` 要求快照与完整恢复能力。off-policy toy / fusion mock 支持 exact；PPO 当前仅支持前两种，不声称逐步一致。向量训练预算应为环境数量的整数倍；PPO 会缩短最后一个 rollout，不额外执行整轮预算。

## 命名与迁移

框架包名从 `pgofp` 改为 `rlharness`，Python 推荐导入 `rlharness.api`。`pgofp` 包通过别名加载相同模块，避免混用两种导入时出现两套注册表或异常类型。旧脚本继续存在。算法配置标识 `prior_flame_m` 等和历史输出目录保持有效，研究设计文档不改写其历史语义。

原 PGOFP README 存档于 `docs/pgofp_research.md`，历史实验结果与数据不搬迁。现有用户未提交的实验资料继续保留。

## 测试边界

测试验证接口、终止语义、更新、日志、恢复和跨进程评估。`scripts/verify_framework.py --include-mujoco` 使用真实 MuJoCo 验证 SAC/PPO/flow 训练与评估。短流程不能证明收敛；正式比较仍需统一预算、多 seed 和独立评估协议。

真实 HFM、官方 FLAME 占位和历史 flow 数值问题详见原研究文档。flow 专用密度、分布、时延和导出工具不属于通用 runner 必须实现的能力。
