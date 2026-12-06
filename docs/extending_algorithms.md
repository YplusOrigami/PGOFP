# 接入算法

## 注册一个 off-policy agent

插件是普通 Python 模块。例如项目根目录 `my_algorithms.py`：

```python
from rlharness.api import BaseAgent, register_algorithm

@register_algorithm(
    "my_algorithm",
    defaults={"params": {"hidden": [128, 128]},
              "forces": {"source.kind": "gaussian"}},
    description="My off-policy learner",
)
class MyAgent(BaseAgent):
    def __init__(self, cfg, env_spec, builder, device):
        # 初始化策略、Q、优化器；参数从 cfg.algorithm.params 获取。
        # builder.dim 为条件维度，env_spec.action_dim 为动作维度。
        ...

    def act(self, ctx, spec, norm, generator, *, deterministic=False, K=1):
        # cond = builder.build(ctx, norm, spec)
        # 返回 ActionResult(action_norm=[B,A]，范围 [-1,1])。
        # 推理应关闭 autograd；随机操作使用传入的 generator。
        ...

    def update(self, batch, uctx):
        # batch.ctx / next_ctx；action_command_norm；reward；bootstrap_mask。
        # bootstrap_mask=1-terminated，truncated 仍 bootstrap。
        # 返回 UpdateResult(metrics={...}, did_actor_update=...)。
        # uctx: 冻结的 spec / norm，命名 rng，env_transitions，do_actor。
        ...

    def state_dict(self):
        # 策略、Q、目标网络、优化器、温度、内部计数器等全部可恢复状态。
        ...

    def load_state_dict(self, state):
        ...
```

这是接口骨架，需要补充学习公式。内置 `SACAgent` 是完整学习算法参考；[random_policy 示例](../examples/plugins/random_policy.py) 是完整可执行的无学习基线，使用 `updates=False` 禁止调度梯度更新。

```bash
python -m rlharness train 'plugins=[my_algorithms]' algorithm=my_algorithm env=toy \
  algorithm.params.hidden='[64,64]' experiment=smoke
python -m rlharness algorithms 'plugins=[my_algorithms]'
```

算法默认值使用 `AlgorithmCfg` 的字段；算法独有参数放入 `params`。未知框架字段仍报错。无需创建 `configs/algorithm/my_algorithm.yaml`；若希望使用配置文件，也可创建同名 YAML，覆盖注册的默认值。重复注册报错，避免同名算法被静默替换。

`register_algorithm` 同时接受装饰器和 `register_algorithm(name, factory, ...)` 形式。可传 `validator(cfg)`，返回 warning 列表，或抛出 `ConfigError` 拒绝不合法参数。

## 接入自带训练循环的算法

```python
from rlharness.api import register_algorithm

register_algorithm(
    "external_learner",
    runner_factory=lambda cfg, run_dir=None: ExternalRunner(cfg, run_dir=run_dir),
    defaults={"params": {}, "forces": {"source.kind": "gaussian"}},
)
```

runner 最小契约：

| 成员 | 行为 |
|---|---|
| `cfg`, `run_dir`, `env_transitions` | 配置、产物目录、真实环境 transition 计数 |
| `build()` | 构造资源，返回自身 |
| `train()` | 训练并写入产物；返回含 `outcome`、`env_transitions`、`gradient_steps` 的字典 |
| `load_state(state, mode)` | 恢复检查点，检查兼容性，拒绝不支持的恢复模式 |
| `evaluate_frozen(episodes, seed_base, *, deterministic=False, K=None, max_steps=None)` | 返回 `(list[EpisodeResult], SourceSpec)`，冻结训练状态，使用独立评估环境 |
| `close()` | 释放环境和写入器，可重复调用 |

使用 `training.checkpoint.CheckpointManager` 写入 `checkpoints/{last,final}.pt` 及 sidecar；最少包含 `cfg_yaml`、`counters.env_transitions` 与重建所需学习器状态。公共 `runner_from_checkpoint` 自动根据 `cfg_yaml` 的算法和插件构造正确 runner，再调用 `load_state`。完整参考实现是 `training/ppo_runner.py`。

训练数据、归一化、优化器和 RNG 的保存/恢复由自定义 runner 负责。声明 unsupported 模式应明确报错，不能悄悄降级；`max_steps` 触发的评估停止应记为 truncated。请添加跨进程训练 → 检查点 → 评估测试，避免插件只在当前 Python 进程中工作。
