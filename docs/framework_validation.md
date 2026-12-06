# RL Harness 重构验证（2026-12-02）

## 环境复用

使用仓库原有 `.venv/bin/python`：Python 3.12.11，macOS arm64，CPU，Torch 2.14.1、Gymnasium 1.4.0、MuJoCo 3.16.0、OmegaConf 2.4.0。没有重建虚拟环境或下载依赖，只在当前环境注册了 `rlharness` 的 editable 入口。

`python -m rlharness validate_install` 已验证 JVP、MuJoCo reset/step、TensorBoard 与配置依赖。环境检查日志：[environment.log](../outputs/validation/framework_refactor_20261202/environment.log)。

## 训练与独立评估

执行：

```bash
.venv/bin/python scripts/verify_framework.py --include-mujoco \
  --output-dir outputs/validation/framework_refactor_20261202
```

| 环境 | 算法 | 真实训练 transitions | 优化器更新 | 新进程评估回合 |
|---|---|---:|---:|---:|
| toy | SAC | 64 | 14 | 2 |
| toy | PPO | 64 | 16 | 2 |
| toy | Gaussian flow | 64 | 14 | 2 |
| InvertedPendulum-v5 | SAC | 64 | 14 | 2 |
| InvertedPendulum-v5 | PPO | 64 | 16 | 2 |
| InvertedPendulum-v5 | Gaussian flow | 64 | 14 | 2 |

六组全部通过。验证包括有限 loss、实际更新、检查点与 SHA256 sidecar、独立进程重建、恢复后的计数器、固定评估环境 seed，以及评估 JSON / CSV。完整日志与产物路径见 [summary.json](../outputs/validation/framework_refactor_20261202/summary.json)。

另外运行了 `prior_flame_m + PID` 的真实 MuJoCo 训练与新进程评估：64 transitions、14 次更新、2 个评估回合，全部完成。产物位于 `outputs/validation/framework_prior_pid_20261202/`。

## 兼容性与恢复

- 原 `pgofp` Python 导入与 `rlharness` 指向同一模块、类型、异常及注册表；旧 CLI 与脚本仍可运行。
- 加载重构前 `outputs/experiments/validation_small/` 中的 Gaussian flow `final.pt` 并完成评估，产物位于 `outputs/validation/framework_legacy_checkpoint/`。
- 外部 SAC 插件仅通过模块注册，无需修改核心工厂或 YAML，检查点在新进程中自动导入保存的插件并完成评估。
- PPO 已验证部分 rollout、单样本 minibatch、策略参数变化、episode_restart、中断保存和 exact_resume 明确拒绝。
- 恢复到新目录时从原 run 加载 replay；独立评估及评估异常后正确恢复 agent 训练模式。

## 回归与静态检查

**非 slow 主回归：210 passed、2 deselected（slow）、无失败。** 两个 warning 来自原有 Torch JIT 弃用及 SAC 指标张量转标量提示。

完整非 slow 回归日志：[regression.log](../outputs/validation/framework_refactor_20261202/regression.log)。测试包括原有数学、环境、控制器、flow、恢复、日志、fusion mock 与实验矩阵，以及新增插件、PPO 生命周期和 CLI 工作流测试。

最终检查又补齐了插件 `algorithm.params` 的恢复兼容指纹；随后插件、跨进程评估、replay 恢复及旧包兼容的 **22 项专项测试全部通过**，见 [plugin_regression.log](../outputs/validation/framework_refactor_20261202/plugin_regression.log)。无插件的历史检查点指纹保持兼容。

新增与修改的框架入口通过 Ruff `F,E9` 检查。源码编译检查排除 exFAT 的 `._*` 元数据文件后通过。两个双摆启动脚本通过 `bash -n`，`git diff --check` 通过。

## 历史矩阵名称校正

`git show HEAD:configs/experiment/double_pendulum_prior_beta_300k.yaml` 已包含名为 `double_pendulum_mpc_beta_sweep_200k_v1` 的配置。该矛盾在重构前存在，导致五个 300k 测试失败。

原 200k 配置完整保留为 `double_pendulum_mpc_beta_200k.yaml`，包括五个 beta 的执行顺序和 15 组实验。300k 配置恢复为 PPO/MPC × 三个 beta × 三个 seed，共 18 组；分别使用 `launch_double_pendulum_200k.sh` 和 `launch_double_pendulum_300k.sh`。没有启动正式大预算实验，也没有改写历史实验数据。

## 验证边界

本次证明训练、持久化、恢复与评估接口可用。64-step 验证不证明收敛，不构成算法性能比较。未在本机验证 CUDA；MPS、真实 HFM 和官方 FLAME 占位状态不变。

原 flow 双峰 Q 重加权 slow 数值问题未在本次重构中修复，两个 slow 测试不属于本次非 slow 回归；背景见 [PGOFP 研究说明](pgofp_research.md)。
