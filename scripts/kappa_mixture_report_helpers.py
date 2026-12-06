"""Readable diagnostic sections shared by the two density-control reports."""


def diagnostic_lines(diagnostic, checks, coverage=False):
    if not diagnostic:
        return []
    fit = diagnostic["matched_fitting"] if coverage else diagnostic["fitting"]
    lines = ["", "## 完成后的拟合诊断", "",
             "与第15—20步相同的32个原训练状态、16个验证状态和2048个新源噪声；缓存噪声为256个，排除κ1。混合采样不保持数值教师的传输耦合，故不比较配对RMSE。", "",
             "| 状态/噪声 | 潜变量KS中位数 | 最坏KS | 平均NLL | 权重有效分量中位数 | 最小σ |", "|---|---:|---:|---:|---:|---:|"]
    for r in fit["summaries"]:
        lines.append(f"| {r['split']} | {r['median_ks']:.6f} | {r['worst_ks']:.6f} | {r['mean_nll']:.5f} | {r['median_effective_components']:.3f} | {r['minimum_std']:.5f} |")
    lines += ["", "有效分量数=exp(权重熵)，仅反映分量权重分散程度，不等于动作分布的峰数；NLL也不代替CDF验收。通用教师审计保留的配对RMSE不用于本家族结论。"]
    if coverage:
        lines += ["", "另从3584个新增训练状态中固定抽32个；这些状态未与第21步训练状态混作同一组比较。", "",
                  "| 新增状态诊断 | KS中位数 | 最坏KS |", "|---|---:|---:|"]
        for r in diagnostic["added_fitting"]["summaries"]:
            lines.append(f"| {r['split']} | {r['median_ks']:.6f} | {r['worst_ks']:.6f} |")
    lines += ["", "## 完整策略时延", "",
              "本机CPU单线程、batch1，20次暖身、7组各50次调用；下表为组平均耗时的中位数。包含采样、Dtrain归一化、固定Q特征/响应探针和PPO解码；不包含环境step。", "",
              "| 策略 | 毫秒/动作 |", "|---|---:|"]
    for r in diagnostic["latency"]["rows"]:
        lines.append(f"| {r['policy']} | {r['median_ms']:.4f} |")
    if checks:
        lines += ["", "## 完整性与软件验证", "",
                  f"完整回归{checks['regression_passed']}项通过，{checks['slow_deselected']}项slow排除；定向静态检查通过。输入/源码快照、缓存与教师绑定、冻结Q和白化、κ1恒等、20k终点以及source RNG均已核对。"]
    lines += ["", "所有结果来自同一开发管线，不能解释为独立训练复现或封存测试结论。"]
    return lines
