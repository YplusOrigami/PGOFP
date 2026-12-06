#!/usr/bin/env python3
"""Registered continuation: preserve the winning capacity run and extend its budget."""

import json
import shutil
from pathlib import Path

import torch
from improve_kappa_fm import DATA, ROOT, SOURCES, event, now, qualify, render_report

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_fm_improvements import fit_feature_fm
from rlharness.experiments.kappa_mujoco_data import file_hash


def main():
    torch.set_num_threads(1)
    name = "step10_capacity_longer"
    parent, folder = ROOT / "step09_capacity", ROOT / name
    parent_p = json.loads((parent / "preregistered.json").read_text())
    parent_q = json.loads((parent / "qualification.json").read_text())
    if parent_q["passed"]:
        raise ValueError("do not extend a qualified teacher before student verification")
    spec = {**parent_p["spec"], "name": name, "steps": 60000,
            "starting_step": 20000, "comparison_parent": "step09_capacity"}
    sources = SOURCES + [str(Path(__file__).relative_to(Path.cwd()))]
    folder.mkdir(exist_ok=True)
    path = folder / "preregistered.json"
    if path.exists() and (folder / "qualification.json").exists():
        historical = json.loads(path.read_text())
        for source, sha in historical["input_sha256"].items():
            assert file_hash(source) == sha
        for source, sha in historical["source_sha256"].items():
            assert file_hash(folder / "source_snapshot" / source) == sha
        print("reused completed continuation; input and archived-source hashes verified", flush=True)
        return
    if path.exists():
        p = json.loads(path.read_text())
        for f, sha in p["input_sha256"].items():
            assert file_hash(f) == sha, f
        for f, sha in p["source_sha256"].items():
            assert file_hash(f) == sha, f
    else:
        inputs = {**parent_p["input_sha256"],
                  **{str(parent / f): file_hash(parent / f) for f in ["best.pt", "last.pt", "qualification.json"]}}
        p = {**parent_p, "time": now(), "step": name, "spec": spec,
             "change": "延续256³模型，增加40k更新至累计60k",
             "motivation": "step09最坏KS降至0.1749，容量增加有收益；继续原模型以区分训练预算不足与表示限制，保留失败和最优历史检查点。",
             "fixed": "step09相同标签、状态、评分器、网络、LR；完整继承模型/EMA/Adam/两路RNG；只增加40k更新",
             "continuation": "父检查点逐项原样继承；只在新目录把训练预算元数据改为60k；绝不修改父检查点",
             "input_sha256": inputs, "source_sha256": {f: file_hash(f) for f in sources}}
        save_json(path, p)
        for source in sources:
            destination = folder / "source_snapshot" / source
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        event(name, "registered", change=p["change"], motivation=p["motivation"])
    if not (folder / "last.pt").exists():
        state = torch.load(parent / "last.pt", map_location="cpu", weights_only=False)
        assert state["step"] == spec["starting_step"]
        assert state["spec"] == parent_p["spec"]
        assert state["label_bank_sha256"] == file_hash(DATA / "label_bank.pt")
        # The model, EMA, optimizer and RNG tensors are not transformed or reset.
        state["parent_spec"] = state["spec"]
        state["spec"] = spec
        torch.save(state, folder / "last.pt")
        shutil.copy2(parent / "best.pt", folder / "best.pt")
        save_json(folder / "continuation_manifest.json", {
            "parent_last_sha256": file_hash(parent / "last.pt"), "initial_child_last_sha256": file_hash(folder / "last.pt"),
            "initial_best_sha256": file_hash(folder / "best.pt"), "tensor_state_unchanged": True,
            "metadata_changed": ["name", "steps", "starting_step", "comparison_parent"]})
    render_report()
    fit_feature_fm(DATA, folder, p["spec"])
    qualify(name)


if __name__ == "__main__":
    main()
