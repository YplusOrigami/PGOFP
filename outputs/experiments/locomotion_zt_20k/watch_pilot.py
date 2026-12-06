#!/usr/bin/env python3
"""Run evaluations while waiting for the training matrix, then audit the final data."""

import json
import subprocess
import sys
import time

from run_pilot import OUT, PROPOSALS, SEED, TASKS


def evaluate(task, policy):
    path = OUT / "holdout" / task / policy / "episodes.csv"
    if not path.is_file():
        subprocess.run([sys.executable, str(OUT / "evaluate_pilot.py"), task, policy], check=True)


pending = {(task, proposal) for task in TASKS for proposal in PROPOSALS}
baselines = set(TASKS)
while pending or baselines:
    for task in sorted(baselines):
        path = OUT / "runs" / f"{task}__standard_normal__s{SEED}" / "config_resolved.yaml"
        if path.exists():
            evaluate(task, "frozen_ppo")
            baselines.remove(task)
    for task, proposal in sorted(pending):
        path = OUT / "runs" / f"{task}__{proposal}__s{SEED}" / "manifest.json"
        try:
            manifest = json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        if "summary" in manifest:
            if manifest["outcome"] == "completed":
                evaluate(task, proposal)
            pending.remove((task, proposal))
    if not (pending or baselines):
        break
    if (OUT / "exit_codes.json").exists():
        assert not pending and not baselines, (pending, baselines)
    time.sleep(15)
subprocess.run([sys.executable, str(OUT / "summarize.py")], check=True)
