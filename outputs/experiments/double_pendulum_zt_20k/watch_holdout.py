#!/usr/bin/env python3
"""Evaluate each 20k endpoint as it becomes available."""

import json
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
pending = {f"{proposal}_s{seed}" for proposal in ("standard_normal", "replay_action") for seed in range(3)}
while pending:
    for name in sorted(pending):
        manifest_path = BASE / "runs" / name / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text())
        except json.JSONDecodeError:
            continue  # The training process may be replacing the manifest.
        if "summary" not in manifest:
            continue
        if manifest["outcome"] == "completed":
            assert manifest["summary"]["env_transitions"] == 20000
            if not (BASE / "holdout" / name / "episodes.csv").is_file():
                subprocess.run([sys.executable, str(BASE / "holdout.py"), name], check=True)
        pending.remove(name)
    if pending:
        time.sleep(20)
subprocess.run([sys.executable, str(BASE / "analyze_holdout.py")], check=True)
