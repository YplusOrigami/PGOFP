#!/usr/bin/env python3
"""Verify the coverage-only change and compare on identical original states."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from audit_kappa_mixture_student import fit, verify
from audit_kappa_rank_student_round import timing
from improve_kappa_fm import DATA, ROOT, now
from run_kappa_mixture_coverage import CACHE, FOLDER, SOURCE, register

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mixture_student import load_mixture_student
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.experiments.kappa_response_student import load_response_student


def main(tests_log, lint_log):
    torch.set_num_threads(1)
    p = register()
    actor, norm, teacher, cache = verify(p, tests_log, lint_log, FOLDER, CACHE,
                                       "src/rlharness/experiments/kappa_mixture_coverage.py")
    source = torch.load(SOURCE, map_location="cpu", weights_only=False)
    metadata = torch.load(DATA / "data.pt", map_location="cpu", weights_only=False)
    assert cache["kind"] == "rank_mixture_coverage_cache.v1" and len(cache["indices"]) == 4096
    assert len(cache["indices"].unique()) == 4096
    assert set(cache["indices"].tolist()).issubset(set(metadata["splits"]["train"].tolist()))
    assert cache["coverage_bindings"]["source_cache_sha256"] == file_hash(SOURCE)
    assert cache["coverage_bindings"]["code_sha256"] == file_hash("src/rlharness/experiments/kappa_mixture_coverage.py")
    assert cache["target_formula_bit_exact_checked"] and not cache["derivative_labels_generated"]
    for field in ["noise", "targets", "features", "obs_raw"]:
        assert torch.equal(cache[field][:512], source[field]), field
    assert torch.equal(cache["indices"][:512], torch.as_tensor(source["indices"]))
    for field in ["feature_center", "feature_scale"]:
        assert torch.equal(cache[field], source[field]), field
    previous = torch.load(ROOT / "rank_mixture21/last.pt", weights_only=False)
    current = torch.load(FOLDER / "last.pt", weights_only=False)
    assert torch.equal(previous["source_rng"], current["source_rng"])
    # All non-data architecture/optimizer inputs stay equal, including the initialization seed.
    assert {k: v for k, v in p["spec"].items() if k != "coverage_states"} == previous["recipe"]["spec"]
    correction = p["implementation_corrections"]
    original_p = json.loads(Path(correction["original_protocol"]).read_text())
    for path, sha in original_p["sources"].items():
        assert file_hash(Path(correction["source_archive"]) / path) == sha
    inputs = [FOLDER / name for name in ["preregistered.json", "qualification.json", "best.pt", "last.pt", "cache_manifest.json"]]
    inputs += [ROOT / "rank_mixture21/diagnostic.json", ROOT / "rank_mixture21/best.pt", SOURCE]
    sources = ["scripts/audit_kappa_mixture_coverage.py", "scripts/audit_kappa_mixture_student.py", "scripts/audit_kappa_rank_student_round.py"]
    protocol = {"time": now(), "diagnostic_only": True,
                "comparison": "same original32 training/16 validation states and source noise as step21, plus an independent32 added-state sample; no paired transport RMSE",
                "inputs": {str(f): file_hash(f) for f in inputs}, "sources": {f: file_hash(f) for f in sources}}
    path = FOLDER / "diagnostic_preregistered.json"
    if path.exists():
        old = json.loads(path.read_text())
        protocol["time"] = old["time"]
        assert old == protocol
    else:
        save_json(path, protocol)
        for f in sources:
            dest = FOLDER / "diagnostic_source_snapshot" / f
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
    if not (FOLDER / "diagnostic.json").exists():
        matched = fit(actor, norm, teacher, source)
        save_json(FOLDER / "matched_fitting.json", matched)
        added = {**cache}
        for field in ["indices", "obs_raw", "noise", "targets", "features"]:
            added[field] = cache[field][512:]
        added_fit = fit(actor, norm, teacher, added)
        # The validation rows are identical here; retain only the added training-state rows.
        added_fit["rows"] = [r for r in added_fit["rows"] if r["split"].startswith("train")]
        added_fit["summaries"] = [r for r in added_fit["summaries"] if r["split"].startswith("train")]
        old_actor = load_mixture_student(ROOT / "rank_mixture21/best.pt")[0]
        baseline = load_response_student(ROOT / "rank_response20_sobolev/best.pt")[0]
        latency = timing({"response_sobolev": baseline, "mixture512": old_actor, "mixture4096": actor}, teacher, norm, source["obs_raw"][:10])
        save_json(FOLDER / "diagnostic.json", {"time": now(), "matched_fitting": matched, "added_fitting": added_fit,
                  "latency": latency, "diagnostic_only": True, "new_environment_steps": 0, "final_test_used": False})
    checks_path = FOLDER / "checks/verification.json"
    checks = json.loads(checks_path.read_text())
    checks.update({"all4096_states_train_only": True, "old512_noise_targets_features_unchanged": True,
                   "original_whitening_unchanged": True, "same_source_rng_as_step21": True,
                   "original_target_formula_bit_exact": True, "failed_attempt_sources_archived": True})
    save_json(checks_path, checks)
    from report_kappa_mixture_coverage import report
    report()
    print("coverage-only integrity/fit/latency audit completed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tests-log", type=Path, required=True)
    parser.add_argument("--lint-log", type=Path, required=True)
    args = parser.parse_args()
    main(args.tests_log, args.lint_log)
