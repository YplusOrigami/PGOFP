import copy

import pytest

from rlharness.experiments.kappa_paired_evaluation import paired_comparison


def episodes(offset=0):
    return {"gamma": 0.99, "cap": None, "rows": [
        {"seed": i, "return": 10 * i + offset, "discounted_return": i + 2 * offset,
         "length": 100, "terminated": False} for i in range(4)
    ]}


def test_pairing_aligns_shuffled_seeds_and_preserves_discounted_metric():
    first, second = episodes(3), episodes()
    second["rows"].reverse()
    comparison = paired_comparison(first, second, repeats=100)
    assert comparison["metrics"]["return"]["paired_bootstrap_95ci"] == [3, 3]
    assert comparison["metrics"]["discounted_return"]["mean_difference"] == 6
    assert comparison["return_wins"] == 4
    assert comparison["metrics"]["terminated"]["mean_difference"] == 0


@pytest.mark.parametrize("change", ["missing", "duplicate", "gamma", "cap", "nonfinite"])
def test_pairing_rejects_incompatible_or_invalid_evaluations(change):
    first, second = episodes(), copy.deepcopy(episodes())
    if change == "missing":
        second["rows"].pop()
    elif change == "duplicate":
        second["rows"][-1]["seed"] = 0
    elif change == "gamma":
        second["gamma"] = 0.9
    elif change == "cap":
        second["cap"] = 50
    else:
        second["rows"][0]["return"] = float("nan")
    with pytest.raises(ValueError):
        paired_comparison(first, second)
