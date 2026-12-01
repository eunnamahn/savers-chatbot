import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from metrics import bootstrap_ci, percentile, rate, summarize  # noqa: E402


def test_rate_empty_is_none():
    assert rate([]) is None and bootstrap_ci([]) is None


def test_ci_contains_point_and_is_deterministic():
    flags = [True] * 6 + [False] * 22
    lo, hi = bootstrap_ci(flags)
    assert lo <= 6 / 28 <= hi and bootstrap_ci(flags) == (lo, hi)


def test_all_true_ci_degenerate():
    assert summarize([True] * 6)["ci95"] == [1.0, 1.0]


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == 2 and percentile([1, 2, 3, 4], 95) == 4
