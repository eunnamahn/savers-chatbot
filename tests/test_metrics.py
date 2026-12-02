import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from metrics import bootstrap_ci, percentile, rate, summarize, wilson_ci  # noqa: E402


def test_rate_empty_is_none():
    assert rate([]) is None and bootstrap_ci([]) is None


def test_ci_contains_point_and_is_deterministic():
    flags = [True] * 6 + [False] * 22
    lo, hi = bootstrap_ci(flags)
    assert lo <= 6 / 28 <= hi and bootstrap_ci(flags) == (lo, hi)


def test_bootstrap_degenerates_at_extremes_but_wilson_does_not():
    s = summarize([False] * 12)
    assert s["ci95Bootstrap"] == [0.0, 0.0]
    lo, hi = s["ci95"]
    assert lo == 0.0 and 0.2 < hi < 0.3  # 0/12의 95% 상한은 약 24%
    lo, hi = summarize([True] * 35)["ci95"]
    assert hi == 1.0 and 0.88 < lo < 0.92


def test_wilson_known_value():
    lo, hi = wilson_ci(2, 28)
    assert abs(lo - 0.0198) < 1e-3 and abs(hi - 0.2265) < 1e-3


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == 2 and percentile([1, 2, 3, 4], 95) == 4
