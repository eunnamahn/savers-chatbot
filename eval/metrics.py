"""비율과 문항 단위 부트스트랩 95% 구간. 외부 의존 없음, 시드 고정."""

from __future__ import annotations

import random
from collections.abc import Sequence


def rate(flags: Sequence[bool]) -> float | None:
    """분모가 0이면 None. 0.0으로 채우면 완벽한 결과처럼 읽힌다."""
    return None if not flags else sum(flags) / len(flags)


def bootstrap_ci(
    flags: Sequence[bool], *, n_boot: int = 10_000, seed: int = 20261202, alpha: float = 0.05
) -> tuple[float, float] | None:
    """문항을 복원 추출해 비율의 백분위 구간을 낸다."""
    if not flags:
        return None
    rng = random.Random(seed)
    values = [1 if f else 0 for f in flags]
    n = len(values)
    stats = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = stats[int((alpha / 2) * n_boot)]
    hi = stats[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (lo, hi)


def summarize(flags: Sequence[bool]) -> dict:
    ci = bootstrap_ci(flags)
    return {
        "count": int(sum(flags)),
        "n": len(flags),
        "rate": rate(flags),
        "ci95": list(ci) if ci else None,
    }


def percentile(values: Sequence[float], q: float) -> float | None:
    """최근접 순위 방식 백분위."""
    if not values:
        return None
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, round(q / 100 * len(ordered) + 0.5) - 1))
    return ordered[k]
