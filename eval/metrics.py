"""비율과 95% 구간. 외부 의존 없음.

기본 구간은 윌슨(Wilson) 점수 구간이다. 문항 단위 부트스트랩은 0건이나 전부(0/12, 35/35)일 때
[0%, 0%]처럼 폭이 0인 구간을 내서 불확실성을 숨긴다(재표본이 모두 같은 값). 그래서 보고에는 윌슨을 쓰고,
부트스트랩 구간은 참고용으로 함께 남긴다(`ci95Bootstrap`). 2026-12-03 변경.
"""

from __future__ import annotations

import math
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


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float] | None:
    """이항 비율의 윌슨 점수 구간. k=0이나 k=n에서도 폭이 0이 되지 않는다."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, center - half)  # 부동소수 오차로 1e-17 같은 값이 남지 않게
    hi = 1.0 if k == n else min(1.0, center + half)
    return (lo, hi)


def summarize(flags: Sequence[bool]) -> dict:
    k, n = int(sum(flags)), len(flags)
    ci = wilson_ci(k, n)
    boot = bootstrap_ci(flags)
    return {
        "count": k,
        "n": n,
        "rate": rate(flags),
        "ci95": list(ci) if ci else None,
        "ci95Method": "wilson",
        "ci95Bootstrap": list(boot) if boot else None,
    }


def percentile(values: Sequence[float], q: float) -> float | None:
    """최근접 순위 방식 백분위."""
    if not values:
        return None
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, round(q / 100 * len(ordered) + 0.5) - 1))
    return ordered[k]
