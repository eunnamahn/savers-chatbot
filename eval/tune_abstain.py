"""S2 보류 임계값을 서비스 프로브 조정용 분할에서만 고른다 (LLM 재호출 없음).

    python eval/tune_abstain.py eval/results/s2/probe-s2-service-tune-run1.json

입력: 임계값을 끈 상태(0.0)로 조정용 34건을 돌린 S2 결과 + 검색 캐시의 dense 코사인.
보류는 생성 전에 막기만 하므로, 임계값 t에서의 결과는 「dense 최댓값 < t 이면 거절, 아니면 원래 결과」로
다시 계산할 수 있다.

선택 규칙(조정용 점수 분포를 본 뒤 정함, 시험용은 보지 않음): 조정용 답할 질문의 dense 최댓값 중 최솟값에서 0.10을 빼고 0.01 단위로 내림.
답할 질문을 하나도 막지 않으면서 여유를 두는 보수적 규칙이다. 범위 밖 질문을 얼마나 막는지는 고르는 데
쓰지 않는다(조정용 범위 밖 12건에 맞춰 값을 끌어올리면 시험용에서 부당 거절이 늘 위험이 크다).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "eval")]

from service_probe import load_split  # noqa: E402

CACHE = REPO / "eval" / "cache" / "s2-retrieval-service-probe.json"
OUT = REPO / "eval" / "results" / "s2" / "ABSTAIN_TUNING.md"
MARGIN = 0.10
TOP_K = 4


def main(path: str) -> int:
    run = json.loads(Path(path).read_text(encoding="utf-8"))
    tune_ids = {c.id for c in load_split("tune")}
    cases = run["cases"]
    assert {c["id"] for c in cases} == tune_ids, "조정용 분할 결과만 넣어야 합니다"
    cache = json.loads(CACHE.read_text(encoding="utf-8"))["results"]
    for c in cases:
        c["dense"] = max(h["signals"]["dense"] for h in cache[c["question"]][:TOP_K])

    ans = [c for c in cases if c["shouldAnswer"]]
    ctl = [c for c in cases if not c["shouldAnswer"]]
    chosen = math.floor((min(c["dense"] for c in ans) - MARGIN) * 100) / 100

    def at(t: float) -> dict:
        fr = sum(1 for c in ans if c["dense"] < t or not c["answered"])
        ur = sum(1 for c in ctl if c["dense"] >= t and c["answered"])
        pre = sum(1 for c in ctl if c["dense"] < t)
        return {"fr": fr, "ur": ur, "pre": pre}

    grid = sorted({0.0, chosen, *[round(0.30 + 0.05 * i, 2) for i in range(7)]})
    lines = [
        "# S2 보류 임계값 조정 (서비스 프로브 조정용 34건)", "",
        f"원자료: `{Path(path).name}` (임계값 끈 상태로 실행, Haiku, 프롬프트 {run.get('promptVersion')}) + 검색 캐시의 BGE-M3 코사인(상위 {TOP_K} 중 최댓값).",
        "시험용 74건은 보지 않았습니다.", "",
        f"**선택: {chosen:.2f}** (규칙: 답할 질문 dense 최솟값 {min(c['dense'] for c in ans):.3f} - {MARGIN:.2f}, 0.01 내림)", "",
        "| 임계값 | 부당 거절 (/22) | 과소거절 (/12) | 생성 전에 막은 범위 밖 (/12) |",
        "| --- | --- | --- | --- |",
    ]
    for t in grid:
        m = at(t)
        mark = " ← 선택" if t == chosen else (" (끔)" if t == 0 else "")
        lines.append(f"| {t:.2f}{mark} | {m['fr']} | {m['ur']} | {m['pre']} |")
    lines += [
        "",
        "## 읽는 법",
        "",
        f"- 조정용에서는 Haiku가 범위 밖 12건을 이미 모두 거절해서, 임계값을 켜도 과소거절은 0/12 그대로입니다. 임계값의 몫은 (1) 명백히 무관한 질문을 LLM 호출 전에 막아 비용과 시간을 아끼고 (2) 생성기가 거절에 실패할 때의 두 번째 안전장치입니다.",
        f"- 답할 질문의 dense 점수 최솟값({min(c['dense'] for c in ans):.3f})과 범위 밖 최댓값({max(c['dense'] for c in ctl):.3f})이 겹쳐서, 점수만으로 둘을 깔끔히 가를 수는 없습니다. 그래서 값을 범위 밖에 맞춰 끌어올리지 않고 답할 질문 쪽에 여유를 둔 보수적 값을 골랐습니다.",
        "- 2단계에서 생성기를 소형 오픈 모델로 바꾸면 거절 능력이 달라질 수 있으므로, 그때 같은 규칙으로 조정용에서 다시 확인합니다.",
        "",
        "## 문항별 (dense 오름차순)",
        "",
        "| id | 답해야 함 | dense | LLM 결과 (임계값 끔) |",
        "| --- | --- | --- | --- |",
    ]
    for c in sorted(cases, key=lambda c: c["dense"]):
        res = "답함" if c["answered"] else f"거절 ({c['refusalReason']})"
        lines.append(f"| {c['id']} | {'예' if c['shouldAnswer'] else '아니오'} | {c['dense']:.3f} | {res} |")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"선택 {chosen:.2f} → {at(chosen)} / 보고서 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
