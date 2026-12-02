"""서비스 프로브 검토표(eval/probes/service/REVIEW.md)를 만든다.

표 칸 안의 원문 청크에는 줄바꿈과 '|'가 섞여 있어 그대로 넣으면 마크다운 표가 깨진다.
칸에 넣기 전에 줄바꿈은 공백으로, '|'는 '\\|'로 바꾼다.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "baseline"), str(REPO / "eval")]

from savers_chatbot.corpus import chunks  # noqa: E402
from service_probe import SPLIT_PATH, load_all  # noqa: E402

OUT = REPO / "eval" / "probes" / "service" / "REVIEW.md"


def cell(text: str, limit: int | None = None) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    if limit and len(t) > limit:
        t = t[:limit] + "…"
    return t.replace("|", "\\|")


def main() -> int:
    cs = chunks()
    tune = set(json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["tune"])
    lines = [
        "# 서비스 프로브 v1 검토표", "",
        "작성: Claude 초안(2026-12-02). 검토: 안은남 완료(2026-12-03). 108건 모두 통과, 수정 문항 없음. 판정 기록: review_2026-12-03.xlsx. 분할은 이 상태로 고정합니다.", "",
        "판정 기준: 답할 질문은 근거 청크 내용만으로 답이 나와야 하고, 범위 밖 질문은 호우·홍수 국민행동요령으로 답할 수 없어야 합니다. 같은 주제인데 답이 없는 질문(HN)은 넣지 않았습니다.", "",
        "## 답할 질문 72", "",
        "| id | 분할 | 유형 | 질문 | 근거 청크 |",
        "| --- | --- | --- | --- | --- |",
    ]
    others: dict[str, list[str]] = {}
    for c in load_all():
        split = "조정" if c.id in tune else "시험"
        if c.should_answer:
            hits = [x for x in cs if c.anchor_in(x.text)]
            ev = "<br>".join(f"{x.id}: {cell(x.text, 90)}" for x in hits[:2])
            lines.append(f"| {c.id} | {split} | {c.stratum[2:]} | {cell(c.question)} | {ev} |")
        else:
            others.setdefault(c.stratum[2:], []).append(f"- {c.id} ({split}) {c.question}")
    lines += ["", "## 범위 밖 질문 36", ""]
    for cat, rows in others.items():
        lines += [f"**{cat}**", "", *rows, ""]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"{OUT} ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
