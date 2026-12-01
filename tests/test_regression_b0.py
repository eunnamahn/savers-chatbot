"""LLM 없이 도는 회귀 테스트: S1 배선(검색·보류)이 B0와 같은 검색 결과를 내는가.

`s1-echo`는 S1과 같은 검색기·보류 단계에 판단 없는 생성기를 끼운 것이다. 그래서 여기 숫자가
B0(팀 문서 FALSE_REFUSAL.md, 0단계 재현)와 다르면 생성기가 아니라 검색·보류가 바뀐 것이다.
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "eval"))

from run_probe import run  # noqa: E402

B0 = json.loads((REPO / "eval/results/b0/false-refusal-b0.json").read_text(encoding="utf-8"))
B0_REAL = {c["id"]: c for c in next(r for r in B0["runs"] if r["corpus"] == "real")["cases"]}


def test_echo_pipeline_reproduces_b0_numbers():
    s = run("s1-echo", "none")["summary"]
    assert (s["falseRefusal"]["count"], s["falseRefusal"]["n"]) == (1, 28)
    assert s["falseRefusalByReason"] == {"retrieval_empty": 1}
    assert (s["underRefusal"]["count"], s["underRefusal"]["n"]) == (6, 6)
    assert s["answeredWithoutAnchorRetrieved"]["count"] == 9
    assert s["citationFaithfulness"]["rate"] == 1.0


def test_echo_pipeline_matches_b0_case_by_case():
    for row in run("s1-echo", "none")["cases"]:
        b0 = B0_REAL[row["id"]]
        assert row["answered"] == b0["answered"], row["id"]
        assert row["topScore"] == b0["topScore"], row["id"]
        assert row["anchorRetrieved"] == (b0["anchorRank"] is not None), row["id"]


def test_s2_cached_retrieval_recall_and_no_regression_vs_bigram():
    """커밋된 S2 검색 캐시: 앵커 회수율 24/28, bigram이 찾던 앵커는 하나도 잃지 않음."""
    s2 = run("s2-echo", "none")
    assert s2["summary"]["anchorRecallAtK"]["count"] == 24
    s1 = {r["id"]: r for r in run("s1-echo", "none")["cases"]}
    for row in s2["cases"]:
        if s1[row["id"]]["anchorRetrieved"]:
            assert row["anchorRetrieved"], row["id"]
