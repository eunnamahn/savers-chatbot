"""S2 검색 결과를 미리 계산해 커밋한다 (LLM 실측을 torch 없는 PC에서 돌리려고).

    pip install -e ".[rag]"
    python scripts/build_retrieval_cache.py

    python scripts/build_retrieval_cache.py --probe service   # 서비스 프로브 108건

팀 프로브 또는 서비스 프로브 질문만 넣는다. 논문 A 문항은 넣지 않는다(GUARDRAILS.md).
검색 결과를 저장만 하고 지표는 계산하지 않는다(시험용 분할을 미리 보지 않으려고).
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "baseline"), str(REPO / "eval" / "baseline"), str(REPO / "eval")]

import argparse  # noqa: E402

from false_refusal_set import load_cases  # noqa: E402
from service_probe import load_all as load_service  # noqa: E402

from savers_chatbot.config import S2_CACHE  # noqa: E402
from savers_chatbot.corpus import chunks  # noqa: E402
import os  # noqa: E402

from savers_chatbot.hybrid import (  # noqa: E402
    DENSE_MODEL,
    RRF_K,
    HybridRetriever,
    OnnxBgeM3,
    corpus_fingerprint,
)

CACHE_DEPTH = 10  # 상위 10까지 저장. top_k를 4에서 바꿔 보는 실험도 다시 계산 없이 한다.


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", choices=["team", "service"], default="team")
    args = parser.parse_args()
    questions = (
        [c.question for c in load_cases()] if args.probe == "team" else [c.question for c in load_service()]
    )
    target = S2_CACHE if args.probe == "team" else S2_CACHE.with_name("s2-retrieval-service-probe.json")
    corpus = chunks()
    # BGE_M3_DIR로 이미 받아 둔 모델 폴더를 지정할 수 있다 (없으면 HF 캐시로 내려받음).
    retriever = HybridRetriever(corpus, encoder=OnnxBgeM3(os.environ.get("BGE_M3_DIR")))
    results = {}
    for question in questions:
        hits = retriever.search(question, top_k=CACHE_DEPTH)
        results[question] = [
            {"id": h.id, "score": h.score, "signals": h.signals} for h in hits
        ]
    payload = {
        "generatedAt": datetime.now(UTC).isoformat(),
        "denseModel": DENSE_MODEL,
        "sparse": "BM25(k1=1.5, b=0.75) over char bigrams",
        "fusion": f"RRF k={RRF_K}",
        "corpusFingerprint": corpus_fingerprint(corpus),
        "depth": CACHE_DEPTH,
        "questions": "team chat_answerable_v0 (34)" if args.probe == "team" else "service_probe_v1 (108)",
        "results": results,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(results)}건 저장: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
