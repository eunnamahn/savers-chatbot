"""서비스 파이프라인으로 팀 거절 프로브 34건을 돌린다 (S1부터).

    python eval/run_probe.py --variant s1-echo          # LLM 없음, CI와 같은 조건
    python eval/run_probe.py --variant s1               # ANTHROPIC_API_KEY 필요

프로브 정의와 앵커는 팀 프로브(`eval/probes/chat_answerable_v0.jsonl`, 작성 안은남)를
팀 로더(`eval/baseline/false_refusal_set.py`)로 읽는다. 논문 A 평가셋은 쓰지 않는다.

지표 정의
- 부당 거절: 앵커가 있는(답할 수 있는) 질문을 거절
- 과소거절: 대조군(답이 없는 질문)에 답함
- 엉뚱 근거 답변: 답했지만 앵커 청크가 검색 상위 k에 없음 (팀 정의 그대로)
- 앵커 인용 답변: 답했고 유효 인용 중 하나가 앵커 청크를 가리킴 (답변 근거 적중)
- 인용 충실도: 모델이 낸 인용 중 해당 청크에 글자 그대로 있는 비율 (거르기 전 기준)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for extra in (REPO / "baseline", REPO / "eval" / "baseline", REPO / "src", REPO / "eval"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from false_refusal_set import REAL_CORPUS, load_cases  # noqa: E402
from metrics import percentile, summarize  # noqa: E402
from service_probe import load_split  # noqa: E402

from savers_chatbot.config import LLM_VARIANTS, VARIANTS, build_pipeline  # noqa: E402
from savers_chatbot.generation import PROMPT_VERSION  # noqa: E402

# 100만 토큰당 USD (2026-12 기준, 인계 문서). 모델을 바꾸면 여기도 바꾼다.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.0, 10.0)}


def _cases(probe: str, split: str | None):
    """(id, question, shouldAnswer, anchor 판정 함수) 목록. 팀·서비스 프로브를 같은 모양으로."""
    if probe == "team":
        out = []
        for c in load_cases():
            anchor = c.anchor_for(REAL_CORPUS)
            out.append((c.id, c.question, c.should_answer, lambda t, a=anchor: bool(a) and a in t))
        return out, "team chat_answerable_v0 (34)"
    cases = load_split(split)
    label = f"service_probe_v1 {split} ({len(cases)})"
    return [(c.id, c.question, c.should_answer, c.anchor_in) for c in cases], label


def run(variant: str, model: str, probe: str = "team", split: str | None = None) -> dict:
    pipeline = build_pipeline(variant, model=model)
    cases, probe_label = _cases(probe, split)
    rows = []
    for case_id, question, should_answer, anchor_in in cases:
        start = time.perf_counter()
        result = pipeline.answer(question)
        latency = time.perf_counter() - start
        anchor_ids = {c.id for c in result.retrieved if anchor_in(c.text)}
        rows.append(
            {
                "id": case_id,
                "question": question,
                "shouldAnswer": should_answer,
                "answered": result.answered,
                "refusalReason": result.refusal_reason,
                "answer": result.answer,
                "citations": [vars(c) for c in result.citations],
                "invalidCitations": [vars(c) for c in result.invalid_citations],
                "retrievedIds": [c.id for c in result.retrieved],
                "topScore": result.retrieved[0].score if result.retrieved else None,
                "anchorRetrieved": bool(anchor_ids),
                "citesAnchor": any(c.chunk_id in anchor_ids for c in result.citations),
                "latencySec": round(latency, 4),
                "inputTokens": result.usage.input_tokens,
                "outputTokens": result.usage.output_tokens,
                "stopReason": result.stop_reason,
                # 거절 원인을 나중에 다시 볼 수 있게 모델 원문을 남긴다 (1차 실측에는 없었음).
                "generatorRaw": result.generator_raw,
            }
        )

    answerable = [r for r in rows if r["shouldAnswer"]]
    controls = [r for r in rows if not r["shouldAnswer"]]
    answered = [r for r in answerable if r["answered"]]
    reasons: dict[str, int] = {}
    for r in answerable:
        if not r["answered"]:
            reasons[r["refusalReason"]] = reasons.get(r["refusalReason"], 0) + 1
    cites_valid = [True] * sum(len(r["citations"]) for r in rows if r["answered"])
    cites_all = cites_valid + [False] * sum(len(r["invalidCitations"]) for r in rows)
    in_price, out_price = PRICES.get(model, (0.0, 0.0))
    llm_used = variant in LLM_VARIANTS
    cost = [
        (r["inputTokens"] * in_price + r["outputTokens"] * out_price) / 1e6 for r in rows
    ]
    latencies = [r["latencySec"] for r in rows]

    return {
        "generatedAt": datetime.now(UTC).isoformat(),
        "variant": variant,
        "model": model if llm_used else None,
        "promptVersion": PROMPT_VERSION if llm_used else None,
        "probe": probe_label,
        "topK": pipeline.top_k,
        "retriever": type(pipeline.retriever).__name__,
        "summary": {
            "falseRefusal": summarize([not r["answered"] for r in answerable]),
            "falseRefusalByReason": reasons,
            "underRefusal": summarize([r["answered"] for r in controls]),
            "answeredWithoutAnchorRetrieved": summarize(
                [r["answered"] and not r["anchorRetrieved"] for r in answerable]
            ),
            "answeredCitingAnchor": summarize([r["citesAnchor"] for r in answerable]),
            # 검색만의 지표: 앵커가 상위 k에 들어왔나 (생성기와 무관)
            "anchorRecallAtK": summarize([r["anchorRetrieved"] for r in answerable]),
            "citationFaithfulness": summarize(cites_all),
            "answeredCount": len(answered),
            "latencySec": {"p50": percentile(latencies, 50), "p95": percentile(latencies, 95)},
            "costUsd": {
                "total": round(sum(cost), 6),
                "perQuestion": round(sum(cost) / len(cost), 6) if cost else None,
            },
        },
        "cases": rows,
    }


def _fmt(s: dict) -> str:
    if s["rate"] is None:
        return "측정 불가"
    lo, hi = s["ci95"]
    return f"{s['count']}/{s['n']} ({s['rate']:.1%}, 95% 윌슨 [{lo:.1%}, {hi:.1%}])"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--probe", choices=["team", "service"], default="team")
    parser.add_argument("--split", choices=["tune", "test"],
                        help="서비스 프로브 분할. test는 최종 보고 때 변형마다 한 번만")
    parser.add_argument("--final", action="store_true",
                        help="--split test 실행을 확인한다 (실수로 시험용을 보는 것을 막음)")
    args = parser.parse_args()

    if args.probe == "service" and not args.split:
        parser.error("--probe service에는 --split tune|test가 필요합니다")
    if args.split == "test" and not args.final:
        parser.error("시험용은 최종 보고 때 한 번만 봅니다. 정말이면 --final을 붙이세요")
    report = run(args.variant, args.model, args.probe, args.split)
    pipeline_k = report["topK"]
    suffix = "" if args.probe == "team" else f"-service-{args.split}"
    out = args.out or REPO / "eval" / "results" / args.variant.split("-")[0] / f"probe-{args.variant}{suffix}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    s = report["summary"]
    print(f"[{args.variant}] 모델 {report['model'] or '-'} · 프로브 {report['probe']}")
    print(f"  부당 거절      {_fmt(s['falseRefusal'])}  원인 {s['falseRefusalByReason']}")
    print(f"  과소거절       {_fmt(s['underRefusal'])}")
    print(f"  엉뚱 근거 답변 {_fmt(s['answeredWithoutAnchorRetrieved'])}")
    print(f"  앵커 인용 답변 {_fmt(s['answeredCitingAnchor'])}")
    print(f"  앵커 회수율    {_fmt(s['anchorRecallAtK'])}  (검색 상위 {pipeline_k}건)")
    print(f"  인용 충실도    {_fmt(s['citationFaithfulness'])}")
    print(f"  응답 시간      P50 {s['latencySec']['p50']:.3f}s · P95 {s['latencySec']['p95']:.3f}s")
    print(f"  비용           ${s['costUsd']['total']:.4f} (질문당 ${s['costUsd']['perQuestion']:.6f})")
    print(f"보고서: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
