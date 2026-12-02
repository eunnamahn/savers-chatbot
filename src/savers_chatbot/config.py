"""변형 이름 -> 파이프라인. 변형 정의는 PLAN.md 표와 같다."""

from __future__ import annotations

from savers_chatbot.abstain import FixedThreshold
from savers_chatbot.corpus import REPO_ROOT, chunks
from savers_chatbot.generation import ClaudeGenerator, EchoGenerator
from savers_chatbot.pipeline import Pipeline
from savers_chatbot.retrieval import TeamBigramRetriever

S2_CACHE = REPO_ROOT / "eval" / "cache" / "s2-retrieval-team-probe.json"
S2_CACHE_DIR = REPO_ROOT / "eval" / "cache"

# S2 보류 임계값: BGE-M3 코사인(상위 4 중 최댓값). 서비스 프로브 조정용 34건에서만 골랐다
# (eval/tune_abstain.py, eval/results/s2/ABSTAIN_TUNING.md). 규칙: 조정용 답할 질문의 최솟값 - 0.10, 0.01 내림.
S2_ABSTAIN = FixedThreshold(0.38, signal="dense")

VARIANTS = ("s1", "s1-echo", "s2", "s2-cached", "s2-echo", "s2-live-echo")
LLM_VARIANTS = {"s1", "s2", "s2-cached"}


def build_pipeline(variant: str, *, model: str = "claude-haiku-5-5") -> Pipeline:
    def llm():
        return ClaudeGenerator(model=model)

    if variant == "s1":
        # 문자 bigram(팀) + 실제 LLM + 고정 임계값. 검색과 보류는 B0와 같다.
        return Pipeline(TeamBigramRetriever(), FixedThreshold(0.0), llm())
    if variant == "s1-echo":
        # S1과 같은 배선에 LLM 대신 결정적 생성기. CI 회귀 기준.
        return Pipeline(TeamBigramRetriever(), FixedThreshold(0.0), EchoGenerator())
    if variant == "s2-live-echo":
        # 키 없는 데모·Docker 점검용: 실제 하이브리드 검색 + 판단 없는 생성기.
        from savers_chatbot.hybrid import HybridRetriever

        return Pipeline(HybridRetriever(chunks()), S2_ABSTAIN, EchoGenerator())
    if variant in {"s2", "s2-cached", "s2-echo"}:
        # BGE-M3 + BM25 (RRF) + 실제 LLM + dense 코사인 고정 임계값(S2_ABSTAIN).
        if variant == "s2":
            from savers_chatbot.hybrid import HybridRetriever

            retriever = HybridRetriever(chunks())
        else:
            from savers_chatbot.hybrid import CachedRetriever

            retriever = CachedRetriever(sorted(S2_CACHE_DIR.glob("s2-retrieval-*.json")), chunks())
        generator = EchoGenerator() if variant == "s2-echo" else llm()
        return Pipeline(retriever, S2_ABSTAIN, generator)
    raise ValueError(f"unknown variant: {variant} (choices: {VARIANTS})")
