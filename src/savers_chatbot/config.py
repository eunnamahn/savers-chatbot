"""변형 이름 -> 파이프라인. 변형 정의는 PLAN.md 표와 같다."""

from __future__ import annotations

from savers_chatbot.abstain import FixedThreshold
from savers_chatbot.generation import ClaudeGenerator, EchoGenerator
from savers_chatbot.pipeline import Pipeline
from savers_chatbot.retrieval import TeamBigramRetriever

VARIANTS = ("s1", "s1-echo")


def build_pipeline(variant: str, *, model: str = "claude-haiku-5-5") -> Pipeline:
    if variant == "s1":
        # 문자 bigram(팀) + 실제 LLM + 고정 임계값. 검색과 보류는 B0와 같다.
        return Pipeline(TeamBigramRetriever(), FixedThreshold(0.0), ClaudeGenerator(model=model))
    if variant == "s1-echo":
        # S1과 같은 배선에 LLM 대신 결정적 생성기. CI 회귀 기준.
        return Pipeline(TeamBigramRetriever(), FixedThreshold(0.0), EchoGenerator())
    raise ValueError(f"unknown variant: {variant} (choices: {VARIANTS})")
