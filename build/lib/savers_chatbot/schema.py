"""서비스 안에서 단계끼리 주고받는 값. 팀 엔진의 pydantic 계약 모델과 일부러 분리했다."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# 왜 답하지 않았는지. 보고서에서 단계별로 세려고 나눈다.
RefusalReason = Literal[
    "retrieval_empty",  # 검색 결과 0건
    "abstain",  # 보류 단계가 막음 (점수가 임계값 미만)
    "generator_refusal",  # 모델이 근거가 질문에 답하지 않는다고 판단
    "citation_invalid",  # 모델이 답했지만 유효한 인용이 하나도 없음
    "generator_error",  # 응답을 해석할 수 없음
    "generator_truncated",  # 출력 길이 제한에 걸려 잘림
]

REFUSAL_MESSAGE = (
    "제공된 국민행동요령에서 이 질문에 대한 내용을 찾지 못했습니다. "
    "긴급한 상황이면 119 또는 지자체 안내를 따르세요."
)


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    score: float
    title: str = ""
    url: str | None = None
    # 검색기가 남기는 보조 점수 (예: dense 코사인, BM25 순위). 보류 단계가 골라 쓴다.
    signals: dict = field(default_factory=dict, compare=False, hash=False)


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    quote: str


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class Draft:
    """생성기가 돌려준 것. 아직 인용 검증 전."""

    answerable: bool
    answer: str | None
    citations: list[Citation] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    raw: str = ""
    parse_error: bool = False  # 출력이 약속한 JSON이 아니었음
    stop_reason: str | None = None  # API가 알려 준 종료 이유 (max_tokens면 잘린 것)


@dataclass(frozen=True)
class Answer:
    """서비스가 최종으로 내보내는 것."""

    answer: str | None
    citations: list[Citation]
    refusal_reason: RefusalReason | None
    retrieved: list[Chunk]
    usage: Usage = field(default_factory=Usage)
    invalid_citations: list[Citation] = field(default_factory=list)
    generator_raw: str = ""
    stop_reason: str | None = None

    @property
    def answered(self) -> bool:
        return self.answer is not None

    @property
    def message(self) -> str:
        return self.answer if self.answer is not None else REFUSAL_MESSAGE
