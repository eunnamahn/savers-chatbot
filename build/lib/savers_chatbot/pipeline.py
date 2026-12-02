"""검색 → 보류 → 생성 → 인용 검증 → (실패 시) 거절. 순서는 고정이고 각 단계는 바꿔 끼운다."""

from __future__ import annotations

from dataclasses import dataclass

from savers_chatbot.abstain import Abstainer
from savers_chatbot.citations import split_citations
from savers_chatbot.generation import Generator
from savers_chatbot.retrieval import Retriever
from savers_chatbot.schema import Answer, Chunk


@dataclass
class Pipeline:
    retriever: Retriever
    abstainer: Abstainer
    generator: Generator
    top_k: int = 4

    def answer(self, question: str) -> Answer:
        chunks = self.retriever.search(question, top_k=self.top_k)
        gate = self.gate(question, chunks)
        return gate if gate is not None else self.generate_checked(question, chunks)

    def gate(self, question: str, chunks: list[Chunk]) -> Answer | None:
        """생성 전에 막을지. 막으면 거절 Answer, 통과면 None."""
        if not chunks:
            return Answer(None, [], "retrieval_empty", chunks)
        if self.abstainer.should_abstain(question, chunks):
            return Answer(None, [], "abstain", chunks)
        return None

    def generate_checked(self, question: str, chunks: list[Chunk]) -> Answer:
        """생성 → 인용 검증 → (실패 시) 거절. API 스트림이 검색과 따로 부를 수 있게 분리."""
        draft = self.generator.generate(question, chunks)
        trace = {"usage": draft.usage, "generator_raw": draft.raw, "stop_reason": draft.stop_reason}
        if not draft.answerable:
            if draft.parse_error and draft.stop_reason == "max_tokens":
                reason = "generator_truncated"
            elif draft.parse_error:
                reason = "generator_error"
            else:
                reason = "generator_refusal"
            return Answer(None, [], reason, chunks, **trace)

        valid, invalid = split_citations(draft.citations, chunks)
        if not valid:
            # 근거를 하나도 제대로 대지 못한 답은 내보내지 않는다.
            return Answer(None, [], "citation_invalid", chunks, invalid_citations=invalid, **trace)
        return Answer(draft.answer, valid, None, chunks, invalid_citations=invalid, **trace)


__all__ = ["Pipeline"]
