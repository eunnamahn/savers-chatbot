"""검색 단계. `Retriever` 프로토콜만 지키면 bigram(B0·S1)과 하이브리드(S2)를 바꿔 끼운다."""

from __future__ import annotations

from typing import Protocol

from savers_chatbot.schema import Chunk


class Retriever(Protocol):
    def search(self, question: str, *, top_k: int) -> list[Chunk]: ...


class TeamBigramRetriever:
    """팀 `FixtureRetriever`(문자 bigram, 문턱 0.05)를 그대로 감싼다. 동작은 바꾸지 않는다.

    B0와 같은 검색 결과를 내야 S1에서 생성기만 바뀐 효과를 볼 수 있다.
    재난 유형은 호우(flood) 고정, 대상자 태그는 팀 프로브 기준 프로필(반지하·이동 가능)과 같다.
    실제 원문 코퍼스에는 취약 태그가 없어 태그 가산점은 결과에 영향이 없다.
    """

    def __init__(self, tags: list[str] | None = None) -> None:
        from ai_engine.retrieval import FixtureRetriever  # baseline/ (팀 코드)

        from savers_chatbot.corpus import team_passages

        self._inner = FixtureRetriever(team_passages())
        self._tags = tags if tags is not None else ["banjiha"]

    def search(self, question: str, *, top_k: int) -> list[Chunk]:
        passages = self._inner.search(
            question, disaster_type="flood", tags=self._tags, top_k=top_k
        )
        return [
            Chunk(id=p.id, text=p.text, score=p.score, title=p.title, url=p.url)
            for p in passages
        ]
