"""보류 단계: 검색 결과를 보고 생성 전에 답하지 않기로 할지 정한다.

방식은 설정으로 바꿔 끼운다. 지금은 고정 임계값만 있다. 논문 A(투고 중)가 검증한 방식은
투고 뒤 필요하면 같은 `Abstainer` 프로토콜로 추가한다(S3, 현재 계획에서 보류). 그 방식의
내용과 숫자는 투고 전까지 이 저장소에 넣지 않는다(GUARDRAILS.md 5번).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from savers_chatbot.schema import Chunk


class Abstainer(Protocol):
    def should_abstain(self, question: str, chunks: list[Chunk]) -> bool: ...


@dataclass(frozen=True)
class FixedThreshold:
    """검색 결과의 점수가 `min_top_score` 미만이면 보류.

    - `signal=None`: 1위 청크의 `score`를 본다. 검색기마다 척도가 다르다(bigram 겹침 비율 등).
      기본값 0.0은 「검색기가 돌려준 것은 통과」로, B0·S1에서는 팀 검색기의 자체 문턱(0.05)만 작동한다.
    - `signal="dense"`: 상위 k 청크의 BGE-M3 코사인 중 최댓값을 본다. S2의 `score`는 RRF 순위 점수라
      관련도가 아니어서, 하이브리드 검색에서는 이 신호를 쓴다.
    """

    min_top_score: float = 0.0
    signal: str | None = None

    def should_abstain(self, question: str, chunks: list[Chunk]) -> bool:
        if not chunks:
            return True
        if self.signal is None:
            value = chunks[0].score
        else:
            values = [c.signals[self.signal] for c in chunks if self.signal in c.signals]
            if not values:  # 신호가 없는 검색기와 잘못 짝지은 설정. 조용히 통과시키지 않는다.
                raise ValueError(f"검색 결과에 '{self.signal}' 신호가 없습니다")
            value = max(values)
        return value < self.min_top_score
