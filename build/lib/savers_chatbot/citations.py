"""인용 검증: 인용문이 가리킨 청크에 글자 그대로 있는가.

모델에게 「근거만 쓰라」고 하는 것은 요청일 뿐이라, 출력 쪽에서 확인한다.
공백 차이만 허용한다(줄바꿈·연속 공백을 하나로). 그 밖의 차이는 인용 실패로 본다.
"""

from __future__ import annotations

import re

from savers_chatbot.schema import Chunk, Citation

_WS = re.compile(r"\s+")
MIN_QUOTE_CHARS = 8  # 「하세요」 같은 짧은 조각으로 인용을 채우는 것을 막는다


def _norm(text: str) -> str:
    return _WS.sub(" ", text).strip()


def is_faithful(citation: Citation, chunks_by_id: dict[str, Chunk]) -> bool:
    chunk = chunks_by_id.get(citation.chunk_id)
    if chunk is None:
        return False
    quote = _norm(citation.quote)
    if len(quote.replace(" ", "")) < MIN_QUOTE_CHARS:
        return False
    return quote in _norm(chunk.text)


def split_citations(
    citations: list[Citation], chunks: list[Chunk]
) -> tuple[list[Citation], list[Citation]]:
    """(유효, 무효)로 나눈다."""
    by_id = {c.id: c for c in chunks}
    valid = [c for c in citations if is_faithful(c, by_id)]
    invalid = [c for c in citations if not is_faithful(c, by_id)]
    return valid, invalid
