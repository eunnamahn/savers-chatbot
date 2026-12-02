"""생성 단계. `Generator` 프로토콜: (질문, 검색된 청크) -> Draft(답 또는 거절 + 인용).

팀 스텁과 달리 실제 모델이 근거를 읽고 「이 근거로 질문에 답할 수 있는가」를 먼저 판단한다.
팀 프롬프트는 근거가 *비었을 때만* 거절하게 되어 있어, 엉뚱한 근거가 들어오면 그대로 답했다
(과소거절 6/6의 생성기 쪽 원인). 이 프롬프트는 근거가 질문에 답하지 않으면 거절하게 한다.

출력은 JSON 하나. 인용은 청크 id와 원문 구절이며, 구절이 원문에 그대로 있는지는
`citations.py`가 따로 확인한다.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import replace
from typing import Any, Protocol

from savers_chatbot.schema import Chunk, Citation, Draft, Usage

PROMPT_VERSION = "s1-v2"

SYSTEM_PROMPT = """너는 재난 국민행동요령 안내 챗봇이다. 주민의 질문에 아래 <근거>만 보고 답한다.

규칙
1. <근거>에 있는 내용만 쓴다. 근거에 없는 사실, 수치, 기관명, 전화번호를 덧붙이지 않는다.
2. 먼저 <근거>가 이 질문에 실제로 답하는지 판단한다. 단어가 몇 개 겹칠 뿐 질문에 답하지 않으면 답하지 않는다. 재난 행동요령과 관계없는 질문도 답하지 않는다.
3. 답할 때는 안내 문장의 근거를 citations에 넣는다(최대 3개). quote는 해당 근거 원문에서 글자 그대로 복사한 핵심 구절 하나로, 한 문장을 넘기지 않는다(고치거나 요약하지 않는다).
4. 답은 3문장 이하, 쉬운 말, 존댓말로 쓴다. "안전합니다"처럼 안전을 단정하지 않는다.

출력은 아래 JSON 객체 하나만. 설명이나 코드 블록 표시를 붙이지 않는다.
답할 때: {"answerable": true, "answer": "...", "citations": [{"id": "근거 id", "quote": "원문 구절"}]}
답하지 않을 때: {"answerable": false, "answer": null, "citations": []}"""


def build_user_message(question: str, chunks: list[Chunk]) -> str:
    evidence = "\n".join(f'<doc id="{c.id}">\n{c.text}\n</doc>' for c in chunks)
    return f"<근거>\n{evidence}\n</근거>\n\n<질문>\n{question}\n</질문>"


class Generator(Protocol):
    def generate(self, question: str, chunks: list[Chunk]) -> Draft: ...


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def parse_draft(raw: str, usage: Usage = Usage()) -> Draft | None:
    """모델 출력을 Draft로. 해석할 수 없으면 None (서비스는 거절로 처리)."""
    text = _FENCE.sub("", raw.strip())
    try:
        obj: Any = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            obj = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    if not isinstance(obj, dict) or not isinstance(obj.get("answerable"), bool):
        return None
    citations = []
    for item in obj.get("citations") or []:
        if isinstance(item, dict) and isinstance(item.get("id"), str) and isinstance(
            item.get("quote"), str
        ):
            citations.append(Citation(chunk_id=item["id"], quote=item["quote"]))
    answer = obj.get("answer")
    if obj["answerable"] and not (isinstance(answer, str) and answer.strip()):
        return None
    return Draft(
        answerable=obj["answerable"],
        answer=answer.strip() if obj["answerable"] else None,
        citations=citations,
        usage=usage,
        raw=raw,
    )


class ClaudeGenerator:
    """Anthropic Messages API. 키는 환경 변수 ANTHROPIC_API_KEY에서만 읽는다."""

    def __init__(
        self,
        model: str = "claude-haiku-5-5",
        # s1-v1의 600은 한국어 답 + 긴 인용에서 잘림이 났다(1차 실측 34건 중 7건). 여유를 둔다.
        max_tokens: int = 1500,
        client: Any | None = None,
    ) -> None:
        if client is None:
            import anthropic

            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError("ANTHROPIC_API_KEY 환경 변수가 없습니다")
            client = anthropic.Anthropic(max_retries=3)
        self._client = client
        self.model = model
        self.max_tokens = max_tokens

    def generate(self, question: str, chunks: list[Chunk]) -> Draft:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_user_message(question, chunks)}],
        )
        raw = "".join(
            getattr(block, "text", "") for block in response.content if block.type == "text"
        )
        usage = Usage(
            input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens
        )
        stop = getattr(response, "stop_reason", None)
        draft = parse_draft(raw, usage)
        if draft is None:
            return Draft(
                answerable=False, answer=None, usage=usage, raw=raw, parse_error=True, stop_reason=stop
            )
        return replace(draft, stop_reason=stop)


class EchoGenerator:
    """LLM 없는 결정적 생성기. CI와 파이프라인 회귀 테스트용.

    팀 스텁처럼 판단 없이 항상 답한다: 1위 청크의 첫 문장을 답으로, 그 문장을 인용으로.
    그래서 이 생성기로 잰 거절은 전부 검색·보류 단계의 거절이다.
    """

    def generate(self, question: str, chunks: list[Chunk]) -> Draft:
        top = chunks[0]
        # 번호 목록("1. ...")에서 「1.」만 잘리지 않도록 글자 수가 충분한 첫 줄을 쓴다.
        lines = [ln.strip() for ln in top.text.splitlines() if ln.strip()]
        first = next((ln for ln in lines if len(ln.replace(" ", "")) >= 8), top.text.strip())
        return Draft(
            answerable=True, answer=first, citations=[Citation(chunk_id=top.id, quote=first)]
        )
