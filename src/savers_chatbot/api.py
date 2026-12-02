"""HTTP 서비스: POST /v1/answer, POST /v1/answer/stream (SSE), GET /healthz, GET /v1/info.

실행: SAVERS_VARIANT=s2 ANTHROPIC_API_KEY=... uvicorn savers_chatbot.api:app

스트리밍에 대해: 생성기 출력은 인용 검증을 통과해야 내보낸다. 모델 토큰을 검증 전에 흘려보내면
근거 없는 문장이 화면에 먼저 뜰 수 있어서, 스트림은 단계 이벤트(검색 완료 → 생성 중 → 결과)를
보내고 답은 검증이 끝난 뒤 한 번에 보낸다. 사용자는 2~4초 기다리는 동안 진행 상황을 본다.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from savers_chatbot.generation import PROMPT_VERSION
from savers_chatbot.pipeline import Pipeline
from savers_chatbot.schema import REFUSAL_MESSAGE, Answer, Chunk

log = logging.getLogger("savers_chatbot")

MAX_QUESTION_CHARS = 500


class AnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


class CitationOut(BaseModel):
    chunkId: str
    quote: str
    section: str
    sourceUrl: str | None


class AnswerOut(BaseModel):
    answered: bool
    message: str  # 화면에 보여 줄 문장 (답 또는 거절 안내)
    citations: list[CitationOut]
    refusalReason: str | None
    latencyMs: int


def _to_out(result: Answer, started: float) -> AnswerOut:
    by_id = {c.id: c for c in result.retrieved}
    return AnswerOut(
        answered=result.answered,
        message=result.message,
        citations=[
            CitationOut(
                chunkId=c.chunk_id,
                quote=c.quote,
                section=by_id[c.chunk_id].title if c.chunk_id in by_id else "",
                sourceUrl=by_id[c.chunk_id].url if c.chunk_id in by_id else None,
            )
            for c in result.citations
        ],
        refusalReason=result.refusal_reason,
        latencyMs=round((time.perf_counter() - started) * 1000),
    )


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(pipeline: Pipeline | None = None, variant: str | None = None) -> FastAPI:
    variant = variant or os.environ.get("SAVERS_VARIANT", "s2")
    state: dict = {"pipeline": pipeline}

    def get_pipeline() -> Pipeline:
        if state["pipeline"] is None:  # 첫 요청 때 만든다 (BGE-M3 적재에 수십 초)
            from savers_chatbot.config import build_pipeline

            state["pipeline"] = build_pipeline(variant, model=os.environ.get("SAVERS_MODEL", "claude-haiku-5-5"))
        return state["pipeline"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # 기동 때 미리 적재한다(BGE-M3 첫 적재가 수십 초라 첫 사용자가 기다리지 않게).
        # SAVERS_EAGER=0이면 첫 요청 때 적재. 실패해도 서버는 뜨고 /healthz의 ready가 false로 남는다.
        if state["pipeline"] is None and os.environ.get("SAVERS_EAGER", "1") != "0":
            try:
                await run_in_threadpool(get_pipeline)
            except Exception:
                log.exception("pipeline warm-up failed")
        yield

    app = FastAPI(title="SAVERS 주민 챗봇", version="0.1.0", lifespan=lifespan)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True, "ready": state["pipeline"] is not None}

    @app.get("/v1/info")
    def info() -> dict:
        p = state["pipeline"]
        return {
            "variant": variant,
            "promptVersion": PROMPT_VERSION,
            "retriever": type(p.retriever).__name__ if p else None,
            "generator": type(p.generator).__name__ if p else None,
            "topK": p.top_k if p else None,
        }

    @app.post("/v1/answer", response_model=AnswerOut)
    def answer(req: AnswerRequest) -> AnswerOut:
        # 동기 함수: FastAPI가 스레드 풀에서 돌려 이벤트 루프를 막지 않는다.
        started = time.perf_counter()
        try:
            result = get_pipeline().answer(req.question.strip())
        except Exception as exc:  # 모델 호출 실패 등. 내부 오류 문구는 밖으로 내보내지 않는다.
            log.exception("answer failed")
            raise HTTPException(status_code=503, detail="잠시 후 다시 시도해 주세요.") from exc
        out = _to_out(result, started)
        log.info(json.dumps({"answered": out.answered, "reason": out.refusalReason,
                             "latencyMs": out.latencyMs, "nCitations": len(out.citations)}))
        return out

    @app.post("/v1/answer/stream")
    def answer_stream(req: AnswerRequest) -> StreamingResponse:
        def events() -> Iterator[str]:
            started = time.perf_counter()
            q = req.question.strip()
            try:
                p = get_pipeline()
                chunks: list[Chunk] = p.retriever.search(q, top_k=p.top_k)
                yield _sse("retrieved", {"count": len(chunks), "sections": [c.title for c in chunks]})
                result = p.gate(q, chunks)
                if result is None:
                    yield _sse("generating", {})
                    result = p.generate_checked(q, chunks)
                yield _sse("result", _to_out(result, started).model_dump())
            except Exception:
                log.exception("stream failed")
                yield _sse("error", {"message": "잠시 후 다시 시도해 주세요."})

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


app = create_app()

__all__ = ["app", "create_app", "REFUSAL_MESSAGE"]
