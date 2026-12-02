"""코퍼스 적재. 청크 경계와 id는 팀 파이프라인과 같게 맞춘다(같은 99청크, `real-000`~)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# 설치형(Docker 등)에서는 패키지가 저장소 밖에 있으므로 SAVERS_CORPUS로 위치를 준다.
CORPUS_PATH = Path(os.environ.get("SAVERS_CORPUS", REPO_ROOT / "data" / "flood_action_manual.csv"))


@lru_cache(maxsize=1)
def _cached(path: str):
    # 팀 `eval/false_refusal_set.real_corpus_passages`와 같은 절차. 팀 청킹 코드를 그대로 호출한다.
    from ai_engine.chunking import chunk_csv
    from ai_engine.indexing import chunk_metadata
    from ai_engine.models import Passage

    passages = []
    for index, chunk in enumerate(chunk_csv(Path(path))):
        metadata = chunk_metadata(chunk)
        passages.append(
            Passage(
                id=f"real-{index:03d}",
                title=str(metadata["stage"]),
                text=chunk.text,
                score=0.0,
                tags=[str(metadata["disaster_type"])],
                url=chunk.url,
            )
        )
    return tuple(passages)


def team_passages(path: Path = CORPUS_PATH) -> list:
    """팀 `Passage` 목록. 검색기 어댑터와 평가 도구가 함께 쓴다."""
    return list(_cached(str(path)))


def chunks() -> list:
    """서비스용 `Chunk` 목록 (팀 청크와 같은 id·본문)."""
    from savers_chatbot.schema import Chunk

    return [Chunk(id=p.id, text=p.text, score=0.0, title=p.title, url=p.url) for p in team_passages()]
