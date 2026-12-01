import json

import pytest

from savers_chatbot.hybrid import BM25, CachedRetriever, HybridRetriever, _ranks, bigram_tokens, corpus_fingerprint, rrf_fuse
from savers_chatbot.schema import Chunk

DOCS = [
    Chunk("d0", "물이 차오르면 높은 곳으로 대피하세요.", 0.0),
    Chunk("d1", "가스 냄새가 나면 창문을 열어 환기하세요.", 0.0),
    Chunk("d2", "지하차도와 하천 주변으로 지나가지 마세요.", 0.0),
]


def fake_encoder(texts):
    # 「가스」가 들어가면 d1 쪽, 「물」이면 d0 쪽을 가리키는 장난감 임베딩
    return [[1.0 if "물" in t else 0.0, 1.0 if "가스" in t else 0.0, 1.0 if "하천" in t else 0.0] for t in texts]


def test_bm25_prefers_overlapping_doc():
    bm = BM25([bigram_tokens(d.text) for d in DOCS])
    s = bm.scores(bigram_tokens("가스 냄새"))
    assert s.index(max(s)) == 1 and s[0] == 0.0


def test_ranks_break_ties_by_position():
    assert _ranks([0.5, 0.9, 0.5]) == [2, 1, 3]


def test_rrf_rewards_agreement():
    fused = rrf_fuse([0.9, 0.1, 0.5], [3.0, 0.0, 1.0])
    assert fused.index(max(fused)) == 0


def test_hybrid_never_empty_and_keeps_signals():
    r = HybridRetriever(DOCS, encoder=fake_encoder)
    hits = r.search("주식 전망 알려 줘", top_k=2)
    assert len(hits) == 2 and {"dense", "bm25", "denseRank", "bm25Rank"} <= set(hits[0].signals)
    assert r.search("가스 냄새가 나요", top_k=1)[0].id == "d1"


def test_cached_retriever_roundtrip_and_guard(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"corpusFingerprint": corpus_fingerprint(DOCS),
                             "results": {"q": [{"id": "d2", "score": 0.03, "signals": {"dense": 0.4}}]}}), encoding="utf-8")
    hit = CachedRetriever(p, DOCS).search("q", top_k=4)[0]
    assert hit.id == "d2" and hit.text == DOCS[2].text and hit.signals["dense"] == 0.4
    with pytest.raises(KeyError):
        CachedRetriever(p, DOCS).search("캐시에 없는 질문", top_k=4)
    with pytest.raises(ValueError):
        CachedRetriever(p, DOCS[:2])
