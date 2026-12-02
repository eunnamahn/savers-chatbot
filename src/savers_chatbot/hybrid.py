"""S2 검색: BGE-M3 dense + BM25를 RRF로 합친다.

- dense: `BAAI/bge-m3` 정규화 임베딩의 코사인. 말 바꿔 쓴 질문("애를 데려가도 돼요?")을 잡으려고 넣는다.
- BM25: 문자 bigram 토큰. 한국어 교착어라 공백 단위 토큰은 조사 때문에 거의 겹치지 않는다.
  팀 검색기와 같은 bigram이지만, 겹침 비율 대신 IDF 가중과 길이 정규화를 쓴다.
- RRF: 두 순위만 쓰고 점수 척도는 버린다(k=60). 그래서 `Chunk.score`(RRF)는 질문과의 관련도가
  아니다. 보류 단계에서 쓸 관련도 신호는 `signals["dense"]`(코사인)에 따로 남긴다.

검색 결과가 0건이 되는 일은 없다. 「답할지 말지」는 보류 단계와 생성기가 정한다.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from savers_chatbot.schema import Chunk

DENSE_MODEL = "BAAI/bge-m3"
RRF_K = 60


def bigram_tokens(text: str) -> list[str]:
    compact = "".join(text.split())
    return [compact[i : i + 2] for i in range(len(compact) - 1)]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = sum(self.len) / len(docs) if docs else 0.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, length in zip(self.tf, self.len, strict=True):
            s = 0.0
            for t in set(query):
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * length / self.avg)
                    )
            out.append(s)
        return out


def _ranks(scores: list[float]) -> list[int]:
    """점수 내림차순 순위(1부터). 동점은 문서 순서로 끊어 결과를 결정적으로 만든다."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    ranks = [0] * len(scores)
    for r, i in enumerate(order, start=1):
        ranks[i] = r
    return ranks


def rrf_fuse(dense: list[float], sparse: list[float], k: int = RRF_K) -> list[float]:
    dr, sr = _ranks(dense), _ranks(sparse)
    return [1 / (k + a) + 1 / (k + b) for a, b in zip(dr, sr, strict=True)]


def corpus_fingerprint(chunks: list[Chunk]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.id.encode() + b"\0" + c.text.encode("utf-8") + b"\0")
    return h.hexdigest()[:16]


class OnnxBgeM3:
    """BGE-M3 dense 인코더 (저장소에 함께 배포되는 ONNX 판, CPU).

    PyTorch 없이 돈다(onnxruntime + tokenizers). 풀링은 모델 설정(1_Pooling)대로 CLS 토큰,
    L2 정규화. 처음 쓸 때 Hugging Face에서 `onnx/` 폴더(약 2.3GB)를 받아 캐시한다.
    """

    def __init__(self, local_dir: str | None = None, max_length: int = 512) -> None:
        import onnxruntime as ort
        from huggingface_hub import snapshot_download
        from tokenizers import Tokenizer

        import os

        root = Path(
            local_dir
            or os.environ.get("BGE_M3_DIR")  # 이미 받아 둔 모델 폴더 (Docker 볼륨 등)
            or snapshot_download(DENSE_MODEL, allow_patterns=["onnx/*", "1_Pooling/config.json"])
        )
        self.tokenizer = Tokenizer.from_file(str(root / "onnx" / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        self.session = ort.InferenceSession(
            str(root / "onnx" / "model.onnx"), providers=["CPUExecutionProvider"]
        )

    def __call__(self, texts: list[str], batch_size: int = 16) -> list[list[float]]:
        import numpy as np

        out: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer.encode_batch(texts[i : i + batch_size])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            tokens = self.session.run(["token_embeddings"], {"input_ids": ids, "attention_mask": mask})[0]
            cls = tokens[:, 0, :]
            cls = cls / np.linalg.norm(cls, axis=1, keepdims=True)
            out.extend(cls.tolist())
        return out


class HybridRetriever:
    """BGE-M3 + BM25 (RRF). `encoder`를 주입하면 테스트에서 모델 없이 돈다."""

    def __init__(self, chunks: list[Chunk], encoder=None) -> None:
        self.chunks = chunks
        if encoder is None:
            encoder = OnnxBgeM3()
        self._encode = encoder
        self._doc_vecs = encoder([c.text for c in chunks])
        self._bm25 = BM25([bigram_tokens(c.text) for c in chunks])

    def search(self, question: str, *, top_k: int) -> list[Chunk]:
        q = self._encode([question])[0]
        dense = [sum(a * b for a, b in zip(q, v, strict=True)) for v in self._doc_vecs]
        sparse = self._bm25.scores(bigram_tokens(question))
        fused = rrf_fuse(dense, sparse)
        dr, sr = _ranks(dense), _ranks(sparse)
        order = sorted(range(len(self.chunks)), key=lambda i: (-fused[i], i))[:top_k]
        return [
            Chunk(
                id=self.chunks[i].id,
                text=self.chunks[i].text,
                score=round(fused[i], 6),
                title=self.chunks[i].title,
                url=self.chunks[i].url,
                signals={
                    "dense": round(dense[i], 6),
                    "bm25": round(sparse[i], 6),
                    "denseRank": dr[i],
                    "bm25Rank": sr[i],
                },
            )
            for i in order
        ]


class CachedRetriever:
    """미리 계산한 검색 결과를 읽는다 (scripts/build_retrieval_cache.py가 만든 JSON).

    LLM 실측은 키가 있는 사용자 PC에서 돈다. 거기에 torch와 2GB 모델을 깔지 않으려고,
    검색은 작업 공간에서 한 번 계산해 커밋하고 PC는 생성만 한다. 검색은 결정적이라 결과가 같다.
    캐시에 없는 질문이면 KeyError로 멈춘다(조용히 빈 결과를 내면 거절로 집계된다).
    """

    def __init__(self, paths: Path | list[Path], chunks: list[Chunk]) -> None:
        paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
        fingerprint = corpus_fingerprint(chunks)
        self.meta, self._results = [], {}
        for path in paths:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if data["corpusFingerprint"] != fingerprint:
                raise ValueError(f"검색 캐시가 현재 코퍼스와 다릅니다: {path}. 캐시를 다시 만드세요.")
            self.meta.append({k: v for k, v in data.items() if k != "results"})
            self._results.update(data["results"])
        self._by_id = {c.id: c for c in chunks}

    def search(self, question: str, *, top_k: int) -> list[Chunk]:
        rows = self._results[question][:top_k]
        out = []
        for r in rows:
            c = self._by_id[r["id"]]
            out.append(
                Chunk(id=c.id, text=c.text, score=r["score"], title=c.title, url=c.url,
                      signals=r.get("signals", {}))
            )
        return out
