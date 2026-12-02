import json

from fastapi.testclient import TestClient

from savers_chatbot.abstain import FixedThreshold
from savers_chatbot.api import create_app
from savers_chatbot.pipeline import Pipeline
from savers_chatbot.schema import Chunk, Citation, Draft

CHUNK = Chunk(id="real-056", text="갑작스런 홍수가 발생하면 높은 곳으로 빨리 대피합시다.", score=0.03, title="물이 밀려들 때는", url="https://example.go.kr/flood")


class Ret:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, question, *, top_k):
        return self.chunks


class Gen:
    def __init__(self, draft=None, boom=False):
        self.draft, self.boom = draft, boom

    def generate(self, question, chunks):
        if self.boom:
            raise RuntimeError("upstream 529 secret detail")
        return self.draft


GOOD = Draft(True, "높은 곳으로 빨리 대피하세요.", [Citation("real-056", "높은 곳으로 빨리 대피합시다")])


def client(chunks=(CHUNK,), draft=GOOD, threshold=0.0, boom=False):
    app = create_app(Pipeline(Ret(list(chunks)), FixedThreshold(threshold), Gen(draft, boom)), variant="test")
    return TestClient(app)


def test_answer_with_citation_and_source():
    r = client().post("/v1/answer", json={"question": "물이 갑자기 불어나요"})
    body = r.json()
    assert r.status_code == 200 and body["answered"] and body["refusalReason"] is None
    assert body["citations"][0] == {"chunkId": "real-056", "quote": "높은 곳으로 빨리 대피합시다",
                                    "section": "물이 밀려들 때는", "sourceUrl": "https://example.go.kr/flood"}


def test_refusal_message_and_reason():
    body = client(draft=Draft(False, None)).post("/v1/answer", json={"question": "주식 전망"}).json()
    assert not body["answered"] and body["refusalReason"] == "generator_refusal"
    assert body["message"].startswith("제공된 국민행동요령에서") and body["citations"] == []


def test_input_validation():
    c = client()
    assert c.post("/v1/answer", json={"question": ""}).status_code == 422
    assert c.post("/v1/answer", json={"question": "가" * 501}).status_code == 422


def test_upstream_error_is_503_without_leaking_detail():
    r = client(boom=True).post("/v1/answer", json={"question": "q"})
    assert r.status_code == 503 and "secret" not in r.text


def _events(text):
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_stream_sends_stages_then_verified_result():
    r = client().post("/v1/answer/stream", json={"question": "물이 갑자기 불어나요"})
    ev = _events(r.text)
    assert [e for e, _ in ev] == ["retrieved", "generating", "result"]
    assert ev[0][1] == {"count": 1, "sections": ["물이 밀려들 때는"]}
    assert ev[2][1]["answered"] and ev[2][1]["citations"][0]["chunkId"] == "real-056"


def test_stream_abstain_skips_generation():
    ev = _events(client(threshold=0.5).post("/v1/answer/stream", json={"question": "q"}).text)
    assert [e for e, _ in ev] == ["retrieved", "result"] and ev[1][1]["refusalReason"] == "abstain"


def test_stream_error_event_without_detail():
    r = client(boom=True).post("/v1/answer/stream", json={"question": "q"})
    assert _events(r.text)[-1] == ("error", {"message": "잠시 후 다시 시도해 주세요."}) and "secret" not in r.text


def test_health_and_info():
    c = client()
    assert c.get("/healthz").json() == {"ok": True, "ready": True}
    assert c.get("/v1/info").json()["generator"] == "Gen"


def test_stream_reports_error_when_pipeline_cannot_be_built(monkeypatch):
    import savers_chatbot.config as config

    def broken(*a, **k):
        raise ModuleNotFoundError("ai_engine")

    monkeypatch.setattr(config, "build_pipeline", broken)
    c = TestClient(create_app(variant="s2"))
    assert _events(c.post("/v1/answer/stream", json={"question": "q"}).text) == [("error", {"message": "잠시 후 다시 시도해 주세요."})]
    assert c.post("/v1/answer", json={"question": "q"}).status_code == 503
