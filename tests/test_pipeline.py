from savers_chatbot.abstain import FixedThreshold
from savers_chatbot.pipeline import Pipeline
from savers_chatbot.schema import Chunk, Citation, Draft

CHUNK = Chunk(id="c1", text="물이 차오르면 높은 곳으로 이동하세요.", score=0.2)


class Ret:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, question, *, top_k):
        return self.chunks[:top_k]


class Gen:
    def __init__(self, draft):
        self.draft, self.called = draft, False

    def generate(self, question, chunks):
        self.called = True
        return self.draft


def run(chunks, draft, threshold=0.0):
    gen = Gen(draft)
    return Pipeline(Ret(chunks), FixedThreshold(threshold), gen).answer("q"), gen


ANSWER = Draft(True, "높은 곳으로 가세요.", [Citation("c1", "높은 곳으로 이동하세요")])


def test_answer_with_valid_citation():
    a, _ = run([CHUNK], ANSWER)
    assert a.answered and a.refusal_reason is None and len(a.citations) == 1


def test_empty_retrieval_skips_generator():
    a, gen = run([], ANSWER)
    assert a.refusal_reason == "retrieval_empty" and not gen.called


def test_abstain_skips_generator():
    a, gen = run([CHUNK], ANSWER, threshold=0.5)
    assert a.refusal_reason == "abstain" and not gen.called


def test_generator_refusal():
    a, _ = run([CHUNK], Draft(False, None))
    assert a.refusal_reason == "generator_refusal" and a.message.startswith("제공된 국민행동요령")


def test_parse_error_is_its_own_reason():
    a, _ = run([CHUNK], Draft(False, None, parse_error=True))
    assert a.refusal_reason == "generator_error"


def test_answer_without_any_faithful_citation_is_refused():
    a, _ = run([CHUNK], Draft(True, "대피소로 가세요.", [Citation("c1", "대피소로 즉시 이동하세요")]))
    assert not a.answered and a.refusal_reason == "citation_invalid" and len(a.invalid_citations) == 1


def test_invalid_citations_are_dropped_but_answer_kept():
    draft = Draft(True, "가세요.", [Citation("c1", "높은 곳으로 이동하세요"), Citation("c1", "지어낸 문장입니다 정말로")])
    a, _ = run([CHUNK], draft)
    assert a.answered and len(a.citations) == 1 and len(a.invalid_citations) == 1


def test_truncation_has_its_own_reason():
    a, _ = run([CHUNK], Draft(False, None, raw='{"answerable": true, "answer": "높', parse_error=True, stop_reason="max_tokens"))
    assert a.refusal_reason == "generator_truncated" and a.generator_raw.startswith("{")


def test_dense_signal_threshold_uses_max_over_chunks():
    import pytest

    lo = Chunk(id="a", text="x", score=0.03, signals={"dense": 0.31})
    hi = Chunk(id="b", text="y", score=0.02, signals={"dense": 0.52})
    t = FixedThreshold(0.38, signal="dense")
    assert t.should_abstain("q", [lo]) and not t.should_abstain("q", [lo, hi])
    with pytest.raises(ValueError):
        t.should_abstain("q", [Chunk(id="c", text="z", score=0.1)])
