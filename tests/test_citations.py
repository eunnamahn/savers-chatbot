from savers_chatbot.citations import is_faithful, split_citations
from savers_chatbot.schema import Chunk, Citation

CHUNK = Chunk(id="real-001", text="침수가 시작되면\n전기 차단기를 내리고  높은 곳으로 이동하세요.", score=0.3)
BY_ID = {CHUNK.id: CHUNK}


def test_verbatim_quote_passes_with_whitespace_differences():
    assert is_faithful(Citation("real-001", "전기 차단기를 내리고 높은 곳으로"), BY_ID)
    assert is_faithful(Citation("real-001", "침수가 시작되면 전기 차단기를"), BY_ID)


def test_paraphrase_fails():
    assert not is_faithful(Citation("real-001", "전기 차단기를 끄고 높은 곳으로"), BY_ID)


def test_wrong_chunk_id_fails():
    assert not is_faithful(Citation("real-999", "전기 차단기를 내리고"), BY_ID)


def test_too_short_quote_fails():
    assert not is_faithful(Citation("real-001", "이동하세요"), BY_ID)


def test_split():
    good, bad = Citation("real-001", "높은 곳으로 이동하세요"), Citation("real-001", "대피소로 가세요 지금")
    assert split_citations([good, bad], [CHUNK]) == ([good], [bad])
