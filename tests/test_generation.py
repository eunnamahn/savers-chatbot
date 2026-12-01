from types import SimpleNamespace

from savers_chatbot.generation import SYSTEM_PROMPT, ClaudeGenerator, build_user_message, parse_draft
from savers_chatbot.schema import Chunk

CHUNKS = [Chunk(id="real-001", text="높은 곳으로 이동하세요.", score=0.3)]


def test_parse_answer():
    d = parse_draft('{"answerable": true, "answer": "올라가세요.", "citations": [{"id": "real-001", "quote": "높은 곳으로 이동하세요."}]}')
    assert d.answerable and d.answer == "올라가세요." and d.citations[0].chunk_id == "real-001"


def test_parse_refusal_and_code_fence():
    d = parse_draft('```json\n{"answerable": false, "answer": null, "citations": []}\n```')
    assert d is not None and not d.answerable and d.answer is None


def test_parse_json_inside_prose():
    d = parse_draft('결과입니다: {"answerable": false, "answer": null, "citations": []}')
    assert d is not None and not d.answerable


def test_parse_failures_return_none():
    assert parse_draft("모르겠습니다") is None
    assert parse_draft('{"answer": "x"}') is None  # answerable 없음
    assert parse_draft('{"answerable": true, "answer": "", "citations": []}') is None


class FakeClient:
    def __init__(self, text):
        self.text, self.calls = text, []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=self.text)],
            usage=SimpleNamespace(input_tokens=120, output_tokens=30),
        )


def test_claude_generator_sends_prompt_and_reads_usage():
    client = FakeClient('{"answerable": false, "answer": null, "citations": []}')
    d = ClaudeGenerator(client=client).generate("주식 전망은?", CHUNKS)
    call = client.calls[0]
    assert call["model"] == "claude-haiku-5-5" and call["system"] == SYSTEM_PROMPT
    assert 'id="real-001"' in call["messages"][0]["content"]
    assert not d.answerable and not d.parse_error and d.usage.input_tokens == 120


def test_claude_generator_marks_unparseable_output():
    d = ClaudeGenerator(client=FakeClient("음...")).generate("q", CHUNKS)
    assert not d.answerable and d.parse_error


def test_user_message_has_question_and_ids():
    msg = build_user_message("어디로 가요?", CHUNKS)
    assert "어디로 가요?" in msg and "real-001" in msg


def test_truncated_output_is_flagged():
    client = FakeClient('{"answerable": true, "answer": "높은 곳으로')
    client.create_orig = client.create

    def create(**kw):
        r = client.create_orig(**kw)
        r.stop_reason = "max_tokens"
        return r

    client.create = create
    d = ClaudeGenerator(client=client).generate("q", CHUNKS)
    assert d.parse_error and d.stop_reason == "max_tokens"
