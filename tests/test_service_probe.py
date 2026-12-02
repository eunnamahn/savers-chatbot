"""서비스 프로브 v1 무결성: 앵커가 원문에 있는가, 분할이 프로브와 맞는가, 팀 프로브와 겹치지 않는가."""

import json
from collections import Counter

from savers_chatbot.corpus import chunks
from service_probe import PROBE_PATH, SPLIT_PATH, file_sha256, load_all, load_split, make_split


def test_counts_and_ids():
    cases = load_all()
    assert len(cases) == 108 and sum(c.should_answer for c in cases) == 72
    assert len({c.id for c in cases}) == 108
    strata = Counter(c.stratum for c in cases)
    assert strata["C:off_topic"] == strata["C:other_disaster"] == strata["C:service_meta"] == 12


def test_every_anchor_is_verbatim_in_some_chunk():
    texts = [c.text for c in chunks()]
    for case in load_all():
        if case.should_answer:
            assert case.anchors, case.id
            assert any(case.anchor_in(t) for t in texts), case.id
        else:
            assert not case.anchors, case.id


def test_no_overlap_with_team_probe():
    team = {json.loads(line)["question"] for line in
            (PROBE_PATH.parent.parent / "chat_answerable_v0.jsonl").read_text(encoding="utf-8").splitlines() if line}
    assert not team & {c.question for c in load_all()}


def test_split_is_frozen_and_matches_probe():
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    assert split["probeSha256"] == file_sha256()
    assert {"tune": split["tune"], "test": split["test"]} == make_split(load_all())
    assert not set(split["tune"]) & set(split["test"])
    assert len(load_split("tune")) == 34 and len(load_split("test")) == 74


def test_hash_ignores_crlf(tmp_path):
    lf = PROBE_PATH.read_bytes()
    crlf = tmp_path / "p.jsonl"
    crlf.write_bytes(lf.replace(b"\n", b"\r\n"))
    assert file_sha256(crlf) == file_sha256()
