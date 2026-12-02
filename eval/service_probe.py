"""서비스 프로브 v1: 로더와 조정용/시험용 분할.

- 파일: eval/probes/service/service_probe_v1.jsonl (팀 로더가 eval/probes/*.jsonl을 모두 읽어서 하위 폴더에 둠) (답할 질문 72 + 범위 밖 36 = 108)
- 답할 질문: 99청크에서 주민 말투로 새로 씀. style = direct(원문 표현에 가까움) /
  paraphrase(말 바꿈) / situational(상황 묘사). anchors = 정답 청크에 글자 그대로 있는 구절,
  여러 개면 그중 하나라도 검색·인용되면 적중.
- 범위 밖: off_topic / other_disaster(호우·홍수 밖 재난) / service_meta(앱 운영) 각 12.
  같은 주제인데 코퍼스에 답이 없는 질문(HN)과 예측 질문은 넣지 않았다. HN은 논문 B 과제다
  (GUARDRAILS.md 4번).
- 논문 A 문항과 판정 규칙 R1~R7을 보지 않고 썼다(GUARDRAILS.md 2번). 팀 프로브와 같은 질문은 없다.
- 작성: Claude 초안(2026-12-02). 검토: 안은남(2026-12-03), 답할 질문은 「근거 청크만으로 답이 되나」,
  범위 밖은 「행동요령에 답이 없나」와 「홍수와 다른 주제인가(HN 아님)」로 판정해 108건 모두 통과.
  판정 기록: eval/probes/service/review_2026-12-03.xlsx. 분할은 이 상태로 고정(2026-12-03).
- 분할: (shouldAnswer, style 또는 category) 층마다 시드 고정으로 30%를 조정용, 나머지를 시험용.
  분할 파일에 프로브 파일의 SHA-256을 함께 적어, 프로브가 바뀌면 분할이 무효가 된다.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROBE_PATH = REPO / "eval" / "probes" / "service" / "service_probe_v1.jsonl"
SPLIT_PATH = REPO / "eval" / "probes" / "service" / "service_probe_v1.split.json"
SPLIT_SEED = 20261202
TUNE_SHARE = 0.30

_WS = re.compile(r"\s+")


@dataclass(frozen=True)
class ProbeCase:
    id: str
    question: str
    should_answer: bool
    anchors: list[str] = field(default_factory=list)
    stratum: str = ""

    def anchor_in(self, text: str) -> bool:
        t = _WS.sub(" ", text)
        return any(_WS.sub(" ", a) in t for a in self.anchors)


def file_sha256(path: Path = PROBE_PATH) -> str:
    """줄바꿈을 LF로 맞춘 뒤의 해시. Windows git이 CRLF로 바꿔 받아도 같은 값이 나오게 한다."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_all(path: Path = PROBE_PATH) -> list[ProbeCase]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        stratum = ("A:" + r["style"]) if r["shouldAnswer"] else ("C:" + r["category"])
        out.append(ProbeCase(r["id"], r["question"], r["shouldAnswer"], r.get("anchors", []), stratum))
    return out


def make_split(cases: list[ProbeCase]) -> dict[str, list[str]]:
    rng = random.Random(SPLIT_SEED)
    tune, test = [], []
    for stratum in sorted({c.stratum for c in cases}):
        ids = sorted(c.id for c in cases if c.stratum == stratum)
        rng.shuffle(ids)
        k = round(len(ids) * TUNE_SHARE)
        tune += ids[:k]
        test += ids[k:]
    return {"tune": sorted(tune), "test": sorted(test)}


def load_split(name: str) -> list[ProbeCase]:
    """name = tune | test. 분할 파일의 해시가 현재 프로브와 다르면 멈춘다."""
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    if split["probeSha256"] != file_sha256():
        raise ValueError("서비스 프로브가 분할 이후 바뀌었습니다. 분할이 무효입니다.")
    ids = set(split[name])
    return [c for c in load_all() if c.id in ids]


def main() -> int:
    """분할 파일을 만든다. 이미 있으면 덮어쓰지 않는다(분할은 한 번만 고정)."""
    if SPLIT_PATH.exists():
        print(f"이미 고정된 분할이 있습니다: {SPLIT_PATH}")
        return 1
    cases = load_all()
    split = make_split(cases)
    payload = {
        "probe": PROBE_PATH.name,
        "probeSha256": file_sha256(),
        "seed": SPLIT_SEED,
        "tuneShare": TUNE_SHARE,
        "rule": "조정용으로만 설정을 고른다. 시험용은 최종 보고 때 변형마다 한 번만 실행한다.",
        "counts": {k: len(v) for k, v in split.items()},
        **split,
    }
    SPLIT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(payload["counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
