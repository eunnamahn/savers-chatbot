# 출처 (NOTICE)

이 저장소는 팀 프로젝트 [SAVERS](https://github.com/eunnamahn/savers-project)(2026 K-디지털 트레이닝 해커톤, 4인 팀, MIT)의 주민 챗봇 부분을 개인이 이어서 만드는 후속 작업입니다. 팀 저장소는 수정하지 않습니다.

## 팀 저장소에서 가져온 파일

기준 커밋: `443a29d61f5e360db6b19ba15af004107d53fe95` (2026-09-02)

| 이 저장소 | 팀 저장소 원래 위치 | 만든 사람 |
| --- | --- | --- |
| `data/flood_action_manual.csv` | `apps/ai-engine/src/ai_engine/fixtures/flood_action_manual.csv` | 원자료: 행정안전부 국민행동요령(재난안전데이터 공유플랫폼). 팀이 내보냄 |
| `eval/probes/chat_answerable_v0.jsonl` | `apps/ai-engine/eval/false_refusal/chat_answerable_v0.jsonl` | 안은남 (팀 QA, 거절 프로브 34건) |

비교 기준(B0)을 재현하려고 팀 엔진의 검색기(문자 bigram)와 스텁 생성기를 가져올 때도 이 표에 추가하고, 파일 머리에 원래 위치를 적습니다.

## 이 저장소에서 새로 만드는 것

실제 LLM 생성기, 하이브리드 검색, 보류 단계, FastAPI 서비스, 서비스 프로브, 채점과 부트스트랩, CI. 모두 안은남 개인 작업입니다.
