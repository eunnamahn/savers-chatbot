# SAVERS 주민 챗봇: 국민행동요령 RAG 서비스 (개인 후속)

> 진행 중 (2026년 12월). 결과표는 측정이 끝나면 채웁니다.

팀 프로젝트 [SAVERS](https://github.com/eunnamahn/savers-project)(2026 K-디지털 트레이닝 해커톤 고용노동부장관상, 4인 팀)에서 주민 챗봇은 근거를 그대로 복사하는 스텁 생성기와 임시 문자 bigram 검색기로 시연했습니다. 그때 제가 만든 거절 프로브 34건에서 **거절해야 할 질문 6건에 모두 답하는 결함(과소거절 6/6)**을 찾았고, 원인을 검색 단계로 좁혔지만 대회 기간에 고치지는 못했습니다.

이 저장소는 그 챗봇을 혼자 이어서 실제로 동작하는 서비스로 만듭니다.

- 스텁을 실제 LLM 생성으로 교체 (출처 인용, 근거가 없으면 거절)
- 문자 bigram 검색을 BGE-M3 + BM25 하이브리드 검색으로 교체
- 보류 단계를 따로 두고 방식을 설정으로 교체 가능하게
- FastAPI 서비스, Docker, CI 회귀 테스트
- 팀 프로브와 새 서비스 프로브로 전후를 다시 측정 (윌슨 95% 구간, 부트스트랩 병기)

## 진행

- 0단계 완료: 팀 엔진을 그대로 가져와 비교 기준 B0 숫자(부당 거절 1/28, 과소거절 6/6, 엉뚱 근거 9/28)를 재현했습니다. [재현 기록](eval/results/b0/REPRODUCTION.md)
- 1단계 진행 중: S1(문자 bigram + Claude Haiku, 인용 필수, 근거가 질문에 답하지 않으면 거절) 실측 완료. 팀 프로브에서 과소거절 6/6 → 0/6, 엉뚱 근거 답변 9/28 → 2/28. 대신 검색 누락이 거절로 드러나 부당 거절 1/28 → 9/28이 됐고, 그중 8건은 검색 원인이라 S2에서 다룹니다. [S1 2차 기록](eval/results/s1/RUN2.md)
- S2(BGE-M3 ONNX + BM25 RRF 검색 + Claude Haiku) 실측: 팀 프로브에서 부당 거절 9/28 → 2/28, 과소거절 0/6 유지, 앵커 인용 답변 15/28 → 23/28, 인용 충실도 39/39. [S2 1차 기록](eval/results/s2/RUN1.md)
- 서비스 프로브 v1(108건, 사용자 전수 검토, 조정 34/시험 74 고정). 조정용으로 S2 보류 임계값을 BGE-M3 코사인 0.38로 정함. [조정 기록](eval/results/s2/ABSTAIN_TUNING.md)

## 실행

```bash
pip install -e ".[dev]"
python -m pytest -q                              # LLM 없음
python eval/run_probe.py --variant s1-echo       # LLM 없음, B0와 같은 검색·보류 확인
python eval/run_probe.py --variant s1            # ANTHROPIC_API_KEY 필요
python eval/run_probe.py --variant s2-cached     # S2: 커밋된 검색 캐시 + LLM
pip install -e ".[rag]" && python scripts/build_retrieval_cache.py   # S2 검색 캐시 다시 만들기 (모델 약 2.3GB)
```

Windows에서는 `scripts\run_s1_windows.ps1`이 키를 화면에 표시하지 않고 입력받아 S1을 돌립니다.

## 서비스 실행

```bash
pip install -e ".[llm,rag,api]"
SAVERS_VARIANT=s2 ANTHROPIC_API_KEY=... uvicorn savers_chatbot.api:app   # 키 없이 점검: SAVERS_VARIANT=s2-live-echo
curl -X POST localhost:8000/v1/answer -H 'content-type: application/json' -d '{"question":"하수구에서 물이 역류해요"}'
```

- `POST /v1/answer`: 답(또는 거절 안내), 인용(청크 id, 원문 구절, 절 제목), 거절 원인, 응답 시간
- `POST /v1/answer/stream`: SSE. `retrieved` → `generating` → `result`. 답은 인용 검증이 끝난 뒤 한 번에 보낸다(검증 전 문장을 흘리지 않으려고)
- `GET /healthz` (`ready`: 검색 모델 적재 완료), `GET /v1/info`
- Docker: `docker build -t savers-chatbot . && docker run -p 8000:8000 -e ANTHROPIC_API_KEY -v savers-models:/models savers-chatbot`. BGE-M3는 첫 기동 때 볼륨에 받는다.

## 구조

`src/savers_chatbot/`: 검색(`Retriever`) → 보류(`Abstainer`) → 생성(`Generator`) → 인용 검증 → 거절. 각 단계는 프로토콜이라 변형마다 바꿔 끼웁니다. `baseline/ai_engine/`은 팀 엔진(B0) 원본으로, 비교 기준으로만 씁니다.

계획: [PLAN.md](PLAN.md) · 규칙: [GUARDRAILS.md](GUARDRAILS.md) · 출처: [NOTICE.md](NOTICE.md)
