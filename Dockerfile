# SAVERS 주민 챗봇 서비스 이미지 (CPU).
#   docker build -t savers-chatbot .
#   docker run -p 8000:8000 -e ANTHROPIC_API_KEY -v savers-models:/models savers-chatbot
# BGE-M3 ONNX(약 2.3GB)는 이미지에 넣지 않고 첫 기동 때 /models 볼륨에 받는다(다음부터는 재사용).
# 키 없이 점검: -e SAVERS_VARIANT=s2-live-echo (실제 검색 + 판단 없는 생성기)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models SAVERS_VARIANT=s2 SAVERS_CORPUS=/app/data/flood_action_manual.csv

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY baseline ./baseline
COPY data ./data
RUN pip install ".[llm,rag,api]"

RUN useradd --create-home --uid 10001 app && mkdir -p /models && chown app /models
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
  CMD python -c "import json,urllib.request,sys; sys.exit(0 if json.load(urllib.request.urlopen('http://127.0.0.1:8000/healthz'))['ready'] else 1)"
CMD ["uvicorn", "savers_chatbot.api:app", "--host", "0.0.0.0", "--port", "8000"]
