# Serves a trained model with FastAPI. Train first so artifacts/<kind>/ exists.
#   docker build -t korean-sentiment .                                   (baseline, small image)
#   docker build --build-arg MODEL_KIND=transformer -t korean-sentiment:tr .
FROM python:3.11-slim

ARG MODEL_KIND=baseline
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src MODEL_KIND=${MODEL_KIND} MODEL_DIR=/app/artifacts/${MODEL_KIND}

WORKDIR /app
COPY requirements.txt requirements-transformer.txt ./
RUN pip install -r requirements.txt && \
    if [ "$MODEL_KIND" = "transformer" ]; then \
      pip install --index-url "$TORCH_INDEX_URL" torch && pip install -r requirements-transformer.txt; \
    fi

COPY src/ src/
COPY artifacts/${MODEL_KIND}/ artifacts/${MODEL_KIND}/

RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "ksent.api:app", "--host", "0.0.0.0", "--port", "8000"]
