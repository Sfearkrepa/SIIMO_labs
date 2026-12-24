FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ENV MODEL_DIR=/app/model PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt \
    && useradd --system --uid 10001 --no-create-home mlapi
COPY src/common.py src/app.py ./src/
ARG MODEL_VERSION=2
COPY exports/v${MODEL_VERSION}/ ./model/
LABEL org.opencontainers.image.title="Customer Personality segmentation" \
      org.opencontainers.image.version="${MODEL_VERSION}"
USER 10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
