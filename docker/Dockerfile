# syntax=docker/dockerfile:1.7

# =============================================================================
# Stage 1: Build React + Vite frontend
# =============================================================================
FROM node:22-slim AS frontend-builder

WORKDIR /frontend

RUN corepack enable

COPY app/frontend/package.json app/frontend/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile

COPY app/frontend/ ./
RUN pnpm build

# =============================================================================
# Stage 2: CUDA 13.0 + cuDNN + TensorRT Python runtime
# =============================================================================
FROM nvidia/cuda:13.0.0-cudnn-runtime-ubuntu24.04 AS runtime

ARG ENABLE_TENSORRT=true

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=automatic \
    UV_HTTP_TIMEOUT=300 \
    PATH="/app/.venv/bin:${PATH}" \
    MODEL_PATH=/data/models \
    VIDEO_PATH=/data/videos \
    VIDEO_DETECTIONS_PATH=/data/detections \
    LOGS_PATH=/data/logs \
    ENABLE_DASHBOARD=false \
    AUTO_DOWNLOAD_MODELS=true \
    INFERENCE_SCENE_CLASS_MODEL=scene_class.onnx \
    INFERENCE_EVENT_CLASS_MODEL=event_class.onnx \
    INFERENCE_PERSON_DETECTION_MODEL=person_detection.onnx \
    INFERENCE_PERSON_TRACK_REID_MODEL=person_track.onnx \
    INFERENCE_PERSON_CLASS_MODEL=person_class.onnx \
    INFERENCE_JERSEY_NUM_REGION_DETECTION_MODEL=jersey_num_region_detection.onnx \
    INFERENCE_JERSEY_NUM_CLASS_MODEL=jersey_num_class.onnx

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      libgl1 \
      libglib2.0-0 \
      nodejs \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.8.2 /uv /uvx /usr/local/bin/

WORKDIR /app

RUN uv python install 3.12

# Install third-party dependencies first for layer caching
COPY pyproject.toml uv.lock ./
COPY app/backend/pyproject.toml ./app/backend/pyproject.toml

RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "${ENABLE_TENSORRT}" = "true" ]; then \
      uv sync --frozen --no-dev --no-install-workspace --extra tensorrt; \
    else \
      uv sync --frozen --no-dev --no-install-workspace; \
    fi

# Copy backend source and built frontend static bundle
COPY app/backend/src ./app/backend/src
COPY --from=frontend-builder /frontend/dist ./app/backend/src/sportsai_app/static

# Install sportsai-app package into the virtual environment
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "${ENABLE_TENSORRT}" = "true" ]; then \
      uv sync --frozen --no-dev --no-editable --extra tensorrt; \
    else \
      uv sync --frozen --no-dev --no-editable; \
    fi

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN sed -i 's/\r$//' /usr/local/bin/entrypoint.sh && chmod +x /usr/local/bin/entrypoint.sh

RUN mkdir -p /data/models /data/videos /data/detections /data/logs

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/health || exit 1

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["sportsai-app", "--host", "0.0.0.0", "--port", "8000"]
