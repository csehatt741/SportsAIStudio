#!/usr/bin/env bash
set -euo pipefail

mkdir -p \
  "${MODEL_PATH:-/data/models}" \
  "${VIDEO_PATH:-/data/videos}" \
  "${VIDEO_DETECTIONS_PATH:-/data/detections}" \
  "${LOGS_PATH:-/data/logs}"

if [ "${1:-}" = "sportsai-app" ]; then
  if [ -z "${AGENT_OLLAMA_HOST:-}" ] && getent hosts ollama >/dev/null 2>&1; then
    export AGENT_OLLAMA_HOST="http://ollama:11434"
    echo "[entrypoint] Detected Docker Ollama service; using AGENT_OLLAMA_HOST=${AGENT_OLLAMA_HOST}"
  fi

  if [ "${SKIP_MODEL_BOOTSTRAP:-false}" != "true" ]; then
    sportsai-models ensure
  fi
fi

exec "$@"
