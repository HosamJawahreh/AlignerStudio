#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export ALIGNER_RESOURCES_ROOT="${ALIGNER_RESOURCES_ROOT:-$ROOT/../AlignerStudioResources}"
PYTHON="$ALIGNER_RESOURCES_ROOT/runtime/python-env/bin/python"
PNPM="$(command -v pnpm || true)"

if [[ ! -x "$PYTHON" ]]; then
  echo "Missing repository Python environment: $PYTHON" >&2
  exit 1
fi
if [[ -z "$PNPM" ]]; then
  echo "Missing pnpm. Install project JavaScript dependencies before starting the demo." >&2
  exit 1
fi

export PYTHONPATH=".:services/api"
export ALIGNERSTUDIO_SEGMENTATION_BACKEND="${ALIGNERSTUDIO_SEGMENTATION_BACKEND:-toothgroupnet}"
export ALIGNERSTUDIO_VALIDATION_PROCESS_ISOLATION="0"

API_PID=""
WEB_PID=""
cleanup() {
  [[ -n "$WEB_PID" ]] && kill "$WEB_PID" 2>/dev/null || true
  [[ -n "$API_PID" ]] && kill "$API_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

"$PYTHON" -m uvicorn app.main:app --app-dir services/api \
  --reload --reload-dir services/api --reload-dir domain --reload-dir engines --reload-dir adapters \
  --host 0.0.0.0 --port 8000 &
API_PID=$!

"$PNPM" --filter @alignerstudio/web dev --host 0.0.0.0 --strictPort &
WEB_PID=$!

for _ in $(seq 1 60); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    break
  fi
  sleep 0.25
done

if ! curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo "Backend failed to become healthy on http://127.0.0.1:8000/health" >&2
  exit 1
fi

for _ in $(seq 1 60); do
  if curl -fsS http://127.0.0.1:5173/ >/dev/null 2>&1; then
    break
  fi
  sleep 0.25
done

if ! curl -fsS http://127.0.0.1:5173/ >/dev/null 2>&1; then
  echo "Frontend failed to become available on http://127.0.0.1:5173/" >&2
  exit 1
fi

echo "AlignerStudio backend:  http://127.0.0.1:8000"
echo "AlignerStudio frontend: http://127.0.0.1:5173"

if command -v xdg-open >/dev/null 2>&1; then
  xdg-open http://127.0.0.1:5173/ >/dev/null 2>&1 || true
fi

wait
