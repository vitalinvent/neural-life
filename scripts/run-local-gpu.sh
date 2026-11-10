#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
command -v docker >/dev/null || { echo "Docker is required for the CUDA sidecar." >&2; exit 1; }
command -v nvidia-smi >/dev/null || { echo "nvidia-smi is not available on this host." >&2; exit 1; }

if [[ -f .env ]]; then set -a; source .env; set +a; fi
mkdir -p "${LIFE_CHECKPOINT_DIR:-./checkpoints}"
docker build -f Dockerfile.gpu -t neural-life-gpu:0.2.0 .
docker rm -f neural-life-gpu >/dev/null 2>&1 || true
docker run -d --rm --name neural-life-gpu --gpus all \
  -p 127.0.0.1:8091:8091 \
  -e LIFE_GPU_ADDR=0.0.0.0 -e LIFE_GPU_PORT=8091 \
  -e LIFE_GPU_PRECISION=fp16 -e LIFE_GPU_BATCH_CELLS=32768 \
  neural-life-gpu:0.2.0 >/dev/null
cleanup(){ docker rm -f neural-life-gpu >/dev/null 2>&1 || true; }
trap cleanup EXIT INT TERM
for _ in $(seq 1 60); do
  if curl -fsS http://127.0.0.1:8091/health >/dev/null; then break; fi
  sleep 2
done
curl -fsS http://127.0.0.1:8091/health || { echo "CUDA worker did not become ready." >&2; exit 1; }

export LIFE_ADDR="${LIFE_ADDR:-:8080}"
export LIFE_GPU_URL="${LIFE_GPU_URL:-http://127.0.0.1:8091}"
export LIFE_BACKEND="${LIFE_BACKEND:-auto}"
export LIFE_CHECKPOINT_DIR="${LIFE_CHECKPOINT_DIR:-./checkpoints}"
go test ./...
go build -trimpath -o ./neural-life ./cmd/life-engine
./neural-life
