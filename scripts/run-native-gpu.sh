#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -f .env ]]; then set -a; source .env; set +a; fi
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found; install/check NVIDIA driver first" >&2; exit 1; }
if [[ -f "$ROOT/gpu-worker/.venv/bin/activate" ]]; then source "$ROOT/gpu-worker/.venv/bin/activate"; fi
command -v python3 >/dev/null || { echo "python3 is required" >&2; exit 1; }
command -v curl >/dev/null || { echo "curl is required" >&2; exit 1; }
nvidia-smi
python3 - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("PyTorch CUDA is unavailable. Install a CUDA-enabled PyTorch wheel and check the driver.")
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda, "GPU:", torch.cuda.get_device_name(0))
PY
mkdir -p "${LIFE_CHECKPOINT_DIR:-./checkpoints}" "$(dirname "${LIFE_DB_PATH:-./data/neural-aquarium.sqlite}")"
export LIFE_GPU_ADDR=127.0.0.1 LIFE_GPU_PORT=8091
export LIFE_GPU_URL="${LIFE_GPU_URL:-http://127.0.0.1:8091}"
export LIFE_BACKEND="${LIFE_BACKEND:-gpu}"
export LIFE_CHECKPOINT_DIR=/home/multiuser/dev/go/neural-life/checkpoints
python3 gpu-worker/server.py & GPU_PID=$!
cleanup(){ kill "$GPU_PID" 2>/dev/null || true; wait "$GPU_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
ready=0
for _ in $(seq 1 60); do
  if curl -fsS "$LIFE_GPU_URL/health" >/dev/null; then ready=1; break; fi
  kill -0 "$GPU_PID" 2>/dev/null || break
  sleep 1
done
if [[ "$ready" != 1 ]]; then echo "CUDA worker did not become ready" >&2; exit 1; fi
curl -fsS "$LIFE_GPU_URL/health"
echo
go test ./...
go run ./cmd/life-engine
