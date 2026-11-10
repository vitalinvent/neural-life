#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi
mkdir -p "${LIFE_CHECKPOINT_DIR:-./checkpoints}"
go test ./...
go build -trimpath -o ./neural-life ./cmd/life-engine
exec ./neural-life
