#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$PROJECT_DIR/backend"
PORT="${PORT:-8000}"

echo "=========================================================="
echo "      Starting LogZero Backend API & SQLite Platform      "
echo "=========================================================="

if [ -d "$PROJECT_DIR/.venv" ]; then
  source "$PROJECT_DIR/.venv/bin/activate"
else
  source "$BACKEND_DIR/venv/bin/activate"
fi
export PYTHONPATH="$PROJECT_DIR:$BACKEND_DIR"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

cd "$BACKEND_DIR"

echo "Backend API:     http://localhost:$PORT"
echo "Swagger Docs:    http://localhost:$PORT/docs"
echo "Status Check:    http://localhost:$PORT/api/v1/status"
echo "WebSocket Feed:  ws://localhost:$PORT/ws/events"
echo ""
echo "Other commands (run from logzero/):"
echo "  Train models:   backend/venv/bin/python train_models.py"
echo "  Verify models:  backend/venv/bin/python verify_models.py"
echo "  Start agent:    backend/venv/bin/python agent/monitor_agent.py"
echo "  Start frontend: (cd frontend && npm run dev)  -> http://localhost:3000"
echo "=========================================================="

exec python3 -u -m uvicorn app.main:app --host 0.0.0.0 --port "$PORT"
