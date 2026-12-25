#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$PROJECT_DIR/logs"
mkdir -p "$LOG_DIR"

echo "=========================================================="
echo "   Starting LogZero (Backend + Frontend + Laptop Agent)   "
echo "=========================================================="

# 1. Backend API (port 8000)
if lsof -nP -iTCP:8000 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "[OK] Backend already running on http://localhost:8000"
else
  echo "[...] Starting backend on http://localhost:8000"
  nohup "$PROJECT_DIR/run.sh" </dev/null >"$LOG_DIR/backend.log" 2>&1 &
  BACKEND_PID=$!
  echo "$BACKEND_PID" >"$LOG_DIR/backend.pid"
  disown "$BACKEND_PID" 2>/dev/null || true
fi

# 2. Frontend Dashboard (port 3000) — no subshell & closed stdin so Vite never exits
if lsof -nP -iTCP:3000 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "[OK] Frontend already running on http://localhost:3000"
else
  echo "[...] Starting frontend on http://localhost:3000"
  nohup npm --prefix "$PROJECT_DIR/frontend" run dev </dev/null >"$LOG_DIR/frontend.log" 2>&1 &
  FRONTEND_PID=$!
  echo "$FRONTEND_PID" >"$LOG_DIR/frontend.pid"
  disown "$FRONTEND_PID" 2>/dev/null || true
fi

# Wait for backend & frontend to become ready
echo "[...] Waiting for backend API..."
BACKEND_OK=0
for _ in $(seq 1 45); do
  if curl -sSf --noproxy '*' "http://localhost:8000/api/v1/status" >/dev/null 2>&1; then
    echo "[OK] Backend API is READY"
    BACKEND_OK=1
    break
  fi
  sleep 1
done
if [ "$BACKEND_OK" -ne 1 ]; then
  echo "[WARN] Backend not ready yet — check $LOG_DIR/backend.log"
fi

echo "[...] Waiting for frontend dashboard..."
FRONTEND_OK=0
for _ in $(seq 1 45); do
  if curl -sSf --noproxy '*' "http://localhost:3000/" >/dev/null 2>&1; then
    echo "[OK] Frontend Dashboard is READY"
    FRONTEND_OK=1
    break
  fi
  sleep 1
done
if [ "$FRONTEND_OK" -ne 1 ]; then
  echo "[WARN] Frontend not ready yet — check $LOG_DIR/frontend.log"
fi

# 3. Laptop Monitoring Agent
if pgrep -f "agent/monitor_agent.py" >/dev/null 2>&1; then
  echo "[OK] Monitoring agent already running"
else
  echo "[...] Starting laptop monitoring agent..."
  PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
  if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="$PROJECT_DIR/backend/venv/bin/python"
  fi
  nohup "$PYTHON_BIN" -u "$PROJECT_DIR/agent/monitor_agent.py" </dev/null >"$LOG_DIR/agent.log" 2>&1 &
  AGENT_PID=$!
  echo "$AGENT_PID" >"$LOG_DIR/agent.pid"
  disown "$AGENT_PID" 2>/dev/null || true
  echo "[OK] Monitoring agent started"
fi

echo ""
echo "=========================================================="
echo "  LogZero is LIVE!"
echo "  Dashboard: http://localhost:3000"
echo "  API Docs:  http://localhost:8000/docs"
echo "  Logs:      $LOG_DIR"
echo "  To stop:   ./stop_all.sh (or double-click Stop LogZero.command)"
echo "=========================================================="

if [ "$FRONTEND_OK" -eq 1 ]; then
  open "http://localhost:3000" || true
fi
