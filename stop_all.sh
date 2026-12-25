#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$PROJECT_DIR/logs"

echo "Stopping LogZero services..."

for name in agent frontend backend; do
  pidfile="$LOG_DIR/$name.pid"
  if [ -f "$pidfile" ]; then
    pid="$(cat "$pidfile" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      echo "[STOPPED] $name (PID $pid)"
    fi
    rm -f "$pidfile"
  fi
done

# Ensure stray child processes are stopped cleanly
pkill -f "agent/monitor_agent.py" 2>/dev/null || true
for port in 8000 3000; do
  pids="$(lsof -tiTCP:$port -sTCP:LISTEN 2>/dev/null || true)"
  if [ -n "$pids" ]; then
    kill $pids 2>/dev/null || true
    for _ in 1 2 3 4 5; do
      if ! lsof -nP -iTCP:$port -sTCP:LISTEN >/dev/null 2>&1; then
        break
      fi
      sleep 0.5
    done
    pids_left="$(lsof -tiTCP:$port -sTCP:LISTEN 2>/dev/null || true)"
    if [ -n "$pids_left" ]; then
      kill -9 $pids_left 2>/dev/null || true
    fi
    echo "[STOPPED] Listener on port $port ($pids)"
  fi
done

echo "All LogZero services stopped."
