#!/usr/bin/env bash
# Agent Studio - local dev launcher
# Starts the FastAPI backend (port 8000) and Streamlit frontend (port 8501).

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Activate virtualenv if present
if [ -d "venv" ]; then
    source venv/bin/activate
fi

echo "Starting FastAPI backend on http://localhost:8000 ..."
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload &
BACKEND_PID=$!

# Give the backend a moment to start
sleep 2

echo "Starting Streamlit frontend on http://localhost:8501 ..."
streamlit run frontend/Home.py --server.port 8501 &
FRONTEND_PID=$!

trap "echo 'Shutting down...'; kill $BACKEND_PID $FRONTEND_PID 2>/dev/null" EXIT INT TERM

wait
