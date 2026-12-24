#!/usr/bin/env bash
# Start a project, or run every test, with one command (macOS / Linux, no Docker needed).
#
#   ./run.sh 1       StudyMate       http://localhost:8501
#   ./run.sh 2       DocQA           http://localhost:8502
#   ./run.sh 3       RAG assistant   http://localhost:8503   (API docs: http://localhost:8000/docs)
#   ./run.sh test    all automated tests
#   ./run.sh key     replace the API key (hidden while you paste it, tested before it is saved)
#
# The first run creates a virtual environment in the project folder and installs its requirements.
# Each project has its own port, so all three can be open at the same time. Ctrl+C stops the app.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
L1="$ROOT/01-beginner-student-utility"
L2="$ROOT/02-intermediate-document-qa"
L3="$ROOT/03-advanced-production-rag"

# setup <folder> <requirements file>... : create .venv if needed, install when a requirements file has changed
setup() {
  local dir="$1" file stale=0; shift
  [ -x "$dir/.venv/bin/python" ] || python3 -m venv "$dir/.venv"
  for file in "$@"; do
    [ "$dir/.venv/.installed" -nt "$file" ] || stale=1
  done
  if [ "$stale" = 1 ]; then
    echo "Installing requirements for $(basename "$dir") (the first time can take a few minutes)..."
    local args=()
    for file in "$@"; do args+=(-r "$file"); done
    "$dir/.venv/bin/python" -m pip install -q --disable-pip-version-check "${args[@]}"
    touch "$dir/.venv/.installed"
  fi
}
setup1() { setup "$L1" "$L1/requirements.txt"; }
setup2() { setup "$L2" "$L2/requirements.txt"; }
setup3() { setup "$L3/backend" "$L3/backend/requirements.txt" "$L3/backend/requirements-dev.txt" "$L3/frontend/requirements.txt"; }

# Only reachable from this computer; this also keeps your public IP address out of the terminal output.
streamlit_app() { # <venv folder> <app folder> <file> <port>
  cd "$2"
  "$1/.venv/bin/python" -m streamlit run "$3" --server.address localhost --server.port "$4"
}

rag_assistant() {
  local py="$L3/backend/.venv/bin/python"
  if curl -s -o /dev/null http://localhost:8000; then
    echo "Port 8000 is already in use. Stop the program that uses it (maybe an earlier ./run.sh 3) and try again." >&2
    exit 1
  fi
  (cd "$L3/backend" && exec "$py" -m uvicorn app.main:app --port 8000) &
  BACKEND_PID=$!                                   # not local: the exit trap needs it
  trap 'kill "$BACKEND_PID" 2>/dev/null || true' EXIT
  echo "Starting the backend (the first run downloads the ~90 MB embedding model)..."
  until curl -sf -o /dev/null http://localhost:8000/health; do
    kill -0 "$BACKEND_PID" 2>/dev/null || { echo "The backend stopped; see the message above." >&2; exit 1; }
    sleep 1
  done
  BACKEND_URL=http://localhost:8000 streamlit_app "$L3/backend" "$L3/frontend" streamlit_app.py 8503
}

run_tests() {
  local failed=0 dir
  for dir in "$L1" "$L2" "$L3/backend"; do
    echo "== ${dir#"$ROOT"/}"
    (cd "$dir" && .venv/bin/python -m pytest -q) || failed=1
  done
  return "$failed"
}

case "${1:-}" in
  1) setup1; streamlit_app "$L1" "$L1" app.py 8501 ;;
  2) setup2; streamlit_app "$L2" "$L2" app.py 8502 ;;
  3) setup3; rag_assistant ;;
  test) setup1; setup2; setup3; run_tests ;;
  key) setup1; "$L1/.venv/bin/python" "$ROOT/set_key.py" ;;
  *) sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
