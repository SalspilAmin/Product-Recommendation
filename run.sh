#!/usr/bin/env bash
# Install dependencies (if needed) and start the recommendation API.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
FULL_PIPELINE=false

usage() {
  cat <<'EOF'
Usage: ./run.sh [options]

Default (for the team): install dependencies and start the API using
the pre-trained model at models/recommender.joblib.

Options:
  --full-pipeline   Regenerate training data and retrain (developers only)
  -h, --help        Show this help

Environment:
  PORT            API port (default: 8000)
  HOST            Bind host (default: 127.0.0.1)

Examples:
  ./run.sh
  ./setup.sh && ./run.sh
  PORT=8080 ./run.sh
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --full-pipeline)
      FULL_PIPELINE=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ ! -f "$ROOT/models/recommender.joblib" ]]; then
  echo "Error: Pre-trained model not found at models/recommender.joblib" >&2
  exit 1
fi

if [[ ! -d "$ROOT/.venv" ]]; then
  echo "No virtual environment found. Running first-time setup..."
  "$ROOT/setup.sh"
fi

PYTHON="$ROOT/.venv/bin/python"
PIP="$ROOT/.venv/bin/pip"
UVICORN="$ROOT/.venv/bin/uvicorn"

echo "Checking dependencies..."
"$PIP" install -q -r "$ROOT/requirements.txt"

if [[ "$FULL_PIPELINE" == true ]]; then
  if [[ ! -f "$ROOT/Products.csv" ]] && [[ ! -f "$ROOT/products.csv" ]]; then
    echo "Error: Products.csv required for --full-pipeline" >&2
    exit 1
  fi
  echo "Generating users and transactions..."
  "$PYTHON" "$ROOT/generate_data.py"
  echo "Training recommendation model..."
  "$PYTHON" "$ROOT/train_model.py"
fi

echo "Starting API at http://127.0.0.1:${PORT}/docs"
exec "$UVICORN" main:app --reload --host "$HOST" --port "$PORT"
