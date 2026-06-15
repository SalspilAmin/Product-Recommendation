#!/usr/bin/env bash
# First-time setup: create virtualenv and install dependencies.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo "=== Product Recommendation API — First-time setup ==="

if ! command -v python3 &>/dev/null; then
  echo "Error: python3 is not installed. Install Python 3.10+ and try again." >&2
  exit 1
fi

if [[ ! -f "$ROOT/models/recommender.joblib" ]]; then
  echo "Error: Pre-trained model not found at models/recommender.joblib" >&2
  exit 1
fi

if [[ ! -d "$ROOT/.venv" ]]; then
  echo "Creating virtual environment..."
  python3 -m venv "$ROOT/.venv"
else
  echo "Virtual environment already exists."
fi

echo "Installing Python packages..."
"$ROOT/.venv/bin/pip" install -q --upgrade pip
"$ROOT/.venv/bin/pip" install -q -r "$ROOT/requirements.txt"

echo ""
echo "Setup complete."
echo ""
echo "Next step — start the API:"
echo "  ./run.sh"
echo ""
echo "API docs: http://127.0.0.1:8000/docs"
