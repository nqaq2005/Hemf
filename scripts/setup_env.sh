#!/usr/bin/env bash
# ==============================================================================
# Create & sync isolated project virtual environment (.venv) with pinned versions
# Usage:
#   bash scripts/setup_env.sh
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"

echo "=== [Med-VLM] Setting up isolated virtual environment at: $VENV_DIR ==="

if command -v uv >/dev/null 2>&1; then
  echo "Using uv to sync exact locked dependencies from uv.lock..."
  UV_PROJECT_ENVIRONMENT="$VENV_DIR" uv sync --frozen --extra dev
else
  PYTHON_BASE="${PYTHON_BASE:-python3.12}"
  if ! command -v "$PYTHON_BASE" >/dev/null 2>&1; then
    PYTHON_BASE="python3"
  fi
  echo "Using $PYTHON_BASE -m venv to create $VENV_DIR and install pinned requirements.txt..."
  "$PYTHON_BASE" -m venv "$VENV_DIR"
  "$VENV_DIR/bin/pip" install --upgrade pip
  "$VENV_DIR/bin/pip" install -r "$REPO_ROOT/requirements.txt"
  "$VENV_DIR/bin/pip" install --no-deps -e "$REPO_ROOT"
fi

echo "Environment ready: $VENV_DIR/bin/python ($("$VENV_DIR/bin/python" --version))"
