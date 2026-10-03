#!/usr/bin/env bash
# 确定性质量门入口（Git Bash / WSL 用）。每次代码改动后运行。
set -e
here="$(cd "$(dirname "$0")" && pwd)"
PY="$here/../.venv/Scripts/python.exe"
[ -f "$PY" ] || PY="$here/../.venv/bin/python"
exec "$PY" "$here/run_checks.py" "$@"
