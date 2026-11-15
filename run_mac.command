#!/bin/bash
set -e
cd "$(dirname "$0")"
SIM_PYTHON="$HOME/so101-sim/.venv312/bin/python"
if [ ! -x "$SIM_PYTHON" ]; then
  echo "Python environment not found: $SIM_PYTHON"
  echo "See README.md to create the Python 3.12 environment."
  exit 1
fi
"$SIM_PYTHON" -m pip install -r requirements.txt
exec "$SIM_PYTHON" hold_control.py --layout reference "$@"
