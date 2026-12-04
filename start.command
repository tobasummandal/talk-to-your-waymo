#!/bin/sh
# macOS: double-click to start the whole system (Linux: ./start.command). Same as: python start.py
# Extra options are passed on (./start.command --model local). First time: SETUP.md.
cd "$(dirname "$0")" || exit 1
if [ -n "$TTYW_PYTHON" ]; then PY="$TTYW_PYTHON"
elif [ -s .ttyw-python ]; then PY="$(head -n 1 .ttyw-python)"
elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
else PY=python3
fi
"$PY" start.py "$@"
status=$?
[ $status -ne 0 ] && { echo; echo "Stopped with an error (see above). Press Enter to close."; read _; }
exit $status
