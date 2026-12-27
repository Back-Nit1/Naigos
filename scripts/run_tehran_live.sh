#!/usr/bin/env bash
# Live Naigos viewer on the Tehran basin terrain, with the CSAR (search-and-rescue) mission.
#
#   scripts/run_tehran_live.sh                 # 10x real time on http://127.0.0.1:8765/
#   scripts/run_tehran_live.sh --speed 1       # true real time (one frame every 2 s, interpolated)
#   scripts/run_tehran_live.sh --mission none  # flight + threats only, no vision stack
#   scripts/run_tehran_live.sh --port 9000     # any extra flag is passed to naigos.demo.live
#
# Later flags override earlier ones, so the defaults below are easy to change.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=".venv/bin/python"
[ -x "$PY" ] || PY=".venv/Scripts/python.exe"  # Windows venv layout
[ -x "$PY" ] || PY="python"
# Windows otherwise reads the UTF-8 viewer page as cp1252 and garbles it.
export PYTHONUTF8=1

exec "$PY" -m naigos.demo.live \
  --aoi tehran_basin \
  --checkpoint auto \
  --mission csar \
  --speed 10 \
  --port 8765 \
  --open \
  "$@"
