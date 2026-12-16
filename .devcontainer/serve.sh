#!/usr/bin/env bash
# Keeps the app running: restarts uvicorn if it exits (e.g. killed for memory)
# and records each exit in the log. Exit code 137 means the process was killed,
# usually because the codespace ran out of memory.
cd "$(dirname "$0")/.."
LOG=/tmp/saksi.log
while true; do
  echo "=== $(date -u '+%F %T') starting uvicorn" >>"$LOG"
  python -m uvicorn saksi.api:app --host 0.0.0.0 --port 8000 >>"$LOG" 2>&1 < /dev/null
  code=$?
  echo "=== $(date -u '+%F %T') uvicorn exited with code $code; restarting in 5 s" >>"$LOG"
  echo "$(date -u '+%F %T') exit $code" >>/tmp/saksi.restarts
  sleep 5
done
