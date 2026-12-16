#!/usr/bin/env bash
# Starts the app on port 8000 in the background, makes the port public and
# writes the link to .devcontainer/LIVE_URL.txt once the models are loaded.
cd "$(dirname "$0")/.."
LOG=/tmp/saksi.log
# serve.sh restarts the app if it ever exits; start only one copy of it.
if ! pgrep -f ".devcontainer/serve.sh" >/dev/null; then
  pkill -f "uvicorn saksi.api:app" 2>/dev/null; sleep 2
  : >"$LOG"
  setsid nohup bash .devcontainer/serve.sh >/dev/null 2>&1 < /dev/null &
fi
URL="https://${CODESPACE_NAME}-8000.${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN:-app.github.dev}"
setsid nohup bash -c '
  for i in $(seq 1 180); do
    curl -fs localhost:8000/api/health | grep -q "\"engine_loaded\": *true" && break; sleep 5
  done
  gh codespace ports visibility 8000:public -c "$CODESPACE_NAME" >/dev/null 2>&1 || true
  { echo "App:      '"$URL"'/app"
    echo "Showcase: https://sudarsan2507-hue.github.io/Ayurai-saski/app.html?api='"$URL"'"; } > .devcontainer/LIVE_URL.txt
' >/dev/null 2>&1 < /dev/null &
echo "AyurAI-Sakshi is starting (models take a few minutes). Log: $LOG"
echo "When ready, the public link is written to .devcontainer/LIVE_URL.txt"
