#!/usr/bin/env bash
# Start the Gradio demo locally, take a headless-Chrome screenshot, stop the demo.
set -euo pipefail
cd "$(dirname "$0")/../space"
PORT=7899
GRADIO_SERVER_PORT=$PORT GRADIO_ANALYTICS_ENABLED=False ../.venv/bin/python app.py > ../results/demo_server_log.txt 2>&1 &
APP=$!
for i in $(seq 60); do curl -s -o /dev/null "http://127.0.0.1:$PORT" && break; sleep 2; done
../.venv/bin/python ../scripts/demo_screenshot.py "http://127.0.0.1:$PORT" "$PWD/../results/figures/demo.png"
kill $APP 2>/dev/null || true
ls -la ../results/figures/demo.png
