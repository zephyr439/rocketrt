#!/usr/bin/env bash
# Start the rocketrt web demo from WSL/Linux, then open http://localhost:7860 in a browser.
cd "$(dirname "$0")" && exec /home/zephyr/miniconda3/envs/recog/bin/python -m rocketrt.app "$@"
