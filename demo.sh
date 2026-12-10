#!/usr/bin/env bash
# Start the rocketrt web demo (Linux / WSL / macOS), then open http://localhost:7860 in a browser.
# Uses $PYTHON if set (e.g. PYTHON=~/miniconda3/envs/recog/bin/python ./demo.sh), else the python on PATH.
cd "$(dirname "$0")" && exec "${PYTHON:-python}" -m rocketrt.app "$@"
