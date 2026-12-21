#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source ./activate-sim.sh
export PYGAME_HIDE_SUPPORT_PROMPT=1
exec python -u ../record-cups.py "$@"
