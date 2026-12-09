#!/bin/bash
# Checkpointed built-in model training that survives container restarts: rerun the same command to resume.
# Usage (from the repo root): setsid nohup .claude/handoff/package/tools/run_training.sh OUT_DIR &
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT="${1:?output directory}"; mkdir -p "$OUT"
CAPLIFE_TRAINING_LOG=1 PYTHONPATH="$(git -C "$HERE" rev-parse --show-toplevel)" python3 "$HERE/train_resumable.py" "$OUT" >> "$OUT/train.log" 2>&1
echo exit $? >> "$OUT/train.log"
