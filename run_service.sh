#!/bin/bash
# Self-healing training supervisor for rosemary-server.
# Runs the trainer in a loop; restarts after crashes/reboots; stops when
# data/TRAINING_COMPLETE appears. Checkpoint resume is handled by train.py.
#
# Usage: ./run_service.sh "<train-args>" [cuda-device-index]
# Example: ./run_service.sh "--corpus code --arch field3d-attn ..." 1

cd "$(dirname "$0")" || exit 1
# All arguments form the train command; device comes from NCA_DEVICE (so the
# whole train invocation can be passed unquoted through systemd ExecStart).
DEVICE="${NCA_DEVICE:-1}"
TRAIN_ARGS="$*"
LOG="data/train-service.log"

echo "$(date) supervisor start (device $DEVICE)" | tee -a "$LOG"
while true; do
  if [ -f data/TRAINING_COMPLETE ]; then
    echo "$(date) TRAINING_COMPLETE found — supervisor exiting" | tee -a "$LOG"
    break
  fi
  echo "$(date) launching trainer: python3 train.py --resume $TRAIN_ARGS" | tee -a "$LOG"
  CUDA_VISIBLE_DEVICES="$DEVICE" python3 train.py --resume $TRAIN_ARGS \
      >> "$LOG" 2>&1
  code=$?
  echo "$(date) trainer exited (code $code); restart in 60s unless complete" | tee -a "$LOG"
  sleep 60
done