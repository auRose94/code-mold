#!/bin/bash
# Self-healing training supervisor for a dedicated training box.
# Runs the trainer in a loop; restarts after crashes, reboots and stalls;
# stops when this architecture's completion marker appears. Checkpoint
# resume is handled by train.py.
#
# Usage: ./run_service.sh <train-args...>
# Env:   NCA_DEVICE         CUDA device index (default 1)
#        NCA_LOG            log file (default data/train-service.log)
#        NCA_STALL_MINUTES  log silence before a hung trainer is killed (15)
#        NCA_POLL_SECONDS   watchdog poll interval (60)
#        NCA_BACKOFF_SECONDS  pause before a relaunch (60; doubled when the
#                             trainer died inside two minutes)
# Example: ./run_service.sh --corpus code --arch field3d-attn ...
#
# Several supervisors may share a data directory, one per --arch. Each
# watches only its own trainer (killed by pid, never by name pattern) and
# its own TRAINING_COMPLETE-<arch> marker in its checkpoint directory
# (train.py --ckpt-dir; data/ by default), so give each its own NCA_LOG.
# A run that shares an --arch with a paused one must be given its own
# --ckpt-dir: --resume would otherwise load the other run's checkpoint.
# An unsuffixed data/TRAINING_COMPLETE stops every supervisor: that is the
# manual off switch.

arch_from_args() {
  local prev
  for a in "$@"; do
    if [ "$prev" = "--arch" ]; then echo "$a"; return; fi
    if [[ "$a" == --arch=* ]]; then echo "${a#--arch=}"; return; fi
    prev="$a"
  done
  echo field  # train.py's default
}

ckpt_dir_from_args() {
  local prev
  for a in "$@"; do
    if [ "$prev" = "--ckpt-dir" ]; then echo "$a"; return; fi
    if [[ "$a" == --ckpt-dir=* ]]; then echo "${a#--ckpt-dir=}"; return; fi
    prev="$a"
  done
  echo data
}

is_complete() {
  [ -f "${2:-data}/TRAINING_COMPLETE-$1" ] || [ -f data/TRAINING_COMPLETE ]
}

kill_tree() {
  # SIGKILL a pid and every descendant, deepest first. Scoped on purpose: a
  # name-pattern kill would take out another supervisor's trainer.
  local c
  for c in $(pgrep -P "$1" 2>/dev/null); do kill_tree "$c"; done
  kill -9 "$1" 2>/dev/null
}

supervise() {
  local device="${NCA_DEVICE:-1}"
  local log="${NCA_LOG:-data/train-service.log}"
  local stall_limit="${NCA_STALL_MINUTES:-15}"
  local poll="${NCA_POLL_SECONDS:-60}"
  local backoff="${NCA_BACKOFF_SECONDS:-60}"
  local arch ckpt marker tpid before now stall started code
  arch=$(arch_from_args "$@")
  ckpt=$(ckpt_dir_from_args "$@")
  marker="$ckpt/TRAINING_COMPLETE-$arch"
  echo "$(date) supervisor start (device $device, arch $arch, log $log, checkpoint dir $ckpt)" | tee -a "$log"
  while true; do
    if is_complete "$arch" "$ckpt"; then
      echo "$(date) $marker found — supervisor exiting" | tee -a "$log"
      return 0
    fi
    echo "$(date) launching trainer: python3 train.py --resume $*" | tee -a "$log"
    before=$(stat -c %s "$log" 2>/dev/null || echo 0)
    started=$(date +%s)
    stall=0
    CUDA_VISIBLE_DEVICES="$device" python3 train.py --resume "$@" \
        >> "$log" 2>&1 &
    tpid=$!
    # Stall watchdog: healthy trainers flush step lines every few minutes.
    # A frozen log while the child lives means a hung GPU context — kill
    # this trainer and let the loop resume from the last checkpoint.
    while kill -0 "$tpid" 2>/dev/null; do
      sleep "$poll"
      now=$(stat -c %s "$log" 2>/dev/null || echo 0)
      if [ "$now" -le "$before" ]; then
        stall=$((stall + 1))
        if [ "$stall" -ge "$stall_limit" ]; then
          echo "$(date) STALL: no log growth in ${stall_limit} polls — killing trainer $tpid" | tee -a "$log"
          kill_tree "$tpid"
          break
        fi
      else
        stall=0
        before=$now
      fi
    done
    wait "$tpid" 2>/dev/null
    code=$?
    echo "$(date) trainer exited (code $code); restarting unless complete" | tee -a "$log"
    # A trainer that dies fast gets a longer pause, so a deterministic crash
    # cannot become a hot loop.
    if (( $(date +%s) - started < 120 )); then
      sleep $((backoff * 2))
    else
      sleep "$backoff"
    fi
  done
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  cd "$(dirname "$0")" || exit 1
  supervise "$@"
fi
