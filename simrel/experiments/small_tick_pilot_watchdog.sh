#!/bin/bash
# Watchdog for the small-tick pilot main runs. Starts the runner, restarts it if it exits before raw/runs/DONE exists
# or if its log has not changed for 45 minutes (a hung pool). The runner skips finished cells, so a restart resumes.
# Run inside tmux under caffeinate:  tmux new -d -s smalltick "caffeinate -dimsu bash simrel/experiments/small_tick_pilot_watchdog.sh"
cd "$(dirname "$0")/../.." || exit 1
OUT=results/simrel/small_tick_pilot
LOG=$OUT/runs.log
DONE=$OUT/raw/runs/DONE
PROCS=${PROCS:-7}
MAX_RESTARTS=20
restarts=0
while [ ! -f "$DONE" ]; do
  echo "[watchdog $(date '+%F %T')] starting runner (restart $restarts)" >> "$LOG"
  python3 simrel/experiments/small_tick_pilot_run.py run "$PROCS" >> "$LOG" 2>&1 &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    sleep 120
    age=$(( $(date +%s) - $(stat -f %m "$LOG") ))
    if [ "$age" -gt 2700 ]; then
      echo "[watchdog $(date '+%F %T')] log idle ${age}s: killing runner $pid" >> "$LOG"
      pkill -P "$pid"; kill "$pid"; sleep 10
    fi
  done
  [ -f "$DONE" ] && break
  restarts=$((restarts + 1))
  if [ "$restarts" -gt "$MAX_RESTARTS" ]; then
    echo "[watchdog $(date '+%F %T')] too many restarts; giving up" >> "$LOG"; exit 1
  fi
  sleep 30
done
echo "[watchdog $(date '+%F %T')] all cells done" >> "$LOG"
