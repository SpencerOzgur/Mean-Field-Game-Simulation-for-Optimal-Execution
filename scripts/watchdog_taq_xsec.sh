#!/usr/bin/env bash
# Watchdog for the TAQ cross-section pull and its single analysis run. Start detached, independent of any session:
#
#   tmux new -d -s taq 'cd ~/mfg && caffeinate -dimsu bash scripts/watchdog_taq_xsec.sh >> data/taq_xsec/watchdog.log 2>&1'
#
# Loop:
# - data/taq_xsec/ALERT.md exists      -> exit (a decision or credentials are needed; nothing is retried);
# - data/taq_xsec/PULL_COMPLETE exists -> once data/taq_xsec/ANALYSIS_READY exists (written after the addendum and the
#   validated analysis code are committed), run scripts/run_taq_xsec_analysis.sh once and exit; until then wait;
# - otherwise run scripts/run_taq_xsec.sh; when it exits without either marker, wait 60 s and restart it.
# Safety: after 20 consecutive restarts without progress (completed files + permanent failures unchanged) it writes
# ALERT.md and exits, so a persistent fault cannot loop for days.
set -u
cd "$(dirname "$0")/.."
D=data/taq_xsec
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') watchdog: $*"; }
progress() { echo $(( $(find "$D/days" -name '*.parquet' | wc -l) + $( [ -f "$D/failed_permanent.csv" ] && tail -n +2 "$D/failed_permanent.csv" | wc -l || echo 0) )); }
log "start pid $$"
stalls=0
last=$(progress)
while true; do
  if [ -f "$D/ALERT.md" ]; then
    log "ALERT.md present: exiting"; exit 0
  fi
  if [ -f "$D/PULL_COMPLETE" ]; then
    if [ -f "$D/ANALYSIS_DONE" ]; then
      log "PULL_COMPLETE and ANALYSIS_DONE present: nothing to do, exiting"; exit 0
    fi
    if [ ! -f "$D/ANALYSIS_READY" ]; then
      log "PULL_COMPLETE present; waiting for ANALYSIS_READY (addendum and analysis code not yet committed)"
      sleep 300; continue
    fi
    log "PULL_COMPLETE and ANALYSIS_READY present: running the single analysis"
    bash scripts/run_taq_xsec_analysis.sh
    log "analysis exited with code $?: exiting"; exit 0
  fi
  log "starting run_taq_xsec.sh"
  bash scripts/run_taq_xsec.sh >> "$D/run.log" 2>&1
  rc=$?
  log "run_taq_xsec.sh exited with code $rc"
  if [ -f "$D/PULL_COMPLETE" ] || [ -f "$D/ALERT.md" ]; then
    continue
  fi
  now=$(progress)
  if [ "$now" -le "$last" ]; then stalls=$((stalls + 1)); else stalls=0; fi
  last=$now
  if [ "$stalls" -ge 20 ]; then
    printf '\n## %s\n\nWatchdog: 20 consecutive restarts of the pull without progress (last exit code %s). Stopped.\nSee data/taq_xsec/run.log and progress.log.\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$rc" >> "$D/ALERT.md"
    log "no progress after 20 restarts: ALERT.md written, exiting"; exit 0
  fi
  sleep 60
done
