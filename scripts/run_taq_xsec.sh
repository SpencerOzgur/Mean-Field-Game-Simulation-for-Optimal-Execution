#!/usr/bin/env bash
# Full server-side TAQ pull for the cross-section (simrel/reports/taq_xsec_plan.md, section 9).
#
#   bash scripts/run_taq_xsec.sh                  every linked sample stock-day (resumes; done files are skipped)
#   bash scripts/run_taq_xsec.sh --only FILE.csv  only the stock-days in FILE.csv (columns permno, day): a test
#
# Normally started by scripts/watchdog_taq_xsec.sh inside tmux (see there). Behaviour (2026-12-10 revision):
# - each stock-day goes to data/taq_xsec/days/<permno>_<YYYYMMDD>.parquet atomically (.tmp, then rename); a final
#   file that opens with the expected columns and 4,321 rows is skipped; an invalid one is renamed *.corrupt<ts>;
# - workers reconnect on a dropped connection with backoff 5, 15, 60, 300 s and retry a stock-day up to 4 times;
# - transient errors (network, timeout, server busy) are retried; permanent ones (table or symbol missing) go to
#   data/taq_xsec/failed_permanent.csv; an authentication or permission error stops everything and writes ALERT.md;
# - data/taq_xsec/progress.log gets a heartbeat every 60 s; data/taq_xsec/PULL_COMPLETE is written only when every
#   linked stock-day is completed or a recorded permanent failure.
# Exit codes: 0 nothing left, 3 stock-days remain (rerun), 2 authentication error (do not rerun), 143 SIGTERM.
# Connections: from the pilot (data/taq_xsec/pilot/summary.csv): 3 if its 3-connection error rate is <= 1%, else 1;
# WORKERS overrides; never more than 3.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/taq_xsec
test -f data/taq_xsec/sample.csv || { echo "data/taq_xsec/sample.csv missing: run the universe step first" >&2; exit 1; }
if [ -f data/taq_xsec/ALERT.md ]; then
  echo "data/taq_xsec/ALERT.md exists: not starting (read it, fix the cause, then remove it)" >&2
  exit 2
fi
if [ -z "${WORKERS:-}" ]; then
  WORKERS=$(awk -F, 'NR > 1 && $1 == 3 { print ($7 <= 0.01) ? 3 : 1 }' data/taq_xsec/pilot/summary.csv 2>/dev/null || true)
  WORKERS=${WORKERS:-3}
fi
[ "$WORKERS" -gt 3 ] && WORKERS=3
echo "$$" > data/taq_xsec/run.pid
exec "$HOME/venvs/wrds/bin/python" -u simrel/experiments/taq_xsec_pull.py pull "$WORKERS" "$@" < /dev/null
