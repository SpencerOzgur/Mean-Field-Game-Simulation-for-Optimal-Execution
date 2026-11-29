#!/usr/bin/env bash
# Full server-side TAQ pull for the cross-section (simrel/reports/taq_xsec_plan.md, section 9).
#
#   caffeinate -i nohup bash scripts/run_taq_xsec.sh > data/taq_xsec/run.log 2>&1 &
#
# Visits every linked sample stock-day in the fixed random order (seed 20261129), skips stock-days already in
# data/taq_xsec/days/, writes each to its own parquet file atomically (.tmp, then rename), retries a failed query twice
# (after 30 s and 120 s) and logs progress to data/taq_xsec/progress.log and every finished stock-day to
# data/taq_xsec/pull_log.csv. Stop: kill "$(cat data/taq_xsec/run.pid)". Resume: launch again (done files are skipped).
# Connections: WORKERS (default 3, from the pilot). Requires `python simrel/experiments/taq_xsec_pull.py universe` first.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/taq_xsec
test -f data/taq_xsec/sample.csv || { echo "data/taq_xsec/sample.csv missing: run the universe step first" >&2; exit 1; }
echo "$$" > data/taq_xsec/run.pid
echo "$(date '+%Y-%m-%d %H:%M:%S') start pid $$ workers ${WORKERS:-3}" >> data/taq_xsec/progress.log
exec "$HOME/venvs/wrds/bin/python" -u simrel/experiments/taq_xsec_pull.py pull "${WORKERS:-3}"
