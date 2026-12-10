#!/usr/bin/env bash
# The single pre-registered analysis of the TAQ cross-section (plan simrel/reports/taq_xsec_plan.md, addenda 1 and 2).
# Called once by scripts/watchdog_taq_xsec.sh when data/taq_xsec/PULL_COMPLETE and data/taq_xsec/ANALYSIS_READY exist.
#
# 1. runs simrel/experiments/taq_xsec_analysis.py run (it refuses without PULL_COMPLETE, or if ANALYSIS_STARTED or
#    ANALYSIS_DONE exists, and writes both markers itself);
# 2. writes per-stock statistics, aggregate tables and three figures to results/simrel/goal2/taq_xsec/, the report to
#    simrel/reports/taq_xsec.md, and stock-day regression inputs to data/taq_xsec/ (git-ignored);
# 3. commits only results/simrel/goal2/taq_xsec/ and simrel/reports/taq_xsec.md on branch taq-xsec (no push).
# On any failure it writes data/taq_xsec/ALERT.md and commits nothing.
set -u
cd "$(dirname "$0")/.."
D=data/taq_xsec
PY=/Users/spencerozgur/PycharmProjects/IEOR_4733/mfg-replication/Mean-Field-Game-Simulation-for-Optimal-Execution/.venv-abides/bin/python
PROCS=${PROCS:-7}
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') analysis: $*"; }
alert() { printf '\n## %s\n\nAnalysis trigger: %s\n\nLast lines of data/taq_xsec/analysis.log:\n\n```\n%s\n```\n' \
            "$(date '+%Y-%m-%d %H:%M:%S')" "$1" "$(tail -n 30 "$D/analysis.log" 2>/dev/null)" >> "$D/ALERT.md"; log "ALERT: $1"; }

if [ ! -x "$PY" ]; then alert "project Python not found at $PY"; exit 1; fi
if [ "$(git rev-parse --abbrev-ref HEAD)" != "taq-xsec" ]; then alert "repository is not on branch taq-xsec"; exit 1; fi
log "starting the single run with $PROCS processes"
PYTHONPATH="$PWD" "$PY" -u simrel/experiments/taq_xsec_analysis.py run "$PROCS" >> "$D/analysis.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then alert "taq_xsec_analysis.py run exited with code $rc (nothing committed)"; exit 1; fi
log "run finished; committing results"
git add results/simrel/goal2/taq_xsec simrel/reports/taq_xsec.md
bad=$(git diff --cached --name-only | grep -v -E '^(results/simrel/goal2/taq_xsec/|simrel/reports/taq_xsec\.md$)' || true)
if [ -n "$bad" ]; then git reset -q; alert "unexpected staged paths, nothing committed: $bad"; exit 1; fi
if ! git commit -q -F - <<'EOF'
taq-xsec: results (single pre-registered run)

Plan simrel/reports/taq_xsec_plan.md with addenda 1 and 2; code simrel/experiments/taq_xsec_analysis.py; report
simrel/reports/taq_xsec.md. Per-stock statistics, aggregate tables and figures only; no tick data.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
then alert "git commit failed"; exit 1; fi
log "committed $(git log -1 --format=%h)"
