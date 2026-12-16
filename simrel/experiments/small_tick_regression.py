"""Small-tick pilot, step 2: bit-for-bit regression test of the generator changes at their defaults.

Plan section 9 (simrel/reports/small_tick_pilot_plan.md, commit 299514a). With default parameters (tick_bp None,
limit_size_mult 1, contiguous False), the following must reproduce the stored per-seed rows exactly:
  - lambda pilot truth.pkl: arm lam0 of XLP_pilot_a01, seeds 0-4, both sizes, all 12 strategies;
  - predator round 2 truth.pkl: arms off and rational_strong of XRP_pilot_a01 and XRP_pilot_l01, seeds 0-4, both sizes,
    all 14 strategies and the twin.
Every stored numeric field is compared (except wall-clock times), with exact equality (NaN equal to NaN).

    python simrel/experiments/small_tick_regression.py [stored results dir]
"""
from __future__ import annotations

import math
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DEFAULT_STORE = Path("/Users/spencerozgur/PycharmProjects/IEOR_4733/mfg-replication/Mean-Field-Game-Simulation-for-Optimal-Execution/results/simrel/goal2")
SEEDS = range(5)
SKIP = {"wall_s", "job_wall_s"}


def same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def compare(new_rows: list, stored: list, key_cols: tuple, label: str) -> tuple[int, int, list]:
    idx = {tuple(r.get(k) for k in key_cols): r for r in stored}
    n_fields, bad = 0, []
    for r in new_rows:
        s = idx.get(tuple(r.get(k) for k in key_cols))
        if s is None:
            bad.append((label, tuple(r.get(k) for k in key_cols), "row missing in store"))
            continue
        for k, v in r.items():
            if k in SKIP:
                continue
            n_fields += 1
            if k not in s or not same(v, s[k]):
                bad.append((label, tuple(r.get(c) for c in key_cols), k, v, s.get(k, "<absent>")))
    return len(new_rows), n_fields, bad


def main(store: Path) -> int:
    from simrel.experiments import lambda_pilot as LP
    from simrel.experiments import lambda_pilot_run as LPR
    from simrel.experiments import reactive_round2 as R2

    keys = ("market", "arm", "seed", "size_frac", "policy")
    total_rows = total_fields = 0
    problems = []

    stored = [r for r in pickle.load(open(store / "lambda_pilot" / "raw" / "truth.pkl", "rb")) if r.get("market") == "XLP_pilot_a01" and r.get("arm") == "lam0"]
    cell = [c for c in LPR.cells() if c[0] == "XLP_pilot_a01" and c[1] == "lam0"][0]
    for s in SEEDS:
        rows = LP.truth_job((cell[0], cell[1], cell[2], cell[3], s))
        n, f, bad = compare(rows, stored, keys, "lambda lam0 a01")
        total_rows, total_fields, problems = total_rows + n, total_fields + f, problems + bad

    allr2 = pickle.load(open(store / "addendum11_round2" / "raw" / "truth.pkl", "rb"))
    V = R2.reference_volume()
    for m in ("XRP_pilot_a01", "XRP_pilot_l01"):
        for a in ("off", "rational_strong"):
            stored = [r for r in allr2 if r.get("market") == m and r.get("arm") == a]
            for s in SEEDS:
                rows = R2.truth_job((m, a, V[m], s))
                n, f, bad = compare(rows, stored, keys, f"round2 {a} {m}")
                total_rows, total_fields, problems = total_rows + n, total_fields + f, problems + bad

    print(f"rows compared {total_rows}, fields compared {total_fields}, differences {len(problems)}")
    for p in problems[:20]:
        print("  DIFF", p)
    return 0 if not problems and total_rows > 0 else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_STORE))
