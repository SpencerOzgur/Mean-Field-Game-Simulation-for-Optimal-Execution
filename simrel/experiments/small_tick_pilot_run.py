"""
Small-tick pilot, Runs A and B (plan section 6 as amended by addenda 1 and 2; markets and configurations from
results/simrel/small_tick_pilot/calib_a2/run_config.json).

    python simrel/experiments/small_tick_pilot_run.py run [procs]      run every pending cell; resumes after a stop
    python simrel/experiments/small_tick_pilot_run.py status           cells done / pending, projected finish

A cell is (run, market, regime, arm, size): 100 evaluation seeds (0-99). Each finished cell is written atomically to
raw/runs/<cell>.pkl (git-ignored) and recorded in runs_progress.csv (wall time only, no outcome). Cells already on
disk are skipped, so the command can be re-run after any interruption; a partly finished cell is recomputed.
raw/runs/DONE is written when every cell exists.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from simrel.configs import reference as C  # noqa: E402
from simrel.experiments import small_tick_pilot as S  # noqa: E402

CFG = S.OUT / "calib_a2" / "run_config.json"
RUNS = S.RAW / "runs"
PROGRESS = S.OUT / "runs_progress.csv"
SEEDS = range(100)
PRIMARY = ["ref", "T_large", "T_medium", "T_small"]
ARMS_B = ["aggressive_strong", "rational_medium", "rational_strong"]


def cells() -> list:
    cfg = json.loads(CFG.read_text())
    out = []
    for m in cfg["markets"]:  # Run A: off arm, primary regimes and the T-small no-gaps variant
        for reg in PRIMARY + ["T_small_nogap"]:
            if reg in cfg["configs"][m]:
                for f in C.SIZES:
                    out.append(("A", m, reg, "off", f))
    for m in cfg["markets"]:  # Run B: predator arms, primary regimes
        for reg in PRIMARY:
            for arm in ARMS_B:
                for f in C.SIZES:
                    out.append(("B", m, reg, arm, f))
    return out


def name(cell) -> str:
    run, m, reg, arm, f = cell
    return f"{run}_{m}_{reg}_{arm}_{int(round(f * 100)):02d}"


def _job(args):
    cell, seed, c = args
    return cell, seed, S.truth_job((cell[1], cell[2], c["kw"], c["fund_vol"], c["volume"], cell[3], seed, [cell[4]]))


def run(procs: int) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CFG.read_text())
    todo = [c for c in cells() if not (RUNS / f"{name(c)}.pkl").exists()]
    print(f"{len(cells())} cells, {len(todo)} pending", flush=True)
    jobs = [(c, s, cfg["configs"][c[1]][c[2]]) for c in todo for s in SEEDS]
    buf, t_cell = {}, {}
    if not PROGRESS.exists():
        PROGRESS.write_text("cell,n_rows,n_failed,wall_s,finished_unix\n")
    t0 = time.time()
    with Pool(procs) as pool:
        for k, (cell, seed, rows) in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
            b = buf.setdefault(cell, [])
            t_cell.setdefault(cell, time.time())
            b.extend(rows)
            if sum(1 for r in b if r.get("policy") == "none" or r.get("failed")) >= len(SEEDS):
                path = RUNS / f"{name(cell)}.pkl"
                pickle.dump(b, open(path.with_suffix(".tmp"), "wb"))
                path.with_suffix(".tmp").replace(path)
                with open(PROGRESS, "a") as fh:
                    fh.write(f"{name(cell)},{len(b)},{sum(1 for r in b if r.get('failed'))},{sum(r.get('job_wall_s', 0) for r in b if r.get('policy') == 'none'):.1f},{time.time():.0f}\n")
                del buf[cell]
            if k % 200 == 0:
                rate = (time.time() - t0) / k
                print(f"  {k}/{len(jobs)} jobs, {(time.time() - t0) / 60:.0f} min, about {rate * (len(jobs) - k) / 3600:.1f} h left", flush=True)
    if all((RUNS / f"{name(c)}.pkl").exists() for c in cells()):
        (RUNS / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        print("DONE", flush=True)


def status() -> None:
    cs = cells()
    done = [c for c in cs if (RUNS / f"{name(c)}.pkl").exists()]
    print(f"{len(done)}/{len(cs)} cells done (Run A {sum(c[0] == 'A' for c in done)}/{sum(c[0] == 'A' for c in cs)}, "
          f"Run B {sum(c[0] == 'B' for c in done)}/{sum(c[0] == 'B' for c in cs)}); DONE marker: {(RUNS / 'DONE').exists()}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 7)
    else:
        status()
