"""
TAQ download for the TAQ check (simrel/reports/taq_check_plan.md). Runs in the separate venv ~/venvs/wrds only:

    ~/venvs/wrds/bin/python simrel/experiments/taq_download.py [SYM,SYM,...] [DAY,DAY,...]

For each stock-day writes data/taq/<SYM>_<YYYY-MM-DD>_trades.parquet (taqmsec.ctm_YYYYMMDD, every row with
sym_root = SYM) and _nbbo.parquet (taqmsec.complete_nbbo_YYYYMMDD, every row with sym_root = SYM). Filters are applied
in the analysis, so that their removals can be counted. Times are kept as nanoseconds after midnight (t_ns). Wall time
and bytes per file go to data/taq/download_log.csv. Existing files are skipped. TAQ is licensed: data/taq/ is
git-ignored.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import wrds

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "taq"
SYMBOLS = ["INTC", "CSCO", "MSFT"]
DAYS = ["2019-01-30", "2019-03-27", "2019-07-30", "2019-08-30", "2019-10-18", "2019-10-30", "2019-12-30", "2020-01-30"]
TNS = "(round(extract(epoch from time_m) * 1000000)::bigint * 1000 + coalesce(time_m_nano, 0)) as t_ns"
SQL = {
    "trades": "select " + TNS + ", time_m::text as time_m, ex, sym_suffix, tr_scond, size, price::float8 as price, tr_corr, tr_seqnum, "
              "tr_source, tr_stop_ind, tte_ind, part_time::text as part_time, part_time_nano "
              "from taqmsec.ctm_{d} where sym_root = %(s)s",
    "nbbo": "select " + TNS + ", sym_suffix, qu_cond, natbbo_ind, qu_source, nbbo_qu_cond, best_bid::float8 as best_bid, "
            "best_bidsizeshares, best_ask::float8 as best_ask, best_asksizeshares from taqmsec.complete_nbbo_{d} where sym_root = %(s)s",
}


def main(symbols: list, days: list) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "download_log.csv"
    new = not log.exists()
    db = wrds.Connection(wrds_username="sozgur")
    with open(log, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["symbol", "day", "table", "rows", "bytes", "seconds"])
        for day in days:
            for sym in symbols:
                for kind, sql in SQL.items():
                    path = OUT / f"{sym}_{day}_{kind}.parquet"
                    if path.exists():
                        print("skip", path.name, flush=True)
                        continue
                    t0 = time.time()
                    df = db.raw_sql(sql.format(d=day.replace("-", "")), params={"s": sym})
                    df = df.sort_values(["t_ns"] + (["tr_seqnum"] if kind == "trades" else []), kind="stable").reset_index(drop=True)
                    tmp = path.with_suffix(".tmp")
                    df.to_parquet(tmp, index=False)
                    tmp.replace(path)
                    dt = time.time() - t0
                    w.writerow([sym, day, kind, len(df), path.stat().st_size, round(dt, 2)])
                    fh.flush()
                    print(f"{path.name}: {len(df)} rows, {path.stat().st_size / 1e6:.1f} MB, {dt:.1f} s", flush=True)
    db.close()


if __name__ == "__main__":
    syms = sys.argv[1].split(",") if len(sys.argv) > 1 else SYMBOLS
    days = sys.argv[2].split(",") if len(sys.argv) > 2 else DAYS
    main(syms, days)
