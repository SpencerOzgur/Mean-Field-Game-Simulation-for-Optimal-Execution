"""
Exploratory follow-up of the TAQ check, scale: can the binned aggregates be computed on the WRDS server instead of
downloading raw ticks? Runs in ~/venvs/wrds only:

    ~/venvs/wrds/bin/python simrel/experiments/taq_serverside.py SYM DAY [SYM DAY ...]

One SQL query per stock-day computes, inside WRDS's PostgreSQL, the 5 s bins (09:45 to 15:45) of volume and Lee-Ready
signed volume of all filtered trades (as variant C of the TAQ check) and the NBBO mid on the 5 s grid. No index is
needed: trades, valid NBBO records and grid times are merged into one stream ordered by time (trades before quotes at
the same nanosecond, so the quote is strictly earlier; grid times after quotes, so the quote is at or before), and the
prevailing quote and the tick test are carried forward with window functions. The result (8,641 rows) is written to
data/taq/server_<SYM>_<DAY>.parquet (git-ignored: derived from licensed data) with the wall time in
data/taq/server_log.csv.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import wrds

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "taq"
T0, T1 = (9 * 3600 + 45 * 60) * 10**9, (15 * 3600 + 45 * 60) * 10**9
TNS = "(round(extract(epoch from time_m) * 1000000)::bigint * 1000 + coalesce(time_m_nano, 0))"
SQL = f"""
with ev as (
    select {TNS} as t, 1 as k, 0::bigint as seq, best_bid as b, best_ask as a, null::numeric as p, null::bigint as sz
      from taqmsec.complete_nbbo_{{d}}
     where sym_root = %(s)s and sym_suffix is null and best_bid > 0 and best_ask > best_bid
    union all
    select {TNS}, 0, tr_seqnum, null, null, price, size
      from taqmsec.ctm_{{d}}
     where sym_root = %(s)s and sym_suffix is null and tr_corr = '00' and time_m >= '09:30:00' and time_m < '16:00:00'
    union all
    select {T0} + i * 5000000000::bigint, 2, i, null, null, null, null from generate_series(0, 4320) as i
), e2 as (
    select *, count(b) over (order by t, k, seq rows unbounded preceding) as qg from ev
), e3 as (
    select *, first_value(b) over w as qb, first_value(a) over w as qa from e2
    window w as (partition by qg order by t, k, seq rows unbounded preceding)
), tr1 as (
    select t, seq, p, sz, qb, qa, sign(p - lag(p) over (order by t, seq)) as dp from e3 where k = 0
), tr2 as (
    select *, count(nullif(dp, 0)) over (order by t, seq rows unbounded preceding) as tg from tr1
), tr3 as (
    select *, first_value(dp) over (partition by tg order by t, seq rows unbounded preceding) as tick from tr2
), tr4 as (
    select t, sz, case when qb is null then 0 when 2 * p > qb + qa then 1 when 2 * p < qb + qa then -1
                       when tg = 0 then 0 else coalesce(tick, 0) end as sgn
      from tr3 where t >= {T0} and t < {T1}
)
select 'bin5' as kind, ((t - {T0}) / 5000000000)::int as i, sum(sz)::float8 as v1, sum(sz * sgn)::float8 as v2 from tr4 group by 2
union all
select 'grid', seq::int, qb::float8, qa::float8 from e3 where k = 2
"""


def main(pairs: list) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "server_log.csv"
    new = not log.exists()
    db = wrds.Connection(wrds_username="sozgur")
    with open(log, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["symbol", "day", "rows", "seconds"])
        for sym, day in pairs:
            t0 = time.time()
            df = db.raw_sql(SQL.format(d=day.replace("-", "")), params={"s": sym})
            dt = time.time() - t0
            df.to_parquet(OUT / f"server_{sym}_{day}.parquet", index=False)
            w.writerow([sym, day, len(df), round(dt, 2)])
            fh.flush()
            print(f"{sym} {day}: {len(df)} rows in {dt:.1f} s", flush=True)
    db.close()


if __name__ == "__main__":
    a = sys.argv[1:]
    main(list(zip(a[::2], a[1::2])))
