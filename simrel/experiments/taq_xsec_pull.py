"""
TAQ cross-section, 2019 (simrel/reports/taq_xsec_plan.md): universe, pipeline pilot and server-side pull. Runs in the
WRDS venv only:

    ~/venvs/wrds/bin/python simrel/experiments/taq_xsec_pull.py universe          CRSP universe, 500-stock sample, TAQ links
    ~/venvs/wrds/bin/python simrel/experiments/taq_xsec_pull.py check             extended query vs the TAQ check's files
    ~/venvs/wrds/bin/python simrel/experiments/taq_xsec_pull.py pilot             20 stocks x 5 days at 1, 2, 3 connections
    ~/venvs/wrds/bin/python simrel/experiments/taq_xsec_pull.py pull [workers]    every sample stock-day (default 3 workers)

One SQL query per stock-day (the validated query of simrel/experiments/taq_serverside.py, extended) returns 4,321 rows,
one per 5 s grid point i (09:45 + 5 i s): the valid NBBO bid and ask in force, a flag for an invalid record in force,
and for bin i (i < 4320) and each variant v in c (all tr_corr = '00'), f (C-filtered) and d (ex in 'Q', 'T'): trades n_v,
shares sh_v, shares of signed trades vs_v, signed shares sv_v and dollar volume dv_v. Signing is Lee-Ready on the full
tape, unchanged from the validated query; the variants only choose which signed trades enter the sums.

All output is derived from licensed data and stays in data/taq_xsec/ (git-ignored). No S3 or S4 is computed here.
"""

from __future__ import annotations

import csv
import multiprocessing as mp
import os
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "taq_xsec"
DAYS_DIR = OUT / "days"
SEED, SEED_PILOT = 20261129, 7
N_PER_DECILE, N_DECILES = 50, 10
HALF_DAYS = {"2019-07-03", "2019-11-29", "2019-12-24"}
USER = "sozgur"

T0, T1 = (9 * 3600 + 45 * 60) * 10**9, (15 * 3600 + 45 * 60) * 10**9
TNS = "(round(extract(epoch from time_m) * 1000000)::bigint * 1000 + coalesce(time_m_nano, 0))"
VALID = "best_bid > 0 and best_ask > best_bid"
REGULAR = "coalesce(ex, '') <> 'D' and coalesce(tr_scond, '') ~ '^[@ FI]*$'"  # taq_followup: ex != 'D' and set(scond) <= set('@ FI')
NASDAQ = "coalesce(ex, '') in ('Q', 'T')"  # Nasdaq: 'Q' Tape C, 'T' Tapes A and B (plan section 11)


def _sums(tag: str, cond: str) -> str:
    f = f" filter (where {cond})" if cond else ""
    return (f"count(*){f}::bigint as n_{tag}, coalesce(sum(sz){f}, 0)::bigint as sh_{tag}, "
            f"coalesce(sum(sz * abs(sgn)){f}, 0)::bigint as vs_{tag}, coalesce(sum(sz * sgn){f}, 0)::bigint as sv_{tag}, "
            f"coalesce(sum(p * sz){f}, 0)::float8 as dv_{tag}")


SQL = f"""
with ev as (
    select {TNS} as t, 1 as k, 0::bigint as seq,
           case when {VALID} then best_bid end as b, case when {VALID} then best_ask end as a,
           case when {VALID} then 1 else 0 end as ok, null::numeric as p, null::bigint as sz, null::boolean as isf, null::boolean as isd
      from taqmsec.complete_nbbo_{{d}}
     where sym_root = %(s)s and {{suf}}
    union all
    select {TNS}, 0, tr_seqnum, null, null, null, price, size, {REGULAR}, {NASDAQ}
      from taqmsec.ctm_{{d}}
     where sym_root = %(s)s and {{suf}} and tr_corr = '00' and time_m >= '09:30:00' and time_m < '16:00:00'
    union all
    select {T0} + i * 5000000000::bigint, 2, i, null, null, null, null, null, null, null from generate_series(0, 4320) as i
), e2 as (
    select *, count(b) over (order by t, k, seq rows unbounded preceding) as qg,
              count(ok) over (order by t, k, seq rows unbounded preceding) as og from ev
), e3 as (
    select *, first_value(b) over w as qb, first_value(a) over w as qa, first_value(ok) over w2 as okin from e2
    window w as (partition by qg order by t, k, seq rows unbounded preceding),
           w2 as (partition by og order by t, k, seq rows unbounded preceding)
), tr1 as (
    select t, seq, p, sz, isf, isd, qb, qa, sign(p - lag(p) over (order by t, seq)) as dp from e3 where k = 0
), tr2 as (
    select *, count(nullif(dp, 0)) over (order by t, seq rows unbounded preceding) as tg from tr1
), tr3 as (
    select *, first_value(dp) over (partition by tg order by t, seq rows unbounded preceding) as tick from tr2
), tr4 as (
    select t, p, sz, isf, isd, case when qb is null then 0 when 2 * p > qb + qa then 1 when 2 * p < qb + qa then -1
                                    when tg = 0 then 0 else coalesce(tick, 0) end as sgn
      from tr3 where t >= {T0} and t < {T1}
), bins as (
    select ((t - {T0}) / 5000000000)::int as i, {_sums("c", "")}, {_sums("f", "isf")}, {_sums("d", "isd")}
      from tr4 group by 1
)
select g.seq::int as i, g.qb::float8 as qb, g.qa::float8 as qa, (coalesce(g.okin, 0) = 0) as bad, {{cols}}
  from (select seq, qb, qa, okin from e3 where k = 2) g left join bins b on b.i = g.seq::int
 order by 1
"""
INT_COLS = [f"{m}_{v}" for v in "cfd" for m in ("n", "sh", "vs", "sv")]
EXPECTED_COLS = ["i", "qb", "qa", "bad"] + INT_COLS + [f"dv_{v}" for v in "cfd"]
N_GRID = 4321
BIN_COLS = ", ".join(f"b.{c}" for c in INT_COLS + [f"dv_{v}" for v in "cfd"])


def _num(col: pd.Series) -> pd.Series:
    """NULL-safe cast: raw_sql's numpy_nullable backend types an all-NULL column as a string array (no trades or no
    valid quote all day), on which fillna(0) raises; go through object and to_numeric instead."""
    return pd.to_numeric(col.astype(object), errors="raise")


def query(db, sym_root: str, sym_suffix, day: str) -> pd.DataFrame:
    suf = "sym_suffix is null" if sym_suffix is None or pd.isna(sym_suffix) or sym_suffix == "" else "sym_suffix = %(x)s"
    df = db.raw_sql(SQL.format(d=day.replace("-", ""), suf=suf, cols=BIN_COLS), params={"s": sym_root, "x": sym_suffix})
    df["i"] = _num(df["i"]).astype(np.int64)
    for c in ("qb", "qa"):
        df[c] = _num(df[c]).astype(float)  # NaN where no valid quote yet
    for c in INT_COLS:
        df[c] = _num(df[c]).fillna(0).astype(np.int64)
    for v in "cfd":
        df[f"dv_{v}"] = _num(df[f"dv_{v}"]).fillna(0.0).astype(float)
    df["bad"] = df["bad"].astype("boolean").fillna(True).astype(bool)
    return df[EXPECTED_COLS]


STATEMENT_TIMEOUT_S = 1800  # the slowest pilot query took 19 s; a dead socket otherwise blocks for an hour (run 2)


def connect():
    """wrds.Connection(wrds_username='sozgur') without the library's interactive fallback: its first attempt is made
    with raise_err=True, so a failure raises the real error (network, authentication) instead of prompting for a
    username on stdin (the EOFError of run 2). TCP keepalives and a statement timeout bound a dead connection."""
    import sqlalchemy as sa
    import wrds
    import wrds.sql
    args = dict(wrds.sql.WRDS_CONNECT_ARGS)
    args.update(connect_timeout=30, keepalives=1, keepalives_idle=30, keepalives_interval=10, keepalives_count=6)
    db = wrds.Connection(wrds_username=USER, autoconnect=False, wrds_connect_args=args)
    db._Connection__make_sa_engine_conn(raise_err=True)
    db.connection.execute(sa.text(f"set statement_timeout = '{STATEMENT_TIMEOUT_S}s'"))
    return db


# ---------------------------------------------------------------- universe
def universe() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    db = connect()
    days = db.raw_sql("select distinct date from crsp.dsf where date between '2019-01-01' and '2019-12-31' order by 1")["date"]
    days = pd.to_datetime(days).dt.strftime("%Y-%m-%d").tolist()
    n_days = len(days)
    base = db.raw_sql("""
        select f.permno, n.shrcd, n.exchcd, n.ticker, n.comnam, abs(f.prc) as prc, f.shrout, abs(f.prc) * f.shrout as mcap
          from crsp.dsf f join crsp.dsenames n on n.permno = f.permno and f.date between n.namedt and coalesce(n.nameendt, '9999-12-31')
         where f.date = '2018-12-31'""")
    full = db.raw_sql("""select permno, count(*) as n from crsp.dsf where date between '2019-01-01' and '2019-12-31' and prc is not null
                         group by 1""")
    rows = base.merge(full, on="permno", how="left")
    rows["n"] = rows["n"].fillna(0).astype(int)
    rows["keep_shrcd"] = rows["shrcd"].isin([10, 11])
    rows["keep_exchcd"] = rows["exchcd"].isin([1, 2, 3])
    rows["keep_prc"] = rows["prc"] > 5
    rows["keep_mcap"] = rows["mcap"].notna() & (rows["mcap"] > 0)
    rows["keep_full2019"] = rows["n"] == n_days
    keep = rows[["keep_shrcd", "keep_exchcd", "keep_prc", "keep_mcap", "keep_full2019"]].all(axis=1)
    filt = pd.DataFrame([{"step": c, "fails": int((~rows[c]).sum())} for c in ["keep_shrcd", "keep_exchcd", "keep_prc", "keep_mcap", "keep_full2019"]]
                        + [{"step": "crsp rows at 2018-12-31", "fails": len(rows)}, {"step": "universe", "fails": int(keep.sum())},
                           {"step": "crsp trading days 2019", "fails": n_days}])
    filt.to_csv(OUT / "universe_filters.csv", index=False)
    u = rows[keep].sort_values("permno").reset_index(drop=True)
    assert u["permno"].is_unique
    u["decile"] = pd.qcut(u["mcap"].rank(method="first"), N_DECILES, labels=False) + 1
    u.to_csv(OUT / "universe.csv", index=False)
    rng = np.random.default_rng(SEED)
    pick = []
    for dec in range(1, N_DECILES + 1):
        perms = np.sort(u.loc[u["decile"] == dec, "permno"].to_numpy())
        pick += rng.choice(perms, N_PER_DECILE, replace=False).tolist()
    sample = u.set_index("permno").loc[pick].reset_index()
    sample["draw_order"] = np.arange(len(sample))
    rng7 = np.random.default_rng(SEED_PILOT)
    pilot = rng7.choice(u["permno"].to_numpy(), 20, replace=False)
    trade_days = [d for d in days if d not in HALF_DAYS]
    pilot_days = {int(p): sorted(rng7.choice(trade_days, 5, replace=False).tolist()) for p in pilot}
    want = sorted(set(sample["permno"].tolist()) | set(int(p) for p in pilot))
    links = db.raw_sql(f"""select permno, date, sym_root, sym_suffix, match_lvl from wrdsapps_link_crsp_taqm.taqmclink
                            where date between '2019-01-01' and '2019-12-31' and permno in ({','.join(map(str, want))})""")
    db.close()
    links["date"] = pd.to_datetime(links["date"]).dt.strftime("%Y-%m-%d")
    links = links.sort_values(["permno", "date", "match_lvl", "sym_root", "sym_suffix"], na_position="first")
    multi = links[links.duplicated(["permno", "date"], keep=False)]
    multi.to_csv(OUT / "links_multiple.csv", index=False)
    links = links.drop_duplicates(["permno", "date"], keep="first")
    links.to_csv(OUT / "links.csv", index=False)
    linked = set(links["permno"])
    sample["linked"] = sample["permno"].isin(linked)
    sample.to_csv(OUT / "sample.csv", index=False)
    sample.loc[~sample["linked"], ["permno", "decile", "ticker", "comnam"]].assign(reason="no TAQ link in 2019").to_csv(OUT / "dropped_stocks.csv", index=False)
    pd.DataFrame([{"permno": p, "day": d} for p, ds in pilot_days.items() for d in ds]).to_csv(OUT / "pilot_tasks.csv", index=False)
    pd.Series(trade_days, name="day").to_csv(OUT / "trade_days.csv", index=False)
    print(f"universe {len(u)} stocks; trading days {n_days} ({len(trade_days)} after half days); sample {len(sample)}, "
          f"unlinked {int((~sample['linked']).sum())}; permno-dates with several links {multi[['permno', 'date']].drop_duplicates().shape[0]}")
    print(filt.to_string(index=False))


def tasks(kind: str) -> pd.DataFrame:
    """Stock-days to pull, with their link; unlinked stock-days are written to unlinked_days.csv."""
    links = pd.read_csv(OUT / "links.csv", dtype={"sym_suffix": str})
    if kind == "pilot":
        t = pd.read_csv(OUT / "pilot_tasks.csv")
    else:
        s = pd.read_csv(OUT / "sample.csv")
        days = pd.read_csv(OUT / "trade_days.csv")["day"].tolist()
        s = s[s["linked"]]
        t = pd.DataFrame([(int(p), d) for p in s["permno"] for d in days], columns=["permno", "day"])
        t = t.sort_values(["permno", "day"]).reset_index(drop=True)
        t = t.iloc[np.random.default_rng(SEED).permutation(len(t))].reset_index(drop=True)
    t = t.merge(links.rename(columns={"date": "day"}), on=["permno", "day"], how="left", sort=False)
    miss = t[t["sym_root"].isna()]
    if kind != "pilot":
        miss[["permno", "day"]].to_csv(OUT / "unlinked_days.csv", index=False)
    return t[t["sym_root"].notna()].reset_index(drop=True)


# ---------------------------------------------------------------- workers
# Robust pull (2026-12-10, after run 2): reconnect with backoff, error classes, permanent-failure record, heartbeat,
# completion marker. Retry policy differs from plan section 9 ("retried twice"); reported as a deviation.
BACKOFF_S = (5, 15, 60, 300)
MAX_RETRIES = 4  # per stock-day and run: one attempt and up to four retries
MAX_TRANSIENT_TOTAL = 15  # query-level transient failures of one stock-day, over all runs, before it counts as permanent
HEARTBEAT_S = 60
FAILED_PERMANENT = OUT / "failed_permanent.csv"
TRANSIENT_LOG = OUT / "transient_failures.csv"
PULL_COMPLETE = OUT / "PULL_COMPLETE"
ALERT = OUT / "ALERT.md"
PERM_COLS = ["permno", "day", "sym_root", "sym_suffix", "reason", "error", "time"]
AUTH_PAT = ("password authentication failed", "no password supplied", "fe_sendauth", "authentication failed",
            "permission denied", "pg_hba.conf", "role \"", "account is locked",
            "account locked", "not authorized", "duo", "too many authentication")
TRANSIENT_PAT = ("timeout", "timed out", "server closed", "connection", "ssl", "could not receive", "could not send",
                 "could not connect", "could not translate host", "network", "terminating", "busy", "too many",
                 "reserved", "temporarily", "canceling statement", "broken pipe", "reset by peer", "eof")
TRANSIENT_TYPES = ("OperationalError", "InterfaceError", "DisconnectionError", "TimeoutError", "ConnectionError",
                   "BrokenPipeError", "ConnectionResetError", "OSError", "EOFError", "AdminShutdown", "QueryCanceled")


def _msg(e: BaseException) -> str:
    return f"{type(e).__name__}: {str(e)[:300]}".replace("\n", " ")


def classify(e: BaseException) -> str:
    """'auth' (stop everything), 'permanent' (table or symbol missing: record, never retry), 'transient' (network,
    timeout, server busy: retry) or 'processing' (a Python-level error on the returned data)."""
    m = f"{type(e).__name__}: {e}".lower()
    if any(p in m for p in AUTH_PAT):
        return "auth"
    if "does not exist" in m or "undefinedtable" in m or "no such table" in m:
        return "permanent"
    names = {c.__name__ for c in type(e).__mro__} | {type(getattr(e, "orig", None)).__name__}
    if names & set(TRANSIENT_TYPES) or any(p in m for p in TRANSIENT_PAT):
        return "transient"
    return "processing"


def _path(d: Path, permno: int, day: str) -> Path:
    return d / f"{permno}_{day.replace('-', '')}.parquet"


def valid_file(p: Path) -> bool:
    """A completed stock-day: opens, has the expected columns in order and all 4,321 grid rows."""
    import pyarrow.parquet as pq
    try:
        pf = pq.ParquetFile(p)
        return pf.metadata.num_rows == N_GRID and pf.schema_arrow.names == EXPECTED_COLS
    except Exception:  # noqa: BLE001
        return False


def write_atomic(df: pd.DataFrame, p: Path) -> None:
    tmp = p.with_name(p.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, p)


def _worker(wid: int, q_in, q_out, out_dir: str, active) -> None:
    import queue as _queue
    out_dir = Path(out_dir)
    parent = os.getppid()
    db = None

    def drop():
        nonlocal db
        try:
            if db is not None:
                db.close()
        except Exception:  # noqa: BLE001
            pass
        db = None
        active[wid] = 0

    def ensure() -> bool:
        """Connect, backing off 5, 15, 60, 300, 300 ... s on transient failures; False on an auth error or orphaning.
        Connection failures are not charged to the stock-day."""
        nonlocal db
        k = 0
        while db is None:
            try:
                db = connect()
                active[wid] = 1
            except Exception as e:  # noqa: BLE001
                kind = classify(e)
                if kind == "auth":
                    q_out.put({"kind": "auth", "worker": wid, "error": _msg(e)})
                    return False
                q_out.put({"kind": "conn_error", "worker": wid, "error": _msg(e)})
                time.sleep(BACKOFF_S[min(k, len(BACKOFF_S) - 1)])
                k += 1
                if os.getppid() != parent:
                    return False
        return True

    while True:
        try:
            job = q_in.get(timeout=30)
        except _queue.Empty:
            if os.getppid() != parent:  # the main process died: do not hold a WRDS connection
                break
            continue
        if job is None:
            break
        permno, day, root, suf = job
        base = {"permno": permno, "day": day, "sym_root": root, "sym_suffix": suf, "worker": wid}
        errs, n_trans, n_proc, result = [], 0, 0, None
        for attempt in range(MAX_RETRIES + 1):
            if not ensure():
                drop()
                return
            t0 = time.time()
            try:
                df = query(db, root, suf, day)
                if len(df) != N_GRID:
                    raise ValueError(f"{len(df)} grid rows, expected {N_GRID}")
                dt = time.time() - t0
                write_atomic(df, _path(out_dir, permno, day))
                result = {**base, "kind": "ok", "seconds": round(dt, 3), "rows": len(df), "errors": len(errs),
                          "trades_c": int(df["n_c"].sum()), "trades_f": int(df["n_f"].sum()),
                          "trades_d": int(df["n_d"].sum()), "bad_share": float(df["bad"].mean()),
                          "error": errs[-1] if errs else ""}
                break
            except Exception as e:  # noqa: BLE001
                kind, msg = classify(e), _msg(e)
                errs.append(msg)
                if kind == "auth":
                    q_out.put({"kind": "auth", "worker": wid, "error": msg})
                    drop()
                    return
                if kind == "permanent":
                    result = {**base, "kind": "permanent", "reason": "table or symbol missing for that date", "error": msg}
                    break
                if kind == "processing":
                    n_proc += 1
                    if n_proc >= 2:  # deterministic: the same data fails twice
                        result = {**base, "kind": "permanent", "reason": "processing error on the returned data",
                                  "error": msg}
                        break
                else:
                    n_trans += 1
                drop()  # reconnect after any failed query
                if attempt < MAX_RETRIES:
                    time.sleep(BACKOFF_S[attempt])
        if result is None:
            result = {**base, "kind": "transient", "n_transient": n_trans, "errors": len(errs), "error": errs[-1]}
        q_out.put(result)
    drop()


LOG_COLS = ["permno", "day", "ok", "seconds", "rows", "errors", "trades_c", "trades_f", "trades_d", "bad_share", "worker", "error"]


def _append_csv(path: Path, cols: list, row: dict) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def read_permanent() -> set:
    if not FAILED_PERMANENT.exists():
        return set()
    f = pd.read_csv(FAILED_PERMANENT)
    return set(zip(f["permno"].astype(int), f["day"].astype(str)))


def scan(jobs: pd.DataFrame, out_dir: Path, permanent: set, quarantine: bool = True):
    """Completed (valid file), permanent failures and to-do jobs. An invalid final file is renamed *.corrupt (kept)."""
    done, perm, todo = [], [], []
    for r in jobs.itertuples():
        key = (int(r.permno), r.day)
        p = _path(out_dir, *key)
        if p.exists():
            if valid_file(p):
                done.append(key)
                continue
            if quarantine:
                os.replace(p, p.with_name(p.name + f".corrupt{int(time.time())}"))
        if key in permanent:
            perm.append(key)
        else:
            todo.append((key[0], key[1], r.sym_root, None if pd.isna(r.sym_suffix) else r.sym_suffix))
    return done, perm, todo


def write_alert(text: str) -> None:
    with open(ALERT, "a") as fh:
        fh.write(f"\n## {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n{text}\n")


def run_jobs(jobs: pd.DataFrame, out_dir: Path, workers: int, log_csv: Path, progress=None, label: str = "",
             marker: bool = False) -> int:
    """Pull every job that is neither completed nor a permanent failure. Returns 0 when nothing is left, 3 when
    stock-days remain (transient failures; a rerun resumes), 2 on an authentication error (ALERT.md written)."""
    import collections
    workers = min(int(workers), 3)
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in out_dir.glob("*.parquet.tmp"):  # partial files of a killed run
        t.unlink()
    trans_count = collections.Counter()
    if TRANSIENT_LOG.exists():
        tl = pd.read_csv(TRANSIENT_LOG)
        for r in tl.itertuples():
            trans_count[(int(r.permno), str(r.day))] += int(r.n_transient)
    permanent = read_permanent()
    done0, perm0, todo = scan(jobs, out_dir, permanent)
    total = len(jobs)
    state = {"done": len(done0), "perm": len(perm0), "processed": 0, "conn_err": 0}
    times = collections.deque()
    lock = threading.Lock()
    t_start = time.time()
    ctx = mp.get_context("spawn")
    active = ctx.Array("i", workers)
    q_in, q_out = ctx.Queue(maxsize=4 * workers), ctx.Queue()  # bounded: a macOS Queue holds at most 32,767 items
    procs = [ctx.Process(target=_worker, args=(w, q_in, q_out, str(out_dir), active), daemon=True) for w in range(workers)]

    def line(tag=""):
        now = time.time()
        with lock:
            while times and now - times[0] > 600:
                times.popleft()
            win = min(600.0, now - t_start)
            rate = len(times) / win * 3600 if win > 0 else 0.0
            rem = total - state["done"] - state["perm"]
            eta = rem / rate if rate > 0 else float("nan")
            s = (f"{time.strftime('%Y-%m-%d %H:%M:%S')} {label}heartbeat completed {state['done']}/{total} "
                 f"failed_permanent {state['perm']} remaining {rem} rate_10min {rate:.0f}/h eta {eta:.2f} h "
                 f"active_connections {sum(active[:])}/{workers} conn_errors {state['conn_err']}{tag}")
        if progress:
            with open(progress, "a") as fh:
                fh.write(s + "\n")
        print(s, flush=True)

    stop_evt = threading.Event()

    def beat():
        while not stop_evt.wait(HEARTBEAT_S):
            line()

    def stop(signum, frame):  # kill / Ctrl-C: stop the workers too; finished files are complete (atomic rename)
        stop_evt.set()
        for p in procs:
            p.terminate()
        for p in procs:
            p.join(timeout=10)
        for t in out_dir.glob("*.parquet.tmp"):
            t.unlink()
        line(f" STOPPED by signal {signum}; rerun to resume")
        os._exit(143)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    line(f" START pid {os.getpid()} workers {workers} todo {len(todo)}")
    if not todo:
        stop_evt.set()
        return _finish(jobs, out_dir, marker, line)
    for p in procs:
        p.start()

    def feed():  # in a thread, so the main loop collects results while jobs are handed out in order
        for j in todo:
            q_in.put(j)
        for _ in range(workers):
            q_in.put(None)

    threading.Thread(target=feed, daemon=True).start()
    threading.Thread(target=beat, daemon=True).start()
    import queue as _queue
    rc = None
    while state["processed"] < len(todo):
        try:
            r = q_out.get(timeout=5)
        except _queue.Empty:
            if not any(p.is_alive() for p in procs):
                print("all workers exited early", flush=True)
                break
            continue
        k = r["kind"]
        if k == "auth":
            write_alert(f"WRDS authentication/permission error in worker {r['worker']}; all WRDS access stopped.\n\n"
                        f"    {r['error']}\n\nCheck ~/.pgpass and the WRDS account (password, Duo, lock) before "
                        f"restarting. Do not restart until fixed: repeated failed logins can lock the account.")
            line(" AUTH ERROR: stopping all workers, ALERT.md written")
            rc = 2
            break
        if k == "conn_error":
            with lock:
                state["conn_err"] += 1
            print(f"{time.strftime('%H:%M:%S')} worker {r['worker']} connect failed (backing off): {r['error']}", flush=True)
            continue
        key = (int(r["permno"]), r["day"])
        row = {"permno": key[0], "day": key[1], "ok": k == "ok", "seconds": r.get("seconds", np.nan),
               "rows": r.get("rows", 0), "errors": r.get("errors", 0), "trades_c": r.get("trades_c", 0),
               "trades_f": r.get("trades_f", 0), "trades_d": r.get("trades_d", 0), "bad_share": r.get("bad_share", np.nan),
               "worker": r["worker"], "error": ("" if k == "ok" else f"[{k}] ") + r.get("error", "")}
        _append_csv(log_csv, LOG_COLS, row)
        with lock:
            state["processed"] += 1
            if k == "ok":
                state["done"] += 1
                times.append(time.time())
        if k == "permanent":
            _append_csv(FAILED_PERMANENT, PERM_COLS, {**r, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
            with lock:
                state["perm"] += 1
        elif k == "transient":
            _append_csv(TRANSIENT_LOG, ["permno", "day", "n_transient", "error", "time"],
                        {**r, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
            trans_count[key] += int(r["n_transient"])
            if trans_count[key] >= MAX_TRANSIENT_TOTAL:
                _append_csv(FAILED_PERMANENT, PERM_COLS,
                            {**r, "reason": f"{trans_count[key]} transient failures over several runs",
                             "time": time.strftime("%Y-%m-%d %H:%M:%S")})
                with lock:
                    state["perm"] += 1
    stop_evt.set()
    if rc == 2:
        for p in procs:
            p.terminate()
        for p in procs:
            p.join(timeout=10)
        return 2
    for p in procs:
        p.join(timeout=60)
        if p.is_alive():
            p.terminate()
    return _finish(jobs, out_dir, marker, line)


def _finish(jobs: pd.DataFrame, out_dir: Path, marker: bool, line) -> int:
    done, perm, todo = scan(jobs, out_dir, read_permanent(), quarantine=False)
    line(f" END completed {len(done)} failed_permanent {len(perm)} remaining {len(todo)}"
         + (" FINISHED" if not todo else ""))
    if not todo and marker:
        PULL_COMPLETE.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\nlinked stock-days {len(jobs)}\n"
                                 f"completed {len(done)}\nfailed_permanent {len(perm)}\n")
    return 0 if not todo else 3


# ---------------------------------------------------------------- check against the TAQ check's files
def check() -> None:
    """Extended query on TAQ-check stock-days: C against the committed server-side output, C-filtered and D against
    a local computation from the raw parquet files with the TAQ check's own signing and filter (bins only)."""
    taq = ROOT / "data" / "taq"
    pairs = [("INTC", "2019-01-30"), ("CSCO", "2019-07-30"), ("MSFT", "2019-10-18")]
    out = OUT / "check"
    out.mkdir(parents=True, exist_ok=True)
    db = connect()
    for sym, day in pairs:
        t0 = time.time()
        df = query(db, sym, None, day)
        print(f"{sym} {day}: {len(df)} rows in {time.time() - t0:.1f} s", flush=True)
        df.to_parquet(out / f"{sym}_{day}.parquet", index=False)
        old = pd.read_parquet(taq / f"server_{sym}_{day}.parquet")
        b = old[old.kind == "bin5"].set_index("i")[["v1", "v2"]].reindex(range(4320)).fillna(0.0)
        g = old[old.kind == "grid"].set_index("i").sort_index()
        d = df.set_index("i")
        ok_c = (np.array_equal(d.loc[:4319, "sh_c"].to_numpy(float), b["v1"].to_numpy()) and
                np.array_equal(d.loc[:4319, "sv_c"].to_numpy(float), b["v2"].to_numpy()))
        ok_g = (np.array_equal(d["qb"].to_numpy(), g["v1"].to_numpy(), equal_nan=True) and
                np.array_equal(d["qa"].to_numpy(), g["v2"].to_numpy(), equal_nan=True))
        print(f"  C bins equal to committed server output: {ok_c}; NBBO grid equal: {ok_g}; bad grid points {int(d['bad'].sum())}", flush=True)
    db.close()


def check_local() -> None:
    """Local half of check(); run in the project environment (it imports the TAQ check's code)."""
    sys.path.insert(0, str(ROOT))
    from simrel.experiments import taq_check as T
    from simrel.experiments import taq_followup as F
    for f in sorted((OUT / "check").glob("*.parquet")):
        sym, day = f.stem.split("_")
        d = pd.read_parquet(f).set_index("i")
        taq = T.load_taq(sym, day)
        tr, q = taq["trades"], taq["nbbo"]
        sign, _ = T.lee_ready(tr, q)
        t_ns, size = tr["t_ns"].to_numpy(np.int64), tr["size"].to_numpy(np.int64)
        price = tr["price"].to_numpy(float)
        seg = (t_ns >= T.T0) & (t_ns < T.T1)
        j = (t_ns - T.T0) // (5 * 10**9)
        masks = {"c": np.ones(len(tr), bool), "f": ~(tr["ex"] == "D").fillna(False).to_numpy(bool) & F.regular(tr["tr_scond"]),
                 "d": tr["ex"].isin(["Q", "T"]).to_numpy(bool)}
        res = []
        for v, m in masks.items():
            k = seg & m
            for name, val in (("n", np.ones(len(tr))), ("sh", size), ("vs", size * np.abs(sign)), ("sv", size * sign)):
                arr = np.zeros(4320)
                np.add.at(arr, j[k], val[k])
                res.append(np.array_equal(arr, d.loc[:4319, f"{name}_{v}"].to_numpy(float)))
            dv = np.zeros(4320)
            np.add.at(dv, j[k], (price * size)[k])
            res.append(np.allclose(dv, d.loc[:4319, f"dv_{v}"].to_numpy(), rtol=1e-12, atol=1e-6))
        # invalid-quote flag on the grid, from all records with positive or missing quotes
        nb = pd.read_parquet(T.TAQ / f"{sym}_{day}_nbbo.parquet")
        nb = nb[nb["sym_suffix"].isna()].sort_values("t_ns", kind="stable")
        okq = ((nb["best_bid"] > 0) & (nb["best_ask"] > nb["best_bid"])).fillna(False).to_numpy(bool)
        g = T.T0 + np.arange(4321) * 5 * 10**9
        idx = np.searchsorted(nb["t_ns"].to_numpy(np.int64), g, side="right") - 1
        bad = np.where(idx >= 0, ~okq[np.clip(idx, 0, None)], True)
        print(f"{sym} {day}: C, C-filtered, D bins equal to local ({len(res)} arrays): {all(res)}; "
              f"invalid-quote flag equal: {np.array_equal(bad, d['bad'].to_numpy())} ({int(bad.sum())} vs {int(d['bad'].sum())})")


# ---------------------------------------------------------------- pilot and pull
def pilot() -> None:
    jobs = tasks("pilot")
    print(f"pilot: {len(jobs)} stock-days with a link", flush=True)
    rows = []
    for w in (1, 2, 3):
        d = OUT / "pilot" / f"c{w}"
        t0 = time.time()
        run_jobs(jobs, d, w, OUT / "pilot" / f"log_c{w}.csv", label=f"[pilot c{w}] ")
        r = pd.read_csv(OUT / "pilot" / f"log_c{w}.csv")
        wall = time.time() - t0
        rows.append(summ(r, w, wall, jobs))
    pd.DataFrame(rows).to_csv(OUT / "pilot" / "summary.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def summ(r: pd.DataFrame, w: int, wall: float, jobs: pd.DataFrame) -> dict:
    ok = r[r["ok"]]
    n_q = len(r) + int(r["errors"].sum()) - int((~r["ok"]).sum())  # attempts
    return {"connections": w, "stock_days": len(jobs), "finished": len(r), "failed": int((~r["ok"]).sum()), "attempts": n_q,
            "errors": int(r["errors"].sum()), "error_rate": float(r["errors"].sum() / max(n_q, 1)), "wall_s": round(wall, 1),
            "throughput_per_h": round(len(ok) / wall * 3600, 0) if wall > 0 else np.nan,
            "query_s_mean": round(float(ok["seconds"].mean()), 2), "query_s_median": round(float(ok["seconds"].median()), 2),
            "query_s_max": round(float(ok["seconds"].max()), 2), "rows_mean": float(ok["rows"].mean()),
            "trades_c_median": float(ok["trades_c"].median()),
            "drop_lt50_f": int((ok["trades_f"] < 50).sum()), "drop_lt50_d": int((ok["trades_d"] < 50).sum()),
            "drop_badquote_gt5pct": int((ok["bad_share"] > 0.05).sum())}


def pull(workers: int, only: str | None = None) -> int:
    """Every linked sample stock-day (or, with `only`, the stock-days listed in that CSV: a test; no marker)."""
    jobs = tasks("full")
    if only:
        sel = pd.read_csv(only)[["permno", "day"]].astype({"permno": int, "day": str})
        jobs = jobs.merge(sel, on=["permno", "day"], how="inner")
    print(f"pull: {len(jobs)} linked stock-days{' (subset ' + only + ')' if only else ''}, {workers} connections", flush=True)
    return run_jobs(jobs, DAYS_DIR, workers, OUT / "pull_log.csv", progress=OUT / "progress.log", marker=only is None,
                    label="[test] " if only else "")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "universe":
        universe()
    elif cmd == "check":
        check()
    elif cmd == "check_local":
        check_local()
    elif cmd == "pilot":
        pilot()
    elif cmd == "pull":
        args = sys.argv[2:]
        only = None
        if "--only" in args:
            i = args.index("--only")
            only = args[i + 1]
            del args[i:i + 2]
        sys.exit(pull(int(args[0]) if args else 3, only))
