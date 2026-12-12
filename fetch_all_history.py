"""
fetch_all_history.py - download guide-price history for EVERY tradeable item,
not just the ones backfill.py picked (500k+ on 2026-11-28).

Why: trade_check.py's results under 2M are exposed to an item-selection bias.
Items that fell below 500k during the test period and stayed there were never
downloaded, so they can't show up as losing trades. With every item's history,
build_dataset.py --all-items can make a dataset with no selection at all.

What it does:
  - Item list: every id in the newest data/guide_daily file (~7,300 items with
    a guide price), minus the ones already in data/history/ (from backfill.py),
    and only items whose TRADE price reached MIN_TRADE_PRICE on some day since
    the trade data starts (data/trade_daily.parquet). Items that never traded
    near the 500k+ ranges can't affect those ranges' results, and skipping them
    saves thousands of requests to a free service. check_filter.py showed a
    200k threshold misses no item that trade_check.py would actually test.
  - For each: one request to Weird Gloop's /exchange/history/rs/all, which
    returns that item's full guide-price history (1 item per request allowed).
  - Saves in the same format as data/history/ (id, timestamp, price, volume)
    to data/history_all/, 200 items per file.
  - Safe to stop (Ctrl+C) and re-run: items already saved are skipped.

Needs the RS3_USER_AGENT environment variable (same as collect.py).
Run:  python fetch_all_history.py --dry-run   (just show how many items qualify)
      python fetch_all_history.py
      python fetch_all_history.py 50          (only the first 50 items, to test)
      python fetch_all_history.py --no-filter (every item, ~5,000 requests)
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

URL = "https://api.weirdgloop.org/exchange/history/rs/all"
ROOT = Path(__file__).resolve().parent
HISTORY_DIR = ROOT / "data" / "history"
GUIDE_DIR = ROOT / "data" / "guide_daily"
OUT_DIR = ROOT / "data" / "history_all"
EMPTY_FILE = OUT_DIR / "_no_history_ids.txt"   # items the API had nothing for
TRADE_FILE = ROOT / "data" / "trade_daily.parquet"   # from fetch_trade_history.py

MIN_TRADE_PRICE = 200_000   # only fetch items that traded at least this high since July

PAUSE = 1.0          # seconds between requests (be polite to the API)
BATCH = 200          # items per saved file


def parse_item(data, item_id):
    """ 
    Turn one item's response into rows: {"<id>": [point, point, ...]}.

    The docs describe each point as a list, [timestamp, price] or
    [timestamp, price, volume], but the API actually sends objects like
    {"timestamp": ..., "price": ..., "volume": ...}, so both are handled.
    Timestamps may be seconds, milliseconds (anything too big to be seconds),
    or text dates; all become seconds.
    """
    points = data.get(str(item_id)) or []
    if not points:
        return pd.DataFrame()
    if isinstance(points[0], dict):
        df = pd.DataFrame(points).reindex(columns=["timestamp", "price", "volume"])
    else:
        df = pd.DataFrame([list(p[:3]) + [None] * (3 - len(p[:3])) for p in points],
                          columns=["timestamp", "price", "volume"])
    ts = pd.to_numeric(df["timestamp"], errors="coerce")
    if ts.isna().all():          # text dates such as "2026-12-12T00:00:00.000Z"
        # seconds since 1970, without depending on how pandas stores the dates
        ts = (pd.to_datetime(df["timestamp"], utc=True)
              - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    df["timestamp"] = np.where(ts > 1e11, ts // 1000, ts).astype("int64")
    df["price"] = pd.to_numeric(df["price"], errors="coerce").astype("float64")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").astype("float64")
    df.insert(0, "id", int(item_id))
    return df.dropna(subset=["price"])


def ids_to_fetch(use_filter=True):
    newest = sorted(GUIDE_DIR.glob("*.parquet"))[-1]
    all_ids = set(pd.read_parquet(newest, columns=["id"])["id"].astype(int))
    have = set(pd.read_parquet(HISTORY_DIR, columns=["id"])["id"].astype(int).unique())
    if OUT_DIR.exists():
        for f in OUT_DIR.glob("*.parquet"):
            have |= set(pd.read_parquet(f, columns=["id"])["id"].unique())
    if EMPTY_FILE.exists():
        have |= {int(x) for x in EMPTY_FILE.read_text().split()}
    missing = all_ids - have
    print(f"items with a guide price: {len(all_ids):,}  already have: "
          f"{len(all_ids & have):,}  missing: {len(missing):,}")
    if not use_filter:
        return sorted(missing)

    if not TRADE_FILE.exists():
        sys.exit(f"{TRADE_FILE.name} not found: run fetch_trade_history.py first, "
                 "or use --no-filter")
    trade = pd.read_parquet(TRADE_FILE, columns=["id", "trade_price"])
    max_trade = trade.groupby(trade["id"].astype(int))["trade_price"].max()
    qualify = set(max_trade.index[max_trade >= MIN_TRADE_PRICE])
    todo = missing & qualify
    print(f"missing items that traded at {MIN_TRADE_PRICE:,}+ since July: {len(todo):,} "
          f"(skipping {len(missing) - len(todo):,} that never did)")
    return sorted(todo)


def save(frames, empty):
    if frames:
        n = len(list(OUT_DIR.glob("part_*.parquet")))
        pd.concat(frames, ignore_index=True).to_parquet(OUT_DIR / f"part_{n:04d}.parquet",
                                                        index=False)
    if empty:
        with open(EMPTY_FILE, "a") as f:
            f.write("".join(f"{i}\n" for i in empty))


def main():
    ua = os.environ.get("RS3_USER_AGENT")
    if not ua:
        sys.exit("set the RS3_USER_AGENT environment variable first (same one collect.py uses)")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": ua})

    args = sys.argv[1:]
    todo = ids_to_fetch(use_filter="--no-filter" not in args)
    print(f"about {len(todo) * PAUSE / 60:.0f} minutes at 1 request per second")
    if "--dry-run" in args:
        return
    limit = [a for a in args if a.isdigit()]
    if limit:
        todo = todo[: int(limit[0])]
    frames, empty, failed = [], [], []
    t0 = time.time()
    try:
        for k, item_id in enumerate(todo, 1):
            time.sleep(PAUSE)
            try:
                resp = session.get(URL, params={"id": item_id}, timeout=60)
                resp.raise_for_status()
                df = parse_item(resp.json(), item_id)
            except Exception as e:
                failed.append(item_id)           # not saved, so the next run retries it
                print(f"  {item_id}: failed ({e})")
                continue
            if df.empty:
                empty.append(item_id)
            else:
                frames.append(df)
            if len(frames) + len(empty) >= BATCH:
                save(frames, empty)
                frames, empty = [], []
            if k % 100 == 0:
                left = (time.time() - t0) / k * (len(todo) - k) / 60
                print(f"  {k:,}/{len(todo):,} items  (~{left:.0f} min left)")
    except KeyboardInterrupt:
        print("stopped; saving what's done so far")
    save(frames, empty)
    print(f"done. failed: {len(failed)} (re-run to retry them)")


if __name__ == "__main__":
    main()