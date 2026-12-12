"""
backfill.py - one-time download of daily GE guide-price history (Weird Gloop API).

    python backfill.py                  # items worth MIN_PRICE+ right now
    python backfill.py --min-price 0    # every item (about 2 hours)
    python backfill.py --refresh        # re-download items already saved

1. Gets every item's current guide price in ONE request (Module:GEPricesByIDs).
2. Keeps items worth MIN_PRICE or more.
3. Downloads each one's full history from api.weirdgloop.org, one request per
   second, saving data/history/<id>.parquet. Items already saved are skipped,
   so you can stop it (Ctrl+C) and run it again later to continue.

This is Jagex's DAILY GUIDE PRICE, a different measurement from the hourly
trade prices collect.py saves, so it lives in its own folder.
"""

import argparse
import logging
import os
import time
from pathlib import Path

import pandas as pd
import requests

USER_AGENT = os.environ.get("RS3_USER_AGENT", "rs3_stonks - personal RS3 GE tracker")
PRICES_BY_ID = "https://runescape.wiki/w/Module:GEPricesByIDs/data.json?action=raw"
HISTORY_URL = "https://api.weirdgloop.org/exchange/history/rs/all"
MIN_PRICE = 100_000
PAUSE = 1.0              # seconds between history requests

ROOT = Path(__file__).resolve().parent
HISTORY_DIR = ROOT / "data" / "history"
LOG_DIR = ROOT / "logs"


def current_prices(session):
    """Item id -> current guide price for every item, from one wiki request."""
    raw = session.get(PRICES_BY_ID, timeout=60)
    raw.raise_for_status()
    # skip bookkeeping keys like "%LAST_UPDATE%"; keep numeric ids only
    return {k: v for k, v in raw.json().items() if k.isdigit() and isinstance(v, (int, float))}


def parse_history(item_id, payload):
    """
    Turn the API's response into a DataFrame (id, timestamp, price, volume).
    Handles entries shaped [ts, price], [ts, price, volume] or {"timestamp": ...}.
    """
    rows = []
    for entry in payload.get(item_id, []):
        if isinstance(entry, dict):
            rows.append((entry.get("timestamp"), entry.get("price"), entry.get("volume")))
        else:
            rows.append((entry[0], entry[1], entry[2] if len(entry) > 2 else None))
    df = pd.DataFrame(rows, columns=["timestamp", "price", "volume"])
    if df.empty:
        return df
    ts = pd.to_numeric(df["timestamp"], errors="coerce")
    if ts.max() > 1e11:                      # milliseconds -> seconds
        ts = ts // 1000
    df["timestamp"] = ts.astype("int64")
    df["price"] = pd.to_numeric(df["price"], errors="coerce").astype("float64")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").astype("float64")
    df.insert(0, "id", item_id)
    return df.dropna(subset=["price"]).sort_values("timestamp")


def save(df, path):
    """Write via a hidden temp file so a half-written file is never left behind."""
    tmp = path.with_name(f".{path.name}.tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description="Download daily GE price history.")
    parser.add_argument("--min-price", type=float, default=MIN_PRICE,
                        help=f"only items currently worth at least this (default {MIN_PRICE:,})")
    parser.add_argument("--refresh", action="store_true",
                        help="re-download items that are already saved")
    args = parser.parse_args()

    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(exist_ok=True)
    logging.basicConfig(filename=LOG_DIR / "backfill.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    prices = current_prices(session)
    wanted = sorted((i for i, p in prices.items() if p >= args.min_price), key=int)
    todo = [i for i in wanted if args.refresh or not (HISTORY_DIR / f"{i}.parquet").exists()]
    print(f"{len(prices):,} items priced; {len(wanted):,} worth {args.min_price:,.0f}+ gp; "
          f"{len(todo):,} to download (~{len(todo) * PAUSE / 60:.0f} min)")

    failed = 0
    for n, item_id in enumerate(todo, start=1):
        time.sleep(PAUSE)
        try:
            resp = session.get(HISTORY_URL, params={"id": item_id}, timeout=60)
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("success") is False:       # e.g. item not in their database
                logging.warning("id %s: %s", item_id, payload.get("error"))
                continue
            df = parse_history(item_id, payload)
            if df.empty:
                logging.warning("id %s: no history returned", item_id)
                continue
            save(df, HISTORY_DIR / f"{item_id}.parquet")
            logging.info("id %s: %d days saved", item_id, len(df))
        except Exception:
            failed += 1
            logging.exception("id %s failed (will retry on next run)", item_id)
        if n % 25 == 0 or n == len(todo):
            print(f"  {n:,}/{len(todo):,} done")

    print(f"Finished. {failed} failed (see logs/backfill.log); run again to retry them.")


if __name__ == "__main__":
    main()