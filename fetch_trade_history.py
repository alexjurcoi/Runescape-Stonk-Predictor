"""
fetch_trade_history.py - download the real trade prices the wiki has (since
Jagex started sending trade data, around late July 2026) and turn them into
one trade price per item per day.
 
Each run:
  1. Finds the first day the /1h endpoint has data for (a few requests).
  2. For every day from then to yesterday, fetches 4 hourly snapshots
     (00, 06, 12, 18 UTC). One request returns every item for that hour.
     Hours already downloaded are skipped, so it's safe to stop and re-run.
  3. Builds data/trade_daily.parquet: per item per day, the volume-weighted
     average of the high (instant-buy) and low (instant-sell) prices over
     those 4 hours.
 
About 600 requests the first time, 1 per second: ~10 minutes.
Needs the RS3_USER_AGENT environment variable (same as collect.py).
 
Output: data/trade_hourly/YYYY-MM-DD.parquet   raw hourly snapshots
        data/trade_daily.parquet               day, id, trade_price, trade_volume
Run:    python fetch_trade_history.py
"""
import os
import sys
import time
from pathlib import Path
 
import numpy as np
import pandas as pd
import requests
 
BASE = "https://prices.runescape.wiki/api/v2/rs"
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "trade_hourly"
OUT_FILE = ROOT / "data" / "trade_daily.parquet"
 
DAY = 86400
HOURS = np.arange(24)     # UTC hours sampled each day
MAX_DAYS_BACK = 200        # search limit for the first day with data
PAUSE = 1.0                # seconds between requests (be polite to the API)
 
 
# ------------------------------------------------------------------ download
def fetch_hour(session, ts):
    """All items for the hour starting at ts, as a DataFrame (empty if no data)."""
    resp = session.get(f"{BASE}/1h", params={"timestamp": ts}, timeout=30)
    resp.raise_for_status()
    data = resp.json().get("data", {})
    df = pd.DataFrame.from_dict(data, orient="index")
    if df.empty:
        return df
    df.index.name = "id"
    df = df.reset_index()
    df.insert(0, "snapshot_time", ts)
    return df
 
 
def has_data(session, day):
    time.sleep(PAUSE)
    return not fetch_hour(session, day * DAY + 12 * 3600).empty
 
 
def first_day_with_data(session, yesterday):
    """
    Binary search: halve the range each step until we find the oldest day with
    data. Assumes data is continuous from that day on (it was in our tests).
    """
    lo, hi = yesterday - MAX_DAYS_BACK, yesterday     # lo: no data (assumed), hi: has data
    if has_data(session, lo):
        return lo
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if has_data(session, mid):
            hi = mid
        else:
            lo = mid
    return hi
 
 
def download(session):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    yesterday = int(time.time()) // DAY - 1
    start = first_day_with_data(session, yesterday)
    print(f"trade data starts {pd.to_datetime(start * DAY, unit='s'):%Y-%m-%d}")
 
    for day in range(start, yesterday + 1):
        path = RAW_DIR / f"{pd.to_datetime(day * DAY, unit='s'):%Y-%m-%d}.parquet"
        have = pd.read_parquet(path) if path.exists() else pd.DataFrame()
        done = set(have["snapshot_time"]) if not have.empty else set()
        new = []
        for hour in HOURS:
            ts = day * DAY + hour * 3600
            if ts in done:
                continue
            time.sleep(PAUSE)
            try:
                df = fetch_hour(session, ts)
            except Exception as e:
                print(f"  {path.stem} {hour:02d}:00 failed ({e}); re-run later to fill it")
                continue
            if not df.empty:
                new.append(df)
        if new:
            out = pd.concat([have, *new], ignore_index=True)
            out["id"] = out["id"].astype(str)
            out.to_parquet(path, index=False)
            print(f"  {path.stem}: {len(new)} new hours")
 
 
# ---------------------------------------------------------- hourly -> daily
def price_volume_pairs(columns):
    """
    Match each price column with its volume column, e.g. avgHighPrice with
    highPriceVolume. The API docs don't list the /1h field names, so this
    finds them by name: a price column contains "price" but not "volume",
    and pairs with the volume column that shares "high" or "low".
    """
    cols = [c for c in columns if c not in ("id", "snapshot_time")]
    prices = [c for c in cols if "price" in c.lower() and "volume" not in c.lower()]
    volumes = [c for c in cols if "volume" in c.lower()]
    pairs = []
    for p in prices:
        side = "high" if "high" in p.lower() else "low" if "low" in p.lower() else None
        v = next((v for v in volumes if side and side in v.lower()), None)
        pairs.append((p, v))
    return pairs
 
 
def build_daily():
    files = sorted(RAW_DIR.glob("*.parquet"))
    if not files:
        sys.exit("no hourly files to build from")
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    pairs = price_volume_pairs(raw.columns)
    if not pairs:
        sys.exit(f"couldn't find price columns in: {list(raw.columns)}")
    print("using price/volume columns:", pairs)
 
    raw["day"] = raw["snapshot_time"] // DAY
    # stack every (price, volume) pair into one long list of observations
    parts = []
    for p, v in pairs:
        part = pd.DataFrame({
            "day": raw["day"], "id": raw["id"].astype(str),
            "price": pd.to_numeric(raw[p], errors="coerce"),
            "volume": pd.to_numeric(raw[v], errors="coerce") if v else np.nan,
        })
        parts.append(part)
    obs = pd.concat(parts, ignore_index=True)
    obs = obs[obs["price"] > 0]
 
    # volume-weighted average where volumes exist, plain average otherwise
    obs["w"] = obs["volume"].where(obs["volume"] > 0)
    obs["pw"] = obs["price"] * obs["w"]
    g = obs.groupby(["day", "id"])
    daily = pd.DataFrame({
        "pw": g["pw"].sum(min_count=1),
        "w": g["w"].sum(min_count=1),
        "plain": g["price"].mean(),
    })
    daily["trade_price"] = (daily["pw"] / daily["w"]).fillna(daily["plain"])
    daily["trade_volume"] = daily["w"].fillna(0)
    daily = daily[["trade_price", "trade_volume"]].reset_index()
    daily.to_parquet(OUT_FILE, index=False)
    first = pd.to_datetime(daily["day"].min() * DAY, unit="s")
    last = pd.to_datetime(daily["day"].max() * DAY, unit="s")
    print(f"saved {len(daily):,} item-days ({daily['id'].nunique():,} items, "
          f"{first:%Y-%m-%d} to {last:%Y-%m-%d}) to {OUT_FILE}")
 
 
def main():
    ua = os.environ.get("RS3_USER_AGENT")
    if not ua:
        sys.exit("set the RS3_USER_AGENT environment variable first (same one collect.py uses)")
    session = requests.Session()
    session.headers.update({"User-Agent": ua})
    download(session)
    build_daily()
 
 
if __name__ == "__main__":
    main()
 