"""
collect.py - saves RS3 Grand Exchange hourly prices for every item.

Run by Windows Task Scheduler every hour (and at logon). Each run:
  1. Refreshes data/items.csv (item id -> name, limit, etc.) from /mapping.
  2. Works out which finished hours are not yet saved in data/prices/.
  3. Fetches each missing hour from /1h?timestamp=... (one request = all items)
     and adds it to that day's Parquet file, data/prices/YYYY-MM-DD.parquet
     (UTC date). If the laptop was off for a while, this fills the gap
     (up to MAX_BACKFILL_HOURS).
  4. About once a day, saves every item's Jagex guide price to
     data/guide_daily/YYYY-MM-DD.parquet (keeps backfill.py's history current).
Errors go to logs/collect.log instead of a console window.

The User-Agent (with your contact info) is read from the RS3_USER_AGENT
environment variable, so it isn't hard-coded in the script.
"""

import logging
import os
import time
from pathlib import Path
import msvcrt

import pandas as pd
import requests

# ---------------------------------------------------------------- settings
BASE = "https://prices.runescape.wiki/api/v2/rs"
USER_AGENT = os.environ.get("RS3_USER_AGENT","rs3_stonks, personal runescape stonk tracker. email:alex.jurcoi@gmail.com, IGN: Coi Pond")

STEP = 3600                  # one hour, in seconds
MAX_BACKFILL_HOURS = 720      # how far back to fill gaps after the laptop was off
FIRST_RUN_HOURS = 24         # how many past hours to grab on the very first run
PAUSE = 1.0                  # seconds between requests (be polite to the API)

# Folders live next to this script, wherever Task Scheduler starts it from.
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
LOG_DIR = ROOT / "logs"
PRICES_DIR = DATA_DIR / "prices"       # one Parquet file per UTC day
ITEMS_CSV = DATA_DIR / "items.csv"
GUIDE_DIR = DATA_DIR / "guide_daily"     # one file per day of Jagex guide prices

PRICES_BY_ID = "https://runescape.wiki/w/Module:GEPricesByIDs/data.json?action=raw"
GUIDE_EVERY = 6 * 3600       # check for a new guide-price update at most every 6 hours


# ---------------------------------------------------------------- helpers
def make_session():
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    return session


def get_json(session, endpoint, params=None):
    """GET BASE/endpoint and return the parsed JSON, raising on HTTP errors."""
    resp = session.get(f"{BASE}/{endpoint}", params=params, timeout=30)
    resp.raise_for_status()          # turns 4xx/5xx responses into an exception
    return resp.json()


def save_items(session):
    """Overwrite items.csv with the current id -> name mapping."""
    mapping = pd.DataFrame(get_json(session, "mapping"))
    mapping["id"] = mapping["id"].astype(str)
    mapping = mapping.drop_duplicates(subset="id", keep="first")
    mapping.to_csv(ITEMS_CSV, index=False)
    logging.info("items.csv refreshed (%d items)", len(mapping))


def save_guide_snapshot(session):
    """
    Save today's guide price for every item (one wiki request), as
    data/guide_daily/YYYY-MM-DD.parquet. Jagex updates guide prices about once a
    day, so this only asks every GUIDE_EVERY seconds.
    """
    GUIDE_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(GUIDE_DIR.glob("*.parquet"))
    if existing and time.time() - existing[-1].stat().st_mtime < GUIDE_EVERY:
        return
    resp = session.get(PRICES_BY_ID, timeout=60)
    resp.raise_for_status()
    raw = resp.json()
    updated = int(raw.get("%LAST_UPDATE%", time.time()))      # when Jagex last updated
    prices = {k: v for k, v in raw.items() if k.isdigit() and isinstance(v, (int, float))}
    df = pd.DataFrame({"id": list(prices), "price": list(prices.values())})
    df["id"] = df["id"].astype(str)
    df["price"] = df["price"].astype("float64")
    df["volume"] = float("nan")
    df.insert(1, "timestamp", updated)
    df["timestamp"] = df["timestamp"].astype("int64")
    path = GUIDE_DIR / f"{pd.Timestamp(updated, unit='s'):%Y-%m-%d}.parquet"
    tmp = path.with_name(f".{path.name}.tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)
    logging.info("guide prices saved (%d items, updated %s)", len(df), path.stem)


def fetch_hour(session, ts):
    """All items' averages for the hour starting at ts, as a DataFrame."""
    data = get_json(session, "1h", params={"timestamp": ts}).get("data", {})
    df = pd.DataFrame.from_dict(data, orient="index")
    if df.empty:
        return df
    df.index.name = "id"
    df = df.reset_index()
    df.insert(0, "snapshot_time", ts)    # put the hour as the first column
    return df


def day_file(ts):
    """Path of the Parquet file that holds the hour starting at ts (UTC day)."""
    day = pd.Timestamp(ts, unit="s").strftime("%Y-%m-%d")
    return PRICES_DIR / f"{day}.parquet"


def fix_types(df):
    """Same column types in every file, so all days read back as one table."""
    df = df.copy()
    df["snapshot_time"] = df["snapshot_time"].astype("int64")
    df["id"] = df["id"].astype(str)
    for col in df.columns.drop(["snapshot_time", "id"]):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df


def last_saved_hour():
    """Most recent snapshot_time already saved, or None if nothing saved yet."""
    files = sorted(PRICES_DIR.glob("*.parquet"))    # names sort by date
    if not files:
        return None
    newest = pd.read_parquet(files[-1], columns=["snapshot_time"])
    return int(newest["snapshot_time"].max()) if not newest.empty else None


def save_hour(df):
    """Add one hour of rows to its day's Parquet file."""
    PRICES_DIR.mkdir(parents=True, exist_ok=True)
    path = day_file(int(df["snapshot_time"].iloc[0]))
    df = fix_types(df)
    if path.exists():
        df = pd.concat([pd.read_parquet(path), df], ignore_index=True)
        df = df.drop_duplicates(subset=["snapshot_time", "id"], keep="last")
    # Write to a hidden temp file, then swap it in, so the dashboard never
    # reads a half-written file (pyarrow skips names starting with ".").
    tmp = path.with_name(f".{path.name}.tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)


def saved_hours(start):
    """Set of every snapshot_time already saved, from start's UTC day onward."""
    first_day = day_file(start).stem           # e.g. "2026-11-30"
    saved = set()
    for path in PRICES_DIR.glob("*.parquet"):
        if path.stem >= first_day:             # "YYYY-MM-DD" strings sort like dates
            times = pd.read_parquet(path, columns=["snapshot_time"])["snapshot_time"]
            saved.update(int(t) for t in times.unique())
    return saved


def hours_to_fetch(now):
    """
    List of hour-start timestamps that are finished but not saved yet.
    Checks every hour in the backfill window, so holes in the middle get
    filled too, not just hours after the newest one saved.
    """
    newest = now - now % STEP - STEP           # start of the last finished hour
    if last_saved_hour() is None:
        start = newest - (FIRST_RUN_HOURS - 1) * STEP
    else:
        start = newest - (MAX_BACKFILL_HOURS - 1) * STEP
    saved = saved_hours(start)
    return [ts for ts in range(start, newest + 1, STEP) if ts not in saved]


# ---------------------------------------------------------------- main
def main():
    DATA_DIR.mkdir(exist_ok=True)
    LOG_DIR.mkdir(exist_ok=True)
    lock = open(DATA_DIR / ".collect.lock", "w")
    try:
        lock = open(DATA_DIR / ".collect.lock", "a")
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)   # fails if another run holds it
    except OSError:
        return  
    logging.basicConfig(
        filename=LOG_DIR / "collect.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    session = make_session()
    try:
        save_items(session)
    except Exception:
        logging.exception("could not refresh items.csv (keeping the old one)")
    try:
        save_guide_snapshot(session)
    except Exception:
        logging.exception("could not save guide prices (will retry next run)")

    todo = hours_to_fetch(int(time.time()))
    if not todo:
        logging.info("nothing to do, already up to date")
        return

    for ts in todo:
        time.sleep(PAUSE)
        try:
            df = fetch_hour(session, ts)
        except Exception:
            logging.exception("failed to fetch hour %d, will retry next run", ts)
            break          # stop here so the gap is retried, not skipped
        if df.empty:
            logging.warning("hour %d returned no data", ts)
            continue
        save_hour(df)
        logging.info("saved hour %d (%d items)", ts, len(df))


if __name__ == "__main__":
    main()