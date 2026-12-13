"""
download.py - everything that fetches data from the internet.

Three jobs, all polite to free services (1 request per second, a User-Agent that
says who is asking):

  collect()          hourly: item names and buy limits (/mapping), today's guide
                     prices, and every finished hour of trade prices not saved yet
                     (one request per hour = every item). Hours go into
                     data/prices/YYYY-MM-DD.parquet (UTC day).
  backfill_prices()  daily: the same, back to the first day the wiki has trade
                     data for (late July 2026), so the models have the full history.
                     The first run downloads ~24 hours x every day since then.
  guide_history()    daily: full guide-price history for any item that doesn't
                     have one yet (Weird Gloop, one item per request), into
                     data/history_all/. The first run takes about 2 hours.

data/prices/ is the one store of hourly trade prices: the dashboard, the models
(core.py) and flips all read it.
"""
import logging
import os
import sys
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
import requests

from .config import DATA, LOGS, user_agent

BASE = "https://prices.runescape.wiki/api/v2/rs"
PRICES_BY_ID = "https://runescape.wiki/w/Module:GEPricesByIDs/data.json?action=raw"
HISTORY_URL = "https://api.weirdgloop.org/exchange/history/rs/all"

PRICES_DIR = DATA / "prices"          # hourly trade prices, one file per UTC day
ITEMS_CSV = DATA / "items.csv"        # id -> name, buy limit, ...
GUIDE_DIR = DATA / "guide_daily"      # one file per day of Jagex guide prices
HISTORY_DIR = DATA / "history"        # full guide history (older downloads, 500k+ items)
HISTORY_ALL_DIR = DATA / "history_all"   # full guide history, every other item
NO_HISTORY_FILE = HISTORY_ALL_DIR / "_no_history_ids.txt"   # items Weird Gloop had nothing for
OLD_TRADE_DIR = DATA / "trade_hourly"    # older second copy of the hourly prices (merged in)

STEP = 3600                  # one hour, in seconds
DAY = 86400
PAUSE = 1.0                  # seconds between requests (be polite to the APIs)
MAX_BACKFILL_HOURS = 720     # collect(): how far back it fills gaps after the PC was off
FIRST_RUN_HOURS = 24         # collect(): hours to grab on the very first run
MAX_DAYS_BACK = 400          # backfill_prices(): search limit for the first day with data
GUIDE_EVERY = 6 * 3600       # check for a new guide-price update at most every 6 hours
BATCH = 200                  # guide_history(): items per saved file


# ---------------------------------------------------------------- shared helpers
def make_session():
    session = requests.Session()
    session.headers.update({"User-Agent": user_agent()})
    return session


@contextmanager
def prices_lock(wait):
    """
    Only one job writes to data/prices/ at a time. wait=False: give up at once if
    another job holds it (the hourly collect); wait=True: wait for it (the daily run).
    Yields True if the lock was taken.
    """
    DATA.mkdir(parents=True, exist_ok=True)
    f = open(DATA / ".prices.lock", "a")
    taken = False
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                taken = True
                break
            except OSError:
                if not wait:
                    break
                time.sleep(5)
        yield taken
    finally:
        f.close()                                   # closing the file releases the lock


def fetch_hour(session, ts):
    """Every item's averages for the hour starting at ts, as a DataFrame (empty if none)."""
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


def price_volume_pairs(columns):
    """
    Match each price column with its volume column, e.g. avgHighPrice with
    highPriceVolume, by name: a price column contains "price" but not "volume",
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


def day_file(ts):
    """Path of the Parquet file that holds the hour starting at ts (UTC day)."""
    return PRICES_DIR / f"{pd.Timestamp(ts, unit='s'):%Y-%m-%d}.parquet"


def fix_types(df):
    """Same column types in every file, so all days read back as one table."""
    df = df.copy()
    df["snapshot_time"] = df["snapshot_time"].astype("int64")
    df["id"] = df["id"].astype(str)
    for col in df.columns.drop(["snapshot_time", "id"]):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df


def save_hours(frames):
    """Add hours of rows to their days' Parquet files (one write per day)."""
    PRICES_DIR.mkdir(parents=True, exist_ok=True)
    df = fix_types(pd.concat(frames, ignore_index=True))
    for path, part in df.groupby(df["snapshot_time"].map(day_file)):
        if path.exists():
            part = pd.concat([pd.read_parquet(path), part], ignore_index=True)
            part = part.drop_duplicates(subset=["snapshot_time", "id"], keep="last")
        # write a hidden temp file, then swap it in, so the dashboard never reads a
        # half-written file (pyarrow skips names starting with ".")
        tmp = path.with_name(f".{path.name}.tmp")
        part.to_parquet(tmp, index=False, compression="zstd")
        os.replace(tmp, path)


def saved_hours(start):
    """Every snapshot_time already saved, from start's UTC day onward."""
    first_day = day_file(start).stem
    saved = set()
    for path in PRICES_DIR.glob("*.parquet"):
        if path.stem >= first_day:             # "YYYY-MM-DD" strings sort like dates
            times = pd.read_parquet(path, columns=["snapshot_time"])["snapshot_time"]
            saved.update(int(t) for t in times.unique())
    return saved


def fetch_missing_hours(session, start, newest, say=print):
    """Download every hour from start to newest that isn't saved yet. Returns how many."""
    saved = saved_hours(start)
    todo = [ts for ts in range(start, newest + 1, STEP) if ts not in saved]
    if not todo:
        return 0
    say(f"{len(todo):,} hours to download (~{len(todo) * PAUSE / 60:.0f} min)")
    frames, done = [], 0
    for k, ts in enumerate(todo, 1):
        time.sleep(PAUSE)
        try:
            df = fetch_hour(session, ts)
        except Exception as e:
            say(f"  {pd.Timestamp(ts, unit='s'):%Y-%m-%d %H:00} failed ({e}); will retry next run")
            break                              # stop, so the gap is retried, not skipped
        if not df.empty:
            frames.append(df)
            done += 1
        if len(frames) >= 24 or k == len(todo):    # save about a day at a time
            if frames:
                save_hours(frames)
            frames = []
        if k % 200 == 0:
            say(f"  {k:,}/{len(todo):,} hours")
    if frames:
        save_hours(frames)
    return done


# ---------------------------------------------------------------- items and guide prices
def save_items(session):
    """Overwrite items.csv with the current id -> name mapping."""
    resp = session.get(f"{BASE}/mapping", timeout=30)
    resp.raise_for_status()
    mapping = pd.DataFrame(resp.json())
    mapping["id"] = mapping["id"].astype(str)
    mapping = mapping.drop_duplicates(subset="id", keep="first")
    mapping.to_csv(ITEMS_CSV, index=False)
    return len(mapping)


def save_guide_snapshot(session):
    """
    Today's guide price for every item (one wiki request), as
    data/guide_daily/YYYY-MM-DD.parquet. Jagex updates guide prices about once a
    day, so this asks at most every GUIDE_EVERY seconds. Returns True if saved.
    """
    GUIDE_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(GUIDE_DIR.glob("*.parquet"))
    if existing and time.time() - existing[-1].stat().st_mtime < GUIDE_EVERY:
        return False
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
    return True


# ---------------------------------------------------------------- job 1: hourly collect
def collect():
    """The hourly job (scheduled task). Quietly does nothing if another job is writing."""
    logging.basicConfig(filename=LOGS / "collect.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    with prices_lock(wait=False) as taken:
        if not taken:
            return
        session = make_session()
        try:
            logging.info("items.csv refreshed (%d items)", save_items(session))
        except Exception:
            logging.exception("could not refresh items.csv (keeping the old one)")
        try:
            if save_guide_snapshot(session):
                logging.info("guide prices saved")
        except Exception:
            logging.exception("could not save guide prices (will retry next run)")
        now = int(time.time())
        newest = now - now % STEP - STEP           # start of the last finished hour
        first_run = not any(PRICES_DIR.glob("*.parquet"))
        start = newest - ((FIRST_RUN_HOURS if first_run else MAX_BACKFILL_HOURS) - 1) * STEP
        n = fetch_missing_hours(session, start, newest, say=logging.info)
        logging.info("saved %d new hours", n) if n else logging.info("already up to date")


# ---------------------------------------------------------------- job 2: full trade history
def first_day_with_data(session, last_day):
    """Binary search for the oldest day the wiki has trade data for."""
    def has_data(day):
        time.sleep(PAUSE)
        return not fetch_hour(session, day * DAY + 12 * 3600).empty

    lo, hi = last_day - MAX_DAYS_BACK, last_day        # lo: no data (assumed), hi: has data
    if has_data(lo):
        return lo
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if has_data(mid):
            hi = mid
        else:
            lo = mid
    return hi


def merge_old_trade_files():
    """
    Older versions kept a second copy of the hourly prices in data/trade_hourly/.
    Merge it into data/prices/ once, so its days don't have to be downloaded again.
    """
    files = sorted(OLD_TRADE_DIR.glob("*.parquet")) if OLD_TRADE_DIR.exists() else []
    if not files:
        return
    print(f"merging {len(files)} days from {OLD_TRADE_DIR.name}/ into {PRICES_DIR.name}/")
    for f in files:
        save_hours([pd.read_parquet(f)])
    OLD_TRADE_DIR.rename(OLD_TRADE_DIR.with_name("trade_hourly_merged"))


def backfill_prices():
    """Every hour of trade prices since the wiki started having them (daily job)."""
    with prices_lock(wait=True):
        merge_old_trade_files()
        session = make_session()
        n_items = save_items(session)
        print(f"items.csv refreshed ({n_items:,} items)")
        if save_guide_snapshot(session):
            print("guide prices saved")
        now = int(time.time())
        newest = now - now % STEP - STEP
        # the first day with trade data is looked up once, then remembered
        first_file = DATA / ".first_trade_day"
        try:
            start_day = int(first_file.read_text())
        except (OSError, ValueError):
            start_day = first_day_with_data(session, newest // DAY)
            first_file.write_text(str(start_day))
        print(f"trade prices from {pd.Timestamp(start_day * DAY, unit='s'):%Y-%m-%d}")
        n = fetch_missing_hours(session, start_day * DAY, newest)
        print(f"saved {n:,} new hours" if n else "trade prices already up to date")


# ---------------------------------------------------------------- job 3: guide history
def parse_item(data, item_id):
    """
    One item's response -> rows (id, timestamp, price, volume). Points may be lists
    or objects; timestamps seconds, milliseconds or text dates; all become seconds.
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
        ts = (pd.to_datetime(df["timestamp"], utc=True)
              - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    df["timestamp"] = np.where(ts > 1e11, ts // 1000, ts).astype("int64")
    df["price"] = pd.to_numeric(df["price"], errors="coerce").astype("float64")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").astype("float64")
    df.insert(0, "id", int(item_id))
    return df.dropna(subset=["price"])


def history_ids_missing():
    """Items with a guide price today that have no saved guide history yet."""
    guide_files = sorted(GUIDE_DIR.glob("*.parquet"))
    if not guide_files:
        return []
    all_ids = set(pd.read_parquet(guide_files[-1], columns=["id"])["id"].astype(int))
    have = set()
    for folder in (HISTORY_DIR, HISTORY_ALL_DIR):
        for f in folder.glob("*.parquet") if folder.exists() else []:
            have |= set(pd.read_parquet(f, columns=["id"])["id"].astype(int).unique())
    if NO_HISTORY_FILE.exists():
        have |= {int(x) for x in NO_HISTORY_FILE.read_text().split()}
    missing = sorted(all_ids - have)
    print(f"items with a guide price: {len(all_ids):,}  with history: "
          f"{len(all_ids & have):,}  missing: {len(missing):,}")
    return missing


def guide_history(limit=None):
    """Download the full guide-price history of every item that doesn't have one yet."""
    HISTORY_ALL_DIR.mkdir(parents=True, exist_ok=True)
    todo = history_ids_missing()[:limit]
    if not todo:
        return
    print(f"about {len(todo) * PAUSE / 60:.0f} minutes at 1 request per second")
    session = make_session()

    def save(frames, empty):
        if frames:
            n = len(list(HISTORY_ALL_DIR.glob("part_*.parquet")))
            pd.concat(frames, ignore_index=True).to_parquet(
                HISTORY_ALL_DIR / f"part_{n:04d}.parquet", index=False)
        if empty:
            with open(NO_HISTORY_FILE, "a") as f:
                f.write("".join(f"{i}\n" for i in empty))

    frames, empty, failed = [], [], []
    t0 = time.time()
    try:
        for k, item_id in enumerate(todo, 1):
            time.sleep(PAUSE)
            try:
                resp = session.get(HISTORY_URL, params={"id": item_id}, timeout=60)
                resp.raise_for_status()
                df = parse_item(resp.json(), item_id)
            except Exception as e:
                failed.append(item_id)           # not saved, so the next run retries it
                print(f"  {item_id}: failed ({e})")
                continue
            (frames if not df.empty else empty).append(df if not df.empty else item_id)
            if len(frames) + len(empty) >= BATCH:
                save(frames, empty)
                frames, empty = [], []
            if k % 100 == 0:
                left = (time.time() - t0) / k * (len(todo) - k) / 60
                print(f"  {k:,}/{len(todo):,} items  (~{left:.0f} min left)")
    except KeyboardInterrupt:
        print("stopped; saving what's done so far")
    save(frames, empty)
    print(f"guide history done. failed: {len(failed)} (they're retried next run)")


if __name__ == "__main__":
    sys.exit("run this through main.py (e.g. python main.py --collect)")
