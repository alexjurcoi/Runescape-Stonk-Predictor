"""
data.py - loading and analysis helpers for the Dash app (and notebooks).

Two kinds of price data (all downloaded by download.py):
  * hourly trade prices  - data/prices/
  * daily guide prices   - data/history/, data/history_all/  (full history per item)
                           data/guide_daily/                 (every item, once a day)
Movers use hourly trades when there is enough history, otherwise guide prices.
Imported, never run directly, so there is no main().
"""

import time

import pandas as pd
import pyarrow.dataset as ds

from .download import GUIDE_DIR, HISTORY_ALL_DIR, HISTORY_DIR, ITEMS_CSV, PRICES_DIR

STEP = 3600                    # one hour, in seconds
DAY = 86400
TIMEZONE = "America/New_York"  # times are shown in this zone
THIN_FRACTION = 0.5            # an hour with < 50% of the usual item count is "thin"
WINDOW_HOURS = 6               # prices are averaged over this many hours at each end


# ---------------------------------------------------------------- loading
def _dataset():
    return ds.dataset(PRICES_DIR, format="parquet")


def item_names():
    """Item id -> name, from items.csv."""
    if not ITEMS_CSV.exists():                  # first run, before the first download
        return pd.Series(dtype=str, name="name")
    items = pd.read_csv(ITEMS_CSV, dtype={"id": str}, usecols=["id", "name"])
    return items.set_index("id")["name"]


def with_names(ids):
    """Item names from /mapping for a column of ids; unknown ids get a placeholder."""
    ids = pd.Series(ids, dtype=str)
    return ids.map(item_names()).fillna("Unknown item (id " + ids + ")").values


def _finish(df):
    """Add readable local time and item name columns."""
    df["time"] = (pd.to_datetime(df["snapshot_time"], unit="s", utc=True)
                  .dt.tz_convert(TIMEZONE).dt.tz_localize(None))
    df["name"] = with_names(df["id"])
    return df


_counts_cache = {"loaded_at": 0.0, "counts": None}


def hour_counts(max_age=300):
    """
    How many items traded in each saved hour (Series: snapshot_time -> count).
    Reads only the snapshot_time column, and reuses the answer for max_age seconds.
    """
    if time.time() - _counts_cache["loaded_at"] > max_age:
        if not any(PRICES_DIR.glob("*.parquet")):      # first run: nothing saved yet
            return pd.Series(dtype="int64")
        times = _dataset().to_table(columns=["snapshot_time"]).column("snapshot_time")
        _counts_cache["counts"] = times.to_pandas().value_counts().sort_index()
        _counts_cache["loaded_at"] = time.time()
    return _counts_cache["counts"]


def load_hours(hours, ids=None):
    """All rows for the given list of snapshot_times (optionally only some items)."""
    row_filter = ds.field("snapshot_time").isin([int(h) for h in hours])
    if ids is not None:
        row_filter = row_filter & ds.field("id").isin([str(i) for i in ids])
    return _finish(_dataset().to_table(filter=row_filter).to_pandas())


def load_prices(days=None, ids=None):
    """Every saved hour from the last N days (None = all), optionally only some items."""
    row_filter = None
    if days is not None:
        cutoff = int(hour_counts().index.max() - days * DAY)
        row_filter = ds.field("snapshot_time") >= cutoff
    if ids is not None:
        id_filter = ds.field("id").isin([str(i) for i in ids])
        row_filter = id_filter if row_filter is None else row_filter & id_filter
    return _finish(_dataset().to_table(filter=row_filter).to_pandas())


_guide_cache = {"loaded_at": 0.0, "table": None}


def guide_table(max_age=600):
    """
    Every saved daily guide price: id, timestamp, day, price, volume.
    Combines the full histories with the daily snapshots, keeping one
    price per item per day. Reused for max_age seconds.
    """
    if time.time() - _guide_cache["loaded_at"] > max_age:
        parts = []
        for folder in (HISTORY_DIR, HISTORY_ALL_DIR, GUIDE_DIR):
            if folder.exists() and any(folder.glob("*.parquet")):
                table = ds.dataset(folder, format="parquet").to_table(
                    columns=["id", "timestamp", "price", "volume"])
                parts.append(table.to_pandas())
        if parts:
            df = pd.concat(parts, ignore_index=True)
            df["id"] = df["id"].astype(str)
            df["day"] = df["timestamp"] // DAY                 # whole days since 1970
            df = (df.sort_values("timestamp")
                    .drop_duplicates(subset=["id", "day"], keep="last"))
        else:
            df = pd.DataFrame(columns=["id", "timestamp", "price", "volume", "day"])
        _guide_cache["table"] = df
        _guide_cache["loaded_at"] = time.time()
    return _guide_cache["table"]


def load_guide_history(item_id, days=None):
    """Daily guide prices for one item (empty if none saved). days: last N days only."""
    g = guide_table()
    df = g[g["id"] == str(item_id)].copy()
    if days is not None:
        df = df[df["timestamp"] >= time.time() - days * DAY]
    df["time"] = (pd.to_datetime(df["timestamp"], unit="s", utc=True)
                  .dt.tz_convert(TIMEZONE).dt.tz_localize(None))
    return df


# ---------------------------------------------------------------- analysis
def trusted_hours():
    """Saved hours that are not thin (e.g. not during an outage)."""
    counts = hour_counts()
    return counts[counts >= THIN_FRACTION * counts.median()].index


def _summarize(df, n_hours):
    """
    One row per item: average mid price, and volume scaled to a full window
    (so a window with fewer saved hours isn't penalised by the volume filter).
    """
    df = df.assign(
        mid=df[["avgHighPrice", "avgLowPrice"]].mean(axis=1),
        volume=df["highPriceVolume"].fillna(0) + df["lowPriceVolume"].fillna(0),
    )
    out = df.groupby("id").agg(price=("mid", "mean"), volume=("volume", "sum"))
    out["volume"] = out["volume"] * WINDOW_HOURS / n_hours
    return out


def _span(seconds):
    """3600*30 -> '30 hours', 86400*12 -> '12.0 days'."""
    hours = seconds / STEP
    return f"{hours:.0f} hours" if hours < 48 else f"{hours / 24:.1f} days"


def hourly_movers(days, min_price=0, min_volume=0):
    """
    Percent change per item between ~days ago and now, from hourly trade prices.

    Each end is the average over WINDOW_HOURS trusted hours, which smooths out
    single odd trades. Returns (DataFrame or None, message for the user).
    """
    counts = hour_counts()
    if counts.empty:
        return None, "No data saved yet."

    good = trusted_hours()
    newest = good.max()
    target = newest - days * DAY
    half = WINDOW_HOURS * STEP / 2

    # Usable as soon as part of the "then" window exists; the average then just
    # uses the saved hours on the recent side of the target.
    if target + half < counts.index.min():
        saved = _span(newest - counts.index.min() + STEP)
        return None, f"Not enough history yet: {saved} saved, needs {days} days."

    now_hours = good[good > newest - WINDOW_HOURS * STEP]
    then_hours = good[(good >= target - half) & (good <= target + half)]
    if len(then_hours) == 0:
        return None, "No trusted hours near that date (outage?)."

    now = _summarize(load_hours(now_hours), len(now_hours))
    then = _summarize(load_hours(then_hours), len(then_hours))
    both = now.join(then, lsuffix="_now", rsuffix="_then", how="inner")
    both = both[
        (both["volume_now"] >= min_volume)
        & (both["volume_then"] >= min_volume)
        & (both["price_now"] >= min_price)
    ]
    both["pct_change"] = (both["price_now"] / both["price_then"] - 1) * 100
    both["name"] = with_names(both.index)
    return both.reset_index(), f"{len(both):,} items compared"


GUIDE_TOLERANCE_DAYS = 3      # "then" may use a guide price up to 3 days before the target


def guide_movers(days, min_price=0):
    """
    Percent change per item from daily guide prices: the latest guide price vs
    the guide price on (or up to GUIDE_TOLERANCE_DAYS before) the day `days` ago.
    No volume filter: guide-price volume is a different measure from trade volume.
    Returns (DataFrame or None, message for the user).
    """
    g = guide_table()
    if g.empty:
        return None, "No guide prices saved (it's downloaded by the daily update)."

    newest_day = g["day"].max()
    target_day = newest_day - days

    latest = g[g["day"] >= newest_day - 1]                     # priced in the last ~day
    latest = latest.sort_values("day").groupby("id").last()
    past = g[(g["day"] <= target_day) & (g["day"] >= target_day - GUIDE_TOLERANCE_DAYS)]
    if past.empty:
        return None, f"Guide history doesn't reach back {days} days (it's downloaded by the daily update)."
    past = past.sort_values("day").groupby("id").last()

    both = latest[["price", "volume"]].join(past[["price", "volume"]],
                                            lsuffix="_now", rsuffix="_then", how="inner")
    both = both[(both["price_now"] >= min_price) & (both["price_then"] > 0)]
    both["pct_change"] = (both["price_now"] / both["price_then"] - 1) * 100
    both["name"] = with_names(both.index)
    both.index.name = "id"
    return both.reset_index(), f"{len(both):,} items compared"


def compute_movers(days, min_price=0, min_volume=0):
    """
    Movers for one horizon, from the best data available:
    hourly trade prices if enough are saved, otherwise daily guide prices.
    Returns (DataFrame or None, message, source label or None).
    """
    movers, message = hourly_movers(days, min_price, min_volume)
    if movers is not None:
        return movers, message, "hourly trades"
    guide, guide_message = guide_movers(days, min_price)
    if guide is not None:
        return guide, guide_message, "daily guide price"
    return None, f"{message} {guide_message}", None