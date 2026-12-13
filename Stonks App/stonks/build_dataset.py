"""
build_dataset.py - turn daily guide-price history into an ML-ready table.

Input : data/history/*.parquet      (from backfill.py: id, timestamp, price, volume)
        data/guide_daily/*.parquet  (from collect.py: same columns, one file per day,
                                     keeps the history current after the backfill)
Output: data/dataset.parquet    one row per (day, item) with
          - features: only information known on that day
          - targets:  log return over the NEXT 1, 5, 10, 15, 30 days

Rows from the last 30 days have some targets missing (the future hasn't
happened yet). They are kept on purpose: the newest day's rows are the ones
you'll score to get "what to buy now".

Run from anywhere:  python build_dataset.py
Needs pandas 2.2 or newer (for ffill's limit_area).

All-items mode:  python build_dataset.py --all-items
  Also reads data/history_all/ (from fetch_all_history.py) and keeps EVERY item,
  with no 500k filter, so tests have no item-selection bias. Only days from
  ALL_ITEMS_START on are kept, to fit in memory with ~7,000 items. Saves to
  data/dataset_all.parquet; data/dataset.parquet (what train.py uses) is untouched.

  Options (all-items mode only):
    --from YYYY-MM-DD   keep days from this date instead of ALL_ITEMS_START
    --out NAME          file name in data/ instead of dataset_all.parquet
  For long_check.py:  python build_dataset.py --all-items --from 2019-01-01 --out dataset_long.parquet
  (Many years x ~7,000 items needs several GB of memory; use a later --from if it runs out.)
"""
import sys

import numpy as np
import pandas as pd

# the data folder comes from config.py: the user's folder when installed, the
# work no matter which folder you run it from.
from .config import HOME as ROOT

HISTORY_DIR = ROOT / "data" / "history"
GUIDE_DIR = ROOT / "data" / "guide_daily"
OUT_FILE = ROOT / "data" / "dataset.parquet"

HISTORY_ALL_DIR = ROOT / "data" / "history_all"
ALL_OUT_FILE = ROOT / "data" / "dataset_all.parquet"
ALL_ITEMS_START = "2026-01-01"   # all-items mode keeps days from here on

HORIZONS = [1, 5, 10, 15, 30, 60, 90, 180]   # days ahead to forecast (60+ for long_check.py)
MIN_COVERAGE = 0.9              # drop items with prices on fewer than 90% of their days
DAY = 86400                     # seconds in a day
NEW_ITEM_MIN_PRICE = 500_000    # guide_daily items not in the backfill join once they reach this


# --------------------------------------------------------------------- load
def add_guide_daily(hist, all_items=False):
    """
    Append collect.py's daily guide snapshots to the backfilled history.

    - An item is added if it's already in the history, or if its guide price
      was NEW_ITEM_MIN_PRICE or more on any day in guide_daily. That brings in
      items released (or items that crossed 500k) after the backfill, and
      keeps them even if their price later drops. guide_daily has every
      tradeable item (~7,300), so without this filter thousands of cheap
      items with only a few days of prices would come in.
    - Where both sources have the same item on the same day, the history row
      wins, because it has volume and the guide snapshot doesn't.
    - all_items=True skips the price filter: every item is added.
    """
    files = sorted(GUIDE_DIR.glob("*.parquet"))   # collect.py's half-written ".tmp" files don't match
    if not files:
        print("no guide_daily files found, using history only")
        return hist
    guide = pd.concat([pd.read_parquet(f, columns=["id", "timestamp", "price", "volume"])
                       for f in files], ignore_index=True)
    # collect.py saves ids as text; match whatever type the history uses
    guide["id"] = guide["id"].astype(hist["id"].dtype)
    in_history = guide["id"].isin(hist["id"].unique())
    # ids that reached the price floor on at least one day
    big_ids = guide.loc[guide["price"] >= NEW_ITEM_MIN_PRICE, "id"].unique()
    is_big = guide["id"].isin(big_ids)
    new_items = guide.loc[is_big & ~in_history, "id"].nunique()
    if all_items:
        print(f"items in guide_daily that aren't in the history: "
              f"{guide.loc[~in_history, 'id'].nunique()} (all kept)")
    else:
        print(f"items added that aren't in the backfill: {new_items}")
        guide = guide[in_history | is_big]

    # drop guide rows for (item, day) pairs the history already covers.
    # A MultiIndex of (id, day) pairs lets isin() check both columns at once.
    hist_keys = pd.MultiIndex.from_arrays([hist["id"], hist["timestamp"] // DAY])
    guide_keys = pd.MultiIndex.from_arrays([guide["id"], guide["timestamp"] // DAY])
    guide = guide[~guide_keys.isin(hist_keys)]

    last = pd.to_datetime(guide["timestamp"].max(), unit="s") if len(guide) else None
    print(f"added {len(guide):,} rows from {len(files)} guide_daily files (newest: {last:%Y-%m-%d})"
          if last is not None else "guide_daily adds no new days")
    return pd.concat([hist, guide], ignore_index=True)


def arg(name, default):
    """The value after a command-line option, e.g. arg('--from', '2026-01-01')."""
    if name in sys.argv:
        return sys.argv[sys.argv.index(name) + 1]
    return default


def read_history(folder):
    """Every saved guide-price history file in a folder (empty if there are none)."""
    cols = ["id", "timestamp", "price", "volume"]
    files = sorted(folder.glob("*.parquet")) if folder.exists() else []
    if not files:
        return pd.DataFrame({"id": pd.Series(dtype="int64"), "timestamp": pd.Series(dtype="int64"),
                             "price": pd.Series(dtype="float64"),
                             "volume": pd.Series(dtype="float64")})
    return pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)


def load_clean(all_items=False):
    """
    One price per item per day, low-coverage items removed.
    Returns (df, prior_days). prior_days is only used in all-items mode: for
    each item, the days with a price before ALL_ITEMS_START, so age_days can
    still count from the item's real first price after older days are dropped.
    """
    df = read_history(HISTORY_DIR)
    if all_items:
        extra = read_history(HISTORY_ALL_DIR)
        extra["id"] = extra["id"].astype(df["id"].dtype)
        extra = extra[~extra["id"].isin(df["id"].unique())]    # history/ wins if both have an item
        print(f"history_all adds {extra['id'].nunique():,} items")
        df = pd.concat([df, extra], ignore_index=True)
    df = add_guide_daily(df, all_items)
    # a price of 0 (or below) isn't a real price, and log(0) = -infinity would
    # break every feature and target that uses it. Treat those days as missing.
    bad = (df["price"] <= 0).sum()
    df = df[df["price"] > 0]
    print(f"removed {bad:,} rows with a price of 0 or below")

    df["day"] = df["timestamp"] // DAY
    df = (df.sort_values("timestamp")
            .drop_duplicates(subset=["id", "day"], keep="last"))

    # coverage = days that have a price / data days between the item's first and
    # last price. "Data days" are days where at least one item has a price, so a
    # day collect.py missed (laptop off) doesn't count against anyone. Without
    # this, one missed day drops a 9-day-old item below 90%.
    data_days = np.sort(df["day"].unique())
    days = df.groupby("id")["day"]
    # searchsorted gives each day's position in data_days, so the difference
    # counts the data days from the item's first to last day
    span = (np.searchsorted(data_days, days.max(), side="right")
            - np.searchsorted(data_days, days.min(), side="left"))
    coverage = days.count() / span
    keep = coverage[coverage >= MIN_COVERAGE].index
    print(f"items: {len(coverage):,}  dropped for low coverage: {len(coverage) - len(keep)}")
    df = df[df["id"].isin(keep)]

    prior_days = None
    if all_items:
        start = pd.Timestamp(arg("--from", ALL_ITEMS_START)).value // 10**9 // DAY
        prior_days = df[df["day"] < start].groupby("id")["day"].nunique()
        df = df[df["day"] >= start]
    return df, prior_days


def to_wide(df, column):
    """Rows = every calendar day, columns = items."""
    wide = df.pivot(index="day", columns="id", values=column)
    return wide.reindex(range(wide.index.min(), wide.index.max() + 1))


# ----------------------------------------------------------------- features
def build_columns(price, volume):
    """
    Every feature and target as a wide (day x item) table, all the same shape.
    Each feature on day D uses only prices up to and including day D.
    """
    cols = {}
    logp = np.log(price)
    # diff() = this row minus the previous row, so this is the log return since yesterday
    daily = logp.diff()

    # price level: lets the model treat cheap and expensive items differently
    cols["log_price"] = logp

    # momentum: log return over the past n days
    for n in [1, 5, 10, 30]:
        cols[f"mom_{n}d"] = logp - logp.shift(n)

    # distance from moving average. rolling(n).mean() is the average of the
    # last n rows (today included); it's NaN until n days of history exist.
    for n in [10, 30]:
        cols[f"ma_dist_{n}d"] = logp - np.log(price.rolling(n).mean())

    # volatility: how much the daily price has been swinging over 20 days
    cols["volatility_20d"] = daily.rolling(20).std()

    # activity: share of the last 20 days with no price change at all.
    # (daily == 0) is True/False; where(daily.notna()) puts NaN back where
    # there was no price, so missing days don't count as "flat".
    flat = (daily == 0).astype(float).where(daily.notna())
    cols["flat_20d"] = flat.rolling(20).mean()

    # item age: number of days with a price so far. cumsum() is a running total,
    # and notna() is True (counted as 1) on days that have a price.
    cols["age_days"] = price.notna().cumsum().where(price.notna())

    # volume (only exists from Dec 2022, NaN before; tree models handle NaN).
    # log1p(x) = ln(1 + x), which works when volume is 0.
    # min_periods=10 means: give a value if at least 10 of the 20 days have volume.
    vol_20 = volume.rolling(20, min_periods=10).mean()
    vol_5 = volume.rolling(5, min_periods=3).mean()
    cols["log_volume_20d"] = np.log1p(vol_20)
    cols["volume_trend"] = np.log1p(vol_5) - np.log1p(vol_20)   # recent vs usual trading

    # targets: log return over the next h days. shift(-h) pulls the price from
    # h days later up onto today's row. Convert back to percent with np.expm1().
    for h in HORIZONS:
        cols[f"target_{h}d"] = logp.shift(-h) - logp

    return cols


# --------------------------------------------------------------- wide -> long
def to_long(cols, like):
    """
    Turn the wide tables into one long table, one row per (day, item).

    from_product makes every (day, item) pair in the same order that
    to_numpy().ravel() flattens a wide table: all items for day 1, then
    all items for day 2, and so on. So the columns line up row for row.
    """
    index = pd.MultiIndex.from_product([like.index, like.columns], names=["day", "id"])
    data = {name: wide.to_numpy(dtype="float32").ravel() for name, wide in cols.items()}
    long = pd.DataFrame(data, index=index)
    # backstop: any infinity left over becomes NaN, which models treat as missing
    long = long.replace([np.inf, -np.inf], np.nan)
    # keep only rows where the item had a price that day
    return long[long["log_price"].notna()]


# --------------------------------------------------------------------- main
def main():
    all_items = "--all-items" in sys.argv
    out_file = (ROOT / "data" / arg("--out", ALL_OUT_FILE.name)) if all_items else OUT_FILE
    df, prior_days = load_clean(all_items)

    price = to_wide(df, "price")
    # ffill: fill a missing day with the last known price, but only between
    # an item's first and last price ("inside"), never before release or after.
    price = price.ffill(limit_area="inside")
    # volume gets the exact same rows and columns as price, so everything lines up
    volume = to_wide(df, "volume").reindex(index=price.index, columns=price.columns)
    if all_items:
        # with thousands of items, 32-bit numbers halve the memory; the saved
        # dataset is 32-bit anyway, so nothing is lost
        price, volume = price.astype("float32"), volume.astype("float32")

    cols = build_columns(price, volume)
    if all_items:
        # add the days each item had before ALL_ITEMS_START, so age_days means
        # the same thing as in the full dataset. Adding a Series to a table
        # lines it up by column, i.e. by item.
        prior = prior_days.reindex(price.columns).fillna(0)
        cols["age_days"] = cols["age_days"] + prior
    dataset = to_long(cols, price)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(out_file)

    first = pd.to_datetime(dataset.index.get_level_values("day").min() * DAY, unit="s")
    last = pd.to_datetime(dataset.index.get_level_values("day").max() * DAY, unit="s")
    print(f"rows: {len(dataset):,}  columns: {dataset.shape[1]}  "
          f"days: {first:%Y-%m-%d} to {last:%Y-%m-%d}")
    print("rows with a known target:")
    for h in HORIZONS:
        print(f"  {h:>2}d: {dataset[f'target_{h}d'].notna().sum():,}")
    print(f"saved to {out_file}")


if __name__ == "__main__":
    main()
