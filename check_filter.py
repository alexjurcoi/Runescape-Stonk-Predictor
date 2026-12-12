"""
check_filter.py - would a "trade price reached 300k since July" filter miss
items that matter? Uses only data you already have; no downloads.

Check 1 (history): how often did an item go from under LOW to HIGH or more
         within WINDOW days, using daily guide prices from data/history/?
Check 2 (filter):  among items in data/history/ whose guide price was HIGH or
         more on some day since the trade data starts, how many have a trade
         price (data/trade_daily.parquet) that never reached LOW? Those are the
         items the filter would wrongly skip.

Run: python check_filter.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
HISTORY_DIR = ROOT / "data" / "history"
TRADE_FILE = ROOT / "data" / "trade_daily.parquet"

LOW = 300_000        # the proposed filter threshold
HIGH = 500_000       # the lowest price range we care about
WINDOW = 140         # days: about the length of the trade-data test period
DAY = 86400


def daily_guide():
    """Wide table: rows = days, columns = items, values = guide price."""
    df = pd.read_parquet(HISTORY_DIR, columns=["id", "timestamp", "price"])
    df = df[df["price"] > 0]
    df["day"] = df["timestamp"] // DAY
    df = df.sort_values("timestamp").drop_duplicates(["id", "day"], keep="last")
    wide = df.pivot(index="day", columns="id", values="price")
    wide = wide.reindex(range(wide.index.min(), wide.index.max() + 1))
    return wide.ffill(limit_area="inside")


def main():
    guide = daily_guide()
    print(f"history: {guide.shape[1]:,} items, {guide.shape[0]:,} days")

    # ---- check 1: under LOW, then HIGH+ within WINDOW days
    # The highest price over the NEXT WINDOW days: reverse the table, take a
    # rolling max (which looks backward), and reverse it back.
    future_max = guide[::-1].rolling(WINDOW, min_periods=1).max()[::-1].shift(-1)
    crossed = (guide < LOW) & (future_max >= HIGH)
    items_crossed = crossed.any()
    ever_low = (guide < LOW).any()
    print(f"\nCheck 1: items that were under {LOW:,} and reached {HIGH:,}+ within "
          f"{WINDOW} days, at any time in their history")
    print(f"  {items_crossed.sum():,} of {ever_low.sum():,} items that were ever under "
          f"{LOW:,} ({items_crossed.sum() / max(ever_low.sum(), 1):.1%})")
    # how big a share of all (item, day) chances this happens on
    low_days = (guide < LOW).sum().sum()
    print(f"  per day spent under {LOW:,}: {crossed.sum().sum() / max(low_days, 1):.2%} "
          f"of those days were followed by {HIGH:,}+ within {WINDOW} days")

    # ---- check 2: would the trade-price filter have missed any of them?
    if not TRADE_FILE.exists():
        print(f"\nCheck 2 skipped: {TRADE_FILE.name} not found (run fetch_trade_history.py)")
        return
    trade = pd.read_parquet(TRADE_FILE)
    trade["id"] = trade["id"].astype(guide.columns.dtype)
    start = int(trade["day"].min())
    in_test = guide.loc[guide.index >= start]
    big = in_test.columns[(in_test >= HIGH).any()]          # HIGH+ on some test day
    max_trade = trade.groupby("id")["trade_price"].max()
    no_trades = [i for i in big if i not in max_trade.index]
    traded = [i for i in big if i in max_trade.index]
    missed = [i for i in traded if max_trade[i] < LOW]
    print(f"\nCheck 2: items in history at {HIGH:,}+ (guide) on some day since "
          f"{pd.to_datetime(start * DAY, unit='s'):%Y-%m-%d}: {len(big):,}")
    print(f"  traded in that time: {len(traded):,}   never traded: {len(no_trades):,}")
    print(f"  traded, but trade price never reached {LOW:,} (filter would miss): {len(missed)}")
    if missed:
        print("  those items (id: highest guide since July / highest trade price):")
        for i in missed[:20]:
            print(f"    {i}: {in_test[i].max():,.0f} / {max_trade[i]:,.0f}")


if __name__ == "__main__":
    main()