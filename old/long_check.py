"""
long_check.py - can a model pick items for LONG holds (30-180 days), tested on
years of guide prices, with realistic trading costs?

Trade prices only exist since 2026-07-24, too short for long holds. But over a
long hold the guide price's lag is small next to the move, so guide prices can
stand in for trade prices, with two adjustments to keep it honest:

  1. Delayed entry. Returns are measured from ENTRY_DELAY days after the
     signal day, not the signal day itself. The guide price lags trades by
     days to weeks; by entering later, most of that catch-up has already
     happened, so the model can't profit from lag you couldn't capture.
  2. Trading cost. Every hold pays the buy-sell gap (spread) once, plus the 2%
     sales tax. Each item's spread is its median gap in the trade data
     (instant-buy vs instant-sell price); items without enough trade data get
     their price range's median.

So the return scored (and trained on) for a signal on day d, held h days, is:
    log(guide[d+DELAY+h] / guide[d+DELAY]) - spread + log(1 - tax)

Walk-forward test: for each of the last TEST_YEARS years, train on every row
whose answer ends before that year starts, test on that year. Same scoring as
trade_check.py: top 10% per price range per day vs all items.

Proxy check: for holds that fit inside the trade period, the guide-based return
above is compared with the REAL round trip (buy at instant-buy, sell at
instant-sell, minus tax) on the same items and days. If they track each other,
the long-hold results can be trusted more.

Input : data/dataset_long.parquet  (python build_dataset.py --all-items
                                    --from 2019-01-01 --out dataset_long.parquet)
        data/trade_hourly/           (for spreads and the proxy check)
Run:    python long_check.py
"""
import numpy as np
import pandas as pd

from train import FEATURES, ROOT, fit
from trade_check import (PRICE_BINS, PRICE_LABELS, SELL_TAX, DAY, MIN_TOP, TOP_FRAC,
                         clean_daily, load_raw, rank_corr_by_day)

LONG_FILE = ROOT / "data" / "dataset_long.parquet"
RESULTS_FILE = ROOT / "data" / "long_check_results.csv"

HORIZONS = [30, 60, 90, 180]
ENTRY_DELAY = 7              # days between the signal and the (simulated) purchase
TEST_YEARS = 4
MIN_SPREAD_DAYS = 10         # trade days needed to use an item's own spread
MIN_VOLUME = 20              # guide daily volume (20-day average) needed to be judged;
                             # volume only exists from Dec 2022, earlier rows aren't filtered
GUIDE_MIN_LEAF = 2000


# ------------------------------------------------------------------- data
def load_long():
    cols = FEATURES + [f"target_{h}d" for h in HORIZONS]
    df = pd.read_parquet(LONG_FILE, columns=cols).reset_index()
    df["price"] = np.exp(df["log_price"].astype("float64"))
    df["bucket"] = pd.cut(df["price"], bins=PRICE_BINS, labels=PRICE_LABELS, right=False)
    return df


def add_delayed_targets(df):
    """
    log return from day d+DELAY to d+DELAY+h, for every horizon.
    Done on a wide (day x item) table, then each row's value is looked up by
    position: row = its day, column = its item. That avoids merging tables of
    millions of rows.
    """
    logp = df.pivot(index="day", columns="id", values="log_price").astype("float32")
    first_day = logp.index.min()
    logp = logp.reindex(range(first_day, logp.index.max() + 1))
    arr = logp.to_numpy()
    rows = (df["day"] - first_day).to_numpy()
    cols = logp.columns.get_indexer(df["id"])       # each row's item column
    n = len(arr)
    for h in HORIZONS:
        a, b = rows + ENTRY_DELAY, rows + ENTRY_DELAY + h
        ok = b < n                                   # the hold must end inside the data
        vals = np.full(len(df), np.nan, dtype="float32")
        vals[ok] = arr[b[ok], cols[ok]] - arr[a[ok], cols[ok]]
        df[f"delayed_{h}d"] = vals
    return df


def spreads(df, clean):
    """Per item: median log(instant-buy / instant-sell) in the trade data, with a price-range fallback."""
    c = clean.dropna(subset=["buy_price", "sell_price"])
    c = c.assign(spread=np.log(c["buy_price"] / c["sell_price"]).clip(lower=0))
    per_item = c.groupby("id")["spread"].agg(["median", "count"])
    own = per_item.loc[per_item["count"] >= MIN_SPREAD_DAYS, "median"]
    # fallback: median spread of items in the same price range (by the item's median price)
    item_price = df.groupby("id")["price"].median()
    item_bucket = pd.cut(item_price, bins=PRICE_BINS, labels=PRICE_LABELS, right=False)
    bucket_spread = own.groupby(item_bucket.reindex(own.index), observed=True).median()
    fallback = item_bucket.map(bucket_spread).astype("float64")
    spread = own.reindex(item_price.index).fillna(fallback)
    print("typical spread (buy vs sell) by price range, from the trade data:")
    print((bucket_spread * 100).round(2).rename("spread_%").to_string())
    print(f"items using their own spread: {len(own):,} of {len(item_price):,}")
    return spread


# ---------------------------------------------------------------- scoring
def top_vs_all(test):
    rows = []
    for bucket, g in test.groupby("bucket", observed=True):
        by_day = g.groupby("day")["pred"]
        k = np.maximum(MIN_TOP, np.ceil(TOP_FRAC * by_day.transform("size")))
        top = g[by_day.rank(ascending=False, method="first") <= k]
        rows.append({"bucket": bucket, "rank_corr": rank_corr_by_day(g),
                     "items_per_day": g.groupby("day").size().mean(),
                     "top_%": top["actual"].mean() * 100, "all_%": g["actual"].mean() * 100})
    return rows


def proxy_check(df, clean, spread):
    """Guide-based net return vs the real round trip, on the same items and days."""
    buy = clean.pivot(index="day", columns="id", values="buy_price")
    sell = clean.pivot(index="day", columns="id", values="sell_price")
    days = range(min(buy.index.min(), sell.index.min()), max(buy.index.max(), sell.index.max()) + 1)
    lb, ls = np.log(buy.reindex(days)), np.log(sell.reindex(days).reindex(columns=buy.columns))
    # conservative, as in trade_check.py: enter at the higher of the day's two
    # prices (needs instant-buys that day), exit at the lower (needs instant-sells)
    entry = np.fmax(lb, ls).where(lb.notna())
    exit_ = np.fmin(lb, ls).where(ls.notna())
    print(f"\nProxy check: guide-based net return vs REAL round trip "
          f"(buy on day d+{ENTRY_DELAY} at the higher trade price, sell h days later at "
          f"the lower one, minus {SELL_TAX:.0%} tax)")
    for h in HORIZONS:
        real = (exit_.shift(-(ENTRY_DELAY + h)) - entry.shift(-ENTRY_DELAY) + np.log(1 - SELL_TAX))
        real = (real.rename_axis(index="day", columns="id").reset_index()
                    .melt(id_vars="day", var_name="id", value_name="real").dropna())
        if real.empty:
            print(f"  {h}d: not enough trade data yet")
            continue
        real["id"] = real["id"].astype(df["id"].dtype)
        m = df[["day", "id", "bucket", f"net_{h}d"]].merge(real, on=["day", "id"]).dropna()
        if m.empty:
            print(f"  {h}d: not enough trade data yet")
            continue
        corr = m[f"net_{h}d"].corr(m["real"], method="spearman")
        by = m.groupby("bucket", observed=True).agg(
            proxy_avg_pct=(f"net_{h}d", lambda x: np.expm1(x).mean() * 100),
            real_avg_pct=("real", lambda x: np.expm1(x).mean() * 100),
            rows=("real", "size"))
        print(f"\n  {h}d holds: {m['day'].nunique()} days, rank correlation proxy vs real {corr:+.3f}")
        print(by.round(2).to_string())


# --------------------------------------------------------------------- main
def main():
    df = load_long()
    print(f"loaded {len(df):,} rows, {df['id'].nunique():,} items, "
          f"{pd.to_datetime(df['day'].min() * DAY, unit='s'):%Y-%m-%d} to "
          f"{pd.to_datetime(df['day'].max() * DAY, unit='s'):%Y-%m-%d}")

    raw = load_raw(df[["day", "id", "price"]], df["id"].dtype)
    clean = clean_daily(raw)
    spread = spreads(df, clean)

    df = add_delayed_targets(df)
    cost = df["id"].map(spread).astype("float64") - np.log(1 - SELL_TAX)
    for h in HORIZONS:
        df[f"net_{h}d"] = df[f"delayed_{h}d"] - cost        # log return after costs
    proxy_check(df, clean, spread)

    results = []
    print(f"\nWalk-forward: last {TEST_YEARS} years, entry {ENTRY_DELAY} days after the signal")
    for h in HORIZONS:
        target = f"net_{h}d"
        known = df[df[target].notna()]
        last = int(known["day"].max())
        # judged only if traded enough (where volume is known; it isn't before Dec 2022)
        vol_ok = known["log_volume_20d"].isna() | (known["log_volume_20d"] >= np.log1p(MIN_VOLUME))
        for k in range(TEST_YEARS, 0, -1):
            start = last - k * 365 + 1
            train = known[known["day"] + ENTRY_DELAY + h < start]   # answers end before the test year
            test = known[(known["day"] >= start) & (known["day"] < start + 365) & vol_ok]
            if train.empty or test.empty:
                continue
            model = fit(train, target, min_samples_leaf=GUIDE_MIN_LEAF)
            t = test.assign(pred=model.predict(test[FEATURES]), actual=np.expm1(test[target]))
            year = pd.to_datetime(start * DAY, unit="s")
            print(f"  {h}d, test from {year:%Y-%m-%d}: corr {rank_corr_by_day(t):+.3f}")
            for r in top_vs_all(t):
                results.append({"horizon": f"{h}d", "test_from": f"{year:%Y-%m}", **r})

    res = pd.DataFrame(results)
    res["edge_%"] = res["top_%"] - res["all_%"]
    res.to_csv(RESULTS_FILE, index=False)
    for metric, label in [("top_%", "top%: what the picks returned after costs (positive = profit)"),
                          ("edge_%", "edge%: picks minus all items"),
                          ("all_%", "all%: average item after costs (the market)")]:
        t = res.pivot_table(index=["horizon", "test_from"], columns="bucket", values=metric,
                            sort=False)
        t = t[[b for b in PRICE_LABELS if b in t.columns]]
        print(f"\n{label}")
        print(t.round(2).to_string())
    print(f"\nreturns are per hold, after the item's buy-sell spread and {SELL_TAX:.0%} tax; "
          f"entry {ENTRY_DELAY} days after the signal. The most recent test year includes "
          "the July 2026 GE change; earlier years are from the old (slower) guide price.")


if __name__ == "__main__":
    main()