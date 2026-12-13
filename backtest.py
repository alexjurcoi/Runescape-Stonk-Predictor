"""
backtest.py - how would the model's picks have done in the past?

One model, three holding periods, two numbers each:

  10-day holds   tested on REAL trade prices (the last 90 days of trade data).
                 Retrained every 7 days on everything before.
  90/180-day     tested on GUIDE prices over the last 4 years (trade prices
  holds          don't go back that far). Entry is 7 days after the signal and
                 each hold pays the item's typical buy-sell gap + 2% tax.
                 Holds that cross the July 2026 GE change are left out: that
                 change made many guide prices jump at once, which would look
                 like profit you couldn't really have made.

  Profit %   the average return of the model's picks (best 10% of each price
             range each day) per trade, after all costs. Positive = gold made.
  Win %      the share of weeks (10-day) or months (90/180-day) in which the
             picks made money on average.

Details (correlations, market returns, items per day, per year) are saved to
data/backtest_details.csv.

Run:  python backtest.py
Needs data/dataset_all.parquet (update.py) and, for 90/180 days,
data/dataset_long.parquet (update.py --long).
"""
import numpy as np
import pandas as pd

from core import (DATA, DATASET_ALL, DATASET_LONG, GUIDE_FEATURES, PRICE_LABELS,
                  SELL_TAX, TRADE_FEATURES, add_trade_columns, as_date, clean_trades,
                  fit, is_liquid, item_spreads, load_dataset, rank_corr_by_day, to_day,
                  top_mask)

SHORT_H = 10
SHORT_TEST_DAYS = 90
RETRAIN_EVERY = 7
LONG_HORIZONS = [90, 180]
LONG_TEST_YEARS = 4
ENTRY_DELAY = 7
GE_CHANGE_DAY = to_day("2026-07-27")
DETAILS_FILE = DATA / "backtest_details.csv"


def summarize(t, label, block_days):
    """Profit %, win %, and details per price range, from predictions `t` (pred, ret)."""
    t = t.copy()
    t["top"] = top_mask(t)
    t["block"] = (t["day"] - t["day"].min()) // block_days
    picks = t[t["top"]]
    rows = []
    for b in PRICE_LABELS:
        p, a = picks[picks["bucket"] == b], t[t["bucket"] == b]
        if p.empty:
            continue
        by_block = p.groupby("block")["ret"].mean()
        rows.append({
            "horizon": label, "bucket": b,
            "profit_%": p["ret"].mean() * 100,
            "win_%": (by_block > 0).mean() * 100,
            "market_%": a["ret"].mean() * 100,
            "rank_corr": rank_corr_by_day(a),
            "items_per_day": a.groupby("day").size().mean(),
            "periods": len(by_block),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------- 10-day, real prices
def short_test():
    df = load_dataset(DATASET_ALL)
    clean = clean_trades(df)
    df = add_trade_columns(df, clean, [SHORT_H])
    target = f"roundtrip_{SHORT_H}d"
    rows = df[df[target].notna()]
    last = int(rows["day"].max())
    first = last - SHORT_TEST_DAYS + 1
    out = []
    for cut in range(first, last + 1, RETRAIN_EVERY):
        # a round trip from day d ends on d+1+h; train only on ones finished before cut
        train = rows[rows["day"] + 1 + SHORT_H < cut]
        test = rows[(rows["day"] >= cut) & (rows["day"] < cut + RETRAIN_EVERY)]
        test = test[is_liquid(test)]
        if train.empty or test.empty:
            continue
        model = fit(train, target, TRADE_FEATURES, min_samples_leaf=200)
        out.append(test.assign(pred=model.predict(test[TRADE_FEATURES]),
                               ret=np.expm1(test[target])))
    t = pd.concat(out)
    print(f"10-day test: {as_date(first)} to {as_date(last)}, real trade prices")
    return summarize(t, f"{SHORT_H}d", block_days=7), clean


# --------------------------------------------------------- 90/180-day, guide prices
def long_test(clean_all):
    if not DATASET_LONG.exists():
        print(f"{DATASET_LONG.name} not found: run update.py --long for the 90/180-day test")
        return pd.DataFrame()
    df = load_dataset(DATASET_LONG, columns=GUIDE_FEATURES)
    spread = item_spreads(df, clean_all)
    cost = df["id"].map(spread).astype("float64") - np.log(1 - SELL_TAX)

    # guide price ENTRY_DELAY days after the signal, and h days after that
    logp = df.pivot(index="day", columns="id", values="log_price").astype("float32")
    d0 = logp.index.min()
    arr = logp.reindex(range(d0, logp.index.max() + 1)).to_numpy()
    rows = (df["day"] - d0).to_numpy()
    cols = logp.columns.get_indexer(df["id"])
    del logp

    results = []
    for h in LONG_HORIZONS:
        a, b = rows + ENTRY_DELAY, rows + ENTRY_DELAY + h
        ok = b < len(arr)
        net = np.full(len(df), np.nan, dtype="float32")
        net[ok] = arr[b[ok], cols[ok]] - arr[a[ok], cols[ok]]
        df["net"] = net - cost.to_numpy()                        # log return after costs
        entry_day = df["day"] + ENTRY_DELAY
        crosses = (entry_day < GE_CHANGE_DAY) & (entry_day + h >= GE_CHANGE_DAY)
        known = df[df["net"].notna() & ~crosses]
        last = int(known["day"].max())
        traded = known["log_volume_20d"].isna() | (known["log_volume_20d"] >= np.log1p(20))
        out = []
        for k in range(LONG_TEST_YEARS, 0, -1):
            start = last - k * 365 + 1
            train = known[known["day"] + ENTRY_DELAY + h < start]
            test = known[(known["day"] >= start) & (known["day"] < start + 365) & traded]
            if train.empty or test.empty:
                continue
            model = fit(train, "net", GUIDE_FEATURES, min_samples_leaf=2000)
            out.append(test.assign(pred=model.predict(test[GUIDE_FEATURES]),
                                   ret=np.expm1(test["net"])))
        t = pd.concat(out)
        print(f"{h}-day test: {as_date(t['day'].min())} to {as_date(t['day'].max())}, "
              f"guide prices (holds crossing the July 2026 GE change left out)")
        results.append(summarize(t, f"{h}d", block_days=30))
    return pd.concat(results)


def main():
    short, clean = short_test()
    long_ = long_test(clean)
    res = pd.concat([short, long_], ignore_index=True)
    res.to_csv(DETAILS_FILE, index=False)

    table = res.pivot(index="bucket", columns="horizon", values=["profit_%", "win_%"])
    horizons = list(dict.fromkeys(res["horizon"]))
    show = pd.DataFrame(index=[b for b in PRICE_LABELS if b in table.index])
    for h in horizons:
        show[f"{h} profit %"] = table[("profit_%", h)].round(1)
        show[f"{h} win %"] = table[("win_%", h)].round(0)
    print("\nProfit % = average return per trade after all costs (positive = gold made)")
    print("Win %    = share of weeks (10d) or months (90d/180d) the picks made money\n")
    print(show.to_string())
    print(f"\n(details in {DETAILS_FILE.name})")


if __name__ == "__main__":
    main()
