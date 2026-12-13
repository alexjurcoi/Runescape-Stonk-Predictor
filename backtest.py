"""
backtest.py - how would the model's picks have done in the past?

One model, three holding periods, two numbers each:

  10-day holds   tested on REAL trade prices (the last 90 days of trade data).
                 Retrained every 7 days on everything before. Two versions, each
                 with its own model:
                   instant  buy and sell at once: you pay the buy-sell spread
                   patient  buy offer at the instant-sell price, sell offer at the
                            instant-buy price: you earn the spread, if they fill
  90/180-day     tested on GUIDE prices over the last 4 years (trade prices
  holds          don't go back that far). Entry is 7 days after the signal and
                 each hold pays the item's typical buy-sell gap + 2% tax.
                 Holds that cross the July 2026 GE change, or start within 60 days
                 after it, are left out: that change made many guide prices jump
                 at once, which would look like profit you couldn't really have made.

Glitch guards: items under 100 gp or in their first 30 days are skipped, and in
profit % / win % a single trade counts as at most +100%.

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

from core import (APPROVED_FILE, DATA, DATASET_ALL, DATASET_LONG, GUIDE_FEATURES, MAX_GAIN,
                  MIN_AGE_DAYS, MIN_PRICE, PASS_PICKS, PASS_PROFIT, PASS_WIN, PRICE_LABELS,
                  SELL_TAX, STRATEGIES, TRADE_FEATURES, add_trade_columns, as_date,
                  clean_trades, fit, item_info, item_spreads, load_dataset, rank_corr_by_day,
                  target, to_day, top_mask, tradable)

SHORT_H = 10
SHORT_TEST_DAYS = 90
RETRAIN_EVERY = 7
LONG_HORIZONS = [90, 180]
LONG_TEST_YEARS = 4
ENTRY_DELAY = 7
GE_CHANGE_DAY = to_day("2026-07-27")
GE_SETTLE_DAYS = 60        # long holds starting this soon after the change are left out too
DETAILS_FILE = DATA / "backtest_details.csv"
PICKS_FILE = DATA / "backtest_picks.parquet"   # every backtest pick, for checking
PICKS_LOG = []


def summarize(t, label, unit, block_days):
    """Profit %, win %, and details per price range, from predictions `t` (pred, ret)."""
    t = t.copy()
    t["ret_raw"] = t["ret"]
    t["ret"] = t["ret"].clip(upper=MAX_GAIN)          # glitch guard for profit % and win %
    # a pick = in the top 10% of its price range that day AND expected to make money
    t["top"] = top_mask(t) & (t["pred"] > 0)
    t["block"] = (t["day"] - t["day"].min()) // block_days
    picks = t[t["top"]]
    PICKS_LOG.append(picks[["day", "id", "bucket", "price", "pred", "ret_raw"]]
                     .rename(columns={"ret_raw": "ret"}).assign(horizon=label))
    rows = []
    for b in PRICE_LABELS:
        p, a = picks[picks["bucket"] == b], t[t["bucket"] == b]
        if p.empty:
            continue
        by_block = p.groupby("block")["ret"].mean()
        rows.append({
            "horizon": label, "unit": unit, "bucket": b,
            "profit_%": p["ret"].mean() * 100,
            "win_%": (by_block > 0).mean() * 100,
            "market_%": a["ret"].mean() * 100,
            "rank_corr": rank_corr_by_day(a),
            "items_per_day": a.groupby("day").size().mean(),
            "periods": len(by_block),
            "picks": len(p),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------- 10-day, real prices
def short_test():
    df = load_dataset(DATASET_ALL)
    clean = clean_trades(df)
    df = add_trade_columns(df, clean, [SHORT_H])
    results = []
    for strategy in STRATEGIES:
        tgt = target(strategy, SHORT_H)
        rows = df[df[tgt].notna()]
        last = int(rows["day"].max())
        first = last - SHORT_TEST_DAYS + 1
        out = []
        for cut in range(first, last + 1, RETRAIN_EVERY):
            # a round trip from day d ends on d+1+h; train only on ones finished before cut
            train = rows[rows["day"] + 1 + SHORT_H < cut]
            test = rows[(rows["day"] >= cut) & (rows["day"] < cut + RETRAIN_EVERY)]
            test = test[tradable(test)]
            if train.empty or test.empty:
                continue
            model = fit(train, tgt, TRADE_FEATURES, min_samples_leaf=200)
            out.append(test.assign(pred=model.predict(test[TRADE_FEATURES]),
                                   ret=np.expm1(test[tgt])))
        t = pd.concat(out)
        print(f"10-day {strategy} test: {as_date(first)} to {as_date(last)}, real trade prices")
        results.append(summarize(t, f"{SHORT_H}d {strategy}", "weeks", block_days=7))
    return pd.concat(results), clean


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
        crosses = ((entry_day < GE_CHANGE_DAY + GE_SETTLE_DAYS)
                   & (entry_day + h >= GE_CHANGE_DAY))
        known = df[df["net"].notna() & ~crosses]
        last = int(known["day"].max())
        traded = ((known["log_volume_20d"].isna() | (known["log_volume_20d"] >= np.log1p(20)))
                  & (known["price"] >= MIN_PRICE) & (known["age_days"] >= MIN_AGE_DAYS))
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
              f"guide prices (holds near the July 2026 GE change left out)")
        results.append(summarize(t, f"{h}d", "months", block_days=30))
    return pd.concat(results)


def main():
    short, clean = short_test()
    long_ = long_test(clean)
    res = pd.concat([short, long_], ignore_index=True)
    res.to_csv(DETAILS_FILE, index=False)

    print("\nProfit %  = average return per pick after all costs (positive = gold made);")
    print(f"            a single trade counts as at most +{MAX_GAIN:.0%}")
    print("Win %     = share of weeks (10d) or months (90d/180d) whose picks made money")
    print("weeks / months = how many the win % is based on; picks = how many trades in total")
    print("Skill     = Spearman rank correlation between predicted and actual return, per day,")
    print("            averaged. 0 = random, 1 = perfect order, below 0 = backwards.")
    print("            For markets, a steady 0.05-0.10 is already useful.")
    for h in dict.fromkeys(res["horizon"]):
        r = res[res["horizon"] == h].set_index("bucket")
        unit = r["unit"].iloc[0]
        show = pd.DataFrame({
            "profit %": r["profit_%"].round(1),
            "win %": r["win_%"].round(0).astype(int),
            unit: r["periods"],
            "picks": r["picks"],
            "skill": r["rank_corr"].round(2),
        })
        print(f"\n--- {h} hold ---")
        print(show.to_string())

    # the 5 biggest single wins per horizon: a check for bad data driving the average
    picks = pd.concat(PICKS_LOG, ignore_index=True)
    picks.to_parquet(PICKS_FILE, index=False)
    names = item_info()["name"]
    print("\nBiggest single wins per hold, before the +100% cap (check these for glitches)")
    for h, p in picks.groupby("horizon", sort=False):
        top = p.nlargest(5, "ret")
        show = pd.DataFrame({
            "bought": top["day"].map(as_date),
            "item": [names.get(str(i), i) for i in top["id"]],
            "range": top["bucket"],
            "price at signal": top["price"].round(0).astype("int64").map("{:,}".format),
            "return %": (top["ret"] * 100).round(0).astype("int64").map("{:,}".format),
        })
        print(f"\n--- {h} hold ---")
        print(show.to_string(index=False))

    # which ranges (and which way of trading) picks.py may use: the 10-day results
    short_res = res[res["horizon"].str.startswith(f"{SHORT_H}d ")].copy()
    short_res["strategy"] = short_res["horizon"].str.split().str[1]
    ok = short_res[(short_res["profit_%"] > PASS_PROFIT) & (short_res["win_%"] >= PASS_WIN)
                   & (short_res["picks"] >= PASS_PICKS)]
    ok[["strategy", "bucket", "profit_%", "win_%", "picks", "rank_corr"]].to_csv(
        APPROVED_FILE, index=False)
    print(f"\napproved for picks.py (10d profit % > {PASS_PROFIT:g}, win % >= {PASS_WIN:g}, "
          f"{PASS_PICKS}+ picks):")
    for strategy in STRATEGIES:
        b = ok.loc[ok["strategy"] == strategy, "bucket"]
        print(f"  {strategy:<8} {', '.join(b) or 'none'}")
    print(f"(details in {DETAILS_FILE.name}, every pick in {PICKS_FILE.name})")


if __name__ == "__main__":
    main()