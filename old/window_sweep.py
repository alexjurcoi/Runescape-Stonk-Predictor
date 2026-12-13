"""
window_sweep.py - does retraining more often, or training only on recent days,
make rt_model+s better? A robustness check, not a contest.

The question: if the market's "rules" change quickly, a model retrained every
day on only recent days should beat one retrained every 2 weeks on all history.
If the rules are stable, they should all come out about the same.

Every setting is tested on the SAME days (the last TEST_SPAN days that have a
known round-trip result), with the same scoring as trade_check.py: top 10% of
each price range each day, round trip = buy at instant-buy on d+1, sell at
instant-sell on d+1+h (conservatively: the worse price each day), minus
2% tax, only items with 20+ trades/day and 10+ on each side.

Settings compared, for each horizon (1, 5, 10 days):
  training:   expanding  = every day since the trade data starts
              sliding30  = only the last 30 days before each retrain
              sliding60  = only the last 60 days
  retrain:    every 1, 3, 7 or 15 days

Don't pick the single best cell: with 12 settings x 8 price ranges, some will
look good by luck. Look for a pattern that holds across price ranges and
horizons, and for the share of weeks that were profitable.

Results are saved as they finish (data/window_sweep.csv), so it's safe to stop
with Ctrl+C and re-run: finished settings are skipped.
Run:  python window_sweep.py            (full sweep, roughly 1-2 hours)
      python window_sweep.py --report   (just print the tables from what's saved)
"""
import sys
import time

import numpy as np
import pandas as pd

from train import ROOT, fit, load
from trade_check import (ALL_FILE, is_liquid, PRICE_BINS, PRICE_LABELS,
                         SPREAD_FEATURES, TOP_FRAC, MIN_TOP, TRADE_MIN_LEAF, DAY,
                         clean_daily, load_raw, rank_corr_by_day, trade_columns)

OUT_FILE = ROOT / "data" / "window_sweep.csv"
HORIZONS = [1, 5, 10]
TEST_SPAN = 90                       # days tested, the same for every setting
RETRAIN_DAYS = [15, 7, 3, 1]         # slowest first, so quick results come in early
TRAINING = {"expanding": None, "sliding60": 60, "sliding30": 30}
FOCUS = "500k-1M"                    # the range whose weekly consistency is reported


# ------------------------------------------------------------------- data
def prepare():
    """The same table trade_check.py builds: features, round-trip targets, volume."""
    df = load(ALL_FILE if ALL_FILE.exists() else None)
    df["bucket"] = pd.cut(df["price"], bins=PRICE_BINS, labels=PRICE_LABELS, right=False)
    id_dtype = df["id"].dtype
    raw = load_raw(df[["day", "id", "price"]], id_dtype)
    start = int(raw["day"].min())
    clean = clean_daily(raw)
    tc = trade_columns(clean, df[["day", "id", "log_price"]], id_dtype)
    df = df[df["day"] >= start].merge(tc, on=["day", "id"], how="left")
    return df


# ---------------------------------------------------------------- scoring
def daily_stats(test):
    """
    Per day and price range: the sum and count of the top picks' returns and
    of all items' returns. Sums (not averages) so days can be added up later.
    """
    by_day = test.groupby(["bucket", "day"], observed=True)["pred"]
    n = by_day.transform("size")
    k = np.maximum(MIN_TOP, np.ceil(TOP_FRAC * n))
    top = test[by_day.rank(ascending=False, method="first") <= k]
    agg = lambda t: t.groupby(["bucket", "day"], observed=True)["actual"].agg(["sum", "count"])
    out = agg(top).rename(columns={"sum": "top_sum", "count": "top_n"}).join(
        agg(test).rename(columns={"sum": "all_sum", "count": "all_n"}))
    return out.reset_index()


def run_setting(df, h, training_days, every):
    """Walk forward through the test days, retraining every `every` days."""
    target = f"roundtrip_{h}d"
    rows = df[df[target].notna()]
    last = int(rows["day"].max())
    first = last - TEST_SPAN + 1
    tests, skipped = [], 0
    for cut in range(first, last + 1, every):
        # a round trip from day d ends on d+1+h, so training answers must end before cut
        ends = rows["day"] + 1 + h
        mask = ends < cut
        if training_days is not None:
            mask &= ends >= cut - training_days
        train = rows[mask]
        test = rows[(rows["day"] >= cut) & (rows["day"] < cut + every)
                    & is_liquid(rows)]
        if test.empty:
            continue
        if train.empty:
            # every setting must be tested on the same days, so this is reported
            skipped += test["day"].nunique()
            continue
        model = fit(train, target, features=SPREAD_FEATURES, min_samples_leaf=TRADE_MIN_LEAF)
        tests.append(test.assign(pred=model.predict(test[SPREAD_FEATURES]),
                                 actual=np.expm1(test[target])))
    test = pd.concat(tests)
    stats = daily_stats(test)
    # rank correlation, all ranges together and per range, kept as extra rows
    corr = [{"bucket": "all", "day": -1, "corr": rank_corr_by_day(test)}]
    for b, g in test.groupby("bucket", observed=True):
        corr.append({"bucket": b, "day": -1, "corr": rank_corr_by_day(g)})
    stats = pd.concat([stats, pd.DataFrame(corr)], ignore_index=True)
    stats["first_test_day"] = first
    if skipped:
        print(f"    note: {skipped} test days skipped (no training data before them yet)")
    return stats


# ----------------------------------------------------------------- report
def report(res):
    res = res.copy()
    res["bucket"] = res["bucket"].astype(str)
    days = res[res["day"] >= 0]
    corr = res[res["day"] < 0]
    order = [(t, e) for t in TRAINING for e in sorted(RETRAIN_DAYS)]
    for h in HORIZONS:
        d = days[days["horizon"] == h]
        if d.empty:
            continue
        g = d.groupby(["training", "retrain_days", "bucket"])[["top_sum", "top_n", "all_sum", "all_n"]].sum()
        top = (g["top_sum"] / g["top_n"] * 100).unstack("bucket")
        edge = top - (g["all_sum"] / g["all_n"] * 100).unstack("bucket")
        cols = [b for b in PRICE_LABELS if b in top.columns]
        idx = [i for i in order if i in top.index]
        print(f"\n===== {h}d round trips, rt_model+s, last {TEST_SPAN} days =====")
        print("\ntop%_rt (what the picks returned; positive = profit)")
        print(top.loc[idx, cols].round(2).to_string())
        print("\nedge%_rt (picks minus random items)")
        print(edge.loc[idx, cols].round(2).to_string())

        # consistency: share of 7-day blocks where the focus range's picks made money
        f = d[d["bucket"] == FOCUS].copy()
        f["week"] = (f["day"] - f["first_test_day"]) // 7
        w = f.groupby(["training", "retrain_days", "week"])[["top_sum", "top_n"]].sum()
        weekly = (w["top_sum"] / w["top_n"])
        share = (weekly > 0).groupby(["training", "retrain_days"]).mean() * 100
        c = corr[corr["horizon"] == h].set_index(["training", "retrain_days", "bucket"])["corr"]
        summary = pd.DataFrame({
            "corr_all": c.xs("all", level="bucket"),
            f"corr_{FOCUS}": c.xs(FOCUS, level="bucket") if FOCUS in c.index.get_level_values(2) else np.nan,
            f"weeks_profitable_{FOCUS}_%": share,
            "weeks": weekly.groupby(["training", "retrain_days"]).size(),
        })
        print(f"\nranking quality and weekly consistency ({FOCUS})")
        print(summary.loc[[i for i in idx if i in summary.index]].round(3).to_string())


def main():
    done = pd.read_csv(OUT_FILE) if OUT_FILE.exists() else pd.DataFrame()
    if "--report" in sys.argv:
        report(done)
        return

    df = prepare()
    todo = [(h, t, e) for e in RETRAIN_DAYS for h in HORIZONS for t in TRAINING]
    if not done.empty:
        have = set(zip(done["horizon"], done["training"], done["retrain_days"]))
        todo = [x for x in todo if x not in have]
    print(f"{len(todo)} settings to run")
    t_all = time.time()
    try:
        for k, (h, t, e) in enumerate(todo, 1):
            t0 = time.time()
            stats = run_setting(df, h, TRAINING[t], e)
            stats = stats.assign(horizon=h, training=t, retrain_days=e)
            stats.to_csv(OUT_FILE, mode="a", header=not OUT_FILE.exists(), index=False)
            print(f"  [{k}/{len(todo)}] {h}d, {t}, retrain every {e}d: "
                  f"{time.time() - t0:.0f}s  (total {(time.time() - t_all) / 60:.0f} min)")
    except KeyboardInterrupt:
        print("stopped; finished settings are saved, re-run to continue")
    report(pd.read_csv(OUT_FILE))


if __name__ == "__main__":
    main()