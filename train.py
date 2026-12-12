"""
train.py - forecast each item's return over the next 1, 5, 10, 15 and 30 days.

Input : data/dataset.parquet        (from build_dataset.py)
Output: data/eval_results.csv       how well past picks would have done
        data/picks.csv              top predicted items right now, per price range
        models/model_{h}d.joblib    the trained models, for the dashboard later

Two stages for each horizon:
  1. Walk-forward test. For each of the last TEST_YEARS years: train only on
     data from before that year, predict that year, and check whether the top
     picks beat the average item. This is the honest "would it have worked?" test.
  2. Final model. Train on all data, then score the newest day to get picks.

Run:  python train.py
"""
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).parent
DATA_FILE = ROOT / "data" / "dataset.parquet"
EVAL_FILE = ROOT / "data" / "eval_results.csv"
PICKS_FILE = ROOT / "data" / "picks.csv"
MODEL_DIR = ROOT / "models"

HORIZONS = [1, 5, 10, 15, 30]
TEST_YEARS = 3              # walk-forward test on each of the last 3 years
MAX_TRAIN_ROWS = 2_000_000  # random sample of training rows, to keep training fast
TOP_N = 20                  # how many top picks per day per price range to evaluate
PICKS_PER_BUCKET = 10       # how many picks per price range to save for today

PRICE_BINS = [0, 500_000, 5_000_000, 50_000_000, 500_000_000, np.inf]
PRICE_LABELS = ["<500k", "500k-5M", "5M-50M", "50M-500M", "500M+"]

FEATURES = ["log_price", "mom_1d", "mom_5d", "mom_10d", "mom_30d",
            "ma_dist_10d", "ma_dist_30d", "volatility_20d", "flat_20d",
            "age_days", "log_volume_20d", "volume_trend"]

# For item names in picks.csv. Uses the same RS3_USER_AGENT environment variable
# as collect.py. If it's missing or the request fails, picks.csv just has ids.
MAPPING_URL = "https://prices.runescape.wiki/api/v2/rs/mapping"
USER_AGENT = os.environ.get("RS3_USER_AGENT", "rs3_stonks personal tracker")


# --------------------------------------------------------------------- data
def load(path=None):
    """The dataset as a table. path: another dataset file (default: DATA_FILE)."""
    df = pd.read_parquet(DATA_FILE if path is None else path)
    # reset_index turns the (day, id) row labels into ordinary columns
    df = df.reset_index()
    df["price"] = np.exp(df["log_price"].astype("float64"))
    # pd.cut sorts each price into a range from PRICE_BINS. right=False makes
    # each range include its lower edge: 500,000 exactly goes in "500k-5M".
    df["bucket"] = pd.cut(df["price"], bins=PRICE_BINS, labels=PRICE_LABELS, right=False)
    return df


# -------------------------------------------------------------------- model
def fit(train, target, features=None, min_samples_leaf=2000):
    """
    Train one gradient-boosted tree model on (a sample of) the training rows.
    features: which columns to learn from; leave it out to use FEATURES.
    min_samples_leaf: rows needed behind every rule the trees learn. 2000 suits
      millions of rows; smaller training sets need less, or the trees can
      barely split at all.
    """
    features = FEATURES if features is None else features
    if len(train) > MAX_TRAIN_ROWS:
        # Neighbouring days of the same item have nearly identical features and
        # overlapping futures, so a random sample loses very little information.
        train = train.sample(MAX_TRAIN_ROWS, random_state=0)
    model = HistGradientBoostingRegressor(
        max_iter=200,             # number of trees
        learning_rate=0.1,        # how much each tree corrects the previous ones
        max_leaf_nodes=31,        # how detailed each tree can be
        min_samples_leaf=min_samples_leaf,   # rows behind each final branch: guards against chasing noise
        l2_regularization=1.0,    # mild penalty against extreme values in the leaves
        early_stopping=False,     # its built-in check uses a random split, which leaks future data
        random_state=0,
    )
    model.fit(train[features], train[target])
    return model


# --------------------------------------------------------------- evaluation
def rank_corr_by_day(test):
    """
    Average over days of the rank correlation between predicted and actual return.
    1 = ranked items perfectly, 0 = no better than random order.

    Spearman correlation is the ordinary (Pearson) correlation of the ranks, so
    this ranks both columns within each day and computes that correlation for
    all days at once, instead of calling a function once per day. Same numbers
    as .corr(method="spearman"), much faster. Days where every actual return
    (or every prediction) is identical have nothing to rank: they become NaN
    and are left out of the average, with no warning.
    """
    d = test[["day", "pred", "actual"]].dropna()
    by_day = d.groupby("day")
    # rank within each day; ties share the average rank, as in scipy's spearmanr
    rp = by_day["pred"].rank()
    ra = by_day["actual"].rank()
    # transform("mean") gives each row its own day's average, so these are
    # each rank's distance from its day's mean rank
    dp = rp - rp.groupby(d["day"]).transform("mean")
    da = ra - ra.groupby(d["day"]).transform("mean")
    num = (dp * da).groupby(d["day"]).sum()
    den = np.sqrt((dp ** 2).groupby(d["day"]).sum() * (da ** 2).groupby(d["day"]).sum())
    per_day = num / den.where(den > 0)    # den is 0 when a day's values are all the same
    return per_day.mean()


def top_vs_all(test):
    """For each price range: average return of the daily top picks vs all items."""
    rows = []
    # observed=True: skip price ranges that have no rows (needed for pd.cut categories)
    for bucket, g in test.groupby("bucket", observed=True):
        # sort by prediction, then head(TOP_N) keeps the first TOP_N rows of each day
        top = g.sort_values("pred", ascending=False).groupby("day").head(TOP_N)
        rows.append({
            "bucket": bucket,
            "rank_corr": rank_corr_by_day(g),     # ranking quality within this price range
            "items_per_day": g.groupby("day").size().mean(),
            "top_return": top["actual"].mean(),
            "all_return": g["actual"].mean(),
        })
    return rows


def splits(df, h):
    """
    The walk-forward test years for horizon h, as (year, train, test) tuples.
    baseline_check.py uses this too, so both scripts test on exactly the same days.
    """
    target = f"target_{h}d"
    known = df[df[target].notna()]
    last_day = known["day"].max()
    for k in range(TEST_YEARS, 0, -1):
        test_start = last_day - k * 365 + 1
        test_end = test_start + 365
        # A training row on day d uses the price on day d + h as its answer.
        # Requiring d + h < test_start keeps every answer from peeking into the test year.
        train = known[known["day"] + h < test_start]
        test = known[(known["day"] >= test_start) & (known["day"] < test_end)]
        year = pd.to_datetime(test_start * 86400, unit="s").year
        # yield hands back one result and pauses here until the loop asks for the next
        yield year, train, test


def walk_forward(df, h):
    target = f"target_{h}d"
    rows = []
    for year, train, test in splits(df, h):
        t0 = time.time()
        model = fit(train, target)
        # assign adds new columns and returns a new table. expm1 turns log returns
        # back into ordinary fractions (0.05 = +5%) so averages read naturally.
        test = test.assign(pred=model.predict(test[FEATURES]),
                           actual=np.expm1(test[target]))
        corr = rank_corr_by_day(test)    # all price ranges together, for the progress line
        print(f"  {h}d  test from {year}: rank corr {corr:+.3f}  ({time.time() - t0:.0f}s)")
        # each row now carries its own price range's rank_corr from top_vs_all
        for r in top_vs_all(test):
            rows.append({"horizon": f"{h}d", "test_from": year, **r})
    return rows


# -------------------------------------------------------------------- picks
def item_names():
    """id -> name from the wiki's /mapping. Empty dict if the request fails."""
    try:
        r = requests.get(MAPPING_URL, headers={"User-Agent": USER_AGENT}, timeout=30)
        r.raise_for_status()   # turns a 403/500 response into an error we catch below
        m = pd.DataFrame(r.json()).drop_duplicates(subset="id", keep="first")
        # zip pairs up the two columns; dict turns the pairs into id -> name
        return dict(zip(m["id"].astype(str), m["name"]))
    except Exception as e:
        print(f"could not fetch item names ({e}); picks will show ids only")
        return {}


def final_picks(df, h):
    target = f"target_{h}d"
    model = fit(df[df[target].notna()], target)
    joblib.dump(model, MODEL_DIR / f"model_{h}d.joblib")   # saves the model to a file

    today = df[df["day"] == df["day"].max()]
    today = today.assign(horizon=f"{h}d",
                         predicted_pct=np.expm1(model.predict(today[FEATURES])) * 100)
    top = (today.sort_values("predicted_pct", ascending=False)
                .groupby("bucket", observed=True).head(PICKS_PER_BUCKET))
    # list each price range together, best pick first
    return top.sort_values(["bucket", "predicted_pct"], ascending=[True, False])


# --------------------------------------------------------------------- main
def main():
    MODEL_DIR.mkdir(exist_ok=True)
    df = load()
    print(f"loaded {len(df):,} rows")

    eval_rows, picks = [], []
    for h in HORIZONS:
        print(f"horizon {h}d")
        eval_rows += walk_forward(df, h)
        picks.append(final_picks(df, h))

    # ---- evaluation summary, averaged over the test years
    ev = pd.DataFrame(eval_rows)
    ev.to_csv(EVAL_FILE, index=False)
    summary = ev.groupby(["horizon", "bucket"], sort=False)[
        ["rank_corr", "items_per_day", "top_return", "all_return"]].mean()
    summary["edge"] = summary["top_return"] - summary["all_return"]
    for col in ["top_return", "all_return", "edge"]:
        summary[col] = (summary[col] * 100).round(2)   # fractions -> percent
    summary["rank_corr"] = summary["rank_corr"].round(3)
    summary["items_per_day"] = summary["items_per_day"].round(0)
    print(f"\nTop {TOP_N} picks vs all items (average % return over the horizon, test years only)")
    print(summary.to_string())

    # ---- today's picks
    names = item_names()
    p = pd.concat(picks)
    # map looks up each id in the names dict
    p["name"] = p["id"].astype(str).map(names)
    p["price"] = p["price"].round(0)
    p["predicted_pct"] = p["predicted_pct"].round(2)
    p = p[["horizon", "bucket", "id", "name", "price", "predicted_pct"]]
    p.to_csv(PICKS_FILE, index=False)
    as_of = pd.to_datetime(df["day"].max() * 86400, unit="s")
    print(f"\npicks as of {as_of:%Y-%m-%d} saved to {PICKS_FILE}")
    print(p[p["horizon"] == "30d"].to_string(index=False))


if __name__ == "__main__":
    main()