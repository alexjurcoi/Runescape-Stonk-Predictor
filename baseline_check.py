"""
baseline_check.py - can one feature on its own, with no model, rank items as
well as train.py's model does?
 
For each horizon and each walk-forward test year (the exact same days as
train.py), it ranks items by one feature at a time instead of by a model's
prediction, then scores that ranking with train.py's own scoring functions.
 
How to read it:
  - If one feature (say mom_5d) gets close to the model's rank correlation,
    the model is mostly repeating that feature. With guide prices, that
    usually means it's learning how the guide price lags, not a real edge.
  - If the best single feature is far below the model, the model is combining
    features in a way that adds something.
 
Each feature's direction ("+": higher value = expect a higher return,
"-": lower value = expect a higher return) is chosen from the training years
only, so the test year is never used to pick it.
 
Input : data/dataset.parquet, data/eval_results.csv (run train.py first)
Output: data/baseline_results.csv
Run:    python baseline_check.py
"""
import time
 
import numpy as np
import pandas as pd
 
# Importing from train.py reuses its exact data loading, test years and scoring,
# so the baseline and the model are measured the same way. (train.py's main()
# doesn't run on import, because of its  if __name__ == "__main__":  guard.)
from train import (EVAL_FILE, FEATURES, HORIZONS, ROOT, load, rank_corr_by_day,
                   splits, top_vs_all)
 
OUT_FILE = ROOT / "data" / "baseline_results.csv"
SIGN_SAMPLE = 500_000   # training rows used to pick each feature's direction
 
 
def direction(train, feature, target):
    """+1 if higher feature values went with higher returns in the training years, else -1."""
    s = train[[feature, target]].dropna()
    if len(s) > SIGN_SAMPLE:
        s = s.sample(SIGN_SAMPLE, random_state=0)
    # Spearman = correlation of ranks; rank() then corr() is the fast way to get it
    c = s.rank().corr().iloc[0, 1]
    return 1 if c >= 0 else -1
 
 
def main():
    df = load()
    print(f"loaded {len(df):,} rows")
 
    rows = []
    for h in HORIZONS:
        target = f"target_{h}d"
        for year, train, test in splits(df, h):
            t0 = time.time()
            actual = np.expm1(test[target])
            for f in FEATURES:
                sign = direction(train, f, target)
                t = test.assign(pred=sign * test[f], actual=actual)
                pooled = rank_corr_by_day(t)
                for r in top_vs_all(t):
                    rows.append({"horizon": f"{h}d", "feature": f,
                                 "sign": "+" if sign > 0 else "-",
                                 "test_from": year, "pooled_corr": pooled, **r})
            print(f"  {h}d  test from {year}: done  ({time.time() - t0:.0f}s)")
 
    res = pd.DataFrame(rows)
    res.to_csv(OUT_FILE, index=False)
 
    # ---- table 1: every feature's rank correlation, all price ranges together
    # (averaged over test years). The sign shown is the 2025 test year's.
    pooled = (res.drop_duplicates(["horizon", "feature", "test_from"])
                 .groupby(["feature", "horizon"], sort=False)["pooled_corr"].mean()
                 .unstack("horizon"))         # unstack turns horizons into columns
    signs = (res[res["test_from"] == res["test_from"].max()]
                .drop_duplicates(["horizon", "feature"])
                .pivot(index="feature", columns="horizon", values="sign"))
    pooled = pooled.sort_values("30d", ascending=False)
    shown = pooled.round(3).astype(str) + " (" + signs.loc[pooled.index, pooled.columns] + ")"
    print("\nRank correlation of each single feature, all price ranges (direction in brackets)")
    print(shown.to_string())
 
    # ---- table 2: model vs best single feature, per price range
    if not EVAL_FILE.exists():
        print(f"\n{EVAL_FILE.name} not found: run train.py first for the side-by-side table")
        return
    model = (pd.read_csv(EVAL_FILE)
               .groupby(["horizon", "bucket"], sort=False)[["rank_corr", "top_return", "all_return"]]
               .mean())
    model["edge"] = model["top_return"] - model["all_return"]
 
    # the best feature per horizon is the one with the highest pooled correlation
    best = pooled.idxmax()        # horizon -> feature name
    feat = (res.groupby(["horizon", "bucket", "feature"], sort=False)
               [["rank_corr", "top_return", "all_return"]].mean())
    feat["edge"] = feat["top_return"] - feat["all_return"]
 
    out = []
    for (hz, bucket), m in model.iterrows():
        f = best[hz]
        b = feat.loc[(hz, bucket, f)]
        out.append({"horizon": hz, "bucket": bucket,
                    "model_corr": m["rank_corr"], "best_feature": f, "feature_corr": b["rank_corr"],
                    "model_edge_%": m["edge"] * 100, "feature_edge_%": b["edge"] * 100})
    side = pd.DataFrame(out).set_index(["horizon", "bucket"])
    print("\nModel vs best single feature, per price range (test years averaged)")
    print(side.round({"model_corr": 3, "feature_corr": 3,
                      "model_edge_%": 2, "feature_edge_%": 2}).to_string())
    print(f"\nall results saved to {OUT_FILE}")
 
 
if __name__ == "__main__":
    main()
 