"""
forward_test.py - the real test: make picks every day, then score them on
real trade prices once their hold is over. No backtest can be fooled by
hindsight here, because each day's picks are saved before the outcome exists.

Each run:
  1. Model: rt_model+s (trained on round-trip returns, with the spread input)
     for each horizon in HORIZONS, trained on every finished round trip so far.
     It's saved in models/ and retrained every RETRAIN_EVERY days.
  2. Picks: on the newest day that has trade data, the top 10% of each price
     range (at least 3), among items with 20+ trades/day. Saved to
     data/forward/picks_YYYY-MM-DD.csv. An existing day's file is never
     overwritten, so the record can't be changed after the fact.
  3. Scores: every saved pick whose hold has finished is scored on real trade
     prices (buy at instant-buy on the day after the signal, sell at
     instant-sell h days later, minus 2% tax), next to the average item in
     the same price range that day. Saved to data/forward/scores.csv.

Daily routine (after collect.py has been running):
    python fetch_trade_history.py       (adds the newest trade hours)
    python build_dataset.py --all-items (adds the newest guide prices)
    python forward_test.py

Testing only:  python forward_test.py --as-of 2026-11-01
  makes picks as if it were that day (training only on what was known then)
  and saves them as picks_..._SIMULATED.csv, which the scores keep separate.
"""
import sys

import joblib
import numpy as np
import pandas as pd

from train import ROOT, fit
from trade_check import (DAY, MIN_TOP, MIN_TRADES_PER_DAY, PRICE_LABELS, SELL_TAX,
                         SPREAD_FEATURES, TOP_FRAC, TRADE_MIN_LEAF)
from window_sweep import prepare

FORWARD_DIR = ROOT / "data" / "forward"
MODEL_DIR = ROOT / "models"
ITEMS_CSV = ROOT / "data" / "items.csv"
HORIZONS = [5, 10]
RETRAIN_EVERY = 7          # days


def as_date(day):
    return pd.to_datetime(int(day) * DAY, unit="s").strftime("%Y-%m-%d")


def get_model(df, h, as_of=None):
    """rt_model+s for horizon h: the saved one if it's recent enough, else retrain."""
    target = f"roundtrip_{h}d"
    rows = df[df[target].notna()]
    if as_of is not None:
        # testing: only round trips that had finished by that day
        rows = rows[rows["day"] + 1 + h < as_of]
        return fit(rows, target, features=SPREAD_FEATURES, min_samples_leaf=TRADE_MIN_LEAF)
    path = MODEL_DIR / f"forward_rt_{h}d.joblib"
    known_through = int(rows["day"].max())
    if path.exists():
        saved = joblib.load(path)
        if known_through - saved["trained_through"] < RETRAIN_EVERY:
            return saved["model"]
    print(f"  retraining the {h}d model on {len(rows):,} round trips "
          f"(through {as_date(known_through)})")
    model = fit(rows, target, features=SPREAD_FEATURES, min_samples_leaf=TRADE_MIN_LEAF)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "trained_through": known_through}, path)
    return model


def item_info():
    """id -> name and GE buy limit, from collect.py's items.csv."""
    if not ITEMS_CSV.exists():
        return pd.DataFrame(columns=["name", "buy_limit"])
    items = pd.read_csv(ITEMS_CSV, usecols=lambda c: c in ("id", "name", "limit"))
    items = items.rename(columns={"limit": "buy_limit"})
    return items.set_index(items["id"].astype(str)).drop(columns="id")


def make_picks(df, signal_day, simulated):
    tag = "_SIMULATED" if simulated else ""
    path = FORWARD_DIR / f"picks_{as_date(signal_day)}{tag}.csv"
    if path.exists():
        print(f"picks for {as_date(signal_day)} already saved; not overwriting")
        return
    today = df[(df["day"] == signal_day) & (df["trades_per_day"] >= MIN_TRADES_PER_DAY)]
    today = today.dropna(subset=["spread"])
    info = item_info()
    picks = []
    for h in HORIZONS:
        model = get_model(df, h, signal_day if simulated else None)
        t = today.assign(pred=model.predict(today[SPREAD_FEATURES]))
        by = t.groupby("bucket", observed=True)["pred"]
        k = np.maximum(MIN_TOP, np.ceil(TOP_FRAC * by.transform("size")))
        top = t[by.rank(ascending=False, method="first") <= k]
        picks.append(top.assign(horizon=h, predicted_net_pct=np.expm1(top["pred"]) * 100))
    p = pd.concat(picks)
    p["key"] = p["id"].astype(str)
    p = p.join(info, on="key")
    p["signal_day"] = as_date(signal_day)
    cols =["signal_day", "horizon", "bucket", "id", "name", "buy_limit", "price",
            "spread", "trades_per_day", "predicted_net_pct"]
    p = p[[c for c in cols if c in p.columns]].sort_values(
        ["horizon", "bucket", "predicted_net_pct"], ascending=[True, True, False])
    p = p.rename(columns={"price": "guide_price"})
    p["spread"] = (np.expm1(p["spread"]) * 100).round(2)
    p["predicted_net_pct"] = p["predicted_net_pct"].round(2)
    FORWARD_DIR.mkdir(parents=True, exist_ok=True)
    p.to_csv(path, index=False)
    print(f"saved {len(p)} picks for {as_date(signal_day)} to {path.name}")
    focus = p[(p["bucket"] == "500k-1M")]
    if len(focus):
        print(focus.drop(columns=["signal_day", "bucket"]).to_string(index=False))


def score(df):
    files = sorted(FORWARD_DIR.glob("picks_*.csv"))
    if not files:
        return
    rows = []
    for f in files:
        p = pd.read_csv(f)
        p["simulated"] = "SIMULATED" in f.name
        rows.append(p)
    picks = pd.concat(rows, ignore_index=True)
    # days since 1970, without depending on how pandas stores the dates
    picks["day"] = (pd.to_datetime(picks["signal_day"]) - pd.Timestamp("1970-01-01")) // pd.Timedelta(days=1)
    picks["id"] = picks["id"].astype(df["id"].dtype)

    liquid = df[df["trades_per_day"] >= MIN_TRADES_PER_DAY]
    out = []
    for h in HORIZONS:
        col = f"roundtrip_{h}d"
        ph = picks[picks["horizon"] == h].merge(df[["day", "id", col]], on=["day", "id"], how="left")
        # the market: every liquid item in the same price range, same signal day
        market = (liquid.dropna(subset=[col]).groupby(["day", "bucket"], observed=True)[col]
                        .apply(lambda x: np.expm1(x).mean() * 100).rename("market_pct")
                        .reset_index())
        market["bucket"] = market["bucket"].astype(str)
        ph = ph.merge(market, on=["day", "bucket"], how="left")
        ph["return_pct"] = np.expm1(ph[col]) * 100
        out.append(ph.drop(columns=[col]))
    scored = pd.concat(out, ignore_index=True)
    scored.to_csv(FORWARD_DIR / "scores.csv", index=False)

    done = scored.dropna(subset=["return_pct"])
    waiting = scored["return_pct"].isna().sum()
    print(f"\nscored picks: {len(done):,}   not finished yet (or no trade on entry/exit): {waiting:,}")
    if done.empty:
        return
    for simulated, d in done.groupby("simulated"):
        label = "SIMULATED (testing only)" if simulated else "REAL forward picks"
        day_level = d.groupby(["horizon", "bucket", "signal_day"]).agg(
            picks=("return_pct", "mean"), market=("market_pct", "first"))
        summary = day_level.groupby(["horizon", "bucket"]).agg(
            days=("picks", "size"), pick_pct=("picks", "mean"), market_pct=("market", "mean"),
            days_profitable_pct=("picks", lambda x: (x > 0).mean() * 100))
        summary["edge_pct"] = summary["pick_pct"] - summary["market_pct"]
        order = [b for b in PRICE_LABELS if b in summary.index.get_level_values("bucket")]
        summary = summary.reindex(order, level="bucket")
        print(f"\n{label}: average per signal day, after the buy-sell gap and "
              f"{SELL_TAX:.0%} tax")
        print(summary.round(2).to_string())


def main():
    df = prepare()
    signal_day = int(df.loc[df["spread"].notna(), "day"].max())
    simulated = "--as-of" in sys.argv
    if simulated:
        signal_day = int(pd.Timestamp(sys.argv[sys.argv.index("--as-of") + 1]).value
                         // 10**9 // DAY)
    print(f"signal day: {as_date(signal_day)}{' (SIMULATED)' if simulated else ''}")
    make_picks(df, signal_day, simulated)
    score(df)


if __name__ == "__main__":
    main()