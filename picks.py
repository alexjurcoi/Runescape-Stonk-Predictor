"""
picks.py - today's picks, and how past picks actually did.

Each run (once a day, after update.py):
  1. Model: trained on every finished 10-day round trip so far (real trade
     prices), saved in models/ and retrained every 7 days.
  2. Today's picks: the best 10% of each price range among items you could
     really trade (the same volume filter as backtest.py). Saved to
     data/picks/picks_YYYY-MM-DD.csv. A day's file is never overwritten, so the
     record can't change after the fact.
  3. Score: every saved pick whose 10 days are up is scored on real trade
     prices, the same way as backtest.py.

  Profit %  average return per pick after all costs (positive = gold made)
  Win %     share of weeks in which the picks made money on average

Run:  python picks.py
Test: python picks.py --as-of 2026-11-01   (picks as if it were that day, using
      only what was known then; saved and scored separately as SIMULATED)
"""
import sys

import joblib
import numpy as np
import pandas as pd

from core import (DATA, DATASET_ALL, PRICE_LABELS, ROOT, TRADE_FEATURES,
                  add_trade_columns, as_date, clean_trades, fit, is_liquid, item_info,
                  load_dataset, to_day, top_mask)

H = 10
RETRAIN_EVERY = 7
PICKS_DIR = DATA / "picks"
MODEL_FILE = ROOT / "models" / f"picks_{H}d.joblib"
TARGET = f"roundtrip_{H}d"


def get_model(df, as_of=None):
    rows = df[df[TARGET].notna()]
    if as_of is not None:                       # testing: only what had finished by then
        rows = rows[rows["day"] + 1 + H < as_of]
        return fit(rows, TARGET, TRADE_FEATURES, min_samples_leaf=200)
    known_through = int(rows["day"].max())
    if MODEL_FILE.exists():
        saved = joblib.load(MODEL_FILE)
        if known_through - saved["trained_through"] < RETRAIN_EVERY:
            return saved["model"]
    print(f"retraining on {len(rows):,} finished round trips (through {as_date(known_through)})")
    model = fit(rows, TARGET, TRADE_FEATURES, min_samples_leaf=200)
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "trained_through": known_through}, MODEL_FILE)
    return model


def make_picks(df, day, simulated):
    path = PICKS_DIR / f"picks_{as_date(day)}{'_SIMULATED' if simulated else ''}.csv"
    if path.exists():
        print(f"picks for {as_date(day)} already saved; not overwriting")
        return
    today = df[(df["day"] == day)].dropna(subset=["spread"])
    today = today[is_liquid(today)]
    model = get_model(df, day if simulated else None)
    today = today.assign(pred=model.predict(today[TRADE_FEATURES]))
    p = today[top_mask(today)].copy()
    p["predicted_%"] = (np.expm1(p["pred"]) * 100).round(1)
    p["spread_%"] = (np.expm1(p["spread"]) * 100).round(1)
    p["key"] = p["id"].astype(str)
    p = p.join(item_info(), on="key")
    p["date"] = as_date(day)
    p = p[["date", "bucket", "id", "name", "buy_limit", "price", "spread_%",
           "trades_per_day", "predicted_%"]].rename(columns={"price": "guide_price"})
    p["guide_price"] = p["guide_price"].round(0)
    p["trades_per_day"] = p["trades_per_day"].round(0)
    p = p.sort_values(["bucket", "predicted_%"], ascending=[True, False])
    PICKS_DIR.mkdir(parents=True, exist_ok=True)
    p.to_csv(path, index=False)
    print(f"saved {len(p)} picks for {as_date(day)} to {path.name}")
    print(p.drop(columns=["date"]).to_string(index=False))


def score(df):
    files = sorted(PICKS_DIR.glob("picks_*.csv"))
    if not files:
        return
    picks = pd.concat([pd.read_csv(f).assign(simulated="SIMULATED" in f.name) for f in files])
    picks["day"] = picks["date"].map(to_day)
    picks["id"] = picks["id"].astype(df["id"].dtype)
    picks = picks.merge(df[["day", "id", TARGET]], on=["day", "id"], how="left")
    picks["ret"] = np.expm1(picks[TARGET])
    done = picks.dropna(subset=["ret"])
    print(f"\npicks scored: {len(done):,}   still within their {H} days "
          f"(or no trade on entry/exit day): {len(picks) - len(done):,}")
    for simulated, d in done.groupby("simulated"):
        d = d.assign(week=(d["day"] - d["day"].min()) // 7)
        rows = []
        for b in PRICE_LABELS:
            x = d[d["bucket"] == b]
            if x.empty:
                continue
            weekly = x.groupby("week")["ret"].mean()
            rows.append({"range": b, "picks": len(x), "profit %": round(x["ret"].mean() * 100, 1),
                         "win %": round((weekly > 0).mean() * 100), "weeks": len(weekly)})
        label = "SIMULATED (testing only)" if simulated else "REAL picks"
        print(f"\n{label}: profit % per pick after all costs, win % = share of weeks positive")
        print(pd.DataFrame(rows).to_string(index=False))


def main():
    df = load_dataset(DATASET_ALL)
    df = add_trade_columns(df, clean_trades(df), [H])
    simulated = "--as-of" in sys.argv
    day = (to_day(sys.argv[sys.argv.index("--as-of") + 1]) if simulated
           else int(df.loc[df["spread"].notna(), "day"].max()))
    print(f"pick day: {as_date(day)}{' (SIMULATED)' if simulated else ''}")
    make_picks(df, day, simulated)
    score(df)


if __name__ == "__main__":
    main()
