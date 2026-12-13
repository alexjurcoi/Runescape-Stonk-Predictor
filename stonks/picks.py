"""
picks.py - today's picks for each hold length, and how past picks actually did.

Each run (once a day, after update.py and backtest.py):
  1. Models: one per way of trading (instant, patient: see core.py) and hold
     length (PICK_HORIZONS in core.py: 5, 10, 15, 30 days), trained on every
     finished round trip so far (real trade prices), saved in models/ and
     retrained daily.
  2. Today's picks, per hold length: in each price range the backtest approved
     for that hold, using the way of trading that did best there, the best 10%
     of items you could really trade (the same filters as backtest.py) that the
     model expects to make money on. Sorted by expected gold. Saved to
     data/picks/picks_YYYY-MM-DD_<N>d.csv. A day's file is never overwritten,
     so the record can't change after the fact.
  3. Score: every saved pick whose hold is over is scored on real trade prices,
     the same way as backtest.py.

  Profit %  average return per pick after all costs (positive = gold made)
  Win %     share of weeks in which the picks made money on average

Run:  python main.py --picks
Redo: python main.py --picks --redo   (replace TODAY's picks and retrain the models, e.g. after a
      change to the rules. Past days are never replaced.)
Test: python main.py --picks --as-of 2026-11-01   (picks as if it were that day, using
      only what was known then; saved and scored separately as SIMULATED)
"""
import re
import sys
import time

import joblib
import numpy as np
import pandas as pd

from .core import (APPROVED_FILE, DATA, DATASET_ALL, MAX_SHARE_OF_VOLUME, OPEN_UP_TO, SELL_TAX,
                  PICK_HORIZONS, PRICE_LABELS, ROOT, STRATEGIES, TRADE_FEATURES,
                  add_trade_columns, as_date, clean_trades, fit, item_info, load_dataset,
                  target, to_day, top_mask, tradable)

SHOW = 10                  # picks printed per hold length (all of them are saved)
RETRAIN_EVERY = 1          # days; the daily run keeps the models fresh

# written at the top of every picks file, as lines starting with "#"
COLUMN_NOTES = """\
# Picks from picks.py. Columns:
# date               day the picks were made (the last day of data)
# hold_days          how long to hold: sell this many days after buying
# strategy           instant: buy and sell at once (buy at the instant-buy price, sell at the
#                      instant-sell price). patient: put in a buy offer near the instant-sell
#                      price and, at the end, a sell offer near the instant-buy price
# buy_on             buy on this day (the day after the picks)
# sell_on            sell on this day (hold_days after buying)
# bucket             price range of the item
# id, name           item id and name
# guide_price        GE guide price on the pick day (gp)
# buy_price          today's price to buy at: instant-sell price (patient) or instant-buy price (instant)
# expected_sell_price the price the model expects you to sell at when the hold is up:
#                      buy_price grown by the predicted return, with the 2% tax added back
# spread_%           gap between instant-buy and instant-sell price that day; you pay it on a quick round trip
# traded_per_day     average amount of the item traded per day over the last 14 days
# buy_limit          GE buy limit (per 4 hours)
# qty                suggested amount: one buy limit, at most {share:.0%} of traded_per_day
# gp_to_invest       qty x guide_price
# predicted_%        the model's expected return over the hold, after the 2% tax (and, for instant, the spread)
# expected_gp_profit gp_to_invest x predicted_%
"""
PICKS_DIR = DATA / "picks"
SCORE_FILE = DATA / "picks_score.csv"     # how REAL past picks did, for the dashboard


def get_model(df, strategy, h, as_of=None, force=False):
    tgt = target(strategy, h)
    model_file = ROOT / "models" / f"picks_{strategy}_{h}d.joblib"
    rows = df[df[tgt].notna()]
    if as_of is not None:                       # testing: only what had finished by then
        rows = rows[rows["day"] + 1 + h < as_of]
        return fit(rows, tgt, TRADE_FEATURES, min_samples_leaf=200)
    known_through = int(rows["day"].max())
    if model_file.exists() and not force:
        saved = joblib.load(model_file)
        if known_through - saved["trained_through"] < RETRAIN_EVERY:
            return saved["model"]
    print(f"  retraining the {h}-day {strategy} model on {len(rows):,} finished round trips "
          f"(through {as_date(known_through)})")
    model = fit(rows, tgt, TRADE_FEATURES, min_samples_leaf=200)
    model_file.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "trained_through": known_through}, model_file)
    return model


def approved_ranges(h):
    """For hold h: price range -> way of trading to use, and the ranges only opened by you."""
    if not APPROVED_FILE.exists():
        print("  no approved_ranges.csv yet: run backtest.py first. Picking in all ranges, "
              "instant, for now.")
        return {b: "instant" for b in PRICE_LABELS}, set()
    ok = pd.read_csv(APPROVED_FILE)
    for col, default in [("strategy", "instant"), ("passed", "yes"), ("hold_days", 10)]:
        if col not in ok:                       # file from an older backtest.py
            ok[col] = default
    ok = ok[ok["hold_days"] == h].copy()
    # per range: a way of trading that passed beats one that was only opened; then best profit
    ok["_pass"] = ok["passed"] == "yes"
    best = ok.sort_values(["_pass", "profit_%"], ascending=False).drop_duplicates("bucket")
    best = best.set_index("bucket").reindex([b for b in PRICE_LABELS if b in set(best["bucket"])])
    print(f"  ranges (way of trading, passed the backtest?, its {h}-day profit %, win %, skill):")
    for b, r in best.iterrows():
        print(f"    {b:<10} {r['strategy']:<8} {r['passed']:<12} {r['profit_%']:+.1f}%   "
              f"{r['win_%']:.0f}%   {r['rank_corr']:.2f}")
    if best.empty:
        print("    none")
    return best["strategy"].to_dict(), set(best.index[~best["_pass"]])


def read_picks(path):
    """A picks file, skipping the column notes at the top."""
    with open(path) as f:
        notes = sum(1 for line in f if line.startswith("#"))
    df = pd.read_csv(path, skiprows=notes)
    if "hold_days" not in df:                   # files from before there were several holds
        m = re.search(r"_(\d+)d", path.stem)
        df["hold_days"] = int(m.group(1)) if m else 10
    return df


def picks_file(day, h, simulated):
    return PICKS_DIR / f"picks_{as_date(day)}_{h}d{'_SIMULATED' if simulated else ''}.csv"


def make_picks(df, day, h, simulated, redo=False):
    t0 = time.time()
    path = picks_file(day, h, simulated)
    print(f"\n=== {h}-day hold: buy on {as_date(day + 1)}, sell on {as_date(day + 1 + h)} ===")
    if path.exists() and not redo:
        print(f"  already saved; not overwriting (use --redo to replace today's)")
        return
    today = df[(df["day"] == day)].dropna(subset=["spread"])
    today = today[tradable(today)]
    use, opened = approved_ranges(h)
    if OPEN_UP_TO:      # in ranges you opened (not passed), skip items above your price cap
        today = today[~(today["bucket"].isin(opened) & (today["price"] > OPEN_UP_TO))]
    parts = []
    for strategy in STRATEGIES:
        ranges = [b for b, s in use.items() if s == strategy]
        if not ranges:
            continue
        model = get_model(df, strategy, h, day if simulated else None, force=redo)
        t = today.assign(pred=model.predict(today[TRADE_FEATURES]), strategy=strategy)
        # top 10% of each price range, and only items the model expects to make money on
        parts.append(t[top_mask(t) & (t["pred"] > 0) & t["bucket"].isin(ranges)])
    p = pd.concat(parts) if parts else today.iloc[:0].assign(pred=np.nan, strategy="")
    p["predicted_%"] = (np.expm1(p["pred"]) * 100).round(1)
    p["spread_%"] = (np.expm1(p["spread"]) * 100).round(1)
    p["key"] = p["id"].astype(str)
    p = p.join(item_info(), on="key")
    p["date"] = as_date(day)
    p["hold_days"] = h
    p["buy_on"] = as_date(day + 1)             # the backtest buys the day after the signal
    p["sell_on"] = as_date(day + 1 + h)        # and sells h days after buying
    limit = p["buy_limit"].astype("float64").fillna(np.inf)
    p["qty"] = np.floor(np.minimum(limit, MAX_SHARE_OF_VOLUME * p["trades_per_day"]))
    p["gp_to_invest"] = (p["qty"] * p["price"]).round(0)
    p["expected_gp_profit"] = (p["gp_to_invest"] * np.expm1(p["pred"])).round(0)
    # the price you'd buy at today (patient: the instant-sell price your offer sits at;
    # instant: the instant-buy price), and the price the model expects you to sell at
    # when the hold is up: that, grown by the predicted return, with the 2% tax added back
    buy = np.where(p["strategy"] == "patient", p["instasell_today"], p["instabuy_today"])
    p["buy_price"] = pd.Series(buy, index=p.index).fillna(p["price"]).round(0)
    p["expected_sell_price"] = (p["buy_price"] * np.exp(p["pred"]) / (1 - SELL_TAX)).round(0)
    p = p[["date", "hold_days", "strategy", "buy_on", "sell_on", "bucket", "id", "name", "price",
           "buy_price", "expected_sell_price", "spread_%", "trades_per_day", "buy_limit", "qty",
           "gp_to_invest", "predicted_%", "expected_gp_profit"]].rename(columns={"price": "guide_price",
                                                 "trades_per_day": "traded_per_day"})
    p["guide_price"] = p["guide_price"].round(0)
    p["traded_per_day"] = p["traded_per_day"].round(0)
    p = p.sort_values("expected_gp_profit", ascending=False)     # biggest expected gold first
    PICKS_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        f.write(COLUMN_NOTES.format(share=MAX_SHARE_OF_VOLUME))
        p.to_csv(f, index=False)
    total = p[["gp_to_invest", "expected_gp_profit"]].sum()
    print(f"  {'replaced with' if redo else 'saved'} {len(p)} picks in {path.name}: invest "
          f"{total['gp_to_invest']:,.0f} gp, expected profit {total['expected_gp_profit']:,.0f} gp "
          f"({time.time() - t0:.0f}s)")
    if not p.empty:
        show = p.head(SHOW).drop(columns=["date", "hold_days", "buy_on", "sell_on"])
        for c in ["guide_price", "gp_to_invest", "expected_gp_profit"]:
            show[c] = show[c].map("{:,.0f}".format)
        print(f"  top {min(SHOW, len(p))} by expected gold:")
        print(show.to_string(index=False))


def score(df):
    files = sorted(PICKS_DIR.glob("picks_*.csv"))
    if not files:
        return
    picks = pd.concat([read_picks(f).assign(simulated="SIMULATED" in f.name) for f in files])
    picks["day"] = picks["date"].map(to_day)
    picks["id"] = picks["id"].astype(df["id"].dtype)
    if "strategy" not in picks:
        picks["strategy"] = "instant"           # files from before there were two ways
    picks["strategy"] = picks["strategy"].fillna("instant")
    cols = {(s, h): target(s, h) for s in STRATEGIES for h in PICK_HORIZONS}
    picks = picks.merge(df[["day", "id", *cols.values()]], on=["day", "id"], how="left")
    picks["ret"] = np.nan
    for (s, h), c in cols.items():              # each pick scored the way it was meant to trade
        m = (picks["strategy"] == s) & (picks["hold_days"] == h)
        picks.loc[m, "ret"] = np.expm1(picks.loc[m, c])
    done = picks.dropna(subset=["ret"])
    print(f"\npicks scored: {len(done):,}   not yet (hold not over, or no trade on the "
          f"buy/sell day): {len(picks) - len(done):,}")
    real = []
    for simulated, d in done.groupby("simulated"):
        d = d.assign(week=(d["day"] - d["day"].min()) // 7)
        rows = []
        for (h, b), x in d.groupby(["hold_days", "bucket"]):
            weekly = x.groupby("week")["ret"].mean()
            rows.append({"hold_days": h, "range": b, "picks": len(x),
                         "profit %": round(x["ret"].mean() * 100, 1),
                         "win %": round((weekly > 0).mean() * 100), "weeks": len(weekly)})
        rows = pd.DataFrame(rows)
        rows["_order"] = rows["range"].map({b: k for k, b in enumerate(PRICE_LABELS)})
        rows = rows.sort_values(["hold_days", "_order"]).drop(columns="_order")
        if not simulated:
            real = rows
        label = "SIMULATED (testing only)" if simulated else "REAL picks"
        print(f"\n{label}: profit % per pick after all costs, win % = share of weeks positive")
        print(rows.to_string(index=False))
    (real if len(real) else pd.DataFrame(columns=["hold_days", "range", "picks", "profit %",
                                                  "win %", "weeks"])).to_csv(SCORE_FILE, index=False)


def main():
    df = load_dataset(DATASET_ALL)
    df = add_trade_columns(df, clean_trades(df), PICK_HORIZONS)
    simulated = "--as-of" in sys.argv
    day = (to_day(sys.argv[sys.argv.index("--as-of") + 1]) if simulated
           else int(df.loc[df["spread"].notna(), "day"].max()))
    print(f"pick day: {as_date(day)}{' (SIMULATED)' if simulated else ''}")
    print(f"qty = one buy limit, at most {MAX_SHARE_OF_VOLUME:.0%} of the amount traded per day; "
          "predicted_% = expected return after tax (and the spread, if instant)")
    # --redo only ever applies to today's picks: the real run always picks for the latest day
    for h in PICK_HORIZONS:
        make_picks(df, day, h, simulated, redo="--redo" in sys.argv)
    score(df)


if __name__ == "__main__":
    main()
