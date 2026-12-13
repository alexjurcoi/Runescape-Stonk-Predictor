"""
picks.py - today's picks, and how past picks actually did.

Each run (once a day, after update.py):
  1. Models: one per way of trading (instant, patient: see core.py), trained on
     every finished 10-day round trip so far (real trade prices), saved in
     models/ and retrained daily.
  2. Today's picks: in each price range the backtest approved, using the way of
     trading that did best there, the best 10% of items you could really trade
     (the same filters as backtest.py). Saved to
     data/picks/picks_YYYY-MM-DD.csv. A day's file is never overwritten, so the
     record can't change after the fact.
  3. Score: every saved pick whose 10 days are up is scored on real trade
     prices, the same way as backtest.py.

  Profit %  average return per pick after all costs (positive = gold made)
  Win %     share of weeks in which the picks made money on average

Run:  python picks.py
Redo: python picks.py --redo   (replace TODAY's picks and retrain the model, e.g. after a
      change to the rules. Past days are never replaced.)
Test: python picks.py --as-of 2026-11-01   (picks as if it were that day, using
      only what was known then; saved and scored separately as SIMULATED)
"""
import sys

import joblib
import numpy as np
import pandas as pd

from core import (APPROVED_FILE, DATA, OPEN_UP_TO, MAX_SHARE_OF_VOLUME, MIN_GP_PROFIT, DATASET_ALL, PRICE_LABELS, ROOT, STRATEGIES,
                  TRADE_FEATURES, add_trade_columns, as_date, clean_trades, fit, item_info,
                  load_dataset, target, to_day, top_mask, tradable)

H = 10
RETRAIN_EVERY = 1          # days; the daily run keeps the models fresh

# written at the top of every picks file, as lines starting with "#"
COLUMN_NOTES = """\
# Picks from picks.py. Columns:
# date               day the picks were made (the last day of data)
# strategy           instant: buy and sell at once (buy at the instant-buy price, sell at the
#                      instant-sell price). patient: put in a buy offer near the instant-sell
#                      price and, at the end, a sell offer near the instant-buy price
# buy_on             buy on this day (the day after the picks)
# sell_on            sell on this day (10 days after buying)
# bucket             price range of the item
# id, name           item id and name
# guide_price        GE guide price on the pick day (gp)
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


def get_model(df, strategy, as_of=None, force=False):
    tgt = target(strategy, H)
    model_file = ROOT / "models" / f"picks_{strategy}_{H}d.joblib"
    rows = df[df[tgt].notna()]
    if as_of is not None:                       # testing: only what had finished by then
        rows = rows[rows["day"] + 1 + H < as_of]
        return fit(rows, tgt, TRADE_FEATURES, min_samples_leaf=200)
    known_through = int(rows["day"].max())
    if model_file.exists() and not force:
        saved = joblib.load(model_file)
        if known_through - saved["trained_through"] < RETRAIN_EVERY:
            return saved["model"]
    print(f"retraining the {strategy} model on {len(rows):,} finished round trips "
          f"(through {as_date(known_through)})")
    model = fit(rows, tgt, TRADE_FEATURES, min_samples_leaf=200)
    model_file.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "trained_through": known_through}, model_file)
    return model


def approved_ranges():
    """price range -> the way of trading to use there (the approved one with the best profit)."""
    if not APPROVED_FILE.exists():
        print("no approved_ranges.csv yet: run backtest.py first. Picking in all ranges, "
              "instant, for now.")
        return {b: "instant" for b in PRICE_LABELS}, set()
    ok = pd.read_csv(APPROVED_FILE)
    if "strategy" not in ok:                    # file from an older backtest.py
        ok["strategy"] = "instant"
    if "passed" not in ok:
        ok["passed"] = "yes"
    # per range: a way of trading that passed beats one that was only opened; then best profit
    ok["_pass"] = ok["passed"] == "yes"
    best = ok.sort_values(["_pass", "profit_%"], ascending=False).drop_duplicates("bucket")
    best = best.set_index("bucket").reindex([b for b in PRICE_LABELS if b in set(best["bucket"])])
    print("picking in these ranges (way of trading, passed the backtest?, its 10-day "
          "profit %, win %, model skill):")
    for b, r in best.iterrows():
        print(f"  {b:<10} {r['strategy']:<8} {r['passed']:<12} {r['profit_%']:+.1f}%   "
              f"{r['win_%']:.0f}%   {r['rank_corr']:.2f}")
    if best.empty:
        print("  none")
    return best["strategy"].to_dict(), set(best.index[~best["_pass"]])


def read_picks(path):
    """A picks file, skipping the column notes at the top."""
    with open(path) as f:
        notes = sum(1 for line in f if line.startswith("#"))
    return pd.read_csv(path, skiprows=notes)


def make_picks(df, day, simulated, redo=False):
    path = PICKS_DIR / f"picks_{as_date(day)}{'_SIMULATED' if simulated else ''}.csv"
    if path.exists() and not redo:
        print(f"picks for {as_date(day)} already saved; not overwriting "
              f"(use --redo to replace today's)")
        return
    today = df[(df["day"] == day)].dropna(subset=["spread"])
    today = today[tradable(today)]
    use, opened = approved_ranges()
    if OPEN_UP_TO:      # in ranges you opened (not passed), skip items above your price cap
        today = today[~(today["bucket"].isin(opened) & (today["price"] > OPEN_UP_TO))]
    parts = []
    for strategy in STRATEGIES:
        ranges = [b for b, s in use.items() if s == strategy]
        if not ranges:
            continue
        model = get_model(df, strategy, day if simulated else None, force=redo)
        t = today.assign(pred=model.predict(today[TRADE_FEATURES]), strategy=strategy)
        # top 10% of each price range, and only items the model expects to make money on
        parts.append(t[top_mask(t) & (t["pred"] > 0) & t["bucket"].isin(ranges)])
    p = pd.concat(parts) if parts else today.iloc[:0].assign(pred=np.nan, strategy="")
    if p.empty:
        print(f"no picks for {as_date(day)}: the model expects nothing to make money")
    p["predicted_%"] = (np.expm1(p["pred"]) * 100).round(1)
    p["spread_%"] = (np.expm1(p["spread"]) * 100).round(1)
    p["key"] = p["id"].astype(str)
    p = p.join(item_info(), on="key")
    p["date"] = as_date(day)
    p["buy_on"] = as_date(day + 1)             # the backtest buys the day after the signal
    p["sell_on"] = as_date(day + 1 + H)        # and sells H days after buying
    limit = p["buy_limit"].astype("float64").fillna(np.inf)
    p["qty"] = np.floor(np.minimum(limit, MAX_SHARE_OF_VOLUME * p["trades_per_day"]))
    p["gp_to_invest"] = (p["qty"] * p["price"]).round(0)
    p["expected_gp_profit"] = (p["gp_to_invest"] * np.expm1(p["pred"])).round(0)
    small = (p["expected_gp_profit"] < MIN_GP_PROFIT).sum()
    p = p[p["expected_gp_profit"] >= MIN_GP_PROFIT]
    print(f"{small} picks dropped for an expected profit under {MIN_GP_PROFIT:,} gp")
    p = p[["date", "strategy", "buy_on", "sell_on", "bucket", "id", "name", "price", "spread_%",
           "trades_per_day", "buy_limit", "qty", "gp_to_invest", "predicted_%",
           "expected_gp_profit"]].rename(columns={"price": "guide_price",
                                                 "trades_per_day": "traded_per_day"})
    p["guide_price"] = p["guide_price"].round(0)
    p["traded_per_day"] = p["traded_per_day"].round(0)
    p = p.sort_values(["bucket", "predicted_%"], ascending=[True, False])
    PICKS_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        f.write(COLUMN_NOTES.format(share=MAX_SHARE_OF_VOLUME))
        p.to_csv(f, index=False)
    print(f"{'replaced with' if redo else 'saved'} {len(p)} picks for {as_date(day)} in {path.name}")
    if not p.empty:
        print(f"\nbuy on {as_date(day + 1)}, sell on {as_date(day + 1 + H)} ({H}-day hold)")
        print(f"qty = one buy limit, capped at {MAX_SHARE_OF_VOLUME:.0%} of the amount traded per day")
        print("instant = buy and sell at once; patient = buy offer near the instant-sell price,")
        print("          sell offer near the instant-buy price")
        print("predicted_% = the model's expected return after tax (and the spread, if instant)")
        print("expected_gp_profit = gp_to_invest x predicted_%\n")
        print("top 5 per price range (all of them are in the file):")
        show = p.groupby("bucket", sort=False).head(5).drop(columns=["date", "buy_on", "sell_on"])
        for c in ["guide_price", "gp_to_invest", "expected_gp_profit"]:
            show[c] = show[c].map("{:,.0f}".format)
        print(show.to_string(index=False))
        total = p[["gp_to_invest", "expected_gp_profit"]].sum()
        print(f"\nall {len(p)} picks: invest {total['gp_to_invest']:,.0f} gp, "
              f"expected profit {total['expected_gp_profit']:,.0f} gp")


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
    cols = {s: target(s, H) for s in STRATEGIES}
    picks = picks.merge(df[["day", "id", *cols.values()]], on=["day", "id"], how="left")
    picks["ret"] = np.nan
    for s, c in cols.items():                   # each pick scored the way it was meant to trade
        m = picks["strategy"] == s
        picks.loc[m, "ret"] = np.expm1(picks.loc[m, c])
    done = picks.dropna(subset=["ret"])
    pd.DataFrame(columns=["range", "picks", "profit %", "win %", "weeks"]).to_csv(
        SCORE_FILE, index=False)                # reset; filled below once real picks are scored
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
        if not simulated:
            pd.DataFrame(rows).to_csv(SCORE_FILE, index=False)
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
    # --redo only ever applies to today's picks: the real run always picks for the latest day
    make_picks(df, day, simulated, redo="--redo" in sys.argv)
    score(df)


if __name__ == "__main__":
    main()